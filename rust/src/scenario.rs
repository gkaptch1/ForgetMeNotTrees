//! Generic multi-epoch evolution framework for building and benchmarking
//! forests incrementally.
//!
//! # Overview
//!
//! An [`EvolutionPlan`] describes how a forest grows through multiple stages
//! and epochs, with optional checkpoints saved to disk at specified points.
//! Each checkpoint writes three files:
//!
//! - `{name}.fmnf` — the serialized forest
//! - `{name}.state` — compact text log of epoch-by-epoch key assignments
//! - `{name}.probes` — precomputed probe targets for benchmarking
//!
//! The `.state` file contains enough information to continue the evolution
//! from any checkpoint via [`continue_evolution`].

use crate::fmn::FMNForest;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

// ──────────────────────────── Types ────────────────────────────

/// Describes an incremental evolution of a forest through stages,
/// with checkpoints saved at specified epoch boundaries.
#[derive(Clone, Debug)]
pub struct EvolutionPlan {
    pub name: String,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Entries per FMN leaf (0 = one leaf per epoch batch).
    pub max_entries_per_leaf: u32,
    /// Leaves per bucket — a power of two. Part of what the
    /// evolution's forests commit, so a fixture built under one value is
    /// not readable under another.
    pub bucket_leaves: u64,
    pub stages: Vec<Stage>,
    pub checkpoints: Vec<CheckpointDef>,
}

/// A group of epochs with uniform parameters.
#[derive(Clone, Debug)]
pub struct Stage {
    pub num_epochs: usize,
    pub fresh_per_epoch: usize,
    /// Small fixed number of existing keys to re-insert each epoch.
    pub updates_per_epoch: usize,
    pub update_selection: UpdateSelection,
}

/// How to pick which existing keys to update.
#[derive(Clone, Debug)]
pub enum UpdateSelection {
    /// No updates (convenience — same as updates_per_epoch = 0).
    None,
    /// Deterministic stride across all existing keys, shifted each epoch.
    Spread,
}

/// When to save a checkpoint during the evolution.
#[derive(Clone, Debug)]
pub struct CheckpointDef {
    /// Save after this absolute epoch index completes (0-based).
    pub after_epoch: usize,
    /// Checkpoint name — files will be `{name}.fmnf`, `{name}.state`, `{name}.probes`.
    pub name: String,
}

/// Per-epoch log of what happened — stored in the `.state` file.
#[derive(Clone, Debug)]
pub struct EpochLog {
    pub epoch: usize,
    /// Key index range for fresh keys: [fresh_start, fresh_end).
    pub fresh_start: usize,
    pub fresh_end: usize,
    /// Key indices of existing keys that were updated this epoch.
    pub updated_keys: Vec<usize>,
}

/// What category of key to probe in benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeCategory {
    /// Key from epoch 0, never updated.
    NeverUpdatedEarly,
    /// Key from the last epoch, never updated.
    NeverUpdatedLate,
    /// Key last updated in a middle epoch.
    UpdatedMiddle,
    /// Key updated in the final epoch.
    UpdatedRecently,
}

/// A single probe target: category, key index, and the epoch to pass to `prove_latest`.
#[derive(Clone, Debug)]
pub struct ProbeTarget {
    pub category: ProbeCategory,
    pub key_index: usize,
    pub entry_epoch: usize,
}

/// Loaded evolution state from a `.state` file.
#[derive(Clone, Debug)]
pub struct EvolutionState {
    pub next_key_index: usize,
    pub current_epoch: usize,
    pub total_leaves: usize,
    pub unique_keys: usize,
    pub epoch_logs: Vec<EpochLog>,
}

// ──────────────────────────── Key helpers ────────────────────────────

pub fn scenario_key(i: usize) -> Vec<u8> {
    format!("skey-{i:08}").into_bytes()
}

pub fn scenario_val(i: usize, epoch: usize) -> Vec<u8> {
    format!("sval-{i:08}-e{epoch:04}").into_bytes()
}

// ──────────────────────────── Spread selection ────────────────────────────

/// Select `count` keys from `0..existing_keys` using deterministic stride,
/// shifted by `epoch` so different epochs touch different keys.
fn select_spread(existing_keys: usize, count: usize, epoch: usize) -> Vec<usize> {
    if existing_keys == 0 || count == 0 {
        return vec![];
    }
    let count = count.min(existing_keys);
    let step = existing_keys / count;
    if step == 0 {
        return (0..count).collect();
    }
    let offset = (epoch.wrapping_mul(7)) % step;
    (0..count).map(|i| (offset + i * step) % existing_keys).collect()
}

// ──────────────────────────── Build evolution ────────────────────────────

/// Build an evolution from scratch and write checkpoints to `fixture_dir`.
pub fn build_evolution(plan: &EvolutionPlan, fixture_dir: &str) {
    let mut forest = FMNForest::with_evict(
        plan.m,
        plan.k,
        plan.lam,
        plan.max_entries_per_leaf,
        plan.bucket_leaves,
    );
    let mut state = EvolutionState {
        next_key_index: 0,
        current_epoch: 0,
        total_leaves: 0,
        unique_keys: 0,
        epoch_logs: Vec::new(),
    };

    run_evolution(plan, fixture_dir, &mut forest, &mut state, 0);
}

/// Continue an evolution from a saved checkpoint.
///
/// `from_checkpoint` is the name of an existing checkpoint (without extension).
/// The plan's stages are applied starting from the state saved in that checkpoint.
/// **Important:** `plan.checkpoints[*].after_epoch` must use absolute epoch indices
/// (i.e., counting from the very first epoch of the original evolution, not relative
/// to the continuation point).
pub fn continue_evolution(plan: &EvolutionPlan, fixture_dir: &str, from_checkpoint: &str) {
    let state_path = Path::new(fixture_dir).join(format!("{from_checkpoint}.state"));
    let mut state = load_state(&state_path)
        .unwrap_or_else(|e| panic!("load state {}: {e}", state_path.display()));

    let fmnf_path = Path::new(fixture_dir).join(format!("{from_checkpoint}.fmnf"));
    let mut forest = FMNForest::load_from_file(&fmnf_path)
        .unwrap_or_else(|e| panic!("load forest {}: {e}", fmnf_path.display()));

    // Warm root bloom caches so merges during bulk_add can proceed. A root
    // above bucket height carries no filter, so there is nothing to warm.
    for root in forest.roots.iter().filter(|r| r.bloom_root.is_some()) {
        root.get_bloom(plan.m, plan.k, plan.lam);
    }

    let start_epoch = state.current_epoch + 1;
    run_evolution(plan, fixture_dir, &mut forest, &mut state, start_epoch);
}

/// Core evolution loop shared by `build_evolution` and `continue_evolution`.
fn run_evolution(
    plan: &EvolutionPlan,
    fixture_dir: &str,
    forest: &mut FMNForest,
    state: &mut EvolutionState,
    start_epoch: usize,
) {
    // Build a set of checkpoint epoch indices for fast lookup.
    let checkpoint_map: std::collections::HashMap<usize, &CheckpointDef> = plan
        .checkpoints
        .iter()
        .map(|c| (c.after_epoch, c))
        .collect();

    let mut abs_epoch = start_epoch;

    for stage in &plan.stages {
        for _ in 0..stage.num_epochs {
            // Skip epochs that were already completed.
            if abs_epoch < start_epoch {
                abs_epoch += 1;
                continue;
            }

            forest.current_epoch = abs_epoch as u64;

            let mut items: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

            // ── Updates ──
            let updates = match stage.update_selection {
                UpdateSelection::None => vec![],
                UpdateSelection::Spread => {
                    select_spread(state.unique_keys, stage.updates_per_epoch, abs_epoch)
                }
            };
            for &ki in &updates {
                items.push((scenario_key(ki), scenario_val(ki, abs_epoch)));
            }

            // ── Fresh keys ──
            let fresh_start = state.next_key_index;
            for _ in 0..stage.fresh_per_epoch {
                let ki = state.next_key_index;
                state.next_key_index += 1;
                items.push((scenario_key(ki), scenario_val(ki, abs_epoch)));
            }
            let fresh_end = state.next_key_index;

            state.total_leaves += items.len();
            state.unique_keys = state.next_key_index;

            state.epoch_logs.push(EpochLog {
                epoch: abs_epoch,
                fresh_start,
                fresh_end,
                updated_keys: updates,
            });

            let t = Instant::now();
            forest.bulk_add(items);
            let elapsed = t.elapsed();

            print!(
                "  epoch {abs_epoch:>3}: +{} fresh",
                fresh_end - fresh_start
            );
            let n_upd = state.epoch_logs.last().unwrap().updated_keys.len();
            if n_upd > 0 {
                print!(", {n_upd} updates");
            }
            println!(
                " → {} total entries ({:.1}s)",
                state.total_leaves,
                elapsed.as_secs_f64()
            );

            state.current_epoch = abs_epoch;

            // ── Checkpoint? ──
            if let Some(cp) = checkpoint_map.get(&abs_epoch) {
                save_checkpoint(plan, forest, state, fixture_dir, cp);
            }

            abs_epoch += 1;
        }
    }
}

/// Save a checkpoint: .fmnf + .state + .probes files.
fn save_checkpoint(
    plan: &EvolutionPlan,
    forest: &mut FMNForest,
    state: &EvolutionState,
    fixture_dir: &str,
    cp: &CheckpointDef,
) {
    std::fs::create_dir_all(fixture_dir).expect("create fixture dir");

    let fmnf_path = Path::new(fixture_dir).join(format!("{}.fmnf", cp.name));
    let state_path = Path::new(fixture_dir).join(format!("{}.state", cp.name));
    let probes_path = Path::new(fixture_dir).join(format!("{}.probes", cp.name));

    print!("  ── checkpoint '{}' … ", cp.name);
    std::io::stdout().flush().ok();

    let t = Instant::now();

    // Evict for compact storage.
    forest.evict_internal_blooms();
    forest.save_to_file(&fmnf_path).expect("save checkpoint fmnf");

    // Write state.
    save_state(state, &state_path).expect("save state");

    // Compute and write probes.
    let num_epochs = state.current_epoch + 1;
    let probes = compute_probes(&state.epoch_logs, num_epochs, 3);
    save_probes(&probes, &cp.name, &probes_path).expect("save probes");

    let kb = std::fs::metadata(&fmnf_path)
        .map(|m| m.len() / 1024)
        .unwrap_or(0);
    println!(
        "{} KB, {:.1}s",
        kb,
        t.elapsed().as_secs_f64()
    );

    // Warm root caches back up for next epoch (roots above bucket height
    // carry no filter).
    for root in forest.roots.iter().filter(|r| r.bloom_root.is_some()) {
        root.get_bloom(plan.m, plan.k, plan.lam);
    }
}

// ──────────────────────────── Probe computation ────────────────────────────

/// Compute probe targets from epoch logs.
///
/// For each applicable [`ProbeCategory`], finds `count` distinct keys.
pub fn compute_probes(
    epoch_logs: &[EpochLog],
    num_epochs: usize,
    count: usize,
) -> Vec<ProbeTarget> {
    let mut probes = Vec::new();

    if epoch_logs.is_empty() {
        return probes;
    }

    // Build a quick lookup: key_index → last epoch it was updated in.
    // Only tracks keys that have been updated at least once.
    let mut updated_last_epoch: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for log in epoch_logs {
        for &ki in &log.updated_keys {
            updated_last_epoch.insert(ki, log.epoch);
        }
    }

    let last_epoch = epoch_logs.last().unwrap().epoch;

    // ── NeverUpdatedEarly: key from epoch 0, never updated ──
    if let Some(first_log) = epoch_logs.first() {
        let mut found = 0;
        let range_len = first_log.fresh_end - first_log.fresh_start;
        let step = if range_len > count { range_len / count } else { 1 };
        let mut i = first_log.fresh_start;
        while found < count && i < first_log.fresh_end {
            if !updated_last_epoch.contains_key(&i) {
                probes.push(ProbeTarget {
                    category: ProbeCategory::NeverUpdatedEarly,
                    key_index: i,
                    entry_epoch: first_log.epoch,
                });
                found += 1;
            }
            i += step;
        }
    }

    // ── NeverUpdatedLate: key from the last epoch, never updated ──
    if let Some(last_log) = epoch_logs.last() {
        let mut found = 0;
        let range_len = last_log.fresh_end - last_log.fresh_start;
        let step = if range_len > count { range_len / count } else { 1 };
        let mut i = last_log.fresh_start;
        while found < count && i < last_log.fresh_end {
            // Fresh keys from the last epoch can't have been updated.
            probes.push(ProbeTarget {
                category: ProbeCategory::NeverUpdatedLate,
                key_index: i,
                entry_epoch: last_log.epoch,
            });
            found += 1;
            i += step;
        }
    }

    // ── UpdatedMiddle: key whose last update was in a "middle" epoch ──
    if num_epochs >= 3 {
        let mid_lo = 1;
        let mid_hi = last_epoch.saturating_sub(1);
        let mut found = 0;
        // Collect candidate (key, epoch) pairs from middle epochs.
        for log in epoch_logs {
            if found >= count {
                break;
            }
            if log.epoch >= mid_lo && log.epoch <= mid_hi {
                for &ki in &log.updated_keys {
                    if found >= count {
                        break;
                    }
                    // Only include if this is still the LAST update for this key.
                    if updated_last_epoch.get(&ki) == Some(&log.epoch) {
                        probes.push(ProbeTarget {
                            category: ProbeCategory::UpdatedMiddle,
                            key_index: ki,
                            entry_epoch: log.epoch,
                        });
                        found += 1;
                    }
                }
            }
        }
    }

    // ── UpdatedRecently: key updated in the final epoch ──
    if let Some(last_log) = epoch_logs.last() {
        let mut found = 0;
        for &ki in &last_log.updated_keys {
            if found >= count {
                break;
            }
            probes.push(ProbeTarget {
                category: ProbeCategory::UpdatedRecently,
                key_index: ki,
                entry_epoch: last_log.epoch,
            });
            found += 1;
        }
    }

    probes
}

// ──────────────────────────── State I/O ────────────────────────────

fn save_state(state: &EvolutionState, path: &Path) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "next_key_index {}", state.next_key_index)?;
    writeln!(f, "current_epoch {}", state.current_epoch)?;
    writeln!(f, "total_leaves {}", state.total_leaves)?;
    writeln!(f, "unique_keys {}", state.unique_keys)?;
    for log in &state.epoch_logs {
        write!(f, "epoch {} {} {}", log.epoch, log.fresh_start, log.fresh_end)?;
        for &ki in &log.updated_keys {
            write!(f, " {ki}")?;
        }
        writeln!(f)?;
    }
    f.flush()?;
    Ok(())
}

fn load_state(path: &Path) -> Result<EvolutionState, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;

    let mut next_key_index = 0usize;
    let mut current_epoch = 0usize;
    let mut total_leaves = 0usize;
    let mut unique_keys = 0usize;
    let mut epoch_logs = Vec::new();

    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "next_key_index" => {
                next_key_index = parts[1].parse().map_err(|e| format!("parse: {e}"))?;
            }
            "current_epoch" => {
                current_epoch = parts[1].parse().map_err(|e| format!("parse: {e}"))?;
            }
            "total_leaves" => {
                total_leaves = parts[1].parse().map_err(|e| format!("parse: {e}"))?;
            }
            "unique_keys" => {
                unique_keys = parts[1].parse().map_err(|e| format!("parse: {e}"))?;
            }
            "epoch" => {
                let epoch: usize = parts[1].parse().map_err(|e| format!("parse: {e}"))?;
                let fresh_start: usize = parts[2].parse().map_err(|e| format!("parse: {e}"))?;
                let fresh_end: usize = parts[3].parse().map_err(|e| format!("parse: {e}"))?;
                let updated_keys: Vec<usize> = parts[4..]
                    .iter()
                    .map(|s| s.parse().map_err(|e| format!("parse: {e}")))
                    .collect::<Result<_, _>>()?;
                epoch_logs.push(EpochLog {
                    epoch,
                    fresh_start,
                    fresh_end,
                    updated_keys,
                });
            }
            _ => {} // ignore unknown keys for forward compat
        }
    }

    Ok(EvolutionState {
        next_key_index,
        current_epoch,
        total_leaves,
        unique_keys,
        epoch_logs,
    })
}

fn save_probes(probes: &[ProbeTarget], checkpoint_name: &str, path: &Path) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "# Probes for {checkpoint_name}")?;
    writeln!(f, "# category key_index entry_epoch")?;
    for p in probes {
        let cat = match p.category {
            ProbeCategory::NeverUpdatedEarly => "never_updated_early",
            ProbeCategory::NeverUpdatedLate => "never_updated_late",
            ProbeCategory::UpdatedMiddle => "updated_middle",
            ProbeCategory::UpdatedRecently => "updated_recently",
        };
        writeln!(f, "{cat} {} {}", p.key_index, p.entry_epoch)?;
    }
    f.flush()?;
    Ok(())
}

/// Load precomputed probe targets from a `.probes` file.
pub fn load_probes(fixture_dir: &str, checkpoint_name: &str) -> Vec<ProbeTarget> {
    let path = Path::new(fixture_dir).join(format!("{checkpoint_name}.probes"));
    let contents = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));

    let mut probes = Vec::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            continue;
        }
        let category = match parts[0] {
            "never_updated_early" => ProbeCategory::NeverUpdatedEarly,
            "never_updated_late" => ProbeCategory::NeverUpdatedLate,
            "updated_middle" => ProbeCategory::UpdatedMiddle,
            "updated_recently" => ProbeCategory::UpdatedRecently,
            _ => continue,
        };
        let key_index: usize = match parts[1].parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let entry_epoch: usize = match parts[2].parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        probes.push(ProbeTarget {
            category,
            key_index,
            entry_epoch,
        });
    }
    probes
}

// ──────────────────────────── Default plan ────────────────────────────

/// The default evolution plan used by `gen_fixtures` and `quick_bench`.
///
/// Stage 0: 2 epochs × 100,000 fresh, no updates
/// Stage 1: 16 epochs × 50,000 fresh, 15 updates (Spread)
///
/// Checkpoints after epochs 1, 9, and 17.
///
/// Every epoch is ONE leaf (cap 0): one commit is one leaf, and an entry's
/// epoch is its leaf position plus one, so probe epochs (counted from 0
/// here) are proved at `entry_epoch + 1`.
pub fn default_evolution() -> EvolutionPlan {
    EvolutionPlan {
        name: "default".into(),
        m: 27,
        k: 2,
        lam: 256,
        max_entries_per_leaf: 0,
        bucket_leaves: crate::store::DEFAULT_BUCKET_LEAVES,
        stages: vec![
            Stage {
                num_epochs: 2,
                fresh_per_epoch: 100_000,
                updates_per_epoch: 0,
                update_selection: UpdateSelection::None,
            },
            Stage {
                num_epochs: 16,
                fresh_per_epoch: 50_000,
                updates_per_epoch: 15,
                update_selection: UpdateSelection::Spread,
            },
        ],
        checkpoints: vec![
            CheckpointDef {
                after_epoch: 1,
                name: "evo-200k-2ep".into(),
            },
            CheckpointDef {
                after_epoch: 9,
                name: "evo-600k-10ep".into(),
            },
            CheckpointDef {
                after_epoch: 17,
                name: "evo-1000k-18ep".into(),
            },
        ],
    }
}

/// Human-readable label for a [`ProbeCategory`].
pub fn probe_category_label(cat: ProbeCategory) -> &'static str {
    match cat {
        ProbeCategory::NeverUpdatedEarly => "NeverUpdatedEarly",
        ProbeCategory::NeverUpdatedLate => "NeverUpdatedLate",
        ProbeCategory::UpdatedMiddle => "UpdatedMiddle",
        ProbeCategory::UpdatedRecently => "UpdatedRecently",
    }
}
