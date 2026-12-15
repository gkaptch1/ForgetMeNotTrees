//! Traffic shaping: the label universe, who gets updated, who gets
//! queried, and how far back monitoring looks.
//!
//! Labels are PRF-derived from a seed and an index, so a run is
//! reproducible and any process can name label `i` without sharing
//! state: `label(i) = blake3(seed ‖ "label" ‖ i)[..16]`. The universe
//! grows as the update stream registers new labels; index 0 is the
//! oldest (deepest in the forest, most expensive to prove absent
//! against) and index `n-1` the newest.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::store::{LABEL_LEN, VALUE_LEN};

/// PRF label/value space shared by every thread of a run.
#[derive(Debug, Clone, Copy)]
pub struct LabelSpace {
    pub seed: u64,
}

impl LabelSpace {
    pub fn new(seed: u64) -> LabelSpace {
        LabelSpace { seed }
    }

    pub fn label(&self, index: u64) -> Vec<u8> {
        let mut h = blake3::Hasher::new();
        h.update(&self.seed.to_be_bytes());
        h.update(b"fmn-loadgen-label");
        h.update(&index.to_be_bytes());
        h.finalize().as_bytes()[..LABEL_LEN].to_vec()
    }

    /// A distinct value per (label, version) so an update really changes
    /// the committed leaf.
    pub fn value(&self, index: u64, version: u64) -> Vec<u8> {
        let mut h = blake3::Hasher::new();
        h.update(&self.seed.to_be_bytes());
        h.update(b"fmn-loadgen-value");
        h.update(&index.to_be_bytes());
        h.update(&version.to_be_bytes());
        let mut v = h.finalize().as_bytes().to_vec();
        v.truncate(VALUE_LEN);
        v
    }
}

/// How an existing label is chosen — for update targets and for queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pick {
    /// Every registered label equally likely.
    Uniform,
    /// Recency-biased: rank ~ Exp(lambda) over the reversed index, so
    /// larger lambda concentrates harder on the newest labels.
    Recent { lambda: f64 },
    /// Truncated power law over recency rank (rank 1 = newest). The
    /// continuous inverse-CDF form — O(1), no tables, which matters when
    /// the universe is 2^31 labels.
    Zipf { s: f64 },
    /// Adversarial: uniform over the oldest `fraction` of the universe —
    /// the deepest leaves, the longest absence scripts.
    Oldest { fraction: f64 },
    /// A label that is in NO store: indices offset by [`ABSENT_OFFSET`],
    /// far beyond any registrable universe, so the PRF yields labels the
    /// update stream can never commit. For monitor mixes: an absent label
    /// has no entry to reveal, so every answer is a pure non-membership
    /// proof over the window, Unchanged at ANY bound. A lookup on
    /// this mix answers NotFound and counts as an error; that is the mix
    /// being used for the wrong op, not a server fault.
    Absent,
}

/// Index offset for [`Pick::Absent`]: 2^40 labels is ~500x the 2^31
/// design point, so a growing universe cannot reach the absent range and
/// quietly turn "absent" labels real mid-run.
pub const ABSENT_OFFSET: u64 = 1 << 40;

impl Pick {
    /// Parse `uniform`, `recent:2.0`, `zipf:1.1`, `oldest:0.01`.
    pub fn parse(spec: &str) -> Result<Pick, String> {
        let (name, arg) = match spec.split_once(':') {
            Some((n, a)) => (n, Some(a)),
            None => (spec, None),
        };
        let num = |d: f64| -> Result<f64, String> {
            match arg {
                None => Ok(d),
                Some(a) => a.parse::<f64>().map_err(|e| format!("bad `{spec}`: {e}")),
            }
        };
        match name {
            "uniform" => Ok(Pick::Uniform),
            "recent" => Ok(Pick::Recent { lambda: num(4.0)? }),
            "zipf" => Ok(Pick::Zipf { s: num(1.1)? }),
            "oldest" => Ok(Pick::Oldest { fraction: num(0.01)? }),
            "absent" => Ok(Pick::Absent),
            _ => Err(format!("unknown label distribution `{spec}`")),
        }
    }

    /// An index in `0..n` (`n > 0`) — except [`Pick::Absent`], which
    /// deliberately lands in `ABSENT_OFFSET..ABSENT_OFFSET + n`.
    pub fn sample(&self, rng: &mut StdRng, n: u64) -> u64 {
        debug_assert!(n > 0);
        let last = n - 1;
        match *self {
            Pick::Uniform => rng.gen_range(0..n),
            Pick::Absent => ABSENT_OFFSET + rng.gen_range(0..n),
            Pick::Recent { lambda } => {
                let u: f64 = rng.gen_range(0.0..1.0);
                let x = -(1.0 - u).ln() / lambda.max(f64::MIN_POSITIVE);
                let rank = (x * n as f64).floor().min(last as f64) as u64;
                last - rank
            }
            Pick::Zipf { s } => {
                let u: f64 = rng.gen_range(0.0..1.0);
                let nf = n as f64;
                let rank = if (s - 1.0).abs() < 1e-9 {
                    nf.powf(u)
                } else {
                    let e = 1.0 - s;
                    ((1.0 - u) + u * nf.powf(e)).powf(1.0 / e)
                };
                let rank = rank.max(1.0).min(nf) as u64;
                last - (rank - 1)
            }
            Pick::Oldest { fraction } => {
                let window = ((n as f64 * fraction).ceil() as u64).clamp(1, n);
                rng.gen_range(0..window)
            }
        }
    }
}

/// A weighted set of [`Pick`]s, e.g. `90% recent / 9% uniform / 1% oldest`.
#[derive(Debug, Clone)]
pub struct Mix {
    entries: Vec<(Pick, f64)>,
    total: f64,
}

impl Mix {
    pub fn single(p: Pick) -> Mix {
        Mix { entries: vec![(p, 1.0)], total: 1.0 }
    }

    /// Parse `recent:4=0.9,uniform=0.09,oldest:0.01=0.01`. Weights are
    /// normalized; a bare distribution gets weight 1.
    pub fn parse(spec: &str) -> Result<Mix, String> {
        let mut entries = Vec::new();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (dist, weight) = match part.rsplit_once('=') {
                Some((d, w)) => (
                    d,
                    w.parse::<f64>().map_err(|e| format!("bad weight in `{part}`: {e}"))?,
                ),
                None => (part, 1.0),
            };
            if weight < 0.0 {
                return Err(format!("negative weight in `{part}`"));
            }
            entries.push((Pick::parse(dist)?, weight));
        }
        if entries.is_empty() {
            return Err("empty label mix".into());
        }
        let total: f64 = entries.iter().map(|(_, w)| w).sum();
        if total <= 0.0 {
            return Err("label mix weights sum to zero".into());
        }
        Ok(Mix { entries, total })
    }

    pub fn sample(&self, rng: &mut StdRng, n: u64) -> u64 {
        let mut x: f64 = rng.gen_range(0.0..self.total);
        for (pick, w) in &self.entries {
            if x < *w {
                return pick.sample(rng, n);
            }
            x -= *w;
        }
        self.entries[self.entries.len() - 1].0.sample(rng, n)
    }

    pub fn describe(&self) -> String {
        self.entries
            .iter()
            .map(|(p, w)| format!("{p:?}={:.3}", w / self.total))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// How far back a monitoring query looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SincePolicy {
    /// The previous epoch — the cheapest, most common client behaviour.
    LastEpoch,
    /// A day back (2880 epochs at the 30s design tick).
    LastDay,
    /// A week back.
    LastWeek,
    /// The epoch the queried label was last written — the strict-bound
    /// case that needs the caller's known entry.
    SinceInsert,
    /// From genesis: the whole history.
    Genesis,
    /// A fresh uniform draw from `[0, head)` per request — every window
    /// size from one epoch to the whole history, in one cell. The fixed
    /// policies each measure a point; this sweeps the cost-vs-window
    /// curve, and the per-op CSV's `since_epoch`/`covered_leaves` columns
    /// record where each request landed.
    Uniform,
}

impl SincePolicy {
    pub fn parse(spec: &str) -> Result<SincePolicy, String> {
        match spec {
            "last-epoch" => Ok(SincePolicy::LastEpoch),
            "last-day" => Ok(SincePolicy::LastDay),
            "last-week" => Ok(SincePolicy::LastWeek),
            "since-insert" => Ok(SincePolicy::SinceInsert),
            "genesis" => Ok(SincePolicy::Genesis),
            "uniform" => Ok(SincePolicy::Uniform),
            _ => Err(format!("unknown since policy `{spec}`")),
        }
    }

    /// `head` is the server's current epoch, `label_epoch` the epoch the
    /// queried label was last written (if known). `rng` feeds the
    /// randomized policies; the fixed ones never touch it.
    pub fn bound(
        &self,
        rng: &mut StdRng,
        head: u64,
        label_epoch: Option<u64>,
        epochs_per_tick: u64,
    ) -> u64 {
        let back = |n: u64| head.saturating_sub(n);
        match self {
            SincePolicy::LastEpoch => back(1),
            SincePolicy::LastDay => back(2880 / epochs_per_tick.max(1)),
            SincePolicy::LastWeek => back(20160 / epochs_per_tick.max(1)),
            SincePolicy::SinceInsert => label_epoch.unwrap_or(0),
            SincePolicy::Genesis => 0,
            // head-1 is the last-epoch bound and 0 is genesis, so the
            // draw spans exactly the windows the fixed policies pin.
            SincePolicy::Uniform => {
                if head == 0 {
                    0
                } else {
                    rng.gen_range(0..head)
                }
            }
        }
    }
}

/// The update stream's shape for one epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochPlan {
    pub new_keys: u64,
    pub updates: u64,
}

/// Where an epoch's op counts come from.
#[derive(Debug, Clone)]
pub enum UpdateStream {
    /// Replay a captured trace, looping.
    Trace(super::trace::Trace),
    /// `ops_per_epoch` ops of which `update_fraction` are updates.
    Synthetic { ops_per_epoch: u64, update_fraction: f64 },
}

impl UpdateStream {
    pub fn plan(&self, epoch_index: u64, known_labels: u64) -> EpochPlan {
        let (new_keys, updates) = match self {
            UpdateStream::Trace(t) => {
                let e = t.at(epoch_index);
                (e.new_keys as u64, e.updated_keys as u64)
            }
            UpdateStream::Synthetic { ops_per_epoch, update_fraction } => {
                let updates = (*ops_per_epoch as f64 * update_fraction.clamp(0.0, 1.0)) as u64;
                (ops_per_epoch.saturating_sub(updates), updates)
            }
        };
        // Nothing to update before anything is registered.
        if known_labels == 0 {
            EpochPlan { new_keys: new_keys.max(1) + updates, updates: 0 }
        } else {
            EpochPlan { new_keys, updates }
        }
    }
}

/// Per-thread RNG seeded from the run seed, so a run replays exactly.
pub fn thread_rng(seed: u64, thread: u64) -> StdRng {
    StdRng::seed_from_u64(seed ^ (thread.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(pick: Pick, n: u64, count: usize) -> Vec<u64> {
        let mut rng = thread_rng(7, 1);
        (0..count).map(|_| pick.sample(&mut rng, n)).collect()
    }

    #[test]
    fn every_distribution_stays_in_range() {
        for pick in [
            Pick::Uniform,
            Pick::Recent { lambda: 4.0 },
            Pick::Zipf { s: 1.1 },
            Pick::Zipf { s: 1.0 },
            Pick::Oldest { fraction: 0.01 },
        ] {
            for n in [1u64, 2, 1000, 1 << 31] {
                for v in samples(pick, n, 500) {
                    assert!(v < n, "{pick:?} produced {v} for n={n}");
                }
            }
        }
        // Absent lands in its own band, disjoint from any real universe.
        for n in [1u64, 1000, 1 << 31] {
            for v in samples(Pick::Absent, n, 500) {
                assert!(
                    (ABSENT_OFFSET..ABSENT_OFFSET + n).contains(&v),
                    "Absent produced {v} for n={n}"
                );
            }
        }
    }

    #[test]
    fn recency_and_oldest_point_at_opposite_ends() {
        let n = 10_000;
        let recent = samples(Pick::Recent { lambda: 8.0 }, n, 2000);
        let mean_recent = recent.iter().sum::<u64>() as f64 / recent.len() as f64;
        assert!(mean_recent > 0.8 * n as f64, "recent mean index {mean_recent}");

        let oldest = samples(Pick::Oldest { fraction: 0.01 }, n, 500);
        assert!(oldest.iter().all(|&i| i < n / 100), "oldest escaped its window");

        let zipf = samples(Pick::Zipf { s: 1.5 }, n, 2000);
        let mean_zipf = zipf.iter().sum::<u64>() as f64 / zipf.len() as f64;
        assert!(mean_zipf > 0.5 * n as f64, "zipf mean index {mean_zipf}");
    }

    #[test]
    fn mixes_parse_and_respect_weights() {
        let mix = Mix::parse("recent:8=0.9,oldest:0.01=0.1").expect("parse");
        let mut rng = thread_rng(1, 2);
        let n = 10_000;
        let old = (0..2000)
            .map(|_| mix.sample(&mut rng, n))
            .filter(|&i| i < n / 100)
            .count();
        // 10% of samples come from the oldest 1%; the rest land there
        // only rarely.
        assert!((100..350).contains(&old), "oldest share was {old}/2000");

        assert!(Mix::parse("").is_err());
        assert!(Mix::parse("nonsense").is_err());
        assert!(Pick::parse("zipf:x").is_err());
    }

    #[test]
    fn update_stream_bootstraps_an_empty_universe() {
        let s = UpdateStream::Synthetic { ops_per_epoch: 100, update_fraction: 0.9 };
        assert_eq!(s.plan(0, 0), EpochPlan { new_keys: 100, updates: 0 });
        assert_eq!(s.plan(0, 50), EpochPlan { new_keys: 10, updates: 90 });
    }

    #[test]
    fn since_policies_clamp_at_genesis() {
        let mut rng = thread_rng(3, 9);
        assert_eq!(SincePolicy::LastDay.bound(&mut rng, 10, None, 1), 0);
        assert_eq!(SincePolicy::LastEpoch.bound(&mut rng, 10, None, 1), 9);
        assert_eq!(SincePolicy::SinceInsert.bound(&mut rng, 10, Some(4), 1), 4);
        assert_eq!(SincePolicy::Genesis.bound(&mut rng, 10, Some(4), 1), 0);
    }

    #[test]
    fn uniform_since_spans_genesis_to_last_epoch() {
        let mut rng = thread_rng(3, 10);
        let head = 10;
        let draws: Vec<u64> =
            (0..200).map(|_| SincePolicy::Uniform.bound(&mut rng, head, None, 1)).collect();
        // In range: never at head (an empty window) and never past it.
        assert!(draws.iter().all(|&s| s < head), "since escaped [0, head): {draws:?}");
        // Actually spans the range, both extremes included — the point of
        // the policy is one cell covering genesis through last-epoch.
        assert!(draws.iter().any(|&s| s < 2), "never drew near genesis");
        assert!(draws.iter().any(|&s| s >= head - 2), "never drew near last-epoch");
        assert!(draws.iter().collect::<std::collections::HashSet<_>>().len() >= 8);

        // An empty chain has only one possible bound.
        assert_eq!(SincePolicy::Uniform.bound(&mut rng, 0, None, 1), 0);
    }
}
