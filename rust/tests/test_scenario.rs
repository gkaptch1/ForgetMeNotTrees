//! The multi-epoch evolution that `gen_fixtures` writes and `quick_bench`
//! reads, at a size the suite can afford: every checkpoint must save,
//! reload, and prove each probe as the key's latest entry. Nothing else
//! runs this path, which is how it once broke unnoticed (a warm-up that
//! asked a root above bucket height for its filter, and multi-leaf epochs
//! that structural epochs no longer allow).

mod common;

use merkle_bloom::fmn::FMNForest;
use merkle_bloom::scenario::{
    build_evolution, load_probes, scenario_key, CheckpointDef, EvolutionPlan, Stage,
    UpdateSelection,
};

const M: u32 = 20;
const K: u32 = 2;
const LAM: u32 = 256;
/// Small enough that the later checkpoint's forest holds a tree above
/// bucket height, whose root carries no filter.
const BUCKET_LEAVES: u64 = 4;

/// `quick_bench` proves the default plan's probes at `entry_epoch + 1`,
/// which is right only if every epoch is one leaf.
#[test]
fn default_evolution_is_one_leaf_per_epoch() {
    assert_eq!(merkle_bloom::scenario::default_evolution().max_entries_per_leaf, 0);
}

#[test]
fn evolution_checkpoints_reload_and_prove_latest() {
    let dir = common::scratch_dir("test-scenario", "evolution");
    let dir_str = dir.to_str().expect("utf-8 scratch path");
    let plan = EvolutionPlan {
        name: "test".into(),
        m: M,
        k: K,
        lam: LAM,
        max_entries_per_leaf: 0,
        bucket_leaves: BUCKET_LEAVES,
        stages: vec![
            Stage {
                num_epochs: 2,
                fresh_per_epoch: 40,
                updates_per_epoch: 0,
                update_selection: UpdateSelection::None,
            },
            Stage {
                num_epochs: 10,
                fresh_per_epoch: 20,
                updates_per_epoch: 3,
                update_selection: UpdateSelection::Spread,
            },
        ],
        checkpoints: vec![
            CheckpointDef { after_epoch: 1, name: "t-2ep".into() },
            CheckpointDef { after_epoch: 11, name: "t-12ep".into() },
        ],
    };
    build_evolution(&plan, dir_str);

    for cp in &plan.checkpoints {
        let mut forest = FMNForest::load_from_file(dir.join(format!("{}.fmnf", cp.name)))
            .unwrap_or_else(|e| panic!("load {}: {e}", cp.name));
        assert_eq!(forest.n_leaves, cp.after_epoch + 1, "{}: one leaf per epoch", cp.name);

        let probes = load_probes(dir_str, &cp.name);
        assert!(!probes.is_empty(), "{}: no probes", cp.name);
        let roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();
        let running = forest.running_root();
        let n_leaves = forest.n_leaves as u64;
        for p in &probes {
            // Epochs are leaf positions plus one; the scenario counts from 0.
            let proof = forest
                .prove_latest(&scenario_key(p.key_index), p.entry_epoch as u64 + 1)
                .unwrap_or_else(|e| panic!("{}: prove {:?}: {e}", cp.name, p.category));
            assert!(
                FMNForest::verify_latest(
                    &proof, &roots, n_leaves, Some(&running), M, K, LAM, BUCKET_LEAVES,
                ),
                "{}: latest proof for {:?} (key {}, epoch {}) does not verify",
                cp.name, p.category, p.key_index, p.entry_epoch
            );
        }
    }
}
