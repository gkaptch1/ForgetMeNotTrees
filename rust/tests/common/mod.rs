//! Shared fixture helpers for integration tests.
//!
//! Call `load_or_generate(n, evicted, cap)` to get a ready-to-use FMNForest
//! with `n` LEAVES at paper params (M=20, K=2, LAM=256) and `cap` entries per
//! leaf (cap 1 = one entry per leaf).  The forest is serialized
//! to `rust/fixtures/` on first use and loaded from disk thereafter.
//!
//! Fixtures use non-power-of-2 leaf counts to exercise multi-tree (MMR) forests.
//! Full (non-evicted) variants are only generated for ≤ 8K leaves.
//!
//! Also holds `scratch_dir`, the shared per-test store directory helper.

// Every test binary that pulls this module in gets the whole thing; most want
// either the fixtures or `scratch_dir`, not both.
#![allow(dead_code)]

use merkle_bloom::fmn::FMNForest;
use std::path::PathBuf;

pub const M: u32 = 20;
pub const K: u32 = 2;
pub const LAM: u32 = 256;
/// Leaves per bucket for the shared fixtures. Small on purpose:
/// every fixture here has more than 16 leaves, so each one holds BOTH
/// filtered nodes (sizes 1..=16) and bare ones above them — the boundary
/// is in every fixture rather than in a special one.
pub const BL: u64 = 16;

pub fn fixture_key(i: usize) -> Vec<u8> {
    format!("phone-{i:08}").into_bytes()
}

pub fn fixture_val(i: usize) -> Vec<u8> {
    format!("pubkey-{i:08}").into_bytes()
}

pub fn fixture_path(n: usize, evicted: bool, cap: u32) -> PathBuf {
    let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures"));
    let tag = if evicted { "evicted" } else { "full" };
    // Parameter-tagged filename: every parameter that changes the committed
    // bytes is in the name, so `cargo test` (M=20) and `gen_fixtures` (M=27)
    // stay independent and a cap change cannot load a stale forest.
    // `bucket_leaves` is in the name for the same reason the rest are: it
    // decides which nodes carry a filter, so it changes the committed bytes.
    dir.join(format!("forest_{n}_{tag}_m{M}k{K}lam{LAM}c{cap}b{BL}.fmnf"))
}

/// Returns a loaded FMNForest, generating and saving the fixture if it doesn't exist.
///
/// Thread-safety: fixtures are deterministic, so concurrent generation of the
/// same fixture wastes work but stays correct — each generator writes to a
/// private temp file and atomically renames it into place, so a concurrent
/// loader never observes a partially-written fixture.
pub fn load_or_generate(n: usize, evicted: bool, cap: u32) -> FMNForest {
    // Cap 0 (one leaf per batch) would make this whole fixture a single
    // leaf, so fixtures are always built with an explicit cap; tests that
    // want the unbounded regime build their forest directly.
    assert!(cap >= 1, "fixtures need an explicit entries-per-leaf cap");
    let path = fixture_path(n, evicted, cap);
    if !path.exists() {
        eprintln!("[fixture] generating n={n} evicted={evicted} cap={cap} …");
        // `n` counts LEAVES, so a cap of C needs n*C entries.
        let items: Vec<(Vec<u8>, Vec<u8>)> =
            (0..n * cap as usize).map(|i| (fixture_key(i), fixture_val(i))).collect();
        let mut forest = if evicted {
            FMNForest::with_evict(M, K, LAM, cap, BL)
        } else {
            FMNForest::new(M, K, LAM, cap, BL)
        };
        forest.bulk_add(items);
        if evicted {
            forest.evict_internal_blooms();
        }
        std::fs::create_dir_all(path.parent().unwrap()).expect("create fixtures dir");
        static TMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(), seq));
        forest.save_to_file(&tmp).expect("save fixture");
        std::fs::rename(&tmp, &path).expect("publish fixture");
        let kb = std::fs::metadata(&path).map(|m| m.len() / 1024).unwrap_or(0);
        eprintln!("[fixture] saved ({kb} KB) → {}", path.display());
    }
    FMNForest::load_from_file(&path)
        .unwrap_or_else(|e| panic!("load fixture {}: {e}", path.display()))
}

/// One commit is one leaf: a logical epoch's ops become consecutive
/// commits of at most `cap` entries (`cap == 0`: the whole batch, one
/// leaf). Store and oracle must see the same chunks.
pub fn chunk_for_cap<T: Clone>(ops: &[T], cap: u32) -> Vec<Vec<T>> {
    if cap == 0 || ops.len() <= cap as usize {
        return vec![ops.to_vec()];
    }
    ops.chunks(cap as usize).map(|c| c.to_vec()).collect()
}

/// [`chunk_for_cap`] over a whole history of logical epochs.
pub fn chunk_history<T: Clone>(history: Vec<Vec<T>>, cap: u32) -> Vec<Vec<T>> {
    history.iter().flat_map(|ops| chunk_for_cap(ops, cap)).collect()
}

/// The target directory these tests may scratch in.
///
/// Reads `CARGO_TARGET_DIR` at *runtime* rather than baking in
/// `CARGO_MANIFEST_DIR/target`, so a harness that scopes a run to one machine
/// (`export CARGO_TARGET_DIR=target/$HOST_TAG`) scopes the scratch dirs with
/// it. Two machines sharing a filesystem must not race on one scratch path:
/// concurrent `remove_dir_all` + recreate of the same directory fails for
/// whichever loses, and the failure surfaces as an unrelated-looking test bug.
fn target_dir() -> PathBuf {
    match std::env::var_os("CARGO_TARGET_DIR") {
        Some(t) => {
            let t = PathBuf::from(t);
            // Cargo resolves a relative CARGO_TARGET_DIR against its own
            // invocation directory, which is the crate root for `cargo test`.
            if t.is_absolute() {
                t
            } else {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(t)
            }
        }
        None => PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/target")),
    }
}

/// A guaranteed-empty scratch directory for one test, under `<target>/<group>`.
///
/// Tests here deliberately leave their store directories populated so a
/// failure can be examined afterwards, which means every run has to delete the
/// previous run's litter. On NFS that deletion is not reliable: a file unlinked
/// while still open becomes a `.nfsXXXX` silly-rename entry, and readdir
/// cookies can skip entries while a directory is being emptied — both surface
/// as `ENOTEMPTY` from `remove_dir_all`. That made a filesystem quirk a single
/// point of failure for the whole suite: one spurious `DirectoryNotEmpty`
/// aborted a two-hour benchmark run before it built anything.
///
/// So retry, and if the directory still will not go, rename it aside and move
/// on. The contract a test needs is "this path is empty" — a stale sibling
/// costs disk, not correctness.
pub fn scratch_dir(group: &str, name: &str) -> PathBuf {
    let root = target_dir().join(group);
    let dir = root.join(name);
    for attempt in 0..5u32 {
        if !dir.exists() {
            return dir;
        }
        if std::fs::remove_dir_all(&dir).is_ok() && !dir.exists() {
            return dir;
        }
        // Silly-rename entries clear once their holder closes them, so a short
        // backoff is usually all it takes.
        std::thread::sleep(std::time::Duration::from_millis(50u64 << attempt));
    }
    let aside = root.join(format!(".stale-{}-{}", name, std::process::id()));
    let _ = std::fs::rename(&dir, &aside);
    let _ = std::fs::remove_dir_all(&aside);
    // Never hand out a path that still holds a store: the test would open
    // it and inherit its epochs, which reads as an impossible failure
    // ("first commit answered epoch 4"). That is what two `cargo test`
    // invocations sharing one target dir look like — say so instead.
    assert!(
        !dir.exists(),
        "scratch dir {} could not be cleared: is another `cargo test` (or a bench \
         script's test gate) running against the same target directory?",
        dir.display()
    );
    dir
}

// ---------------------------------------------------------------------------
// Bucketed labels: the VRF secret stores are built with, and an oracle
// that derives the same labels the store does.
// ---------------------------------------------------------------------------

use merkle_bloom::buckets::bucket_of;
use merkle_bloom::key_transparency::{dedupe_epoch_entries_bytes, EpochBundle, KTServer};
use merkle_bloom::proofs::LatestProof;
use merkle_bloom::store::StoreConfig;
use merkle_bloom::vrf::{self, SecretKey};
use std::collections::HashMap;

/// The VRF secret every store test builds with — fixed, so a store built
/// in one place derives the same labels when it is reopened or rebuilt
/// in another.
pub fn vrf_secret() -> SecretKey {
    SecretKey::from_seed(*blake3::hash(b"merkle-bloom test vrf secret").as_bytes())
}

/// [`StoreConfig::new`] plus the test VRF secret.
/// Small `bucket_leaves` on purpose: the store differentials build forests
/// of tens to thousands of leaves, so at 16 every one of them spans bucket
/// height and the parity checks cover BOTH node forms. A test that wants a
/// different grid overrides it with `with_bucket_leaves`.
///
/// `fsync` is OFF here, and that is the single reason the suite runs in
/// minutes rather than the better part of an hour: measured, 98% of a
/// commit's wall clock was the drive confirming bytes that no test ever
/// pulls the plug on (see [`StoreConfig::fsync`]). Everything is still
/// written, in the same order, and the manifest is still published by
/// rename, so the recovery paths keep their meaning — a test that stops at
/// a `CommitStage` and reopens sees exactly what it saw before —
/// unbuffered `write_all_at` everywhere is what makes that true.
/// Tests whose subject IS the sync protocol
/// (the crash matrix, the torn tails) put it back with
/// `with_fsync(true)`.
pub fn store_config(m: u32, k: u32, lam: u32) -> StoreConfig {
    StoreConfig::new(m, k, lam)
        .with_vrf_secret(vrf_secret())
        .with_bucket_leaves(BL)
        .with_fsync(false)
}

/// One committed op as the store records it: the identity it was written
/// under, the VRF label the forest commits, and the value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Committed {
    pub id: Vec<u8>,
    pub label: [u8; 16],
    pub value: Vec<u8>,
    /// Leaf position (== epoch − 1) of the commit.
    pub leaf: u64,
}

/// Mirrors the store's label derivation: feed it the same commits in the
/// same order and it produces the `(id, label, value)` triples the store
/// writes — dedupe by identity (last write wins), then
/// `label = VRF(sk, id ‖ bucket)` for the bucket of the commit's leaf.
pub struct VrfLedger {
    sk: SecretKey,
    bucket_leaves: u64,
    chains: HashMap<Vec<u8>, Vec<Committed>>,
    next_leaf: u64,
}

impl VrfLedger {
    pub fn new(cfg: &StoreConfig) -> Self {
        VrfLedger {
            sk: cfg.vrf_secret.clone().expect("store config carries a VRF secret"),
            bucket_leaves: cfg.bucket_leaves,
            chains: HashMap::new(),
            next_leaf: 0,
        }
    }

    /// Leaves committed so far (== the next commit's leaf position).
    pub fn n_leaves(&self) -> u64 {
        self.next_leaf
    }

    /// The label the store will commit `id` under in the NEXT commit:
    /// `VRF(sk, id ‖ bucket of the next leaf)`.
    pub fn next_label(&self, id: &[u8]) -> [u8; 16] {
        let w = bucket_of(self.next_leaf, self.bucket_leaves);
        let id16: [u8; 16] = id.try_into().expect("16-byte identity");
        self.sk.label(&vrf::bucket_alpha(&id16, w)).0
    }

    /// Record one commit of `(id, value)` ops; returns what the store
    /// writes for it, in dedupe order.
    pub fn commit(&mut self, ops: &[(&[u8], &[u8])]) -> Vec<Committed> {
        let deduped = dedupe_epoch_entries_bytes(ops);
        let leaf = self.next_leaf;
        let out: Vec<Committed> = deduped
            .iter()
            .map(|(id, value)| Committed {
                id: id.to_vec(),
                label: self.next_label(id),
                value: value.to_vec(),
                leaf,
            })
            .collect();
        for c in &out {
            self.chains.entry(c.id.clone()).or_default().push(c.clone());
        }
        self.next_leaf += 1;
        out
    }

    /// The identity's newest committed op.
    pub fn latest(&self, id: &[u8]) -> Option<&Committed> {
        self.chains.get(id).and_then(|c| c.last())
    }

    /// Every committed op of the identity, oldest first.
    pub fn chain(&self, id: &[u8]) -> &[Committed] {
        self.chains.get(id).map_or(&[], |c| c.as_slice())
    }
}

/// `(label, value)` slices of committed ops — what the in-RAM engine eats.
pub fn labelled(ops: &[Committed]) -> Vec<(&[u8], &[u8])> {
    ops.iter().map(|c| (&c.label[..], c.value.as_slice())).collect()
}

/// An in-RAM `KTServer` fed through a [`VrfLedger`], so it builds exactly
/// the forest a store fed the same `(id, value)` commits builds. Derefs
/// to the server for everything else.
pub struct Oracle {
    pub server: KTServer,
    pub ledger: VrfLedger,
}

impl Oracle {
    pub fn new(cfg: &StoreConfig) -> Self {
        Oracle {
            server: KTServer::new(
                cfg.m,
                cfg.k,
                cfg.lam,
                cfg.max_entries_per_leaf,
                cfg.bucket_leaves,
            ),
            ledger: VrfLedger::new(cfg),
        }
    }

    /// One commit of `(id, value)` ops: derive the labels, feed the engine.
    pub fn add_epoch_bytes(&mut self, ops: &[(&[u8], &[u8])]) -> EpochBundle {
        let committed = self.ledger.commit(ops);
        self.server.add_epoch_bytes(&labelled(&committed))
    }

    /// The native latest-entry proof for an identity's newest op:
    /// `(label, value, entry_epoch, proof)`, or `None` if never committed.
    pub fn latest(&mut self, id: &[u8]) -> Option<([u8; 16], Vec<u8>, u64, LatestProof)> {
        let c = self.ledger.latest(id)?.clone();
        let epoch = c.leaf + 1;
        let proof = self.server.forest.prove_latest(&c.label, epoch).ok()?;
        Some((c.label, c.value, epoch, proof))
    }
}

impl std::ops::Deref for Oracle {
    type Target = KTServer;
    fn deref(&self) -> &KTServer {
        &self.server
    }
}

impl std::ops::DerefMut for Oracle {
    fn deref_mut(&mut self) -> &mut KTServer {
        &mut self.server
    }
}

// ---------------------------------------------------------------------------
// The plain-reference server: `KTServer` driven by string labels, with the
// single-label lookup / audit / latest proofs and the anchored verifiers the
// in-RAM tests are written against. Nothing served uses this surface — the
// service answers bucketed lookups and monitors — so it lives here, next to
// the tests that measure the plain proofs as the baseline.
// ---------------------------------------------------------------------------

use merkle_bloom::fmn::FMNForest as Forest;
use merkle_bloom::key_transparency::KTClient;
use merkle_bloom::proofs::{global_position, verify_membership_at, MembershipProof, NonMembershipProof};

/// A membership answer: `(label, value)` committed in `epoch`, with the
/// proof the verifier checks against its own audited tree summaries.
#[derive(Debug, Clone)]
pub struct Lookup {
    pub label: String,
    pub value: Vec<u8>,
    pub epoch: u64,
    pub membership_proof: MembershipProof,
}

/// An absence answer: no entry for `label` in any leaf after `since_epoch`.
#[derive(Debug, Clone)]
pub struct Audit {
    pub label: String,
    pub since_epoch: u64,
    pub nonmembership_proof: NonMembershipProof,
}

/// A latest-entry answer: membership plus absence after it, in one proof.
#[derive(Debug, Clone)]
pub struct Latest {
    pub label: String,
    pub value: Vec<u8>,
    pub latest_proof: LatestProof,
}

/// A [`KTServer`] fed string labels, remembering each label's newest value
/// so it can answer the plain-reference queries. Derefs to the engine.
pub struct RefServer {
    pub server: KTServer,
    values: HashMap<Vec<u8>, Vec<u8>>,
}

impl RefServer {
    pub fn new(m: u32, k: u32, lam: u32, max_entries_per_leaf: u32, bucket_leaves: u64) -> Self {
        RefServer {
            server: KTServer::new(m, k, lam, max_entries_per_leaf, bucket_leaves),
            values: HashMap::new(),
        }
    }

    /// One epoch of `(label, value)` writes; last write per label wins.
    pub fn add_epoch(&mut self, entries: &[(&str, &[u8])]) -> EpochBundle {
        let bytes: Vec<(&[u8], &[u8])> = entries.iter().map(|&(l, v)| (l.as_bytes(), v)).collect();
        for (l, v) in dedupe_epoch_entries_bytes(&bytes) {
            self.values.insert(l.to_vec(), v.to_vec());
        }
        self.server.add_epoch_bytes(&bytes)
    }

    /// Membership of `label`'s newest entry.
    pub fn lookup(&mut self, label: &str) -> Option<Lookup> {
        let (tree, local, epoch) = self.server.locate_latest(label.as_bytes())?;
        let value = self.values.get(label.as_bytes())?.clone();
        let membership_proof =
            self.server.forest.prove_membership_by_index(tree, local, label.as_bytes()).ok()?;
        Some(Lookup { label: label.to_string(), value, epoch, membership_proof })
    }

    /// Absence of `label` after `since_epoch`; `None` if it is present there.
    pub fn audit(&mut self, label: &str, since_epoch: u64) -> Option<Audit> {
        let proof = self.server.forest.prove_nonmembership_since(label.as_bytes(), since_epoch).ok()?;
        Some(Audit { label: label.to_string(), since_epoch, nonmembership_proof: proof })
    }

    /// The latest-entry proof for `label`.
    pub fn prove_latest(&mut self, label: &str) -> Option<Latest> {
        let (_, _, epoch) = self.server.locate_latest(label.as_bytes())?;
        let value = self.values.get(label.as_bytes())?.clone();
        let latest_proof = self.server.forest.prove_latest(label.as_bytes(), epoch).ok()?;
        Some(Latest { label: label.to_string(), value, latest_proof })
    }
}

impl std::ops::Deref for RefServer {
    type Target = KTServer;
    fn deref(&self) -> &KTServer {
        &self.server
    }
}

impl std::ops::DerefMut for RefServer {
    fn deref_mut(&mut self) -> &mut KTServer {
        &mut self.server
    }
}

/// The anchored verifiers for the plain-reference proofs: every check is
/// against the client's OWN audited tree summaries and running root, and
/// the answer fields are held to the proof's contents.
pub trait RefVerify {
    fn verify_lookup(&self, r: &Lookup) -> bool;
    /// `(label, value, epoch)` against the proof's contents, and the proof
    /// against the client's tree summaries. The path's side bits fix the
    /// leaf's position, which is the epoch the entry was committed in.
    fn verify_lookup_bytes(&self, label: &[u8], value: &[u8], epoch: u64, proof: &MembershipProof)
        -> bool;
    /// The client's own update landed in the epoch it just audited.
    fn verify_own_update(&self, label: &str, value: &[u8], r: &Lookup) -> bool;
    fn verify_own_update_bytes(&self, label: &[u8], value: &[u8], epoch: u64, proof: &MembershipProof)
        -> bool;
    fn verify_audit(&self, r: &Audit) -> bool;
    /// Also binds the answer to the QUESTION: the proof's key must be the
    /// label the caller asked about.
    fn verify_audit_bytes(&self, label: &[u8], since_epoch: u64, proof: &NonMembershipProof) -> bool;
    fn verify_latest(&self, r: &Latest) -> bool;
    fn verify_latest_bytes(&self, label: &[u8], value: &[u8], proof: &LatestProof) -> bool;
}

impl RefVerify for KTClient {
    fn verify_lookup(&self, r: &Lookup) -> bool {
        self.verify_lookup_bytes(r.label.as_bytes(), &r.value, r.epoch, &r.membership_proof)
    }

    fn verify_lookup_bytes(&self, label: &[u8], value: &[u8], epoch: u64, proof: &MembershipProof)
        -> bool {
        let idx = proof.tree_index as usize;
        let Some(ts) = self.tree_summaries.get(idx) else {
            return false;
        };
        if proof.key != label || proof.value != value {
            return false;
        }
        let sizes: Vec<u64> = self.tree_summaries.iter().map(|ts| ts.size as u64).collect();
        let Some(local) =
            verify_membership_at(proof, &ts.tree_hash, self.m, self.k, self.lam, self.bucket_leaves)
        else {
            return false;
        };
        proof.path.len() == sizes[idx].trailing_zeros() as usize
            && global_position(&sizes, idx, local) + 1 == epoch
    }

    fn verify_own_update(&self, label: &str, value: &[u8], r: &Lookup) -> bool {
        r.label == label
            && r.value == value
            && self.verify_own_update_bytes(label.as_bytes(), value, r.epoch, &r.membership_proof)
    }

    fn verify_own_update_bytes(&self, label: &[u8], value: &[u8], epoch: u64, proof: &MembershipProof)
        -> bool {
        epoch == self.current_epoch && self.verify_lookup_bytes(label, value, epoch, proof)
    }

    fn verify_audit(&self, r: &Audit) -> bool {
        self.verify_audit_bytes(r.label.as_bytes(), r.since_epoch, &r.nonmembership_proof)
    }

    fn verify_audit_bytes(&self, label: &[u8], since_epoch: u64, proof: &NonMembershipProof) -> bool {
        if proof.key != label {
            return false;
        }
        let roots: Vec<[u8; 32]> = self.tree_summaries.iter().map(|ts| ts.tree_hash).collect();
        let total_leaves: u64 = self.tree_summaries.iter().map(|ts| ts.size as u64).sum();
        Forest::verify_nonmembership_since(
            proof,
            &roots,
            total_leaves,
            since_epoch,
            Some(&self.running_root),
            self.m,
            self.k,
            self.lam,
            self.bucket_leaves,
        )
    }

    fn verify_latest(&self, r: &Latest) -> bool {
        self.verify_latest_bytes(r.label.as_bytes(), &r.value, &r.latest_proof)
    }

    fn verify_latest_bytes(&self, label: &[u8], value: &[u8], proof: &LatestProof) -> bool {
        let roots: Vec<[u8; 32]> = self.tree_summaries.iter().map(|ts| ts.tree_hash).collect();
        let total_leaves: u64 = self.tree_summaries.iter().map(|ts| ts.size as u64).sum();
        proof.membership.key == label
            && proof.membership.value == value
            && Forest::verify_latest(
                proof,
                &roots,
                total_leaves,
                Some(&self.running_root),
                self.m,
                self.k,
                self.lam,
                self.bucket_leaves,
            )
    }
}
