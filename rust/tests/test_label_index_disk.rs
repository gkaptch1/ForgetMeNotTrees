//! The on-disk label index (`index/` — memtable + sorted runs).
//!
//! The index is derived state, so nothing here checks its bytes. What is
//! checked is that it is *indistinguishable* from the RAM index it
//! replaces: the same answers, the same misses, and the same committed
//! store bytes. Everything else is recovery: a run whose sidecar
//! swap never happened, a torn sidecar, and a watermark left pointing past
//! a manifest that rolled back.

use std::path::PathBuf;

use merkle_bloom::server::disk::{DiskSource, LatestEntry};
use merkle_bloom::store::entry_log::IdLog;
use merkle_bloom::store::{DiskLabelIndex, LabelIndexMode, StoreConfig, StorePipeline};

mod common;

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-label-index", name)
}

fn ram_config() -> StoreConfig {
    common::store_config(M, K, LAM)
}

fn disk_config(flush: usize) -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_label_index(LabelIndexMode::Disk)
        .with_label_index_flush_entries(flush)
}

/// Merges on the commit thread: the run layout becomes a deterministic
/// function of the commit sequence, which is what lets a test assert a
/// run-count bound at all.
fn inline_merge_config(flush: usize) -> StoreConfig {
    disk_config(flush).with_label_index_merge_inline(true)
}

/// Deterministic epoch workload, ~60% updates once enough labels exist.
/// `hashed` picks between structured labels (every label shares a long
/// prefix, so every record lands in one bucket) and hash-like ones (the
/// production shape, which spreads across buckets) — both must work.
fn epoch_ops(
    e: usize,
    n_ops: usize,
    n_labels_so_far: &mut usize,
    hashed: bool,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut ops = Vec::with_capacity(n_ops);
    for i in 0..n_ops {
        let r = blake3::hash(format!("op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
        let label_id = if *n_labels_so_far > 4 && r % 10 < 6 {
            r % *n_labels_so_far
        } else {
            let id = *n_labels_so_far;
            *n_labels_so_far += 1;
            id
        };
        let value = format!("V-e{e:06}-i{i:06}-{label_id:014}");
        assert_eq!(value.len(), 32);
        ops.push((label(label_id, hashed), value.into_bytes()));
    }
    ops
}

fn label(id: usize, hashed: bool) -> Vec<u8> {
    if hashed {
        blake3::hash(format!("label-{id}").as_bytes()).as_bytes()[..16].to_vec()
    } else {
        format!("L{id:015}").into_bytes()
    }
}

fn as_entries(ops: &[(Vec<u8>, Vec<u8>)]) -> Vec<(&[u8], &[u8])> {
    ops.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect()
}

/// Uneven epoch sizes: a single-op epoch, primes, and sizes straddling a
/// power of two.
const EPOCH_SIZES: [usize; 12] = [24, 1, 31, 16, 7, 33, 9, 12, 40, 3, 17, 25];

/// Every file under `dir` except the derived `index/`, as
/// (relative path, bytes) sorted by path.
///
/// `index/` is excluded by design, not by convenience: flushes are driven
/// by a memtable threshold and (once merges land) by a background worker,
/// so two identical builds can legitimately lay their runs out
/// differently. Everything the store actually commits is in the rest.
fn committed_files(dir: &PathBuf) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read dir") {
            let p = entry.expect("entry").path();
            let rel = p.strip_prefix(dir).expect("prefix").to_string_lossy().into_owned();
            if rel == "index" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push((rel, std::fs::read(&p).expect("read file")));
            }
        }
    }
    out.sort();
    out
}

fn assert_committed_files_identical(a: &PathBuf, b: &PathBuf, tag: &str) {
    let (fa, fb) = (committed_files(a), committed_files(b));
    assert_eq!(
        fa.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        fb.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "different committed file sets ({tag})"
    );
    for ((name, x), (_, y)) in fa.iter().zip(fb.iter()) {
        assert_eq!(x, y, "{name} differs between the two index modes ({tag})");
    }
}

/// Every label's current entry, plus a batch of guaranteed misses, as the
/// disk prover sees them.
fn answers(
    pipeline: &StorePipeline,
    n_labels: usize,
    hashed: bool,
) -> Vec<Option<LatestEntry>> {
    let src = DiskSource::new(pipeline).expect("source");
    let mut out = Vec::with_capacity(n_labels + 100);
    for id in 0..n_labels {
        out.push(src.latest_entry(&label(id, hashed)).expect("lookup"));
    }
    for id in n_labels..n_labels + 100 {
        let miss = src.latest_entry(&label(id + 1_000_000, hashed)).expect("lookup");
        assert!(miss.is_none(), "label {id} should be absent");
        out.push(miss);
    }
    out
}

/// The disk index must be answer-for-answer and byte-for-byte
/// interchangeable with the RAM one.
///
/// Twin stores are built from the same ops with a flush threshold small
/// enough that most lookups land in runs rather than the memtable, and
/// both are reopened halfway so the catch-up scan is exercised on real
/// data rather than an empty log.
fn parity(name: &str, hashed: bool, flush: usize, scale: usize) -> PathBuf {
    let mut n_labels = 0;
    let epochs: Vec<Vec<(Vec<u8>, Vec<u8>)>> = EPOCH_SIZES
        .iter()
        .enumerate()
        .map(|(e, &s)| epoch_ops(e, s * scale, &mut n_labels, hashed))
        .collect();

    let build = |dir_name: &str, cfg: &dyn Fn() -> StoreConfig| -> PathBuf {
        let dir = test_dir(dir_name);
        {
            let mut p = StorePipeline::open(&dir, cfg()).expect("open");
            for (e, ops) in epochs.iter().take(6).enumerate() {
                p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
            }
        }
        // Reopen mid-stream: the disk index adopts its sidecar and
        // catches up from the watermark instead of rescanning.
        let mut p = StorePipeline::open(&dir, cfg()).expect("reopen");
        for (e, ops) in epochs.iter().enumerate().skip(6) {
            p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
        dir
    };

    let ram_dir = build(&format!("{name}-ram"), &ram_config);
    let disk_dir = build(&format!("{name}-disk"), &|| disk_config(flush));

    assert_committed_files_identical(&ram_dir, &disk_dir, name);

    let ram = StorePipeline::open(&ram_dir, ram_config()).expect("open ram");
    let disk = StorePipeline::open(&disk_dir, disk_config(flush)).expect("open disk");
    assert_eq!(
        disk.label_index().mode(),
        LabelIndexMode::Disk,
        "store did not open in disk mode"
    );
    let ix = disk.label_index().as_disk().expect("disk index");
    assert!(ix.run_count() > 0, "flush threshold {flush} never produced a run");
    // Non-vacuity: if the memtable still held everything, this would be
    // the RAM index wearing a different hat.
    assert!(
        disk.label_index().resident_entries() < n_labels,
        "nothing was ever flushed to a run ({name})"
    );
    assert_eq!(
        answers(&ram, n_labels, hashed),
        answers(&disk, n_labels, hashed),
        "disk index answers differ from ram ({name})"
    );
    disk_dir
}

#[test]
fn disk_index_parity_with_ram() {
    parity("parity-structured", false, 8, 1);
}

/// The same parity check with production-shaped labels and runs big enough
/// to need more than one bucket — the path where `.idx` actually does
/// something.
#[test]
fn disk_index_parity_with_bucketed_runs() {
    let dir = parity("parity-hashed", true, 400, 20);
    let idx_bytes: Vec<u64> = std::fs::read_dir(dir.join("index"))
        .expect("index dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "idx"))
        .map(|e| e.metadata().expect("metadata").len())
        .collect();
    assert!(!idx_bytes.is_empty(), "no run index files");
    assert!(
        idx_bytes.iter().any(|&b| b > 8),
        "every run used a single bucket ({idx_bytes:?})"
    );
}

/// A run file whose sidecar swap never landed is invisible and gets
/// cleaned up — the crash window between "run fsynced" and "sidecar
/// renamed".
#[test]
fn orphan_run_ignored() {
    let dir = test_dir("orphan-run");
    let mut n = 0;
    let ops: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..4).map(|e| epoch_ops(e, 20, &mut n, true)).collect();
    {
        let mut p = StorePipeline::open(&dir, disk_config(8)).expect("open");
        for (e, o) in ops.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }
    let before = {
        let p = StorePipeline::open(&dir, disk_config(8)).expect("reopen");
        answers(&p, n, true)
    };

    // A crashed flush: a well-formed run pair with a sequence number no
    // sidecar mentions. Its contents are deliberately wrong (every label
    // mapped to position 0) so that consulting it would be visible.
    let index = dir.join("index");
    let orphan = "run-00000000000000009999-00000000000000009999";
    let mut dat = Vec::new();
    for id in 0..n {
        let mut rec = label(id, true);
        rec.extend_from_slice(&[0u8; 5]);
        dat.push(rec);
    }
    dat.sort();
    std::fs::write(index.join(format!("{orphan}.dat")), dat.concat()).expect("write orphan dat");
    std::fs::write(index.join(format!("{orphan}.idx")), (n as u64).to_le_bytes())
        .expect("write orphan idx");

    let p = StorePipeline::open(&dir, disk_config(8)).expect("reopen with orphan");
    assert_eq!(answers(&p, n, true), before, "an orphan run changed the answers");
    assert!(
        !index.join(format!("{orphan}.dat")).exists(),
        "orphan run file survived the open"
    );
    assert!(!index.join(format!("{orphan}.idx")).exists());
}

/// A torn or unreadable sidecar costs a full rebuild, never a wrong
/// answer.
#[test]
fn torn_sidecar_full_rebuild() {
    let dir = test_dir("torn-sidecar");
    let mut n = 0;
    let ops: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..5).map(|e| epoch_ops(e, 20, &mut n, true)).collect();
    {
        let mut p = StorePipeline::open(&dir, disk_config(8)).expect("open");
        for (e, o) in ops.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }
    let before = {
        let p = StorePipeline::open(&dir, disk_config(8)).expect("reopen");
        answers(&p, n, true)
    };

    let sidecar = dir.join("index").join("CURRENT");
    let mut bytes = std::fs::read(&sidecar).expect("read sidecar");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&sidecar, &bytes).expect("corrupt sidecar");

    let p = StorePipeline::open(&dir, disk_config(8)).expect("reopen after torn sidecar");
    assert_eq!(answers(&p, n, true), before, "rebuild changed the answers");
    let ix = p.label_index().as_disk().expect("disk index");
    assert!(ix.watermark() > 0, "rebuild did not re-flush any run");
}

/// The newest manifest is torn, so recovery falls back an epoch — and the
/// index's watermark now describes leaves the store no longer has. It must
/// throw its runs away rather than answer from them.
#[test]
fn watermark_beyond_manifest() {
    let dir = test_dir("watermark-beyond");
    let mut n = 0;
    let ops: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..5).map(|e| epoch_ops(e, 20, &mut n, true)).collect();
    {
        // Flush on every commit, so the watermark tracks the newest epoch
        // exactly and the rollback is guaranteed to strand it.
        let mut p = StorePipeline::open(&dir, disk_config(1)).expect("open");
        for (e, o) in ops.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
        let ix = p.label_index().as_disk().expect("disk index");
        // Entry space: the watermark counts ops, not leaves.
        assert_eq!(ix.watermark(), p.entry_log().len(), "watermark should be current");
    }

    let newest = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("MANIFEST-"))
        })
        .max()
        .expect("newest manifest");
    let mut bytes = std::fs::read(&newest).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&newest, &bytes).unwrap();

    // The rolled-back store, as the RAM index sees it — the oracle.
    let ram_dir = test_dir("watermark-beyond-ram");
    {
        let mut p = StorePipeline::open(&ram_dir, ram_config()).expect("open ram");
        for (e, o) in ops.iter().take(4).enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }
    let expected = {
        let p = StorePipeline::open(&ram_dir, ram_config()).expect("reopen ram");
        answers(&p, n, true)
    };

    let p = StorePipeline::open(&dir, disk_config(1)).expect("reopen after rollback");
    assert_eq!(p.epoch_log().len(), 4, "store should have rolled back one epoch");
    let ix = p.label_index().as_disk().expect("disk index");
    assert!(
        ix.watermark() <= p.entry_log().len(),
        "watermark {} still past the committed {} entries",
        ix.watermark(),
        p.entry_log().len()
    );
    assert_eq!(answers(&p, n, true), expected, "index answers survived the rollback stale");
}

/// A run record that points at the wrong leaf must produce an error, not
/// another label's key.
///
/// This is the failure the read-site label compare exists for: every layer
/// above it trusts the position, so without the compare a single corrupt
/// run record serves one user's key under another user's name, with a
/// proof that verifies.
#[test]
fn wrong_label_hardening() {
    let dir = test_dir("wrong-label");
    let mut n = 0;
    let ops: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..4).map(|e| epoch_ops(e, 20, &mut n, true)).collect();
    {
        // Threshold 1 flushes at every commit point, so after the last
        // commit the memtable is empty and every answer comes off disk.
        let mut p = StorePipeline::open(&dir, disk_config(1)).expect("open");
        for (e, o) in ops.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }

    // Repoint one record in the newest run at leaf 0, which holds a
    // different label.
    let index = dir.join("index");
    let newest: PathBuf = std::fs::read_dir(&index)
        .expect("index dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "dat"))
        .max()
        .expect("newest run");
    let mut dat = std::fs::read(&newest).expect("read run");
    let victim = {
        let mut found = None;
        for rec in dat.chunks_exact(21) {
            let l = rec[..16].to_vec();
            // Leaf 0's label must stay a different label, or the repoint
            // would be honest.
            if l != label(0, true) {
                found = Some(l);
                break;
            }
        }
        found.expect("a record in the newest run")
    };
    for rec in dat.chunks_exact_mut(21) {
        if rec[..16] == victim[..] {
            rec[16..21].copy_from_slice(&[0u8; 5]);
        }
    }
    std::fs::write(&newest, &dat).expect("write run");

    let p = StorePipeline::open(&dir, disk_config(1)).expect("reopen");
    assert_eq!(
        p.label_index().resident_entries(),
        0,
        "memtable must be empty, or the answer never touches the corrupted run"
    );
    let src = DiskSource::new(&p).expect("source");
    let err = src.latest_entry(&victim).expect_err("a foreign leaf must not be served");
    assert!(
        format!("{err}").contains("which holds"),
        "wrong error — the label compare did not fire: {err}"
    );
}

/// 25 update-heavy epochs with a tiny flush threshold: merging must fold
/// the runs down without ever losing an update.
///
/// Newest-wins is the whole correctness argument for merging. A probe
/// walks runs newest-first, so a merge is only invisible if the record it
/// keeps for a duplicated label is the one that probe would have found —
/// the tracer label, rewritten in three separate epochs that end up in
/// three separate runs, is the direct check.
#[test]
fn tiered_merge_newest_wins() {
    let dir = test_dir("tiered-merge");
    let ram_dir = test_dir("tiered-merge-ram");
    let tracer = label(999_999, true);
    let tracer_epochs = [2usize, 9, 20];

    let mut n = 0;
    let epochs: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..25)
        .map(|e| {
            let mut ops = epoch_ops(e, 20, &mut n, true);
            if tracer_epochs.contains(&e) {
                ops.push((tracer.clone(), format!("V-tracer-e{e:022}").into_bytes()));
            }
            ops
        })
        .collect();

    let build = |d: &PathBuf, cfg: StoreConfig| {
        let mut p = StorePipeline::open(d, cfg).expect("open");
        for (e, o) in epochs.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
        p
    };
    let ram = build(&ram_dir, ram_config());
    let disk = build(&dir, inline_merge_config(8));

    let ix = disk.label_index().as_disk().expect("disk index");
    assert!(ix.merges_adopted() >= 4, "only {} merges ran", ix.merges_adopted());
    // 4-ary tiered compaction keeps at most 3 runs per tier; 25 flushes
    // is three tiers' worth. The point of the bound is that a probe walks
    // a handful of runs, not one per epoch.
    assert!(
        ix.run_count() <= 8,
        "{} live runs after 25 flushes — merging is not keeping up",
        ix.run_count()
    );

    assert_eq!(answers(&ram, n, true), answers(&disk, n, true), "merge changed an answer");

    // The tracer must resolve to its LAST write, which lives in a
    // different run from the two it supersedes.
    let src = DiskSource::new(&disk).expect("source");
    let e = src.latest_entry(&tracer).expect("lookup").expect("tracer present");
    let (value, epoch) = (e.value.clone(), e.epoch());
    let newest = *tracer_epochs.last().unwrap();
    // Committed epoch numbers are 1-based; `newest` is a 0-based index
    // into the commit sequence.
    assert_eq!(epoch, newest as u64 + 1, "tracer resolved to a superseded write");
    assert_eq!(value, format!("V-tracer-e{newest:022}").into_bytes());
}

/// A merge whose output exists but whose sidecar swap never happened: the
/// inputs are still authoritative, and the output is swept up.
///
/// This is the crash window a background merge opens — the worker fsyncs
/// its output on its own thread, and only the next `post_commit` makes it
/// visible.
#[test]
fn merge_crash_recovery() {
    let dir = test_dir("merge-crash");
    let mut n = 0;
    let epochs: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..12).map(|e| epoch_ops(e, 20, &mut n, true)).collect();
    {
        let mut p = StorePipeline::open(&dir, inline_merge_config(8)).expect("open");
        for (e, o) in epochs.iter().enumerate() {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }
    let before = {
        let p = StorePipeline::open(&dir, inline_merge_config(8)).expect("reopen");
        answers(&p, n, true)
    };

    // A finished-but-unpublished merge: same shape and naming as the real
    // thing (a span covering several flush sequence numbers), contents
    // deliberately wrong so that consulting it would show.
    let index = dir.join("index");
    let live: Vec<String> = std::fs::read_dir(&index)
        .expect("index dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "dat"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(!live.is_empty(), "no runs to shadow");
    let ghost = "run-00000000000000000000-00000000000000000011";
    assert!(!live.iter().any(|f| f.starts_with(ghost)), "ghost name collides with a live run");
    let mut recs: Vec<Vec<u8>> = (0..n)
        .map(|id| {
            let mut r = label(id, true);
            r.extend_from_slice(&[0u8; 5]);
            r
        })
        .collect();
    recs.sort();
    std::fs::write(index.join(format!("{ghost}.dat")), recs.concat()).expect("write ghost");
    std::fs::write(index.join(format!("{ghost}.idx")), (n as u64).to_le_bytes())
        .expect("write ghost idx");

    let p = StorePipeline::open(&dir, inline_merge_config(8)).expect("reopen with ghost merge");
    assert_eq!(answers(&p, n, true), before, "an unpublished merge changed the answers");
    assert!(!index.join(format!("{ghost}.dat")).exists(), "ghost merge output survived");
}

/// The background merger under a normal open/close cycle: dropping the
/// pipeline can cancel a merge mid-write, and the reopened store must be
/// correct and free of debris.
#[test]
fn background_merge_survives_drop_and_reopen() {
    let dir = test_dir("bg-merge");
    let ram_dir = test_dir("bg-merge-ram");
    let mut n = 0;
    let epochs: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..20).map(|e| epoch_ops(e, 30, &mut n, true)).collect();

    let mut ram = StorePipeline::open(&ram_dir, ram_config()).expect("open ram");
    for (e, o) in epochs.iter().enumerate() {
        ram.commit_epoch(&as_entries(o), e as u64).expect("commit");
    }

    // Three open/close cycles, so at least one drop lands with a merge in
    // flight or freshly finished and unadopted.
    for chunk in 0..3 {
        let mut p = StorePipeline::open(&dir, disk_config(8)).expect("open");
        for (e, o) in epochs.iter().enumerate().skip(chunk * 7).take(7) {
            p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        }
    }

    let mut p = StorePipeline::open(&dir, disk_config(8)).expect("final reopen");
    assert_eq!(answers(&ram, n, true), answers(&p, n, true), "background merges lost an answer");

    p.drain_index_merges().expect("drain merges");
    let ix = p.label_index().as_disk().expect("disk index");
    let dats = std::fs::read_dir(dir.join("index"))
        .expect("index dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "dat"))
        .count();
    assert_eq!(dats, ix.run_count(), "index directory holds files no run claims");
    assert!(ix.merges_adopted() > 0, "no merge ever completed in the background");
    assert_eq!(answers(&ram, n, true), answers(&p, n, true), "draining merges changed an answer");
}

/// A disk-index store must still replay-verify and match the in-RAM
/// engine: the index is not part of the forest, and swapping it must not
/// change one thing the store commits.
#[test]
fn disk_index_store_matches_oracle() {
    let dir = test_dir("disk-oracle");
    let mut oracle = common::Oracle::new(&disk_config(16));
    let mut n = 0;
    let ops: Vec<Vec<(Vec<u8>, Vec<u8>)>> =
        (0..6).map(|e| epoch_ops(e, 23, &mut n, true)).collect();
    let mut p = StorePipeline::open(&dir, disk_config(16)).expect("open");
    for (e, o) in ops.iter().enumerate() {
        p.commit_epoch(&as_entries(o), e as u64).expect("commit");
        oracle.add_epoch_bytes(&as_entries(o));
    }
    assert_eq!(p.server.forest.forest_root(), oracle.forest.forest_root());
    drop(p);
    let mut reopened = StorePipeline::open(&dir, disk_config(16)).expect("reopen");
    assert_eq!(
        reopened.server.forest.forest_root(),
        oracle.forest.forest_root(),
        "replay under a disk index diverged"
    );
}

/// `insert_batch` is memtable-only (nothing reads the position a key
/// replaces), so what it must get right is the ANSWERS: after batches
/// spread across flushes and inline merges, both label shapes, and
/// within-batch duplicates (deliberately not deduped here — the last
/// position wins), every `get` is the oracle's newest position and a miss
/// is a miss.
fn batch_answers(name: &str, hashed: bool, flush: usize, scale: usize) {
    let dir = test_dir(name);
    std::fs::create_dir_all(&dir).expect("mkdir");
    // The entry log is only read at open (catch-up), and this index is
    // never reopened — an empty log is fine.
    let log = IdLog::open(&dir.join("entry.id")).expect("entry log");
    let mut ix = DiskLabelIndex::open(&dir, &log, 0, flush, true).expect("open");

    let mut oracle: std::collections::HashMap<[u8; 16], u64> = std::collections::HashMap::new();
    let mut n_labels = 0;
    let mut pos = 0u64;
    for (e, &s) in EPOCH_SIZES.iter().enumerate() {
        let ops = epoch_ops(e, s * scale, &mut n_labels, hashed);
        let items: Vec<([u8; 16], u64)> = ops
            .iter()
            .enumerate()
            .map(|(i, (l, _))| {
                (l.as_slice().try_into().expect("16-byte label"), pos + i as u64)
            })
            .collect();
        ix.insert_batch(&items);
        for (label, p) in &items {
            oracle.insert(*label, *p);
        }
        pos += items.len() as u64;
        ix.post_commit(pos).expect("post_commit");
        // Mid-run answers too: newest-first across memtable and runs.
        for (label, &want) in oracle.iter().take(64) {
            assert_eq!(ix.get(label).expect("get"), Some(want), "epoch {e} ({name})");
        }
    }
    assert!(ix.run_count() > 0, "flush {flush} never produced a run ({name})");
    assert!(ix.resident_entries() < oracle.len(), "nothing was ever flushed ({name})");
    for (label, &want) in &oracle {
        assert_eq!(ix.get(label).expect("get"), Some(want), "final answer ({name})");
    }
    for id in 0..50 {
        let miss: [u8; 16] =
            label(id + 1_000_000, hashed).as_slice().try_into().expect("16-byte label");
        assert_eq!(ix.get(&miss).expect("get"), None, "phantom hit ({name})");
    }
}

#[test]
fn insert_batch_answers_match_the_oracle() {
    batch_answers("batch-answers-structured", false, 8, 1);
}

/// The same at a scale where runs span several buckets and tiers.
#[test]
fn insert_batch_answers_match_with_bucketed_runs() {
    batch_answers("batch-answers-bucketed", true, 400, 20);
}

/// Prefix-heavy labels put a whole run in one bucket. A lookup against it
/// must take the binary-search fallback — not read the multi-thousand-record
/// bucket — and still answer exactly; a newer memtable entry still wins.
#[test]
fn prefix_heavy_run_answers_through_the_fallback() {
    let dir = test_dir("batch-oversized-bucket");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let log = IdLog::open(&dir.join("entry.id")).expect("entry log");
    let mut ix = DiskLabelIndex::open(&dir, &log, 0, 3000, true).expect("open");
    let items: Vec<([u8; 16], u64)> = (0..3000usize)
        .map(|id| (label(id, false).as_slice().try_into().expect("16-byte label"), id as u64))
        .collect();
    ix.insert_batch(&items);
    ix.post_commit(3000).expect("post_commit");
    assert_eq!(ix.run_count(), 1, "expected exactly one flushed run");
    assert_eq!(ix.resident_entries(), 0, "memtable should be empty after the flush");
    // 3000 records in one bucket > BUCKET_READ_MAX (1024): the fallback.
    for id in [0usize, 1234, 2999] {
        let l: [u8; 16] = label(id, false).as_slice().try_into().expect("label");
        assert_eq!(ix.get(&l).expect("get"), Some(id as u64));
    }
    let old: [u8; 16] = label(1234, false).as_slice().try_into().expect("label");
    let fresh: [u8; 16] = label(999_999, false).as_slice().try_into().expect("label");
    assert_eq!(ix.get(&fresh).expect("get"), None);
    ix.insert_batch(&[(old, 5000), (fresh, 5001)]);
    assert_eq!(ix.get(&old).expect("get"), Some(5000));
    assert_eq!(ix.get(&fresh).expect("get"), Some(5001));
}
