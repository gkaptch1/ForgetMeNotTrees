//! Persistent storage foundation for the FMN key-transparency server.
//!
//! Append-only, little-endian on-disk formats with manifest-gated commits.
//! Two coordinate spaces run through every file, and the contract is that
//! they are never conflated:
//!
//! - **entry position** — the global index of one `(label, value)` op in
//!   ingest order. Entries are what the identity index points at and what
//!   a leaf's trie is built over.
//! - **leaf position** — the global index of one FMN leaf in the forest's
//!   insertion order. Leaves are what the MMR is made of: node sizes, run
//!   lists, `leaf.anc`, and level-0 node metas all count leaves. One
//!   commit is one leaf, so a leaf's position is its epoch (minus one),
//!   and buckets of `bucket_leaves` positions are the public time grid
//!   labels are pinned to.
//!
//! Two names run through every entry as well. The **identity** is what a
//! caller updates and looks up, and what the index is keyed by; the
//! **label** is what the forest commits — the ECVRF of `(identity,
//! bucket)`, so an auditor can link an identity's updates inside one
//! bucket but not across buckets. The identity index and `entry.id` are the
//! only places the two meet; the trie and the filters see labels alone.
//!
//! A commit's deduped batch of `n_ops` entries becomes exactly one leaf
//! (the cap, if any, bounds the batch). Both spaces append, so every
//! epoch is one contiguous window in each. Within a leaf, entries are
//! written in trie (label keyhash) order, so an entry's offset in its
//! leaf's window is also its rank in the leaf's trie — the third
//! coordinate, and the one a persisted trie top ranges over.
//!
//! - `entry.log` — fixed 48-byte records `label[16] | value[32]`; record
//!   `p` is entry position `p`.
//! - `entry.id` — fixed 16-byte records: the identity entry `p` was
//!   written under. What the index is rebuilt from.
//! - `leaf.log` — fixed 73-byte records
//!   `first_entry u40 | n_entries u32 | trie_root[32] | bloom_root[32]`;
//!   record `p` is leaf position `p`. The leaf's committed hash is
//!   [`leaf_digest`](crate::fmn::leaf_digest) of the record, so a record
//!   that disagrees with its node meta is caught at every read.
//! - `leaf.trie` — only with `trie_top_depth > 0`: fixed
//!   [`TrieTop::record_len`](crate::trie::TrieTop::record_len) records,
//!   record `p` the top `trie_top_depth` levels of leaf `p`'s trie (rank
//!   boundaries of the frontier slots plus the stored node hashes). A
//!   prover walks it instead of rebuilding the leaf, and rebuilds only the
//!   sub-trie under the key's prefix from that slot's `entry.log` window.
//! - `nodes/L{level}.meta` — fixed 106-byte records
//!   `hash[32] | bloom_root[32] | left u40 | right u40 | inner[32]`,
//!   appended in node-creation order. Children are record indices at level
//!   `L-1` ([`REC_NONE`] for leaves / below `min_meta_level`). Nodes are
//!   addressed by descending from the manifest's root list, in creation
//!   order: nodes are immutable and never discarded, so each is written
//!   exactly once. With `min_meta_level == 0`, level-0 record `i` is leaf
//!   `i`. (With one leaf per commit the size-sorted merge is a canonical
//!   append, so leaf order is also creation order — which is what lets a
//!   verifier derive every node's leaf range from its position.)
//! - `epochs.idx` — fixed 60-byte records locating each epoch's entry
//!   window, its leaf window, and its serialized
//!   [`EpochBundle`](crate::key_transparency::EpochBundle) in `bundles.log`.
//! - `parents/L{level}.dat`, `leaf.anc`, `runs/L{min}.dat` — the path
//!   index: upward parent pointers per node, per-LEAF min-level
//!   ancestor pointers, and per-min-level-node leaf-run lists over leaf
//!   positions (see `path_index.rs`). With `min_meta_level > 0`, node metas
//!   and filters exist only for levels ≥ min; the forest tail below that
//!   band lives inline in the manifest as [`TailTree`] records and is
//!   recomputed from `leaf.log` records plus their `entry.log` windows.
//! - `MANIFEST-{epoch}` — the commit point: forest digest, entry and leaf
//!   counts, the cap, `bucket_leaves`, the VRF public key, plus committed
//!   lengths of every other file. Written to a temp file, fsynced, and
//!   atomically renamed; recovery truncates all files back to the newest
//!   valid manifest's lengths and replays.
//!
//! Integrity model: fixed-record files carry no per-record checksum — their
//! contents are bound by the forest's own hashing (any corruption changes
//! node hashes and is caught by digest verification on replay), and torn
//! tails are cut off by manifest truncation. Variable-length data (bundle
//! blobs) and the manifest itself carry crc32. `leaf.trie` is the one
//! derived file: no node hash depends on it, so it is instead byte-compared
//! against a fresh top on replay and re-hashed against `leaf.log`'s
//! `trie_root` on every read — corruption there is an error, never a proof.
//!
//! The in-RAM [`KTServer`](crate::key_transparency::KTServer) is the
//! ingest engine; the pipeline persists everything it produces and can
//! rebuild it by replay (or, with `fast_open`, from the roots alone).
//! Proofs are served from the files by `DiskSource`.

pub mod backfill;
pub mod entry_log;
pub mod epoch_log;
pub mod fast_open;
pub mod filter_store;
pub mod label_index;
pub mod label_index_disk;
pub mod leaf_log;
pub mod leaf_trie;
pub mod manifest;
pub mod node_meta;
pub mod path_index;
pub mod pipeline;
pub mod recovery;

pub use entry_log::{EntryLog, IdLog};
pub use filter_store::{ArtifactCacheCounters, FilterStore, TierPolicy, ANCHOR_SAMPLE_EVERY};
pub use label_index::{LabelIndexMode, LabelStore};
pub use label_index_disk::DiskLabelIndex;
pub use leaf_log::{LeafLog, LeafRecord};
pub use leaf_trie::LeafTrieLog;
pub use manifest::TailTree;
pub use path_index::{concat_runs, AncLog, LeafRun, ParentStore, RunStore};
pub use pipeline::{
    dense_filter_fallbacks, CommitStage, CommitTimings, StoreConfig, StorePipeline,
};

/// Labels are fixed 16 bytes (design point: hashed phone identifiers).
/// Default leaves per bucket. Deployments pick the bucket from the privacy
/// window they want (the 2^31 build uses 16,384 one-epoch leaves, 5.7
/// days of 30-second epochs) and pass it explicitly.
///
/// Must be a power of two: it is the height above which nodes carry no
/// Bloom filter, and only a power of two makes a closed bucket exactly one
/// node. Every component that has a default uses this one, so a store, a
/// client, and a load run agree unless all are told otherwise.
pub const DEFAULT_BUCKET_LEAVES: u64 = 2048;

pub const LABEL_LEN: usize = 16;
/// Values are fixed 32 bytes (public keys).
pub const VALUE_LEN: usize = 32;
/// One `entry.log` record: `label | value`.
pub const ENTRY_RECORD_LEN: usize = LABEL_LEN + VALUE_LEN;
/// One `entry.id` record: the 16-byte identity an entry was written under.
pub const ID_RECORD_LEN: usize = LABEL_LEN;
/// One `leaf.log` record:
/// `first_entry u40 LE | n_entries u32 LE | trie_root | bloom_root`.
pub const LEAF_RECORD_LEN: usize = 5 + 4 + 32 + 32;
/// One `nodes/L{level}.meta` record:
/// `hash | bloom_root | left u40 LE | right u40 LE | inner`.
pub const NODE_META_RECORD_LEN: usize = 32 + 32 + 5 + 5 + 32;
/// u40 sentinel: no child record (leaf, or child below `min_meta_level`).
pub const REC_NONE: u64 = (1 << 40) - 1;
/// One `epochs.idx` record.
pub const EPOCH_RECORD_LEN: usize = 60;

use std::fs::File;
use std::io;
use std::path::Path;

/// The leaves a deduped batch of `n_ops` entries becomes under `cap`
/// (0 = one leaf). Mirrors [`crate::fmn::slice_batch`] as a count.
pub fn leaves_for_ops(n_ops: u64, cap: u32) -> u64 {
    if n_ops == 0 {
        0
    } else if cap == 0 {
        1
    } else {
        n_ops.div_ceil(cap as u64)
    }
}

/// Open (creating if absent) an append-friendly read/write file handle.
/// All record I/O goes through `read_at`/`write_at`, so no cursor state.
pub(crate) fn open_rw(path: &Path) -> io::Result<File> {
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .open(path)
}

/// fsync a directory so a just-renamed file inside it is durable.
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Evict every file under `dir` from the OS page cache
/// (`posix_fadvise(DONTNEED)`), recursively. Returns `(files, bytes)`
/// advised.
///
/// This exists so a "cold" measurement can actually be cold: Linux only
/// evicts page cache under memory pressure, so store pages survive job
/// exits and hours of idle — a fresh slurm allocation inherits whatever
/// earlier runs faulted in, and a cgroup limit does not bound pages
/// other jobs already charged. A committed store's pages are clean
/// (nothing writes it while serving), so DONTNEED drops them outright.
///
/// On non-Linux this walks and counts but evicts nothing — measurement
/// runs are Linux-only; laptops just need the code to build and tests
/// to pass.
pub fn drop_page_cache(dir: &Path) -> io::Result<(u64, u64)> {
    fn walk(dir: &Path, files: &mut u64, bytes: &mut u64) -> io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            if ft.is_dir() {
                walk(&entry.path(), files, bytes)?;
            } else if ft.is_file() {
                let f = File::open(entry.path())?;
                let len = f.metadata()?.len();
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::io::AsRawFd;
                    // Returns errno directly (not via errno variable); an
                    // advisory failure is not worth failing the run over,
                    // but it must not be silent.
                    let rc = unsafe {
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                    };
                    if rc != 0 {
                        eprintln!(
                            "drop_page_cache: fadvise({}) failed: {}",
                            entry.path().display(),
                            io::Error::from_raw_os_error(rc)
                        );
                    }
                }
                *files += 1;
                *bytes += len;
            }
        }
        Ok(())
    }
    let (mut files, mut bytes) = (0u64, 0u64);
    walk(dir, &mut files, &mut bytes)?;
    Ok((files, bytes))
}
