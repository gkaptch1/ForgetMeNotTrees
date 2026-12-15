//! `MANIFEST-{epoch}` — the atomic commit point.
//!
//! A manifest records the forest digest and the committed byte/record
//! lengths of every store file at one epoch. It is written to a temp file,
//! fsynced, atomically renamed into place, and the directory fsynced; a
//! store state is committed iff a valid manifest describes it. Recovery
//! picks the newest manifest whose crc validates and truncates every other
//! file back to its recorded lengths.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use super::filter_store::FilterCounts;
use super::path_index::LeafRun;
use super::sync_dir;

const MAGIC: &[u8; 4] = b"FMNM";
// The manifest records:
// - the committed parameters: `m`, `k`, `lam`, `min_meta_level`,
//   `max_entries_per_leaf`, `trie_top_depth`, `bucket_leaves`, and the VRF
//   public key `vrf_pk` labels are verified under;
// - the forest digest, and `running_root` — the Merkle root of the open
//   bucket's running filter, which the head commits;
// - the committed byte lengths of `entry.log` (one record per entry),
//   `entry.id` (the identity each entry was written under), `leaf.log`
//   (one record per leaf), `leaf.trie` (persisted trie tops),
//   `epochs.idx` and `bundles.log`, and the per-level node-meta record
//   counts;
// - the forest roots, each with its `n_entries` (node metas do not record
//   it, and fast open needs it to rebuild a root a parent carries);
// - the filter-store record counts (per-level EF / cc / dense);
// - the tail trees: inline records for the roots below `min_meta_level`.
// Node-meta and tail records carry the node's `inner` hash, so an
// absence-script cover never materializes children. A node above bucket
// height keeps the fixed 106 B node-meta record with an all-zero
// `bloom_root` (never read); tail records carry an explicit presence tag.
// Only this version is read: a store of any other version is a different
// committed forest and must be rebuilt.
const VERSION: u32 = 11;

/// A forest root below `min_meta_level`, carried inline by the manifest:
/// no node meta or filter artifact exists for it or its descendants —
/// everything about the tree is recomputed from its `leaf.log` runs.
/// At most `min_meta_level` such trees exist (root sizes are distinct
/// powers of two below `2^min`), totalling under `2^min` leaves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailTree {
    /// `log2(size)` — strictly below `min_meta_level`.
    pub level: u32,
    pub hash: [u8; 32],
    /// Merkle root of the tree's filter — `None` above bucket height,
    /// which a tail tree reaches only when `min_meta_level` sits above it.
    pub bloom_root: Option<[u8; 32]>,
    /// Entries under the tree, summed over its leaves.
    pub n_entries: u64,
    /// `h3(INNER_HASH_PREFIX, left.hash, right.hash)` — see
    /// [`NodeMeta::inner`](super::node_meta::NodeMeta::inner). Zero when
    /// the tree is a single leaf (`level == 0`).
    pub inner: [u8; 32],
    /// The tree's leaves as maximal contiguous `leaf.log` windows (leaf
    /// positions), in leaf order.
    pub runs: Vec<LeafRun>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub epoch: u64,
    /// Committed FMN leaves — what the forest shape is made of.
    pub n_leaves: u64,
    /// Committed entries across those leaves.
    pub n_entries: u64,
    pub forest_digest: [u8; 32],
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub min_meta_level: u32,
    /// The engine's leaf cap this store was built with (0 = one leaf per
    /// epoch batch). Part of the committed parameters: opening a store
    /// with a different cap would build incompatible leaves, and the
    /// entry → leaf arithmetic depends on it.
    pub max_entries_per_leaf: u32,
    /// Depth of the persisted leaf trie tops (0 = none). Part of the
    /// committed parameters: it fixes `leaf.trie`'s record size and what
    /// every record means, so `open` refuses a depth that disagrees.
    pub trie_top_depth: u32,
    pub entry_log_bytes: u64,
    pub leaf_log_bytes: u64,
    pub epochs_idx_bytes: u64,
    pub bundles_bytes: u64,
    /// Committed `leaf.trie` length (0 when `trie_top_depth == 0`).
    pub trie_top_bytes: u64,
    /// Committed `entry.id` length (16 B per entry).
    pub entry_id_bytes: u64,
    /// Leaves per label bucket: every update of an identity whose leaf
    /// falls in bucket `w = leaf / bucket_leaves` is labelled `VRF(id, w)`.
    /// Part of the committed parameters — it fixes every label in the store.
    pub bucket_leaves: u64,
    /// The VRF public key every committed label verifies under.
    pub vrf_pk: [u8; 32],
    /// Merkle root of the OPEN bucket's running filter — the OR of the
    /// filters of every tree of size below `bucket_leaves`. All-zero until
    /// the running filter is committed; nothing reads it before then.
    ///
    /// Only the root is persisted: the bundle's `new_root` already binds it
    /// per epoch, and open recomputes the filter itself.
    pub running_root: [u8; 32],
    /// level → committed node-meta record count.
    pub level_counts: BTreeMap<u32, u64>,
    /// Current forest roots in forest order: `(level, record index)`.
    /// The node-meta files are creation-ordered with child pointers, so
    /// this list is the entry point for resolving the committed forest.
    /// Roots below `min_meta_level` have record index [`REC_NONE`]; their
    /// inline records appear in `tail_trees` in the same relative order.
    pub roots: Vec<(u32, u64)>,
    /// Entries under each root, parallel to `roots`. Node metas do not
    /// record entry counts (a node's leaf set is not a contiguous window
    /// in either coordinate space, so it cannot be derived from the epoch
    /// index either), and fast open needs the count to rebuild a root the
    /// next epoch's parents inherit from.
    pub root_entries: Vec<u64>,
    /// Committed filter-store record counts: recovery truncates the
    /// filter files to these, exactly like `level_counts` for node metas.
    pub filter_counts: FilterCounts,
    /// Inline records for the roots below `min_meta_level`, in
    /// root-list order.
    pub tail_trees: Vec<TailTree>,
}

impl Manifest {
    fn file_name(epoch: u64) -> String {
        // Zero-padded decimal so lexical order == numeric order.
        format!("MANIFEST-{epoch:020}")
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&self.epoch.to_le_bytes());
        buf.extend_from_slice(&self.n_leaves.to_le_bytes());
        buf.extend_from_slice(&self.n_entries.to_le_bytes());
        buf.extend_from_slice(&self.forest_digest);
        for v in [
            self.m,
            self.k,
            self.lam,
            self.min_meta_level,
            self.max_entries_per_leaf,
            self.trie_top_depth,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            self.entry_log_bytes,
            self.leaf_log_bytes,
            self.epochs_idx_bytes,
            self.bundles_bytes,
            self.trie_top_bytes,
            self.entry_id_bytes,
            self.bucket_leaves,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.vrf_pk);
        buf.extend_from_slice(&self.running_root);
        buf.extend_from_slice(&(self.level_counts.len() as u32).to_le_bytes());
        for (&level, &count) in &self.level_counts {
            buf.extend_from_slice(&level.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
        }
        assert_eq!(self.roots.len(), self.root_entries.len(), "root_entries parallel to roots");
        buf.extend_from_slice(&(self.roots.len() as u32).to_le_bytes());
        for (&(level, rec), &n_entries) in self.roots.iter().zip(&self.root_entries) {
            buf.extend_from_slice(&level.to_le_bytes());
            buf.extend_from_slice(&rec.to_le_bytes());
            buf.extend_from_slice(&n_entries.to_le_bytes());
        }
        // Filter-store section (v2).
        buf.extend_from_slice(&(self.filter_counts.ef.len() as u32).to_le_bytes());
        for (&level, &(n, bytes)) in &self.filter_counts.ef {
            buf.extend_from_slice(&level.to_le_bytes());
            buf.extend_from_slice(&n.to_le_bytes());
            buf.extend_from_slice(&bytes.to_le_bytes());
        }
        buf.extend_from_slice(&(self.filter_counts.cc.len() as u32).to_le_bytes());
        for (&level, &n) in &self.filter_counts.cc {
            buf.extend_from_slice(&level.to_le_bytes());
            buf.extend_from_slice(&n.to_le_bytes());
        }
        buf.extend_from_slice(&(self.filter_counts.dense.len() as u32).to_le_bytes());
        for (&level, &n) in &self.filter_counts.dense {
            buf.extend_from_slice(&level.to_le_bytes());
            buf.extend_from_slice(&n.to_le_bytes());
        }
        // Tail-tree section (v3).
        buf.extend_from_slice(&(self.tail_trees.len() as u32).to_le_bytes());
        for tail in &self.tail_trees {
            buf.extend_from_slice(&tail.level.to_le_bytes());
            buf.extend_from_slice(&tail.hash);
            match tail.bloom_root {
                Some(root) => {
                    buf.push(1);
                    buf.extend_from_slice(&root);
                }
                None => {
                    buf.push(0);
                    buf.extend_from_slice(&[0u8; 32]);
                }
            }
            buf.extend_from_slice(&tail.n_entries.to_le_bytes());
            buf.extend_from_slice(&tail.inner);
            buf.extend_from_slice(&(tail.runs.len() as u32).to_le_bytes());
            for &(start, len) in &tail.runs {
                buf.extend_from_slice(&start.to_le_bytes());
                buf.extend_from_slice(&len.to_le_bytes());
            }
        }
        let crc = crc32fast::hash(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
        if data.len() < 4 + 4 + 8 + 8 + 8 + 32 + 24 + 56 + 32 + 32 + 4 + 4 {
            return Err(bad("manifest too short"));
        }
        let (body, crc_bytes) = data.split_at(data.len() - 4);
        let stored = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crc32fast::hash(body) != stored {
            return Err(bad("manifest crc mismatch"));
        }
        if &body[0..4] != MAGIC {
            return Err(bad("manifest bad magic"));
        }
        let version = u32::from_le_bytes(body[4..8].try_into().unwrap());
        if version != VERSION {
            // Unsupported (crc-valid) versions abort the open rather than
            // being deleted as torn — see `load_latest`.
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("manifest version {version}, this build reads {VERSION}"),
            ));
        }
        let u64_at = |off: usize| u64::from_le_bytes(body[off..off + 8].try_into().unwrap());
        let u32_at = |off: usize| u32::from_le_bytes(body[off..off + 4].try_into().unwrap());
        let epoch = u64_at(8);
        let n_leaves = u64_at(16);
        let n_entries = u64_at(24);
        let mut forest_digest = [0u8; 32];
        forest_digest.copy_from_slice(&body[32..64]);
        let (m, k, lam, min_meta_level, max_entries_per_leaf, trie_top_depth) =
            (u32_at(64), u32_at(68), u32_at(72), u32_at(76), u32_at(80), u32_at(84));
        let entry_log_bytes = u64_at(88);
        let leaf_log_bytes = u64_at(96);
        let epochs_idx_bytes = u64_at(104);
        let bundles_bytes = u64_at(112);
        let trie_top_bytes = u64_at(120);
        let entry_id_bytes = u64_at(128);
        let bucket_leaves = u64_at(136);
        let mut vrf_pk = [0u8; 32];
        vrf_pk.copy_from_slice(&body[144..176]);
        let mut running_root = [0u8; 32];
        running_root.copy_from_slice(&body[176..208]);
        let n_levels = u32_at(208) as usize;
        let roots_off = 212 + n_levels * 12;
        if body.len() < roots_off + 4 {
            return Err(bad("manifest length mismatch"));
        }
        let mut level_counts = BTreeMap::new();
        for i in 0..n_levels {
            let off = 212 + i * 12;
            level_counts.insert(u32_at(off), u64_at(off + 4));
        }
        let n_roots = u32_at(roots_off) as usize;
        let filters_off = roots_off + 4 + n_roots * 20;
        if body.len() < filters_off + 4 {
            return Err(bad("manifest length mismatch"));
        }
        let mut roots = Vec::with_capacity(n_roots);
        let mut root_entries = Vec::with_capacity(n_roots);
        for i in 0..n_roots {
            let off = roots_off + 4 + i * 20;
            roots.push((u32_at(off), u64_at(off + 4)));
            root_entries.push(u64_at(off + 12));
        }
        // Filter-store section (v2).
        let mut off = filters_off;
        let mut filter_counts = FilterCounts::default();
        let n_ef = u32_at(off) as usize;
        off += 4;
        if body.len() < off + n_ef * 20 + 4 {
            return Err(bad("manifest length mismatch"));
        }
        for _ in 0..n_ef {
            filter_counts
                .ef
                .insert(u32_at(off), (u64_at(off + 4), u64_at(off + 12)));
            off += 20;
        }
        let n_cc = u32_at(off) as usize;
        off += 4;
        if body.len() < off + n_cc * 12 + 4 {
            return Err(bad("manifest length mismatch"));
        }
        for _ in 0..n_cc {
            filter_counts.cc.insert(u32_at(off), u64_at(off + 4));
            off += 12;
        }
        let n_dense = u32_at(off) as usize;
        off += 4;
        if body.len() < off + n_dense * 12 + 4 {
            return Err(bad("manifest length mismatch"));
        }
        for _ in 0..n_dense {
            filter_counts.dense.insert(u32_at(off), u64_at(off + 4));
            off += 12;
        }
        // Tail-tree section (v3).
        let n_tails = u32_at(off) as usize;
        off += 4;
        let mut tail_trees = Vec::with_capacity(n_tails);
        for _ in 0..n_tails {
            if body.len() < off + 4 + 32 + 1 + 32 + 8 + 32 + 4 {
                return Err(bad("manifest length mismatch"));
            }
            let level = u32_at(off);
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&body[off + 4..off + 36]);
            let bloom_root = match body[off + 36] {
                0 => None,
                1 => {
                    let mut root = [0u8; 32];
                    root.copy_from_slice(&body[off + 37..off + 69]);
                    Some(root)
                }
                other => {
                    return Err(bad(&format!("tail tree: bad bloom_root tag {other}")))
                }
            };
            let n_entries = u64_at(off + 69);
            let mut inner = [0u8; 32];
            inner.copy_from_slice(&body[off + 77..off + 109]);
            let n_runs = u32_at(off + 109) as usize;
            off += 113;
            if body.len() < off + n_runs * 12 {
                return Err(bad("manifest length mismatch"));
            }
            let mut runs = Vec::with_capacity(n_runs);
            for _ in 0..n_runs {
                runs.push((u64_at(off), u32_at(off + 8)));
                off += 12;
            }
            tail_trees.push(TailTree { level, hash, bloom_root, n_entries, inner, runs });
        }
        if body.len() != off {
            return Err(bad("manifest length mismatch"));
        }
        Ok(Manifest {
            epoch,
            n_leaves,
            n_entries,
            forest_digest,
            m,
            k,
            lam,
            min_meta_level,
            max_entries_per_leaf,
            trie_top_depth,
            entry_log_bytes,
            leaf_log_bytes,
            epochs_idx_bytes,
            bundles_bytes,
            trie_top_bytes,
            entry_id_bytes,
            bucket_leaves,
            vrf_pk,
            running_root,
            level_counts,
            roots,
            root_entries,
            filter_counts,
            tail_trees,
        })
    }

    /// Durably publish this manifest: temp file, fsync, atomic rename,
    /// directory fsync.
    pub fn write(&self, dir: &Path) -> io::Result<()> {
        self.write_with_fsync(dir, true)
    }

    /// As [`write`](Self::write), but `fsync == false` skips the two
    /// syncs — see [`StoreConfig::fsync`](super::StoreConfig::fsync). The
    /// temp file and the atomic rename stay: a manifest is still never
    /// visible half-written, so every recovery path keeps its meaning
    /// against process death. Only machine death is given up.
    pub fn write_with_fsync(&self, dir: &Path, fsync: bool) -> io::Result<()> {
        let final_path = dir.join(Self::file_name(self.epoch));
        let tmp_path = dir.join(format!("{}.tmp", Self::file_name(self.epoch)));
        {
            let mut file = std::fs::File::create(&tmp_path)?;
            use std::io::Write;
            file.write_all(&self.to_bytes())?;
            if fsync {
                file.sync_all()?;
            }
        }
        std::fs::rename(&tmp_path, &final_path)?;
        if fsync {
            sync_dir(dir)?;
        }
        Ok(())
    }

    /// All manifest files in `dir`, newest epoch first (by file name).
    fn list(dir: &Path) -> io::Result<Vec<PathBuf>> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("MANIFEST-") && !n.ends_with(".tmp"))
            })
            .collect();
        paths.sort();
        paths.reverse();
        Ok(paths)
    }

    /// Load the newest valid manifest, deleting any newer invalid ones
    /// (torn writes that lost the rename race) and stray temp files. A
    /// crc-valid manifest from a DIFFERENT format version is not torn —
    /// it aborts the open rather than being deleted (deleting it would
    /// silently reset the store to empty).
    pub fn load_latest(dir: &Path) -> io::Result<Option<Manifest>> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("MANIFEST-") && n.ends_with(".tmp"))
            {
                std::fs::remove_file(&path)?;
            }
        }
        for path in Self::list(dir)? {
            match std::fs::read(&path).and_then(|data| Self::from_bytes(&data)) {
                Ok(manifest) => return Ok(Some(manifest)),
                Err(e) if e.kind() == io::ErrorKind::Unsupported => return Err(e),
                Err(_) => std::fs::remove_file(&path)?,
            }
        }
        Ok(None)
    }

    /// Delete all but the newest `keep` manifests.
    pub fn prune(dir: &Path, keep: usize) -> io::Result<()> {
        for path in Self::list(dir)?.into_iter().skip(keep) {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}
