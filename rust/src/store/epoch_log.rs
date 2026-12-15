//! `epochs.idx` (fixed 60-byte epoch records) + `bundles.log` (serialized
//! [`EpochBundle`] blobs), and the bundle container encoding.
//!
//! An epoch record names the epoch's window in BOTH coordinate spaces —
//! `[first_entry, first_entry + n_ops)` in `entry.log` and
//! `[first_leaf, first_leaf + n_leaves)` in `leaf.log` — which is what
//! lets a reader map an entry position to its leaf without a per-entry
//! pointer (see `fast_open::EpochIndex`).
//!
//! The bundle container is a *storage* format (versioned, little-endian
//! framing) that embeds the existing big-endian
//! [`CompressedBloom`](crate::proofs::CompressedBloom) proof serialization
//! unchanged — it does not alter any proof wire format.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::key_transparency::{BloomAwareExtensionProof, EpochBundle, TreeSummary};
use crate::proofs::CompressedBloom;

use super::{open_rw, EPOCH_RECORD_LEN};

/// One `epochs.idx` record (on disk: all fields LE, then `bundle_crc` and a
/// crc32 of the preceding 56 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochRecord {
    pub epoch: u64,
    /// Global position of this epoch's first entry in `entry.log`.
    pub first_entry: u64,
    /// Number of (deduped) ops — entries — in this epoch.
    pub n_ops: u32,
    /// Global position of this epoch's first leaf in `leaf.log`.
    pub first_leaf: u64,
    /// Number of FMN leaves the epoch's entries became.
    pub n_leaves: u32,
    /// Caller-supplied timestamp (seconds).
    pub ts: u64,
    /// Byte offset of the bundle blob in `bundles.log`.
    pub bundle_off: u64,
    pub bundle_len: u32,
    /// crc32 of the bundle blob bytes.
    pub bundle_crc: u32,
}

impl EpochRecord {
    /// One past the epoch's last entry position.
    pub fn end_entry(&self) -> u64 {
        self.first_entry + self.n_ops as u64
    }

    /// One past the epoch's last leaf position.
    pub fn end_leaf(&self) -> u64 {
        self.first_leaf + self.n_leaves as u64
    }

    fn to_bytes(self) -> [u8; EPOCH_RECORD_LEN] {
        let mut rec = [0u8; EPOCH_RECORD_LEN];
        rec[0..8].copy_from_slice(&self.epoch.to_le_bytes());
        rec[8..16].copy_from_slice(&self.first_entry.to_le_bytes());
        rec[16..20].copy_from_slice(&self.n_ops.to_le_bytes());
        rec[20..28].copy_from_slice(&self.first_leaf.to_le_bytes());
        rec[28..32].copy_from_slice(&self.n_leaves.to_le_bytes());
        rec[32..40].copy_from_slice(&self.ts.to_le_bytes());
        rec[40..48].copy_from_slice(&self.bundle_off.to_le_bytes());
        rec[48..52].copy_from_slice(&self.bundle_len.to_le_bytes());
        rec[52..56].copy_from_slice(&self.bundle_crc.to_le_bytes());
        let crc = crc32fast::hash(&rec[..56]);
        rec[56..60].copy_from_slice(&crc.to_le_bytes());
        rec
    }

    fn from_bytes(rec: &[u8; EPOCH_RECORD_LEN]) -> io::Result<Self> {
        let stored = u32::from_le_bytes(rec[56..60].try_into().unwrap());
        if crc32fast::hash(&rec[..56]) != stored {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "epochs.idx record crc mismatch",
            ));
        }
        Ok(EpochRecord {
            epoch: u64::from_le_bytes(rec[0..8].try_into().unwrap()),
            first_entry: u64::from_le_bytes(rec[8..16].try_into().unwrap()),
            n_ops: u32::from_le_bytes(rec[16..20].try_into().unwrap()),
            first_leaf: u64::from_le_bytes(rec[20..28].try_into().unwrap()),
            n_leaves: u32::from_le_bytes(rec[28..32].try_into().unwrap()),
            ts: u64::from_le_bytes(rec[32..40].try_into().unwrap()),
            bundle_off: u64::from_le_bytes(rec[40..48].try_into().unwrap()),
            bundle_len: u32::from_le_bytes(rec[48..52].try_into().unwrap()),
            bundle_crc: u32::from_le_bytes(rec[52..56].try_into().unwrap()),
        })
    }
}

pub struct EpochLog {
    idx: File,
    bundles: File,
    n_records: u64,
    bundles_len: u64,
}

impl EpochLog {
    pub fn open(idx_path: &Path, bundles_path: &Path) -> io::Result<Self> {
        let idx = open_rw(idx_path)?;
        let bundles = open_rw(bundles_path)?;
        let idx_len = idx.metadata()?.len();
        if idx_len % EPOCH_RECORD_LEN as u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("epochs.idx length {idx_len} not a multiple of {EPOCH_RECORD_LEN} (recover first)"),
            ));
        }
        let bundles_len = bundles.metadata()?.len();
        Ok(EpochLog {
            idx,
            bundles,
            n_records: idx_len / EPOCH_RECORD_LEN as u64,
            bundles_len,
        })
    }

    pub fn len(&self) -> u64 {
        self.n_records
    }

    pub fn idx_byte_len(&self) -> u64 {
        self.n_records * EPOCH_RECORD_LEN as u64
    }

    pub fn bundles_byte_len(&self) -> u64 {
        self.bundles_len
    }

    /// Append an epoch: bundle blob into `bundles.log`, record into
    /// `epochs.idx`. Returns the completed record.
    pub fn append(
        &mut self,
        epoch: u64,
        (first_entry, n_ops): (u64, u32),
        (first_leaf, n_leaves): (u64, u32),
        ts: u64,
        bundle_bytes: &[u8],
    ) -> io::Result<EpochRecord> {
        let record = EpochRecord {
            epoch,
            first_entry,
            n_ops,
            first_leaf,
            n_leaves,
            ts,
            bundle_off: self.bundles_len,
            bundle_len: bundle_bytes.len() as u32,
            bundle_crc: crc32fast::hash(bundle_bytes),
        };
        self.bundles.write_all_at(bundle_bytes, self.bundles_len)?;
        self.idx
            .write_all_at(&record.to_bytes(), self.n_records * EPOCH_RECORD_LEN as u64)?;
        self.bundles_len += bundle_bytes.len() as u64;
        self.n_records += 1;
        Ok(record)
    }

    pub fn read_record(&self, i: u64) -> io::Result<EpochRecord> {
        let mut rec = [0u8; EPOCH_RECORD_LEN];
        self.idx.read_exact_at(&mut rec, i * EPOCH_RECORD_LEN as u64)?;
        EpochRecord::from_bytes(&rec)
    }

    pub fn read_bundle_bytes(&self, record: &EpochRecord) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; record.bundle_len as usize];
        self.bundles.read_exact_at(&mut buf, record.bundle_off)?;
        if crc32fast::hash(&buf) != record.bundle_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bundle crc mismatch for epoch {}", record.epoch),
            ));
        }
        Ok(buf)
    }

    pub fn sync(&self) -> io::Result<()> {
        self.bundles.sync_all()?;
        self.idx.sync_all()
    }

    pub fn truncate_to(&mut self, n_records: u64, bundles_len: u64) -> io::Result<()> {
        self.idx.set_len(n_records * EPOCH_RECORD_LEN as u64)?;
        self.bundles.set_len(bundles_len)?;
        self.n_records = n_records;
        self.bundles_len = bundles_len;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Bundle container encoding
// ---------------------------------------------------------------------------

// v2 (2026-08-01): the digest-only (stateless bootstrap) proof is no
// longer persisted — its old-root blooms cost ~16 MB per mid-density
// tree per epoch at m=27, which filled a 400 GB disk at 23% of a 2^31
// build, and no steady-state verifier reads it (a stateful client
// audits from its own retained state + the new epoch's root blooms; a
// bootstrapping client gets ONE snapshot regenerated at head). v1
// stores must be rebuilt: their bundles cannot be byte-verified against
// what this code writes.
// v4: summaries carry no epoch — positions are epochs.
// v5: summaries carry an optional bloom root — a tree above bucket height
// has no filter, and "absent" is encoded distinctly from "empty". v4
// bundles describe a different committed forest: rebuild.
const BUNDLE_VERSION: u16 = 5;

fn put_summary(buf: &mut Vec<u8>, ts: &TreeSummary) {
    buf.extend_from_slice(&ts.tree_hash);
    // v5: `None` above bucket height.
    match ts.bloom_root {
        Some(root) => {
            buf.push(1);
            buf.extend_from_slice(&root);
        }
        None => buf.push(0),
    }
    buf.extend_from_slice(&ts.size.to_le_bytes());
    // v3: the entry count and, for a leaf, the trie root the auditor needs
    // to recompute its digest.
    buf.extend_from_slice(&ts.n_entries.to_le_bytes());
    match ts.trie_root {
        Some(root) => {
            buf.push(1);
            buf.extend_from_slice(&root);
        }
        None => buf.push(0),
    }
}

fn put_summaries(buf: &mut Vec<u8>, list: &[TreeSummary]) {
    buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for ts in list {
        put_summary(buf, ts);
    }
}

fn put_blooms(buf: &mut Vec<u8>, list: &[CompressedBloom]) {
    buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for cb in list {
        buf.extend_from_slice(&cb.serialize());
    }
}

/// Serialize an [`EpochBundle`] into the storage container format.
///
/// Only the stateful verifier's needs are persisted: the new epoch's
/// root summaries and root blooms. A `Some` digest-only proof on the
/// in-RAM bundle is deliberately NOT written.
pub fn serialize_bundle(bundle: &EpochBundle) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
    buf.extend_from_slice(&bundle.epoch.to_le_bytes());
    buf.extend_from_slice(&bundle.old_root);
    buf.extend_from_slice(&bundle.new_root);
    let b = &bundle.bloom_aware_proof;
    put_summaries(&mut buf, &b.new_tree_summaries);
    put_blooms(&mut buf, &b.new_tree_blooms);
    buf
}

struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.data.len() < self.off + n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bundle truncated",
            ));
        }
        let s = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }

    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash(&mut self) -> io::Result<[u8; 32]> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    fn summaries(&mut self) -> io::Result<Vec<TreeSummary>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let tree_hash = self.hash()?;
            let bloom_root = match self.take(1)?[0] {
                0 => None,
                1 => Some(self.hash()?),
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("bundle summary: bad bloom_root tag {other}"),
                    ))
                }
            };
            let size = self.u32()?;
            let n_entries = self.u64()?;
            let trie_root = match self.take(1)?[0] {
                0 => None,
                1 => Some(self.hash()?),
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("bundle summary: bad trie_root tag {other}"),
                    ))
                }
            };
            out.push(TreeSummary { tree_hash, bloom_root, size, n_entries, trie_root });
        }
        Ok(out)
    }

    fn blooms(&mut self) -> io::Result<Vec<CompressedBloom>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let (cb, next) = CompressedBloom::deserialize(self.data, self.off)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
            self.off = next;
            out.push(cb);
        }
        Ok(out)
    }
}

/// Decode a bundle container back into an [`EpochBundle`].
pub fn deserialize_bundle(data: &[u8]) -> io::Result<EpochBundle> {
    let mut c = Cursor { data, off: 0 };
    let ver = c.u16()?;
    if ver != BUNDLE_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown bundle version {ver}"),
        ));
    }
    let epoch = c.u64()?;
    let old_root = c.hash()?;
    let new_root = c.hash()?;
    let bloom_aware_proof = BloomAwareExtensionProof {
        new_tree_summaries: c.summaries()?,
        new_tree_blooms: c.blooms()?,
    };
    if c.off != data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes after bundle",
        ));
    }
    Ok(EpochBundle {
        epoch,
        old_root,
        new_root,
        digest_only_proof: None,
        bloom_aware_proof,
    })
}
