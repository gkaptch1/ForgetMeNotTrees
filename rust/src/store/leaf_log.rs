//! `leaf.log` — one 73-byte record per FMN leaf, indexed by global LEAF
//! position. The position IS the leaf's epoch (one leaf per commit).
//!
//! A record is the leaf's committed summary plus the entry window it was
//! built over: `first_entry u40 | n_entries u32 | trie_root | bloom_root`.
//! Its hash is [`leaf_digest`] of those fields, which is how every reader
//! checks the record against the node meta (or manifest tail record) it
//! was reached from.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::fmn::{leaf_digest, FMNNode};

use super::node_meta::{get_u40, put_u40};
use super::{open_rw, LEAF_RECORD_LEN};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafRecord {
    /// Global entry position of the leaf's first entry.
    pub first_entry: u64,
    /// Entries in the leaf — its window is `[first_entry, first_entry + n_entries)`.
    pub n_entries: u32,
    pub trie_root: [u8; 32],
    pub bloom_root: [u8; 32],
}

impl LeafRecord {
    /// The record a leaf node persists as. `first_entry` is the walk's
    /// entry cursor — the node itself does not know where its entries
    /// landed in `entry.log`.
    pub fn of(node: &FMNNode, first_entry: u64) -> Self {
        debug_assert!(node.is_leaf(), "leaf record of an interior node");
        LeafRecord {
            first_entry,
            n_entries: node.n_entries as u32,
            trie_root: node.trie_root.expect("a leaf carries its trie root"),
            // Every leaf is at or below bucket height, so it always has a
            // filter; a leaf without one could not be committed.
            bloom_root: node.bloom_root.expect("a leaf carries its bloom root"),
        }
    }

    /// The leaf hash this record commits to.
    pub fn hash(&self) -> [u8; 32] {
        leaf_digest(&self.trie_root, &self.bloom_root, self.n_entries)
    }

    /// One past the last entry position.
    pub fn end_entry(&self) -> u64 {
        self.first_entry + self.n_entries as u64
    }

    fn to_bytes(self) -> [u8; LEAF_RECORD_LEN] {
        let mut rec = [0u8; LEAF_RECORD_LEN];
        put_u40(&mut rec[0..5], self.first_entry);
        rec[5..9].copy_from_slice(&self.n_entries.to_le_bytes());
        rec[9..41].copy_from_slice(&self.trie_root);
        rec[41..73].copy_from_slice(&self.bloom_root);
        rec
    }

    fn from_bytes(rec: &[u8; LEAF_RECORD_LEN]) -> Self {
        let mut trie_root = [0u8; 32];
        let mut bloom_root = [0u8; 32];
        trie_root.copy_from_slice(&rec[9..41]);
        bloom_root.copy_from_slice(&rec[41..73]);
        LeafRecord {
            first_entry: get_u40(&rec[0..5]),
            n_entries: u32::from_le_bytes(rec[5..9].try_into().unwrap()),
            trie_root,
            bloom_root,
        }
    }
}

/// Append-only log of leaf records; record index == global leaf position.
pub struct LeafLog {
    file: File,
    n_records: u64,
}

impl LeafLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = open_rw(path)?;
        let byte_len = file.metadata()?.len();
        if byte_len % LEAF_RECORD_LEN as u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("leaf.log length {byte_len} not a multiple of {LEAF_RECORD_LEN} (recover first)"),
            ));
        }
        Ok(LeafLog {
            file,
            n_records: byte_len / LEAF_RECORD_LEN as u64,
        })
    }

    /// Number of leaf records.
    pub fn len(&self) -> u64 {
        self.n_records
    }

    pub fn is_empty(&self) -> bool {
        self.n_records == 0
    }

    pub fn byte_len(&self) -> u64 {
        self.n_records * LEAF_RECORD_LEN as u64
    }

    /// Append one leaf record; returns its position.
    pub fn append(&mut self, rec: &LeafRecord) -> io::Result<u64> {
        let pos = self.n_records;
        self.file.write_all_at(&rec.to_bytes(), pos * LEAF_RECORD_LEN as u64)?;
        self.n_records += 1;
        Ok(pos)
    }

    pub fn read(&self, pos: u64) -> io::Result<LeafRecord> {
        if pos >= self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("leaf {pos} beyond leaf.log count {}", self.n_records),
            ));
        }
        let mut rec = [0u8; LEAF_RECORD_LEN];
        self.file.read_exact_at(&mut rec, pos * LEAF_RECORD_LEN as u64)?;
        Ok(LeafRecord::from_bytes(&rec))
    }

    /// Read `n` consecutive records starting at `pos`.
    pub fn read_window(&self, pos: u64, n: usize) -> io::Result<Vec<LeafRecord>> {
        if pos + n as u64 > self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("leaf window [{pos}, {}) beyond leaf.log count {}", pos + n as u64, self.n_records),
            ));
        }
        let mut buf = vec![0u8; n * LEAF_RECORD_LEN];
        self.file.read_exact_at(&mut buf, pos * LEAF_RECORD_LEN as u64)?;
        Ok(buf
            .chunks_exact(LEAF_RECORD_LEN)
            .map(|rec| LeafRecord::from_bytes(rec.try_into().unwrap()))
            .collect())
    }

    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_all()
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        self.file.set_len(n * LEAF_RECORD_LEN as u64)?;
        self.n_records = n;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_record_round_trips() {
        let rec = LeafRecord {
            first_entry: (1 << 39) + 17,
            n_entries: 65536,
            trie_root: [7u8; 32],
            bloom_root: [9u8; 32],
        };
        assert_eq!(LeafRecord::from_bytes(&rec.to_bytes()), rec);
        assert_eq!(rec.end_entry(), (1 << 39) + 17 + 65536);
        assert_eq!(rec.hash(), leaf_digest(&[7u8; 32], &[9u8; 32], 65536));
    }
}
