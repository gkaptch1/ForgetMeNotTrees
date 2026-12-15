//! `leaf.trie` — the persisted top of every leaf's trie: one fixed-size
//! [`TrieTop`] record per leaf position, parallel to `leaf.log`.
//!
//! Present only when the store was built with `trie_top_depth > 0`. The
//! record is derived state: it is written in stage 2 from the trie the
//! engine built, byte-compared against a fresh `top()` on replay, and every
//! hash a prover takes from it is re-derived against `leaf.log`'s
//! `trie_root` at read time ([`TrieTop::walk`]) — a damaged record is an
//! error, never a proof. Its committed length is the manifest's
//! `trie_top_bytes`, which recovery truncates to before this is opened.

use std::io;
use std::path::Path;

use super::filter_store::FixedLevel;
use crate::trie::TrieTop;

pub struct LeafTrieLog {
    inner: FixedLevel,
    depth: u32,
}

impl LeafTrieLog {
    /// Open (creating if absent) at `depth`. A torn trailing record is
    /// dropped here; the committed count is enforced by the caller.
    pub fn open(path: &Path, depth: u32) -> io::Result<Self> {
        if !(1..=TrieTop::MAX_DEPTH).contains(&depth) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("trie top depth {depth} outside 1..={}", TrieTop::MAX_DEPTH),
            ));
        }
        Ok(LeafTrieLog { inner: FixedLevel::open(path, TrieTop::record_len(depth))?, depth })
    }

    pub fn depth(&self) -> u32 {
        self.depth
    }

    pub fn record_len(&self) -> usize {
        TrieTop::record_len(self.depth)
    }

    pub fn len(&self) -> u64 {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn byte_len(&self) -> u64 {
        self.len() * self.record_len() as u64
    }

    /// Append a leaf's top; returns its record index (== leaf position).
    pub fn append(&mut self, top: &TrieTop) -> io::Result<u64> {
        if top.depth() != self.depth {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("trie top of depth {} appended to a depth-{} log", top.depth(), self.depth),
            ));
        }
        self.inner.append(&top.to_bytes())
    }

    pub fn read_raw(&self, pos: u64) -> io::Result<Vec<u8>> {
        self.inner.read(pos)
    }

    pub fn read(&self, pos: u64) -> io::Result<TrieTop> {
        TrieTop::from_bytes(self.depth, &self.read_raw(pos)?).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("leaf.trie record {pos}: {e}"))
        })
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        self.inner.truncate_records(n)
    }

    pub fn sync(&self) -> io::Result<()> {
        self.inner.sync()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trie::EntryTrie;

    fn trie(n: usize, seed: u8) -> EntryTrie {
        let entries = (0..n)
            .map(|i| {
                let h = blake3::hash(&[seed, i as u8, (i >> 8) as u8]);
                (h.as_bytes()[..16].to_vec(), h.as_bytes().to_vec())
            })
            .collect();
        EntryTrie::build(entries).unwrap()
    }

    #[test]
    fn appends_reads_and_truncates_by_record() {
        let dir = std::env::temp_dir()
            .join(format!("fmn-leaf-trie-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("leaf.trie");
        let (a, b) = (trie(100, 1).top(4), trie(3, 2).top(4));
        let mut log = LeafTrieLog::open(&path, 4).unwrap();
        assert!(log.is_empty());
        assert_eq!(log.append(&a).unwrap(), 0);
        assert_eq!(log.append(&b).unwrap(), 1);
        assert_eq!(log.len(), 2);
        assert_eq!(log.byte_len(), 2 * TrieTop::record_len(4) as u64);
        assert_eq!(log.read(0).unwrap(), a);
        assert_eq!(log.read(1).unwrap(), b);
        assert_eq!(log.read_raw(1).unwrap(), b.to_bytes());
        assert!(log.read(2).is_err());
        assert!(log.append(&trie(5, 3).top(5)).is_err(), "depth mismatch");
        log.truncate_records(1).unwrap();
        assert_eq!(log.len(), 1);
        drop(log);
        let reopened = LeafTrieLog::open(&path, 4).unwrap();
        assert_eq!(reopened.len(), 1);
        assert_eq!(reopened.read(0).unwrap(), a);
        assert!(LeafTrieLog::open(&path, 0).is_err());
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
