//! Per-level append-only node metadata files: `nodes/L{level}.meta`.
//!
//! Records are appended in node-creation order and never rewritten — FMN
//! nodes are immutable and never discarded (merges only create parents), so
//! each node is written exactly once. Each record carries u40 child record
//! indices (into the level-below file); the current forest is resolved by
//! descending from the manifest's root list. Level-0 record `i` always
//! corresponds to `leaf.log` position `i` (leaves are created in insertion
//! order).

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::{open_rw, NODE_META_RECORD_LEN, REC_NONE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeMeta {
    pub hash: [u8; 32],
    pub bloom_root: [u8; 32],
    /// Record index of the left child at level - 1 ([`REC_NONE`] if absent).
    pub left: u64,
    /// Record index of the right child at level - 1 ([`REC_NONE`] if absent).
    pub right: u64,
    /// `h3(INNER_HASH_PREFIX, left.hash, right.hash)` — the value an
    /// absence-script cover emits for this node. Persisting it is
    /// what lets a cover at the band floor skip materializing the
    /// children: below `min_meta_level` the children have no records, so
    /// deriving this hash meant rebuilding the whole sub-band subtree —
    /// which profiling showed was ~95% of a 2^20 lookup. Zero for leaves.
    pub inner: [u8; 32],
}

pub(crate) fn put_u40(buf: &mut [u8], v: u64) {
    assert!(v <= REC_NONE, "record index {v} exceeds u40");
    buf.copy_from_slice(&v.to_le_bytes()[..5]);
}

pub(crate) fn get_u40(buf: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    b[..5].copy_from_slice(buf);
    u64::from_le_bytes(b)
}

impl NodeMeta {
    pub fn to_bytes(&self) -> [u8; NODE_META_RECORD_LEN] {
        let mut rec = [0u8; NODE_META_RECORD_LEN];
        rec[..32].copy_from_slice(&self.hash);
        rec[32..64].copy_from_slice(&self.bloom_root);
        put_u40(&mut rec[64..69], self.left);
        put_u40(&mut rec[69..74], self.right);
        rec[74..106].copy_from_slice(&self.inner);
        rec
    }

    pub fn from_bytes(rec: &[u8; NODE_META_RECORD_LEN]) -> Self {
        let mut hash = [0u8; 32];
        let mut bloom_root = [0u8; 32];
        let mut inner = [0u8; 32];
        hash.copy_from_slice(&rec[..32]);
        bloom_root.copy_from_slice(&rec[32..64]);
        inner.copy_from_slice(&rec[74..106]);
        NodeMeta {
            hash,
            bloom_root,
            left: get_u40(&rec[64..69]),
            right: get_u40(&rec[69..74]),
            inner,
        }
    }
}

pub struct NodeMetaStore {
    dir: PathBuf,
    /// level → (file handle, record count). Files are created lazily.
    files: BTreeMap<u32, (File, u64)>,
}

impl NodeMetaStore {
    fn level_path(dir: &Path, level: u32) -> PathBuf {
        dir.join(format!("L{level}.meta"))
    }

    /// Open the `nodes/` directory, discovering existing level files.
    pub fn open(dir: &Path) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(level) = name
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix(".meta"))
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            let file = open_rw(&entry.path())?;
            let byte_len = file.metadata()?.len();
            if byte_len % NODE_META_RECORD_LEN as u64 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: length {byte_len} not a multiple of {NODE_META_RECORD_LEN} (recover first)"),
                ));
            }
            files.insert(level, (file, byte_len / NODE_META_RECORD_LEN as u64));
        }
        Ok(NodeMetaStore {
            dir: dir.to_path_buf(),
            files,
        })
    }

    pub fn count(&self, level: u32) -> u64 {
        self.files.get(&level).map_or(0, |(_, n)| *n)
    }

    pub fn levels(&self) -> impl Iterator<Item = u32> + '_ {
        self.files.keys().copied()
    }

    /// Append one record; returns its record index within the level.
    pub fn append(&mut self, level: u32, meta: &NodeMeta) -> io::Result<u64> {
        if !self.files.contains_key(&level) {
            let file = open_rw(&Self::level_path(&self.dir, level))?;
            self.files.insert(level, (file, 0));
        }
        let (file, n) = self.files.get_mut(&level).unwrap();
        let idx = *n;
        file.write_all_at(&meta.to_bytes(), idx * NODE_META_RECORD_LEN as u64)?;
        *n += 1;
        Ok(idx)
    }

    pub fn get(&self, level: u32, idx: u64) -> io::Result<NodeMeta> {
        let Some((file, n)) = self.files.get(&level) else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no meta file for level {level}"),
            ));
        };
        if idx >= *n {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("node ({level}, {idx}) beyond count {n}"),
            ));
        }
        let mut rec = [0u8; NODE_META_RECORD_LEN];
        file.read_exact_at(&mut rec, idx * NODE_META_RECORD_LEN as u64)?;
        Ok(NodeMeta::from_bytes(&rec))
    }

    pub fn sync_all(&self) -> io::Result<()> {
        for (file, _) in self.files.values() {
            file.sync_all()?;
        }
        Ok(())
    }

    /// Truncate every level to the given record counts; levels absent from
    /// `counts` are deleted entirely (they did not exist at the manifest).
    pub fn truncate_to(&mut self, counts: &BTreeMap<u32, u64>) -> io::Result<()> {
        let existing: Vec<u32> = self.files.keys().copied().collect();
        for level in existing {
            match counts.get(&level) {
                Some(&n) => {
                    let (file, count) = self.files.get_mut(&level).unwrap();
                    file.set_len(n * NODE_META_RECORD_LEN as u64)?;
                    *count = n;
                }
                None => {
                    self.files.remove(&level);
                    std::fs::remove_file(Self::level_path(&self.dir, level))?;
                }
            }
        }
        Ok(())
    }
}
