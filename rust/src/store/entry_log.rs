//! The two per-entry logs, both indexed by global ENTRY position:
//! `entry.log` (48-byte `label | value` records) and `entry.id` (16-byte
//! identities).

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use super::{open_rw, ENTRY_RECORD_LEN, ID_RECORD_LEN, LABEL_LEN, VALUE_LEN};

/// Append-only log of `(label, value)` entry records; record index ==
/// global entry position.
pub struct EntryLog {
    file: File,
    n_records: u64,
}

impl EntryLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = open_rw(path)?;
        let byte_len = file.metadata()?.len();
        if byte_len % ENTRY_RECORD_LEN as u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("entry.log length {byte_len} not a multiple of {ENTRY_RECORD_LEN} (recover first)"),
            ));
        }
        Ok(EntryLog {
            file,
            n_records: byte_len / ENTRY_RECORD_LEN as u64,
        })
    }

    /// Number of entry records.
    pub fn len(&self) -> u64 {
        self.n_records
    }

    pub fn is_empty(&self) -> bool {
        self.n_records == 0
    }

    pub fn byte_len(&self) -> u64 {
        self.n_records * ENTRY_RECORD_LEN as u64
    }

    /// Append one entry; returns its position.
    pub fn append(&mut self, label: &[u8; LABEL_LEN], value: &[u8; VALUE_LEN]) -> io::Result<u64> {
        let mut rec = [0u8; ENTRY_RECORD_LEN];
        rec[..LABEL_LEN].copy_from_slice(label);
        rec[LABEL_LEN..].copy_from_slice(value);
        let pos = self.n_records;
        self.file.write_all_at(&rec, pos * ENTRY_RECORD_LEN as u64)?;
        self.n_records += 1;
        Ok(pos)
    }

    pub fn read(&self, pos: u64) -> io::Result<([u8; LABEL_LEN], [u8; VALUE_LEN])> {
        let mut rec = [0u8; ENTRY_RECORD_LEN];
        self.file.read_exact_at(&mut rec, pos * ENTRY_RECORD_LEN as u64)?;
        let mut label = [0u8; LABEL_LEN];
        let mut value = [0u8; VALUE_LEN];
        label.copy_from_slice(&rec[..LABEL_LEN]);
        value.copy_from_slice(&rec[LABEL_LEN..]);
        Ok((label, value))
    }

    /// Read `n` consecutive records starting at `pos`.
    pub fn read_window(
        &self,
        pos: u64,
        n: usize,
    ) -> io::Result<Vec<([u8; LABEL_LEN], [u8; VALUE_LEN])>> {
        let mut buf = vec![0u8; n * ENTRY_RECORD_LEN];
        self.file.read_exact_at(&mut buf, pos * ENTRY_RECORD_LEN as u64)?;
        Ok(buf
            .chunks_exact(ENTRY_RECORD_LEN)
            .map(|rec| {
                let mut label = [0u8; LABEL_LEN];
                let mut value = [0u8; VALUE_LEN];
                label.copy_from_slice(&rec[..LABEL_LEN]);
                value.copy_from_slice(&rec[LABEL_LEN..]);
                (label, value)
            })
            .collect())
    }

    /// The window as owned `(label, value)` pairs — the shape
    /// [`FMNNode::leaf`](crate::fmn::FMNNode::leaf) takes.
    pub fn read_window_owned(&self, pos: u64, n: usize) -> io::Result<Vec<(Vec<u8>, Vec<u8>)>> {
        Ok(self
            .read_window(pos, n)?
            .into_iter()
            .map(|(l, v)| (l.to_vec(), v.to_vec()))
            .collect())
    }

    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_all()
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        self.file.set_len(n * ENTRY_RECORD_LEN as u64)?;
        self.n_records = n;
        Ok(())
    }
}

/// Append-only log of 16-byte identity records, parallel to `entry.log`:
/// record `p` is the identity entry `p` was written under. The identity
/// is what the index is keyed by; the label
/// in `entry.log` is the VRF output the forest actually commits.
pub struct IdLog {
    file: File,
    n_records: u64,
}

impl IdLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = open_rw(path)?;
        let byte_len = file.metadata()?.len();
        if byte_len % ID_RECORD_LEN as u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("entry.id length {byte_len} not a multiple of {ID_RECORD_LEN} (recover first)"),
            ));
        }
        Ok(IdLog {
            file,
            n_records: byte_len / ID_RECORD_LEN as u64,
        })
    }

    pub fn len(&self) -> u64 {
        self.n_records
    }

    pub fn is_empty(&self) -> bool {
        self.n_records == 0
    }

    pub fn byte_len(&self) -> u64 {
        self.n_records * ID_RECORD_LEN as u64
    }

    /// Append one identity; returns its position.
    pub fn append(&mut self, id: &[u8; ID_RECORD_LEN]) -> io::Result<u64> {
        let pos = self.n_records;
        self.file.write_all_at(id, pos * ID_RECORD_LEN as u64)?;
        self.n_records += 1;
        Ok(pos)
    }

    pub fn read(&self, pos: u64) -> io::Result<[u8; ID_RECORD_LEN]> {
        let mut rec = [0u8; ID_RECORD_LEN];
        self.file.read_exact_at(&mut rec, pos * ID_RECORD_LEN as u64)?;
        Ok(rec)
    }

    /// Read `n` consecutive identities starting at `pos`.
    pub fn read_window(&self, pos: u64, n: usize) -> io::Result<Vec<[u8; ID_RECORD_LEN]>> {
        let mut buf = vec![0u8; n * ID_RECORD_LEN];
        self.file.read_exact_at(&mut buf, pos * ID_RECORD_LEN as u64)?;
        Ok(buf
            .chunks_exact(ID_RECORD_LEN)
            .map(|rec| {
                let mut id = [0u8; ID_RECORD_LEN];
                id.copy_from_slice(rec);
                id
            })
            .collect())
    }

    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_all()
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        self.file.set_len(n * ID_RECORD_LEN as u64)?;
        self.n_records = n;
        Ok(())
    }
}
