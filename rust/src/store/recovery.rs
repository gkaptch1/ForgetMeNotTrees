//! Crash recovery: roll every store file back to the newest valid manifest.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use super::manifest::Manifest;
use super::NODE_META_RECORD_LEN;

/// Truncate `path` to exactly `len` bytes, creating it empty if absent.
///
/// A file *shorter* than its committed length is real corruption (data was
/// fsynced before the manifest), never a torn tail — refuse to zero-fill it.
fn truncate_file(path: &Path, len: u64) -> io::Result<()> {
    let file = super::open_rw(path)?;
    let current = file.metadata()?.len();
    if current < len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{}: {current} bytes on disk but manifest committed {len}",
                path.display()
            ),
        ));
    }
    file.set_len(len)
}

/// Restore `dir` to its newest committed state and return that manifest
/// (`None` if no epoch was ever committed — all files reset to empty).
pub fn recover(dir: &Path) -> io::Result<Option<Manifest>> {
    std::fs::create_dir_all(dir.join("nodes"))?;
    let manifest = Manifest::load_latest(dir)?;

    let (entry_log, entry_id, leaf_log, trie_top, epochs_idx, bundles, level_counts) =
        match &manifest {
            Some(man) => (
                man.entry_log_bytes,
                man.entry_id_bytes,
                man.leaf_log_bytes,
                (man.trie_top_depth > 0).then_some(man.trie_top_bytes),
                man.epochs_idx_bytes,
                man.bundles_bytes,
                man.level_counts.clone(),
            ),
            None => (0, 0, 0, None, 0, 0, BTreeMap::new()),
        };
    truncate_file(&dir.join("entry.log"), entry_log)?;
    truncate_file(&dir.join("entry.id"), entry_id)?;
    truncate_file(&dir.join("leaf.log"), leaf_log)?;
    // Only a store built with trie tops has the file; a depth-0 store must
    // not grow an empty one.
    if let Some(bytes) = trie_top {
        truncate_file(&dir.join("leaf.trie"), bytes)?;
    }
    truncate_file(&dir.join("epochs.idx"), epochs_idx)?;
    truncate_file(&dir.join("bundles.log"), bundles)?;

    let nodes_dir = dir.join("nodes");
    for entry in std::fs::read_dir(&nodes_dir)? {
        let path = entry?.path();
        let Some(level) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix('L'))
            .and_then(|n| n.strip_suffix(".meta"))
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        match level_counts.get(&level) {
            Some(&count) => truncate_file(&path, count * NODE_META_RECORD_LEN as u64)?,
            None => std::fs::remove_file(&path)?,
        }
    }
    // Levels in the manifest must exist on disk with enough data.
    for (&level, &count) in &level_counts {
        truncate_file(
            &nodes_dir.join(format!("L{level}.meta")),
            count * NODE_META_RECORD_LEN as u64,
        )?;
    }

    Ok(manifest)
}
