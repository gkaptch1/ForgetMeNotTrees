//! Leaf-position buckets: the public time grid labels are pinned to (one
//! label per identity per bucket).
//!
//! One commit is one leaf, so a leaf's position IS its epoch and every
//! subtree's leaf range is fixed by its place in the forest. Bucket `w`
//! covers positions `[w·L, (w+1)·L)`; with `L` a power of two a bucket is
//! exactly one node once the forest has grown past it.

/// The bucket containing leaf position `pos`.
#[inline]
pub fn bucket_of(pos: u64, bucket_leaves: u64) -> u64 {
    debug_assert!(bucket_leaves >= 1);
    pos / bucket_leaves
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid() {
        assert_eq!(bucket_of(0, 8), 0);
        assert_eq!(bucket_of(7, 8), 0);
        assert_eq!(bucket_of(8, 8), 1);
        assert_eq!(bucket_of(5, 1), 5);
    }
}
