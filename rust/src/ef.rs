//! Elias-Fano codec for sorted `u32` sequences (word-batched).
//!
//! The wire format is frozen — blobs are persisted inside serialized forests
//! and compared byte-for-byte by the differential tests:
//! ```text
//! num_elements  : u32 BE
//! low_bit_width : u8          (= floor(log2(universe / n)), always 0..=31)
//! low_bits      : packed bitstream, n * low_bit_width bits, padded to byte boundary
//! high_bits     : unary-coded monotone sequence, padded to byte boundary
//! ```
//! Bits are numbered LSB-first within each byte in both streams.
//!
//! The universe is NOT part of the blob: it is the caller's `2^m`, passed as
//! a `u64` so that `m = 32` — whose positions still fit the `u32` every index
//! list holds — can be encoded. `low_bit_width` is clamped to 31, which only
//! bites at `n = 1` in a `2^32` universe (where the formula gives 32) and
//! leaves every blob for a smaller universe byte-identical to what it was.
//!
//! All hot loops work a `u64` at a time. The unary high stream exploits the
//! identity: the `j`-th 1-bit at stream position `p` encodes `high = p - j`,
//! so decode pops 1-bits with `trailing_zeros` and skip-scans count whole
//! words with `count_ones` — no per-bit walk anywhere.
//!
//! Decoding functions reject `low_bit_width > 31` (the encoder cannot emit
//! it for a `u32` universe), so malformed input fails cleanly rather than
//! overflowing a shift.

// ---------------------------------------------------------------------------
// Word-level bit primitives
// ---------------------------------------------------------------------------

/// Load up to 8 bytes at `byte_off` as a little-endian u64, zero-padding past
/// the end of `data`. LE order makes stream bit `byte_off*8 + i` land at word
/// bit `i`.
#[inline]
fn load_word(data: &[u8], byte_off: usize) -> u64 {
    if byte_off >= data.len() {
        return 0;
    }
    let end = (byte_off + 8).min(data.len());
    let mut window = [0u8; 8];
    window[..end - byte_off].copy_from_slice(&data[byte_off..end]);
    u64::from_le_bytes(window)
}

/// Read `width` (≤ 31) bits starting at absolute bit `bit_pos` of `data`.
///
/// The caller guarantees `bit_pos + width` lies within `data`; with
/// `width ≤ 31` and an in-byte shift ≤ 7 the value spans at most 5 bytes,
/// so one padded 8-byte load covers it.
#[inline]
fn read_bits(data: &[u8], bit_pos: usize, width: usize) -> u32 {
    debug_assert!(width <= 31);
    let w = load_word(data, bit_pos / 8);
    ((w >> (bit_pos % 8)) & ((1u64 << width) - 1)) as u32
}

/// OR `width` (≤ 31) bits of `val` into `buf` starting at bit `bit_pos`.
/// The caller guarantees `bit_pos + width` lies within `buf` and the target
/// bits are currently zero.
#[inline]
fn write_bits(buf: &mut [u8], bit_pos: usize, width: usize, val: u32) {
    debug_assert!(width <= 31 && (val as u64) < (1u64 << width));
    let byte = bit_pos / 8;
    let end = (byte + 8).min(buf.len());
    let mut window = [0u8; 8];
    window[..end - byte].copy_from_slice(&buf[byte..end]);
    let w = u64::from_le_bytes(window) | ((val as u64) << (bit_pos % 8));
    buf[byte..end].copy_from_slice(&w.to_le_bytes()[..end - byte]);
}

// ---------------------------------------------------------------------------
// Encode / decode
// ---------------------------------------------------------------------------

/// The largest `m` a COMPRESSED filter can carry: the width of a bit
/// POSITION.
///
/// Every set-bit list in the crate is a `Vec<u32>`, the decoders rebuild a
/// position as `(high << l) | low` in a `u32`, and a chunk proof names its
/// chunk with a `u32` — so `2^32` bits (positions `0..=u32::MAX`) is the last
/// filter those types hold. The UNIVERSE `2^32` is not a position and never
/// appears in a plain EF blob (the header carries `n` and `l`, nothing else),
/// which is why it is passed as a `u64` and costs no format change. The one
/// place a universe IS written — the 4-byte prefix of an inverted-EF blob —
/// is never chosen for a universe that does not fit it
/// (`pick_compression_algo`), so that format is frozen too.
///
/// `m = 33` is the real ceiling: positions would need `u64`, every index list
/// would double, the `Sparse` encoding and the store's anchor blobs would
/// need a second layout. That is the format change, and it is not this one.
///
/// The universe is a `u64` because `1u32 << 32` wraps silently to 1 in
/// release builds: `pick_compression_algo` would see a one-bit universe,
/// choose `Raw`, and every retained root would become `2^m/8` = 537 MB.
/// [`ef_universe`] refuses rather than wraps.
pub const MAX_COMPRESSIBLE_M: u32 = 32;

/// `2^m` as this codec's universe, refusing an `m` whose positions would not
/// fit the `u32` they are stored in.
pub fn ef_universe(m: u32) -> u64 {
    assert!(
        m <= MAX_COMPRESSIBLE_M,
        "a 2^{m}-bit filter cannot be compressed or persisted: bit positions \
         are u32, so m <= {MAX_COMPRESSIBLE_M}. Such a filter still hashes and \
         merkleizes; widening its stored forms to u64 positions is a format \
         change (a second blob layout and twice the index memory).",
    );
    1u64 << m
}

/// `floor(log2(universe / n))`, clamped to the 31 low bits the streams can
/// hold. The clamp only acts at `n = 1` in a `2^32` universe; everywhere a
/// `u32` universe reached, the quotient is below `2^32` and the value is
/// what it always was.
#[inline]
fn low_bit_width(universe: u64, n: u64) -> u8 {
    if universe <= n {
        0
    } else {
        (universe / n).ilog2().min(31) as u8
    }
}

/// Encode sorted `indices` (each in `[0, universe)`) using Elias-Fano.
pub fn elias_fano_encode(indices: &[u32], universe: u64) -> Vec<u8> {
    let n = indices.len() as u32;
    if n == 0 {
        // Just store the count.
        return 0u32.to_be_bytes().to_vec();
    }

    let l = low_bit_width(universe, n as u64);

    // Both stream lengths are known here, so the blob is sized once: growing
    // into it would leave up to twice the capacity, and a persisted filter
    // is also what the auditor RETAINS in memory.
    let low_bytes_total = if l > 0 { (n as usize * l as usize + 7) / 8 } else { 0 };
    let high_bytes_total =
        (n as usize + (indices[indices.len() - 1] >> l) as usize + 7) / 8;
    let mut buf = Vec::with_capacity(5 + low_bytes_total + high_bytes_total);
    buf.extend_from_slice(&n.to_be_bytes());
    buf.push(l);

    // --- Low bits: pack the bottom `l` bits of each index ---
    if l > 0 {
        let low_mask = (1u32 << l) - 1;
        let total_low_bits = n as usize * l as usize;
        let low_bytes = (total_low_bits + 7) / 8;
        let low_start = buf.len();
        buf.resize(low_start + low_bytes, 0u8);
        let low_region = &mut buf[low_start..];
        let mut bit_pos: usize = 0;
        for &idx in indices {
            write_bits(low_region, bit_pos, l as usize, idx & low_mask);
            bit_pos += l as usize;
        }
    }

    // --- High bits: unary encoding ---
    // Element i's 1-bit lands at position high_i + i (its gap zeros are the
    // positions in between, already zero).
    let max_high = (indices[indices.len() - 1] >> l) as usize;
    let total_high_bits = n as usize + max_high;
    let high_bytes = (total_high_bits + 7) / 8;
    let high_start = buf.len();
    buf.resize(high_start + high_bytes, 0u8);
    let high_region = &mut buf[high_start..];
    for (i, &idx) in indices.iter().enumerate() {
        let pos = (idx >> l) as usize + i;
        high_region[pos / 8] |= 1 << (pos % 8);
    }

    buf
}

/// [`elias_fano_encode`] over an ITERATOR of sorted indices, given their
/// count up front — byte-identical output, without the caller first
/// materializing the list.
///
/// The slice form looks ahead exactly twice: at `n`, to pick the low-bit
/// width, and at the last index, to size the high stream. `n` is the
/// parameter here; the high stream is allocated to the bound the universe
/// gives it (`((universe - 1) >> l) + n` bits, at most about `3n`) and
/// truncated to the exact length once the last index has gone past. So
/// packing a `2^m`-bit array costs one popcount pass and one encode pass,
/// never the `4 · n` bytes of an index vector — 524 MB for one in-bucket
/// root at the m = 30 design point.
///
/// Panics if the iterator does not yield exactly `n` indices; out-of-order
/// or out-of-range input is the caller's error and produces a blob that
/// decodes to something else, exactly as the slice form does.
pub fn elias_fano_encode_iter(
    n: usize,
    indices: impl Iterator<Item = u32>,
    universe: u64,
) -> Vec<u8> {
    if n == 0 {
        return 0u32.to_be_bytes().to_vec();
    }
    let n32 = n as u32;
    let l = low_bit_width(universe, n as u64);

    let low_bytes = if l > 0 { (n * l as usize + 7) / 8 } else { 0 };
    let high_bound = (((universe - 1) >> l) as usize + n + 7) / 8;
    // Sized once, up front. Growing into it instead would leave a capacity
    // of up to twice the blob — and this blob is what the auditor RETAINS,
    // so the slack would be real memory held for the life of the bucket.
    let mut buf = Vec::with_capacity(5 + low_bytes + high_bound);
    buf.extend_from_slice(&n32.to_be_bytes());
    buf.push(l);

    let low_start = buf.len();
    buf.resize(low_start + low_bytes, 0u8);
    let high_start = buf.len();
    buf.resize(high_start + high_bound, 0u8);

    let low_mask = if l > 0 { (1u32 << l) - 1 } else { 0 };
    let mut count = 0usize;
    let mut last_high = 0usize;
    for idx in indices {
        assert!(count < n, "elias_fano_encode_iter: more than {n} indices");
        if l > 0 {
            write_bits(
                &mut buf[low_start..low_start + low_bytes],
                count * l as usize,
                l as usize,
                idx & low_mask,
            );
        }
        let high = (idx >> l) as usize;
        let pos = high + count;
        buf[high_start + pos / 8] |= 1 << (pos % 8);
        last_high = high;
        count += 1;
    }
    assert_eq!(count, n, "elias_fano_encode_iter: fewer than {n} indices");
    buf.truncate(high_start + (n + last_high + 7) / 8);
    buf
}

/// Header fields shared by every decoding entry point, validated the same
/// way `elias_fano_decode` always has (plus the `l ≤ 31` rejection).
struct EfHeader {
    n: usize,
    l: usize,
    low_start: usize,
    high_start: usize,
}

/// Parse and validate the EF header. `Ok(None)` = empty set.
fn ef_header(data: &[u8]) -> Option<Option<EfHeader>> {
    if data.len() < 4 {
        return None;
    }
    let n = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
    if n == 0 {
        return Some(None);
    }
    if data.len() < 5 {
        return None;
    }
    let l = data[4] as usize;
    if l > 31 {
        return None;
    }
    let low_start = 5usize;
    let low_bytes = (n * l + 7) / 8;
    if data.len() < low_start + low_bytes {
        return None;
    }
    Some(Some(EfHeader {
        n,
        l,
        low_start,
        high_start: low_start + low_bytes,
    }))
}

/// Decode Elias-Fano encoded data back to sorted indices.
pub fn elias_fano_decode(data: &[u8]) -> Option<Vec<u32>> {
    let hdr = match ef_header(data)? {
        None => return Some(Vec::new()),
        Some(h) => h,
    };
    let EfHeader { n, l, low_start, high_start } = hdr;
    let high_data = &data[high_start..];

    let mut indices = Vec::with_capacity(n);
    let mut elem = 0usize;
    let mut byte_off = 0usize;
    while elem < n {
        if byte_off >= high_data.len() {
            return None; // ran out of high bits
        }
        let mut w = load_word(high_data, byte_off);
        let word_bit_base = byte_off * 8;
        byte_off += 8;
        while w != 0 && elem < n {
            let tz = w.trailing_zeros() as usize;
            w &= w - 1;
            let high = (word_bit_base + tz - elem) as u32;
            let low = if l == 0 {
                0
            } else {
                read_bits(data, low_start * 8 + elem * l, l)
            };
            indices.push((high << l) | low);
            elem += 1;
        }
    }
    Some(indices)
}

// ---------------------------------------------------------------------------
// Streaming iterator
// ---------------------------------------------------------------------------

/// Streaming iterator over EF-encoded indices: yields each index in sorted
/// order without allocating a `Vec<u32>` up front. Use when the consumer
/// only needs one index at a time (e.g. OR-merging into a target buffer).
///
/// Returns `None` if `data` is malformed.
pub fn elias_fano_decode_iter(data: &[u8]) -> Option<EliasFanoIter<'_>> {
    let (n, l, low_start, high_start) = match ef_header(data)? {
        None => (0, 0, 4, 4),
        Some(h) => (h.n, h.l, h.low_start, h.high_start),
    };
    Some(EliasFanoIter {
        data,
        n,
        l,
        low_start,
        high_start,
        word: 0,
        word_bit_base: 0,
        next_byte_off: 0,
        elem: 0,
    })
}

pub struct EliasFanoIter<'a> {
    data: &'a [u8],
    n: usize,
    l: usize,
    low_start: usize,
    high_start: usize,
    /// Remaining unconsumed 1-bits of the current high-stream word.
    word: u64,
    /// Stream bit position of the current word's bit 0.
    word_bit_base: usize,
    /// Byte offset (within the high region) of the next word to load.
    next_byte_off: usize,
    elem: usize,
}

impl<'a> Iterator for EliasFanoIter<'a> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        if self.elem >= self.n {
            return None;
        }
        while self.word == 0 {
            if self.next_byte_off >= self.data.len() - self.high_start {
                return None; // ran out of high bits
            }
            self.word = load_word(&self.data[self.high_start..], self.next_byte_off);
            self.word_bit_base = self.next_byte_off * 8;
            self.next_byte_off += 8;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        let high = (self.word_bit_base + tz - self.elem) as u32;
        let low = if self.l == 0 {
            0
        } else {
            read_bits(self.data, self.low_start * 8 + self.elem * self.l, self.l)
        };
        self.elem += 1;
        Some((high << self.l) | low)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.n - self.elem;
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for EliasFanoIter<'a> {}

// ---------------------------------------------------------------------------
// Point query
// ---------------------------------------------------------------------------

/// Check if `target` is present in Elias-Fano encoded data without full
/// decoding.
///
/// Whole u64 words of the unary stream are skipped while every element in
/// them provably has `high < target_high` (their zero count bounds the high
/// value); only the words that can contain candidates are scanned bit-wise.
/// O(high_bits / 64) worst case, effectively O(1) for uniform sets.
pub fn elias_fano_contains(data: &[u8], target: u32) -> bool {
    let hdr = match ef_header(data) {
        None => return false,
        Some(None) => return false,
        Some(Some(h)) => h,
    };
    let EfHeader { n, l, low_start, high_start } = hdr;
    if data.len() <= high_start {
        return false;
    }
    let high_data = &data[high_start..];

    let target_high = (target >> l) as usize;
    let target_low = if l > 0 { target & ((1u32 << l) - 1) } else { 0 };

    let mut elem = 0usize;
    let mut byte_off = 0usize;
    while elem < n && byte_off < high_data.len() {
        let w = load_word(high_data, byte_off);
        let word_bit_base = byte_off * 8;
        byte_off += 8;

        // Every element in this word has high ≤ (zeros through end of word);
        // if that bound is below target_high the whole word is skippable.
        let ones = w.count_ones() as usize;
        if word_bit_base + 64 - (elem + ones) < target_high {
            elem += ones;
            continue;
        }

        let mut w2 = w;
        while w2 != 0 && elem < n {
            let tz = w2.trailing_zeros() as usize;
            w2 &= w2 - 1;
            let high = word_bit_base + tz - elem;
            if high > target_high {
                return false; // sorted: passed the target's bucket
            }
            if high == target_high {
                if l == 0 {
                    return true;
                }
                if read_bits(data, low_start * 8 + elem * l, l) == target_low {
                    return true;
                }
            }
            elem += 1;
        }

        // Zeros accumulated through end of word exceed target_high ⇒ every
        // later element's high is larger still.
        if word_bit_base + 64 - elem > target_high {
            return false;
        }
    }

    false
}

// ---------------------------------------------------------------------------
// Range extraction
// ---------------------------------------------------------------------------

/// Extract, in ascending order, every encoded value in `[lo, hi)`.
///
/// This is the chunk-window primitive for the tiered filter store: a chunk
/// proof needs only the set bits inside one `lam`-bit window, so decoding
/// the whole blob would waste almost all of its work. The unary stream is
/// word-skipped up to the first candidate (same bound as
/// [`elias_fano_contains`]) and the walk stops at the first value ≥ `hi`.
///
/// Returns `None` on a malformed header (same validation as
/// [`elias_fano_decode`]). A high stream truncated before `hi` is reached
/// yields the values found up to the truncation point.
///
/// `hi` is exclusive and a `u64`: the last window of a `2^32`-bit filter
/// ends at `2^32`, which no `u32` holds (as a `u32` it wrapped to 0 and the
/// window read as empty). `lo` is a position and stays `u32`.
pub fn elias_fano_range_extract(data: &[u8], lo: u32, hi: u64) -> Option<Vec<u32>> {
    let hdr = match ef_header(data)? {
        None => return Some(Vec::new()),
        Some(h) => h,
    };
    let EfHeader { n, l, low_start, high_start } = hdr;
    let high_data = &data[high_start..];
    if lo as u64 >= hi {
        return Some(Vec::new());
    }

    let lo_high = (lo >> l) as usize;
    let mut out = Vec::new();
    let mut elem = 0usize;
    let mut byte_off = 0usize;
    while elem < n && byte_off < high_data.len() {
        let w = load_word(high_data, byte_off);
        let word_bit_base = byte_off * 8;
        byte_off += 8;

        let ones = w.count_ones() as usize;
        if word_bit_base + 64 - (elem + ones) < lo_high {
            // Every element in this word has value < lo.
            elem += ones;
            continue;
        }

        let mut w2 = w;
        while w2 != 0 && elem < n {
            let tz = w2.trailing_zeros() as usize;
            w2 &= w2 - 1;
            let high = (word_bit_base + tz - elem) as u32;
            let low = if l == 0 {
                0
            } else {
                read_bits(data, low_start * 8 + elem * l, l)
            };
            let val = (high << l) | low;
            elem += 1;
            if val as u64 >= hi {
                return Some(out); // sorted: nothing further can be < hi
            }
            if val >= lo {
                out.push(val);
            }
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Seeded (skip-indexed) queries
//
// `elias_fano_contains` / `elias_fano_range_extract` word-skip from the
// START of the unary stream — O(prefix) per query, which the tier bench
// measured at ~250µs for 2^22-leaf anchors and ~1.1ms at 2^24: far over
// the ≤0.1ms chunk-proof budget. The seeded variants take a sample array
// (every `every`-th VALUE of the encoded set, built at encode time) and
// seek in O(log samples + every/64): sample j (element index e = j·every,
// value v) pins the unary-stream bit p = (v >> l) + e; aligning down to
// the containing 64-bit word and popcounting the word's prefix bits
// reconstructs the element counter at the word start, from which the
// standard scan proceeds unchanged. The samples live NEXT TO the stored
// blob (e.g. the filter store's `.skp` files) — the frozen EF wire format
// itself is untouched.
// ---------------------------------------------------------------------------

/// Build the seek-sample array for `indices` (the exact list later passed
/// to [`elias_fano_encode`]): every `every`-th value. `every` must match
/// the value handed to the seeded queries.
pub fn ef_build_samples(indices: &[u32], every: usize) -> Vec<u32> {
    debug_assert!(every > 0);
    indices.iter().step_by(every).copied().collect()
}

/// Seek state: `(element index, aligned byte offset into the high stream)`
/// positioned at the word containing sample `j`'s unary bit, with the
/// element counter adjusted to the word start.
#[inline]
fn seeded_start(
    high_data: &[u8],
    l: usize,
    samples: &[u32],
    every: usize,
    j: usize,
) -> (usize, usize) {
    let e = j * every;
    let v = samples[j];
    let p = (v >> l) as usize + e; // stream bit of element e's unary 1
    let word_byte = (p / 64) * 8;
    let w = load_word(high_data, word_byte);
    let bit_in_word = p - word_byte * 8;
    // Ones strictly below `p` inside this word belong to elements < e.
    let c = if bit_in_word == 0 {
        0
    } else {
        (w & ((1u64 << bit_in_word) - 1)).count_ones() as usize
    };
    (e - c, word_byte)
}

/// [`elias_fano_contains`] with a seek index: identical answers, but the
/// scan starts near the target's bucket instead of at the stream start.
pub fn elias_fano_contains_seeded(
    data: &[u8],
    samples: &[u32],
    every: usize,
    target: u32,
) -> bool {
    let hdr = match ef_header(data) {
        None => return false,
        Some(None) => return false,
        Some(Some(h)) => h,
    };
    let EfHeader { n, l, low_start, high_start } = hdr;
    if data.len() <= high_start {
        return false;
    }
    let high_data = &data[high_start..];

    let target_high = (target >> l) as usize;
    let target_low = if l > 0 { target & ((1u32 << l) - 1) } else { 0 };

    // Largest sample ≤ target: re-scanned elements are all ≤ target, so
    // correctness is unaffected.
    let (mut elem, mut byte_off) = {
        let j = samples.partition_point(|&v| v <= target);
        if j == 0 {
            (0usize, 0usize)
        } else {
            seeded_start(high_data, l, samples, every, j - 1)
        }
    };

    while elem < n && byte_off < high_data.len() {
        let w = load_word(high_data, byte_off);
        let word_bit_base = byte_off * 8;
        byte_off += 8;

        let ones = w.count_ones() as usize;
        if word_bit_base + 64 - (elem + ones) < target_high {
            elem += ones;
            continue;
        }

        let mut w2 = w;
        while w2 != 0 && elem < n {
            let tz = w2.trailing_zeros() as usize;
            w2 &= w2 - 1;
            let high = word_bit_base + tz - elem;
            if high > target_high {
                return false;
            }
            if high == target_high {
                if l == 0 {
                    return true;
                }
                if read_bits(data, low_start * 8 + elem * l, l) == target_low {
                    return true;
                }
            }
            elem += 1;
        }

        if word_bit_base + 64 - elem > target_high {
            return false;
        }
    }

    false
}

/// [`elias_fano_range_extract`] with a seek index: identical output, but
/// the scan starts near `lo`'s bucket instead of at the stream start.
pub fn elias_fano_range_extract_seeded(
    data: &[u8],
    samples: &[u32],
    every: usize,
    lo: u32,
    hi: u64,
) -> Option<Vec<u32>> {
    let hdr = match ef_header(data)? {
        None => return Some(Vec::new()),
        Some(h) => h,
    };
    let EfHeader { n, l, low_start, high_start } = hdr;
    let high_data = &data[high_start..];
    if lo as u64 >= hi {
        return Some(Vec::new());
    }

    let lo_high = (lo >> l) as usize;

    // Largest sample STRICTLY below lo: every re-scanned element has value
    // < lo and is dropped by the `val >= lo` filter — no duplicates.
    let (mut elem, mut byte_off) = {
        let j = samples.partition_point(|&v| v < lo);
        if j == 0 {
            (0usize, 0usize)
        } else {
            seeded_start(high_data, l, samples, every, j - 1)
        }
    };

    let mut out = Vec::new();
    while elem < n && byte_off < high_data.len() {
        let w = load_word(high_data, byte_off);
        let word_bit_base = byte_off * 8;
        byte_off += 8;

        let ones = w.count_ones() as usize;
        if word_bit_base + 64 - (elem + ones) < lo_high {
            elem += ones;
            continue;
        }

        let mut w2 = w;
        while w2 != 0 && elem < n {
            let tz = w2.trailing_zeros() as usize;
            w2 &= w2 - 1;
            let high = (word_bit_base + tz - elem) as u32;
            let low = if l == 0 {
                0
            } else {
                read_bits(data, low_start * 8 + elem * l, l)
            };
            let val = (high << l) | low;
            elem += 1;
            if val as u64 >= hi {
                return Some(out);
            }
            if val >= lo {
                out.push(val);
            }
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Inverted encoding (complement)
// ---------------------------------------------------------------------------

/// Encode sorted set-bit `indices` using inverted Elias-Fano: EF-encodes the
/// *zero* positions (complement) instead of the set positions.
///
/// Wire layout: `universe: u32 BE` followed by normal EF-encoded zero positions.
///
/// That prefix is the one place a universe is written, and it is frozen at
/// four bytes — so a universe that does not fit one (`2^32`) is refused
/// here. It never arrives: `pick_compression_algo` offers this arm only for
/// a universe the prefix can hold, and a filter dense enough to want it has
/// a false-positive rate no deployment would run.
pub fn elias_fano_encode_inverted(indices: &[u32], universe: u64) -> Vec<u8> {
    assert!(
        universe <= u32::MAX as u64,
        "inverted Elias-Fano stores its universe in a frozen 4-byte prefix; \
         a 2^32 universe does not fit and `pick_compression_algo` must not \
         choose this arm for it",
    );
    let universe = universe as u32;
    // Complement via gap runs between consecutive set bits — O(universe)
    // bulk extends instead of a branch per position.
    let mut zeros = Vec::with_capacity((universe as usize).saturating_sub(indices.len()));
    let mut next = 0u32;
    for &idx in indices {
        if idx < next || idx >= universe {
            break; // out-of-order / out-of-range input: cursor sticks, rest are zeros
        }
        zeros.extend(next..idx);
        next = idx + 1;
    }
    zeros.extend(next..universe);

    let mut buf = Vec::new();
    buf.extend_from_slice(&universe.to_be_bytes());
    buf.extend_from_slice(&elias_fano_encode(&zeros, universe as u64));
    buf
}

/// Decode inverted Elias-Fano data back to sorted set-bit indices.
///
/// Reads the universe prefix, decodes zero positions, returns their complement.
pub fn elias_fano_decode_inverted(data: &[u8]) -> Option<Vec<u32>> {
    if data.len() < 4 {
        return None;
    }
    let universe = u32::from_be_bytes(data[0..4].try_into().ok()?);
    let zeros = elias_fano_decode(&data[4..])?;

    let mut set_bits = Vec::with_capacity((universe as usize).saturating_sub(zeros.len()));
    let mut next = 0u32;
    for &z in &zeros {
        if z < next || z >= universe {
            break;
        }
        set_bits.extend(next..z);
        next = z + 1;
    }
    set_bits.extend(next..universe);
    Some(set_bits)
}

/// Estimate the encoded size of Elias-Fano for `n` elements in `[0, universe)`.
pub(crate) fn ef_encoded_size(n: usize, universe: usize) -> usize {
    if n == 0 {
        return 4; // just the count
    }
    // The same clamp the encoders apply, so the estimate and the blob agree
    // at `n = 1` in a `2^32` universe.
    let l = low_bit_width(universe as u64, n as u64) as usize;
    let low_bytes = (n * l + 7) / 8;
    // high bits: n one-bits + max_high zero-bits.  max_high ≈ (universe-1) >> l
    let max_high = (universe - 1) >> l;
    let high_bytes = (n + max_high + 7) / 8;
    4 + 1 + low_bytes + high_bytes // count + l byte + low + high
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // The pre-word-batch codec, kept verbatim as the byte-identity reference.

    // Its universe parameter was widened to `u64` with the encoder's (a
    // `u32` universe was the ceiling it was written for); the arithmetic
    // is untouched except for the same `min(31)` the encoder applies, which
    // no `u32` universe can reach.
    fn reference_encode(indices: &[u32], universe: u64) -> Vec<u8> {
        let n = indices.len() as u32;
        if n == 0 {
            return 0u32.to_be_bytes().to_vec();
        }
        let l = if universe <= n as u64 {
            0u8
        } else {
            (universe / (n as u64)).ilog2().min(31) as u8
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(&n.to_be_bytes());
        buf.push(l);
        if l > 0 {
            let low_mask = (1u32 << l) - 1;
            let total_low_bits = n as usize * l as usize;
            let low_bytes = (total_low_bits + 7) / 8;
            let low_start = buf.len();
            buf.resize(low_start + low_bytes, 0u8);
            let mut bit_pos: usize = 0;
            for &idx in indices {
                let low_val = idx & low_mask;
                for b in 0..l as usize {
                    if (low_val >> b) & 1 == 1 {
                        let byte_idx = low_start + (bit_pos + b) / 8;
                        let bit_idx = (bit_pos + b) % 8;
                        buf[byte_idx] |= 1 << bit_idx;
                    }
                }
                bit_pos += l as usize;
            }
        }
        let max_high = if l < 32 {
            (indices[indices.len() - 1] >> l) as usize
        } else {
            0
        };
        let total_high_bits = n as usize + max_high;
        let high_bytes = (total_high_bits + 7) / 8;
        let high_start = buf.len();
        buf.resize(high_start + high_bytes, 0u8);
        let mut bit_pos: usize = 0;
        let mut prev_high: u32 = 0;
        for &idx in indices {
            let high = if l < 32 { idx >> l } else { 0 };
            let gap = (high - prev_high) as usize;
            bit_pos += gap;
            let byte_idx = high_start + bit_pos / 8;
            let bit_idx = bit_pos % 8;
            buf[byte_idx] |= 1 << bit_idx;
            bit_pos += 1;
            prev_high = high;
        }
        buf
    }

    fn reference_decode(data: &[u8]) -> Option<Vec<u32>> {
        if data.len() < 4 {
            return None;
        }
        let n = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
        if n == 0 {
            return Some(Vec::new());
        }
        if data.len() < 5 {
            return None;
        }
        let l = data[4] as usize;
        let total_low_bits = n * l;
        let low_bytes = (total_low_bits + 7) / 8;
        let low_start = 5;
        if data.len() < low_start + low_bytes {
            return None;
        }
        let mut lows = Vec::with_capacity(n);
        if l > 0 {
            let low_mask = (1u32 << l) - 1;
            let mut bit_pos: usize = 0;
            for _ in 0..n {
                let mut val = 0u32;
                for b in 0..l {
                    let abs_bit = bit_pos + b;
                    let byte_idx = low_start + abs_bit / 8;
                    let bit_idx = abs_bit % 8;
                    if (data[byte_idx] >> bit_idx) & 1 == 1 {
                        val |= 1 << b;
                    }
                }
                lows.push(val & low_mask);
                bit_pos += l;
            }
        } else {
            lows.resize(n, 0);
        }
        let high_start = low_start + low_bytes;
        let high_data = &data[high_start..];
        let mut indices = Vec::with_capacity(n);
        let mut bit_pos: usize = 0;
        let mut current_high: u32 = 0;
        let total_high_bits = high_data.len() * 8;
        for i in 0..n {
            loop {
                if bit_pos >= total_high_bits {
                    return None;
                }
                let byte_idx = bit_pos / 8;
                let bit_idx = bit_pos % 8;
                let bit = (high_data[byte_idx] >> bit_idx) & 1;
                bit_pos += 1;
                if bit == 1 {
                    break;
                }
                current_high += 1;
            }
            let idx = if l < 32 {
                (current_high << l as u32) | lows[i]
            } else {
                lows[i]
            };
            indices.push(idx);
        }
        Some(indices)
    }

    /// Deterministic pseudo-random sorted unique set of `n` values in
    /// `[0, universe)`.
    fn random_set(n: usize, universe: u64, seed: u64) -> Vec<u32> {
        let mut vals = std::collections::BTreeSet::new();
        let mut i = 0u64;
        while vals.len() < n {
            let block = blake3::hash(&[seed.to_be_bytes().as_ref(), &i.to_be_bytes()].concat());
            for chunk in block.as_bytes().chunks_exact(4) {
                if vals.len() >= n {
                    break;
                }
                // A u32 draw reduced mod the universe; a 2^32 universe
                // takes the u32 whole.
                let v = u32::from_be_bytes(chunk.try_into().unwrap()) as u64 % universe;
                vals.insert(v as u32);
            }
            i += 1;
        }
        vals.into_iter().collect()
    }

    /// The test corpus: (indices, universe) covering l = 0, small l, large l,
    /// boundary values, runs, both sparse and dense regimes — and the
    /// `2^32` universe, where positions fill the whole `u32`.
    fn corpus() -> Vec<(Vec<u32>, u32)> {
        let mut cases: Vec<(Vec<u32>, u32)> = vec![
            (vec![], 1024),
            (vec![0], 1024),
            (vec![1023], 1024),
            (vec![0, 1023], 1024),
            (vec![42], 1 << 20),
            ((0..1000).collect(), 1000),          // n == universe → l = 0
            ((0..500).collect(), 1000),           // dense half, consecutive
            ((0..100).map(|i| i * 10).collect(), 1000),
            (vec![0], u32::MAX),                  // l = 31
            (vec![u32::MAX - 1], u32::MAX),       // l = 31, max value
            (vec![7], 8),
        ];
        for (n, universe, seed) in [
            (100usize, 1u32 << 14, 1u64),
            (1000, 1 << 20, 2),
            (5000, 1 << 20, 3),
            (10000, 1 << 14, 4), // ~60% dense
            (16384, 1 << 14, 5), // fully saturated
            (3, 1 << 27, 6),     // paper universe, tiny set
            (4096, 1 << 27, 7),
        ] {
            cases.push((random_set(n, universe as u64, seed), universe));
        }
        cases
    }

    /// The `2^32` universe as a separate corpus: it does not fit the `u32`
    /// the main corpus is typed in, and these are exactly the cases the
    /// `u64` universe adds — `n = 1` (where the low width would be 32
    /// without the clamp), the last position, both ends, and a spread set.
    fn corpus_2p32() -> Vec<Vec<u32>> {
        vec![
            vec![0],
            vec![u32::MAX],
            vec![0, u32::MAX],
            vec![1 << 31],
            random_set(4096, 1u64 << 32, 8),
            random_set(3, 1u64 << 32, 9),
        ]
    }

    /// Everything in the corpus, universes as the encoders take them.
    fn corpus_u64() -> Vec<(Vec<u32>, u64)> {
        let mut all: Vec<(Vec<u32>, u64)> =
            corpus().into_iter().map(|(v, u)| (v, u as u64)).collect();
        all.extend(corpus_2p32().into_iter().map(|v| (v, 1u64 << 32)));
        all
    }

    /// Seeded queries answer identically to the unseeded ones across the
    /// corpus, for every sample interval — hits, misses, and windows,
    /// including window bounds far past the set.
    #[test]
    fn seeded_queries_match_unseeded() {
        for (indices, universe) in corpus() {
            let blob = elias_fano_encode(&indices, universe as u64);
            for &every in &[1usize, 3, 64, 4096] {
                let samples = ef_build_samples(&indices, every);
                // Point queries: every member + probes around members.
                for (i, &v) in indices.iter().enumerate().step_by(1 + indices.len() / 200) {
                    assert!(elias_fano_contains_seeded(&blob, &samples, every, v));
                    for probe in [v.wrapping_sub(1), v + 1, v.wrapping_add(17)] {
                        assert_eq!(
                            elias_fano_contains_seeded(&blob, &samples, every, probe),
                            elias_fano_contains(&blob, probe),
                            "n={} every={every} probe={probe} (near member {i})",
                            indices.len(),
                        );
                    }
                }
                // Windows: aligned and unaligned, small and large.
                let mut probes: Vec<(u32, u32)> = vec![(0, universe.min(1 << 12))];
                for (i, &v) in indices.iter().enumerate().step_by(1 + indices.len() / 50) {
                    let lo = v.saturating_sub((i as u32 % 300) + 1);
                    probes.push((lo, lo.saturating_add(256).min(universe)));
                    probes.push((v, (v + 1).min(universe)));
                }
                probes.push((universe - 1, universe));
                for (lo, hi) in probes {
                    let hi = hi as u64;
                    assert_eq!(
                        elias_fano_range_extract_seeded(&blob, &samples, every, lo, hi),
                        elias_fano_range_extract(&blob, lo, hi),
                        "n={} every={every} window=[{lo},{hi})",
                        indices.len(),
                    );
                }
            }
        }
    }

    /// Over the `u32` corpus this is the proof that widening the universe
    /// moved no byte: the reference is the pre-word-batch codec, and its
    /// arithmetic for a universe below `2^32` is untouched. Over the `2^32`
    /// corpus it pins the new blobs to the same formula.
    #[test]
    fn encode_byte_identical_to_reference() {
        for (indices, universe) in corpus_u64() {
            let new = elias_fano_encode(&indices, universe);
            let old = reference_encode(&indices, universe);
            assert_eq!(new, old, "n={} universe={}", indices.len(), universe);
        }
    }

    /// The streaming encoder must be byte-identical to the slice one, or a
    /// list packed from a bit array and one packed from an index vector
    /// would be different blobs for the same set — and a state file's CRC
    /// covers the bytes of every packed list it holds.
    ///
    /// The corpus spans `l = 0..=31`, `n = 0`, `n == universe` (saturated),
    /// and `universe - 1` as the largest index, which are exactly the cases
    /// where the high stream's length is decided by something other than
    /// `n`.
    #[test]
    fn encode_iter_is_byte_identical_to_encode() {
        for (indices, universe) in corpus_u64() {
            let streamed =
                elias_fano_encode_iter(indices.len(), indices.iter().copied(), universe);
            assert_eq!(
                streamed,
                elias_fano_encode(&indices, universe),
                "n={} universe={universe}",
                indices.len(),
            );
            if !indices.is_empty() {
                assert_eq!(elias_fano_decode(&streamed).unwrap(), indices);
            }
        }
    }

    #[test]
    fn decode_matches_reference_and_roundtrips() {
        for (indices, universe) in corpus_u64() {
            let blob = elias_fano_encode(&indices, universe);
            assert_eq!(elias_fano_decode(&blob), reference_decode(&blob));
            assert_eq!(elias_fano_decode(&blob).unwrap(), indices);
        }
    }

    /// The `2^32` universe end to end: the clamp keeps `l` at 31 for a
    /// single element, the last position round-trips, point and window
    /// queries agree with the decoded set, and the size estimate never
    /// under-states the blob.
    #[test]
    fn the_2p32_universe_encodes_with_u32_positions() {
        let universe = 1u64 << 32;
        let one = elias_fano_encode(&[0], universe);
        assert_eq!(one[4], 31, "n = 1 in a 2^32 universe clamps the low width to 31");
        assert_eq!(elias_fano_decode(&one).unwrap(), vec![0]);
        let last = elias_fano_encode(&[u32::MAX], universe);
        assert_eq!(last[4], 31);
        assert_eq!(elias_fano_decode(&last).unwrap(), vec![u32::MAX]);
        assert!(elias_fano_contains(&last, u32::MAX));
        assert!(!elias_fano_contains(&last, u32::MAX - 1));

        for indices in corpus_2p32() {
            let blob = elias_fano_encode(&indices, universe);
            assert!(
                ef_encoded_size(indices.len(), universe as usize) >= blob.len(),
                "estimate under-states the blob for n={}",
                indices.len(),
            );
            for &v in &indices {
                assert!(elias_fano_contains(&blob, v));
            }
            let lo = indices[indices.len() / 2].saturating_sub(1 << 20);
            let hi = indices[indices.len() / 2] as u64 + (1 << 20);
            let expected: Vec<u32> =
                indices.iter().copied().filter(|&v| v >= lo && (v as u64) < hi).collect();
            assert_eq!(elias_fano_range_extract(&blob, lo, hi).unwrap(), expected);
            // The LAST window of a 2^32-bit filter ends at 2^32 exactly —
            // the bound a u32 `hi` could not express. Both extractors, with
            // a sample index too.
            let last_lo = u32::MAX - ((1u32 << 20) - 1);
            let expected_last: Vec<u32> =
                indices.iter().copied().filter(|&v| v >= last_lo).collect();
            assert_eq!(
                elias_fano_range_extract(&blob, last_lo, 1u64 << 32).unwrap(),
                expected_last,
            );
            let samples = ef_build_samples(&indices, 64);
            assert_eq!(
                elias_fano_range_extract_seeded(&blob, &samples, 64, last_lo, 1u64 << 32)
                    .unwrap(),
                expected_last,
            );
            let from_iter: Vec<u32> = elias_fano_decode_iter(&blob).unwrap().collect();
            assert_eq!(from_iter, indices);
        }
    }

    /// The frozen 4-byte prefix is the one place a universe is written, and
    /// the encoder refuses one it cannot hold rather than truncating it.
    #[test]
    #[should_panic(expected = "frozen 4-byte prefix")]
    fn inverted_refuses_a_universe_its_prefix_cannot_hold() {
        let _ = elias_fano_encode_inverted(&[0, 1, 2], 1u64 << 32);
    }

    #[test]
    fn decode_rejects_truncated_and_garbage() {
        let blob = elias_fano_encode(&random_set(500, 1 << 20, 9), 1 << 20);
        for cut in [0, 1, 3, 4, blob.len() / 2, blob.len() - 1] {
            let truncated = &blob[..cut];
            assert_eq!(elias_fano_decode(truncated), reference_decode(truncated), "cut={cut}");
        }
        // l > 31 is rejected rather than overflowing a shift.
        let mut bad = blob.clone();
        bad[4] = 40;
        assert_eq!(elias_fano_decode(&bad), None);
        assert!(!elias_fano_contains(&bad, 0));
        assert!(elias_fano_decode_iter(&bad).is_none());
        assert_eq!(elias_fano_range_extract(&bad, 0, 100), None);
    }

    #[test]
    fn iter_matches_decode() {
        for (indices, universe) in corpus_u64() {
            let blob = elias_fano_encode(&indices, universe);
            let from_iter: Vec<u32> = elias_fano_decode_iter(&blob).unwrap().collect();
            assert_eq!(from_iter, indices);
            let it = elias_fano_decode_iter(&blob).unwrap();
            assert_eq!(it.len(), indices.len());
        }
    }

    #[test]
    fn contains_exhaustive_small_universe() {
        for (n, seed) in [(0usize, 10u64), (1, 11), (37, 12), (300, 13), (1024, 14)] {
            let universe = 1u32 << 10;
            let indices = random_set(n, universe as u64, seed);
            let blob = elias_fano_encode(&indices, universe as u64);
            let set: std::collections::BTreeSet<u32> = indices.iter().copied().collect();
            for target in 0..universe {
                assert_eq!(
                    elias_fano_contains(&blob, target),
                    set.contains(&target),
                    "n={n} target={target}"
                );
            }
        }
    }

    #[test]
    fn contains_large_universe() {
        let universe = 1u64 << 27;
        let indices = random_set(4096, universe, 15);
        let blob = elias_fano_encode(&indices, universe);
        for &idx in &indices {
            assert!(elias_fano_contains(&blob, idx));
        }
        for probe in random_set(4096, universe, 16) {
            let expected = indices.binary_search(&probe).is_ok();
            assert_eq!(elias_fano_contains(&blob, probe), expected);
        }
    }

    #[test]
    fn range_extract_matches_decode_filter() {
        for (indices, universe) in corpus() {
            let blob = elias_fano_encode(&indices, universe as u64);
            let lam = 256u32;
            let mut windows: Vec<(u32, u32)> = vec![
                (0, universe),
                (0, 0),
                (universe, universe),
                (universe / 2, universe / 2 + 1),
            ];
            // Chunk-aligned windows across the universe, plus unaligned ones.
            for c in 0..8u32 {
                let lo = (universe / 8) * c;
                windows.push((lo, (lo + lam).min(universe)));
                windows.push((lo + 3, (lo + 2 * lam + 5).min(universe)));
            }
            for &idx in indices.iter().take(4) {
                windows.push((idx, idx + 1));
                windows.push((idx.saturating_sub(1), idx));
            }
            for (lo, hi) in windows {
                let expected: Vec<u32> = indices
                    .iter()
                    .copied()
                    .filter(|&v| v >= lo && v < hi)
                    .collect();
                assert_eq!(
                    elias_fano_range_extract(&blob, lo, hi as u64).unwrap(),
                    expected,
                    "n={} universe={universe} window=[{lo},{hi})",
                    indices.len(),
                );
            }
        }
    }

    #[test]
    fn inverted_roundtrip_matches_reference_complement() {
        for (indices, universe) in corpus() {
            if universe > 1 << 20 {
                continue; // complement materializes the universe; keep tests fast
            }
            let blob = elias_fano_encode_inverted(&indices, universe as u64);
            // Reference complement: a per-position scan.
            let mut zeros = Vec::new();
            let mut si = 0usize;
            for pos in 0..universe {
                if si < indices.len() && indices[si] == pos {
                    si += 1;
                } else {
                    zeros.push(pos);
                }
            }
            let mut expected = universe.to_be_bytes().to_vec();
            expected.extend_from_slice(&reference_encode(&zeros, universe as u64));
            assert_eq!(blob, expected, "universe={universe}");
            assert_eq!(elias_fano_decode_inverted(&blob).unwrap(), indices);
        }
    }
}
