//! The request/response envelope of the query API.
//!
//! Conventions follow the hand-rolled proof codecs in [`crate::proofs`]:
//! fixed-width big-endian integers, `u16`/`u32` length-prefixed byte
//! strings, no self-describing framing inside a message. Each message is
//! wrapped in a small envelope (`magic | version | kind`) so a mis-routed
//! or stale body is rejected before it is parsed as something else.
//!
//! What rides on the wire is the answer's convenience fields (`id`,
//! `value`, `since`) plus the proof bytes, and nothing else — no roots, no
//! tree summaries, no leaf counts. The client verifies every response
//! against its OWN audited state
//! ([`KTClient::verify_bucketed_lookup_bytes`](crate::key_transparency::KTClient::verify_bucketed_lookup_bytes)
//! and [`verify_bucketed_monitor_bytes`](crate::key_transparency::KTClient::verify_bucketed_monitor_bytes)),
//! so anything the server says about the forest is at most a hint.
//! `head_epoch` is exactly that: a hint the client uses to notice it is
//! behind, never an input to verification.
//!
//! Responses echo the request's identity (and the monitor bound) so a body
//! is self-describing on the wire. Echoes are NOT evidence: a client must
//! compare them against what it asked and hand the verifier its OWN
//! identity and bound, never the response's.
//!
//! Identities and labels are raw bytes (16 hashed bytes at the design
//! point, not text), so every message carries them length-prefixed.
//!
//! The inner proof encodings are embedded verbatim via their own
//! `serialize`/`deserialize`.

use crate::key_transparency::TreeSummary;
use crate::proofs::ProofError;
use crate::bucketed::{BucketedAbsenceProof, BucketedLookupProof};

/// Envelope magic: "FMN wire".
pub const WIRE_MAGIC: &[u8; 4] = b"FMNW";
/// Envelope version; only this version is decoded.
// The head and snapshot name the filter parameters (`m`, `k`, `lam`), the
// bucket grid the node shapes follow from, and the running filter's root;
// summaries carry an optional bloom root. A lookup carries one VRF proof
// and one membership; a monitor's bound is `since`, a 0-based leaf
// position.
pub const WIRE_VERSION: u16 = 7;
/// Envelope prefix length: magic + version + kind.
pub const ENVELOPE_LEN: usize = 4 + 2 + 1;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WireError {
    #[error("message truncated: {0}")]
    Truncated(&'static str),
    #[error("not an FMN wire message")]
    BadMagic,
    #[error("unsupported wire version {0}")]
    Version(u16),
    #[error("wrong message kind: got {got}, expected {want}")]
    Kind { got: u8, want: u8 },
    #[error("trailing bytes after message")]
    Trailing,
    #[error("bad proof encoding: {0}")]
    Proof(String),
    #[error("field too large to encode: {0}")]
    TooLarge(&'static str),
    #[error("malformed field: {0}")]
    Malformed(&'static str),
}

impl From<ProofError> for WireError {
    fn from(e: ProofError) -> Self {
        WireError::Proof(format!("{e:?}"))
    }
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

/// `GET /v1/head` — the server's current committed state.
///
/// Purely informational: a client that trusts these fields learns
/// nothing it can verify. Its role is liveness/lag reporting and telling
/// the client which epoch bundles it still has to audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    pub epoch: u64,
    pub root: [u8; 32],
    /// FMN leaves — what the forest shape is made of.
    pub n_leaves: u64,
    /// Entries across those leaves.
    pub n_entries: u64,
    pub n_trees: u32,
    /// Filter parameters, so a client can see at a glance whether it is
    /// talking to a server it can verify at all. Informational like the
    /// rest of the head: the client's own audited values are what any
    /// proof is checked against.
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Leaves per bucket.
    pub bucket_leaves: u64,
    /// Merkle root of the OPEN bucket's running filter — committed in the
    /// head digest.
    pub running_root: [u8; 32],
}

/// `POST /v1/update` — one registration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateRequest {
    pub label: Vec<u8>,
    pub value: Vec<u8>,
}

/// 202 response to [`UpdateRequest`]: queued, not yet committed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateAck {
    /// Head epoch at the time of queueing; the update lands in a later one.
    pub head_epoch: u64,
    /// Updates waiting for the next epoch tick, including this one.
    pub queued: u64,
}

/// `GET /v1/lookup/{id}` — the identity's current value plus its
/// bucketed latest-entry proof (see [`crate::bucketed`]).
///
/// `id` echoes what was asked about; the proof binds the answer to it
/// through the VRF public key served in the snapshot. Verified with
/// [`KTClient::verify_bucketed_lookup_bytes`](crate::key_transparency::KTClient::verify_bucketed_lookup_bytes),
/// which returns the newest entry's value and leaf position (its epoch is
/// that position plus one) — so no separate epoch field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupResponse {
    pub id: Vec<u8>,
    pub value: Vec<u8>,
    pub head_epoch: u64,
    pub proof: BucketedLookupProof,
}

/// `GET /v1/monitor/{id}?since=s` — no entry for the identity at any leaf
/// position `>= since` (a 0-based position, inclusive).
///
/// Verified with
/// [`KTClient::verify_bucketed_monitor_bytes`](crate::key_transparency::KTClient::verify_bucketed_monitor_bytes);
/// the bound is echoed so the caller can check the question that was
/// answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorResponse {
    pub id: Vec<u8>,
    pub since: u64,
    pub head_epoch: u64,
    pub proof: BucketedAbsenceProof,
}

/// Response to an admin commit tick: what the epoch did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitAck {
    pub epoch: u64,
    /// Entries written after per-label dedupe.
    pub n_ops: u64,
    pub n_leaves: u64,
    pub n_entries: u64,
    pub root: [u8; 32],
    pub commit_micros: u64,
}

/// `GET /v1/audit?from=&to=` — the epoch bundles a client needs to advance
/// its audited state.
///
/// Each blob is the stored bundle container verbatim
/// ([`crate::store::epoch_log::serialize_bundle`]); the client decodes it
/// with `deserialize_bundle` and feeds it to `KTClient::update_from_epoch`,
/// which is what actually establishes trust in the roots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundlesResponse {
    pub head_epoch: u64,
    /// `(epoch, serialized bundle)` in ascending epoch order.
    pub bundles: Vec<(u64, Vec<u8>)>,
}

/// `GET /v1/snapshot` — the server's current forest state as tree
/// summaries, for a client that adopts a head instead of auditing to it.
///
/// This is the TRUST-ON-FIRST-USE entry point, and it is deliberately
/// weaker than [`BundlesResponse`]: a client that walks the bundle chain
/// derives these summaries for itself and never has to believe the
/// server, whereas a client that adopts this response believes the
/// server's claim about where the chain ended up. What it still gets is
/// everything downstream — every lookup and monitor proof is checked against these summaries and the root they hash to, so a server
/// that answers inconsistently with its own claimed head is still caught.
/// What it gives up is detecting a head that no legitimate epoch chain
/// could have produced.
///
/// Root blooms are NOT included. They are needed only to verify future
/// merges; every query path verifies against summaries alone
/// ([`crate::client::ClientState::to_kt_client`]), and at the design point
/// a single root filter's index list runs to hundreds of MB — which is
/// exactly the cost this endpoint exists to avoid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotResponse {
    pub epoch: u64,
    pub root: [u8; 32],
    /// Current forest roots in forest order.
    pub summaries: Vec<TreeSummary>,
    /// The VRF public key every committed label verifies under.
    pub vrf_pk: [u8; 32],
    /// Leaves per bucket. A client compares this against its OWN
    /// audited value and refuses a mismatch — it is not a parameter the
    /// server gets to choose for the client.
    pub bucket_leaves: u64,
    /// Filter parameters, for the same comparison.
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Merkle root of the OPEN bucket's running filter — committed in the
    /// head digest.
    pub running_root: [u8; 32],
}

// ---------------------------------------------------------------------------
// Hex labels (URL paths)
// ---------------------------------------------------------------------------

/// Lowercase hex — how a raw byte label rides in a URL path.
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0xf) as usize] as char);
    }
    s
}

/// Inverse of [`to_hex`]; `None` on odd length or a non-hex digit.
pub fn from_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in b.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Codec
// ---------------------------------------------------------------------------

/// Reader over a message body: big-endian, bounds-checked.
///
/// Carries `bucket_leaves` because the embedded proof decoders need it: a
/// membership path's level shapes follow from their heights, so the parse
/// depends on the bucket grid. It is the READER's own audited value, never
/// anything the message names — otherwise a server could choose how its
/// own proof is parsed.
pub struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
    bucket_leaves: u64,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8], bucket_leaves: u64) -> Self {
        Cursor { data, off: 0, bucket_leaves }
    }

    pub fn offset(&self) -> usize {
        self.off
    }

    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], WireError> {
        if self.data.len() - self.off < n {
            return Err(WireError::Truncated(what));
        }
        let s = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }

    fn u8(&mut self, what: &'static str) -> Result<u8, WireError> {
        Ok(self.take(1, what)?[0])
    }

    fn u16(&mut self, what: &'static str) -> Result<u16, WireError> {
        Ok(u16::from_be_bytes(self.take(2, what)?.try_into().unwrap()))
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, WireError> {
        Ok(u32::from_be_bytes(self.take(4, what)?.try_into().unwrap()))
    }

    fn u64(&mut self, what: &'static str) -> Result<u64, WireError> {
        Ok(u64::from_be_bytes(self.take(8, what)?.try_into().unwrap()))
    }

    fn hash(&mut self, what: &'static str) -> Result<[u8; 32], WireError> {
        Ok(self.take(32, what)?.try_into().unwrap())
    }

    fn blob16(&mut self, what: &'static str) -> Result<Vec<u8>, WireError> {
        let n = self.u16(what)? as usize;
        Ok(self.take(n, what)?.to_vec())
    }

    fn blob32(&mut self, what: &'static str) -> Result<Vec<u8>, WireError> {
        let n = self.u32(what)? as usize;
        Ok(self.take(n, what)?.to_vec())
    }

    /// Hand the tail to one of the frozen proof decoders and resync.
    fn proof<T, F>(&mut self, f: F) -> Result<T, WireError>
    where
        F: FnOnce(&[u8], usize, u64) -> Result<(T, usize), ProofError>,
    {
        let (v, next) = f(self.data, self.off, self.bucket_leaves)?;
        self.off = next;
        Ok(v)
    }

    /// [`proof`](Self::proof) for a decoder whose parse does not depend on
    /// the bucket grid — one that embeds no membership path.
    fn proof_plain<T, F>(&mut self, f: F) -> Result<T, WireError>
    where
        F: FnOnce(&[u8], usize) -> Result<(T, usize), ProofError>,
    {
        let (v, next) = f(self.data, self.off)?;
        self.off = next;
        Ok(v)
    }
}

fn put_blob16(buf: &mut Vec<u8>, bytes: &[u8], what: &'static str) -> Result<(), WireError> {
    let n = u16::try_from(bytes.len()).map_err(|_| WireError::TooLarge(what))?;
    buf.extend_from_slice(&n.to_be_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn put_blob32(buf: &mut Vec<u8>, bytes: &[u8], what: &'static str) -> Result<(), WireError> {
    let n = u32::try_from(bytes.len()).map_err(|_| WireError::TooLarge(what))?;
    buf.extend_from_slice(&n.to_be_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

/// One message type: a kind tag plus a body codec.
pub trait Wire: Sized {
    const KIND: u8;
    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError>;
    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError>;
}

/// Serialize `msg` with its envelope.
pub fn encode<T: Wire>(msg: &T) -> Result<Vec<u8>, WireError> {
    let mut buf = Vec::with_capacity(ENVELOPE_LEN + 64);
    buf.extend_from_slice(WIRE_MAGIC);
    buf.extend_from_slice(&WIRE_VERSION.to_be_bytes());
    buf.push(T::KIND);
    msg.put(&mut buf)?;
    Ok(buf)
}

/// Parse a `T` from a complete message, rejecting a wrong kind, an
/// unknown version, and trailing bytes.
pub fn decode<T: Wire>(bytes: &[u8], bucket_leaves: u64) -> Result<T, WireError> {
    if bytes.len() < ENVELOPE_LEN {
        return Err(WireError::Truncated("envelope"));
    }
    if &bytes[0..4] != WIRE_MAGIC {
        return Err(WireError::BadMagic);
    }
    let version = u16::from_be_bytes(bytes[4..6].try_into().unwrap());
    if version != WIRE_VERSION {
        return Err(WireError::Version(version));
    }
    let kind = bytes[6];
    if kind != T::KIND {
        return Err(WireError::Kind { got: kind, want: T::KIND });
    }
    let mut c = Cursor::new(&bytes[ENVELOPE_LEN..], bucket_leaves);
    let msg = T::get(&mut c)?;
    if c.offset() != bytes.len() - ENVELOPE_LEN {
        return Err(WireError::Trailing);
    }
    Ok(msg)
}

impl Wire for Head {
    const KIND: u8 = 1;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.epoch.to_be_bytes());
        buf.extend_from_slice(&self.root);
        buf.extend_from_slice(&self.n_leaves.to_be_bytes());
        buf.extend_from_slice(&self.n_entries.to_be_bytes());
        buf.extend_from_slice(&self.n_trees.to_be_bytes());
        buf.extend_from_slice(&self.m.to_be_bytes());
        buf.extend_from_slice(&self.k.to_be_bytes());
        buf.extend_from_slice(&self.lam.to_be_bytes());
        buf.extend_from_slice(&self.bucket_leaves.to_be_bytes());
        buf.extend_from_slice(&self.running_root);
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(Head {
            epoch: c.u64("head.epoch")?,
            root: c.hash("head.root")?,
            n_leaves: c.u64("head.n_leaves")?,
            n_entries: c.u64("head.n_entries")?,
            n_trees: c.u32("head.n_trees")?,
            m: c.u32("head.m")?,
            k: c.u32("head.k")?,
            lam: c.u32("head.lam")?,
            bucket_leaves: c.u64("head.bucket_leaves")?,
            running_root: c.hash("head.running_root")?,
        })
    }
}

impl Wire for UpdateRequest {
    const KIND: u8 = 2;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        put_blob16(buf, &self.label, "update.label")?;
        put_blob16(buf, &self.value, "update.value")
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(UpdateRequest {
            label: c.blob16("update.label")?,
            value: c.blob16("update.value")?,
        })
    }
}

impl Wire for UpdateAck {
    const KIND: u8 = 3;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.head_epoch.to_be_bytes());
        buf.extend_from_slice(&self.queued.to_be_bytes());
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(UpdateAck {
            head_epoch: c.u64("ack.head_epoch")?,
            queued: c.u64("ack.queued")?,
        })
    }
}

impl Wire for LookupResponse {
    const KIND: u8 = 4;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.head_epoch.to_be_bytes());
        put_blob16(buf, &self.id, "lookup.id")?;
        put_blob16(buf, &self.value, "lookup.value")?;
        buf.extend_from_slice(&self.proof.serialize());
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(LookupResponse {
            head_epoch: c.u64("lookup.head_epoch")?,
            id: c.blob16("lookup.id")?,
            value: c.blob16("lookup.value")?,
            proof: c.proof(BucketedLookupProof::deserialize)?,
        })
    }
}

impl Wire for MonitorResponse {
    const KIND: u8 = 5;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.head_epoch.to_be_bytes());
        buf.extend_from_slice(&self.since.to_be_bytes());
        put_blob16(buf, &self.id, "monitor.id")?;
        buf.extend_from_slice(&self.proof.serialize());
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(MonitorResponse {
            head_epoch: c.u64("monitor.head_epoch")?,
            since: c.u64("monitor.since")?,
            id: c.blob16("monitor.id")?,
            proof: c.proof_plain(BucketedAbsenceProof::deserialize)?,
        })
    }
}

impl Wire for CommitAck {
    const KIND: u8 = 7;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.epoch.to_be_bytes());
        buf.extend_from_slice(&self.n_ops.to_be_bytes());
        buf.extend_from_slice(&self.n_leaves.to_be_bytes());
        buf.extend_from_slice(&self.n_entries.to_be_bytes());
        buf.extend_from_slice(&self.root);
        buf.extend_from_slice(&self.commit_micros.to_be_bytes());
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        Ok(CommitAck {
            epoch: c.u64("commit.epoch")?,
            n_ops: c.u64("commit.n_ops")?,
            n_leaves: c.u64("commit.n_leaves")?,
            n_entries: c.u64("commit.n_entries")?,
            root: c.hash("commit.root")?,
            commit_micros: c.u64("commit.commit_micros")?,
        })
    }
}

impl Wire for BundlesResponse {
    const KIND: u8 = 6;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.head_epoch.to_be_bytes());
        let n = u32::try_from(self.bundles.len()).map_err(|_| WireError::TooLarge("bundles"))?;
        buf.extend_from_slice(&n.to_be_bytes());
        for (epoch, blob) in &self.bundles {
            buf.extend_from_slice(&epoch.to_be_bytes());
            put_blob32(buf, blob, "bundles.blob")?;
        }
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        let head_epoch = c.u64("bundles.head_epoch")?;
        let n = c.u32("bundles.count")? as usize;
        let mut bundles = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            let epoch = c.u64("bundles.epoch")?;
            bundles.push((epoch, c.blob32("bundles.blob")?));
        }
        Ok(BundlesResponse { head_epoch, bundles })
    }
}

impl Wire for SnapshotResponse {
    const KIND: u8 = 8;

    fn put(&self, buf: &mut Vec<u8>) -> Result<(), WireError> {
        buf.extend_from_slice(&self.epoch.to_be_bytes());
        buf.extend_from_slice(&self.root);
        let n = u32::try_from(self.summaries.len())
            .map_err(|_| WireError::TooLarge("snapshot.summaries"))?;
        buf.extend_from_slice(&n.to_be_bytes());
        for ts in &self.summaries {
            buf.extend_from_slice(&ts.tree_hash);
            match ts.bloom_root {
                Some(root) => {
                    buf.push(1);
                    buf.extend_from_slice(&root);
                }
                None => buf.push(0),
            }
            buf.extend_from_slice(&ts.size.to_be_bytes());
            buf.extend_from_slice(&ts.n_entries.to_be_bytes());
            match ts.trie_root {
                Some(root) => {
                    buf.push(1);
                    buf.extend_from_slice(&root);
                }
                None => buf.push(0),
            }
        }
        buf.extend_from_slice(&self.vrf_pk);
        buf.extend_from_slice(&self.bucket_leaves.to_be_bytes());
        buf.extend_from_slice(&self.m.to_be_bytes());
        buf.extend_from_slice(&self.k.to_be_bytes());
        buf.extend_from_slice(&self.lam.to_be_bytes());
        buf.extend_from_slice(&self.running_root);
        Ok(())
    }

    fn get(c: &mut Cursor<'_>) -> Result<Self, WireError> {
        let epoch = c.u64("snapshot.epoch")?;
        let root = c.hash("snapshot.root")?;
        let n = c.u32("snapshot.count")? as usize;
        // A forest has one root per set bit of the leaf count, so this is
        // ~64 even at absurd scale; the cap only bounds a hostile length.
        let mut summaries = Vec::with_capacity(n.min(128));
        for _ in 0..n {
            let tree_hash = c.hash("snapshot.tree_hash")?;
            let bloom_root = match c.u8("snapshot.has_bloom_root")? {
                0 => None,
                1 => Some(c.hash("snapshot.bloom_root")?),
                _ => return Err(WireError::Malformed("snapshot.has_bloom_root")),
            };
            let size = c.u32("snapshot.tree_size")?;
            let n_entries = c.u64("snapshot.tree_entries")?;
            let trie_root = match c.u8("snapshot.has_trie_root")? {
                0 => None,
                1 => Some(c.hash("snapshot.trie_root")?),
                _ => return Err(WireError::Malformed("snapshot.has_trie_root")),
            };
            summaries.push(TreeSummary { tree_hash, bloom_root, size, n_entries, trie_root });
        }
        let vrf_pk = c.hash("snapshot.vrf_pk")?;
        let bucket_leaves = c.u64("snapshot.bucket_leaves")?;
        let m = c.u32("snapshot.m")?;
        let k = c.u32("snapshot.k")?;
        let lam = c.u32("snapshot.lam")?;
        let running_root = c.hash("snapshot.running_root")?;
        Ok(SnapshotResponse {
            epoch,
            root,
            summaries,
            vrf_pk,
            bucket_leaves,
            m,
            k,
            lam,
            running_root,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proofs::MembershipProof;

    /// Leaves per bucket the decoder is handed. It is the READER's
    /// own value, never taken from the message — a server that could name
    /// it could choose how its own proofs are parsed.
    const L: u64 = 4;
    use crate::vrf::{Proof, PROOF_LEN};

    fn sample_membership() -> MembershipProof {
        MembershipProof {
            key: b"0123456789abcdef".to_vec(),
            value: vec![9u8; 32],
            tree_index: 3,
            n_entries: 1,
            trie_proof: crate::trie::TrieProof {
                anchor_depth: 0,
                bitmap: [0u8; 32],
                siblings: Vec::new(),
            },
            leaf_bloom_root: [5u8; 32],
            leaf_bloom_proof: crate::bloom::saturated_multi_proof(),
            path: Vec::new(),
        }
    }

    fn sample_latest() -> BucketedLookupProof {
        BucketedLookupProof {
            vrf: Proof([1u8; PROOF_LEN]),
            membership: sample_membership(),
            absence_vrf: vec![Proof([3u8; PROOF_LEN])],
            absence_script: vec![1, 2, 3, 4],
        }
    }

    #[test]
    fn round_trips_every_message() {
        let head = Head {
            epoch: 12,
            root: [7u8; 32],
            n_leaves: 99,
            n_entries: 640,
            n_trees: 4,
            m: 20,
            k: 2,
            lam: 256,
            bucket_leaves: L,
            running_root: [0u8; 32],
        };
        assert_eq!(decode::<Head>(&encode(&head).unwrap(), L).unwrap(), head);

        let req = UpdateRequest { label: vec![0xff; 16], value: vec![0xab; 32] };
        assert_eq!(decode::<UpdateRequest>(&encode(&req).unwrap(), L).unwrap(), req);

        let ack = UpdateAck { head_epoch: 5, queued: 1234 };
        assert_eq!(decode::<UpdateAck>(&encode(&ack).unwrap(), L).unwrap(), ack);

        let lookup = LookupResponse {
            id: vec![0x81; 16], // not valid UTF-8 — identities are raw bytes
            value: vec![3u8; 32],
            head_epoch: 9,
            proof: sample_latest(),
        };
        assert_eq!(decode::<LookupResponse>(&encode(&lookup).unwrap(), L).unwrap(), lookup);

        for absence_vrf in [vec![], vec![Proof([4u8; PROOF_LEN])]] {
            let monitor = MonitorResponse {
                id: vec![0x81; 16],
                since: 4,
                head_epoch: 9,
                proof: BucketedAbsenceProof { absence_vrf, absence_script: vec![0, 1, 2] },
            };
            let bytes = encode(&monitor).unwrap();
            assert_eq!(decode::<MonitorResponse>(&bytes, L).unwrap(), monitor);
            for cut in 1..bytes.len() - ENVELOPE_LEN {
                assert!(decode::<MonitorResponse>(&bytes[..bytes.len() - cut], L).is_err());
            }
        }

        let bundles = BundlesResponse {
            head_epoch: 9,
            bundles: vec![(1, vec![1, 2, 3]), (2, Vec::new()), (3, vec![4; 100])],
        };
        assert_eq!(decode::<BundlesResponse>(&encode(&bundles).unwrap(), L).unwrap(), bundles);

        let ack = CommitAck {
            epoch: 3,
            n_ops: 8000,
            n_leaves: 1 << 20,
            n_entries: 8 << 20,
            root: [5u8; 32],
            commit_micros: 123_456,
        };
        assert_eq!(decode::<CommitAck>(&encode(&ack).unwrap(), L).unwrap(), ack);

        // Empty summaries is the genesis forest, not a malformed message.
        for summaries in [
            Vec::new(),
            vec![
                // A tree above bucket height: no filter at all, which the
                // encoding has to carry as an ABSENCE rather than as zeros.
                TreeSummary {
                    tree_hash: [1; 32],
                    bloom_root: None,
                    size: 1 << 20,
                    n_entries: 8 << 20,
                    trie_root: None,
                },
                // A leaf summary: size 1, and a trie root to recompute
                // its digest from.
                TreeSummary {
                    tree_hash: [3; 32],
                    bloom_root: Some([4; 32]),
                    size: 1,
                    n_entries: 3,
                    trie_root: Some([5; 32]),
                },
            ],
        ] {
            let snap = SnapshotResponse {
                epoch: 9,
                root: [6u8; 32],
                summaries,
                vrf_pk: [7u8; 32],
                bucket_leaves: 2048,
                m: 20,
                k: 2,
                lam: 256,
                running_root: [0u8; 32],
            };
            assert_eq!(decode::<SnapshotResponse>(&encode(&snap).unwrap(), L).unwrap(), snap);
        }
    }

    /// A truncated summary list must be refused rather than silently
    /// decoding short — the client adopts whatever comes back here.
    #[test]
    fn snapshot_truncation_is_refused() {
        let snap = SnapshotResponse {
            epoch: 4,
            root: [1u8; 32],
            summaries: vec![TreeSummary {
                tree_hash: [2; 32],
                bloom_root: Some([3; 32]),
                size: 16,
                n_entries: 16,
                trie_root: None,
            }],
            vrf_pk: [9u8; 32],
            bucket_leaves: 16,
            m: 20,
            k: 2,
            lam: 256,
            running_root: [0u8; 32],
        };
        let full = encode(&snap).unwrap();
        for cut in [1usize, 20, 40, 76] {
            let short = &full[..full.len() - cut];
            assert!(
                decode::<SnapshotResponse>(short, L).is_err(),
                "truncation by {cut} must not decode"
            );
        }
        // A count that claims more summaries than the body carries.
        let mut lying = full.clone();
        let count_at = ENVELOPE_LEN + 8 + 32;
        lying[count_at..count_at + 4].copy_from_slice(&99u32.to_be_bytes());
        assert!(decode::<SnapshotResponse>(&lying, L).is_err());
    }

    #[test]
    fn hex_labels_round_trip() {
        for bytes in [vec![], vec![0u8], vec![0xff; 16], (0u8..=255).collect()] {
            let hex = to_hex(&bytes);
            assert_eq!(hex, hex.to_lowercase());
            assert_eq!(from_hex(&hex), Some(bytes));
        }
        assert_eq!(from_hex("abc"), None, "odd length");
        assert_eq!(from_hex("zz"), None, "not hex");
        assert_eq!(from_hex("ABCD"), Some(vec![0xab, 0xcd]), "uppercase accepted");
        // to_digit(16) must not accept non-ASCII digits.
        assert_eq!(from_hex("１２"), None);
    }

    #[test]
    fn rejects_malformed_envelopes() {
        let head = Head {
            epoch: 1,
            root: [0u8; 32],
            n_leaves: 1,
            n_entries: 1,
            n_trees: 1,
            m: 20,
            k: 2,
            lam: 256,
            bucket_leaves: L,
            running_root: [0u8; 32],
        };
        let good = encode(&head).unwrap();

        assert_eq!(decode::<Head>(&good[..3], L), Err(WireError::Truncated("envelope")));

        let mut bad_magic = good.clone();
        bad_magic[0] ^= 1;
        assert_eq!(decode::<Head>(&bad_magic, L), Err(WireError::BadMagic));

        let mut bad_version = good.clone();
        bad_version[4..6].copy_from_slice(&(WIRE_VERSION + 1).to_be_bytes());
        assert_eq!(decode::<Head>(&bad_version, L), Err(WireError::Version(WIRE_VERSION + 1)));
        // Any other version is refused, older ones included.
        bad_version[4..6].copy_from_slice(&(WIRE_VERSION - 1).to_be_bytes());
        assert_eq!(decode::<Head>(&bad_version, L), Err(WireError::Version(WIRE_VERSION - 1)));

        // A head body parsed as the message kind it is not.
        assert_eq!(
            decode::<UpdateAck>(&good, L),
            Err(WireError::Kind { got: Head::KIND, want: UpdateAck::KIND })
        );

        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(decode::<Head>(&trailing, L), Err(WireError::Trailing));

        let truncated = &good[..good.len() - 1];
        assert!(matches!(decode::<Head>(truncated, L), Err(WireError::Truncated(_))));
    }

    #[test]
    fn rejects_bad_lengths_without_panicking() {
        let lookup = LookupResponse {
            id: vec![0; 16],
            value: vec![2; 32],
            head_epoch: 1,
            proof: sample_latest(),
        };
        let good = encode(&lookup).unwrap();
        // Overstate the identity length: the body ends early instead of
        // reading into the proof.
        let mut lying = good.clone();
        lying[ENVELOPE_LEN + 8] = 0xff;
        assert!(decode::<LookupResponse>(&lying, L).is_err());

        for cut in 1..good.len() {
            // Every truncation is an error, never a panic.
            assert!(decode::<LookupResponse>(&good[..cut], L).is_err());
        }
    }
}
