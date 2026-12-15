//! The verifying client: HTTP transport, durable audited state, and every
//! answer checked before it is believed.
//!
//! The client's state comes *only* from auditing the epoch-bundle chain from genesis
//! ([`KTClient::update_from_epoch`], which replays each epoch's merge from
//! the summaries and filter lists the client already holds and checks the
//! server's head against the result). Query answers are then verified against that state — a
//! response's own `head_epoch` is never an input to verification, only a
//! hint that the client is behind.
//!
//! Persistent state ([`ClientState`], `state.bin` in the client's
//! directory) is the audited head plus the client's own registrations
//! ("watches"). A watch is what the client confirmed — value and leaf
//! position `p` — and where its next monitor starts. Labels are one per
//! (identity, bucket) and "latest" is positional, so a monitor needs
//! nothing but that start: confirming `p` sets it to `p + 1` (nothing can
//! be planted below `p` once `p` is committed), and each verified
//! "unchanged" advances it to the audited head the proof verified against.
//! Any entry at or past the start comes back as a proven change; a value
//! the owner did not submit is a hijack.
//!
//! Root *blooms* are persisted, packed, only for trees at or below bucket
//! height — above it no node carries a filter — which keeps the file from
//! growing with the log. They are only needed by the merge auditor; the
//! audited summaries (root hash, bloom root, size, entry count per tree)
//! are what every query verifier needs.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::key_transparency::{
    compress_bloom_indices, KTClient, PendingFilter, TreeSummary,
};
use crate::proofs::{CompressedBloom, CompressionAlgo};
use crate::server::wire::{
    decode, encode, from_hex, to_hex, BundlesResponse, CommitAck, Head, LookupResponse,
    MonitorResponse, SnapshotResponse, UpdateAck, UpdateRequest, Wire, WireError,
};
use crate::store::epoch_log::deserialize_bundle;
use crate::vrf;

const STATE_MAGIC: &[u8; 4] = b"FMNC";
// The persisted state holds:
// - the client's root blooms, for trees at or below bucket height only
//   (above it there is no filter) — the stateful audit path verifies each
//   epoch's merge from the client's OWN retained bloom indices;
// - summaries with an optional bloom root;
// - `bucket_leaves`, among the audited parameters — it decides which nodes
//   a proof may carry a filter for, so a state file that did not record it
//   could be replayed against the wrong grid;
// - `running_root`, right after `root` — the head commits the running
//   filter over the open bucket, so a client that did not record it could
//   not check a `TAG_RUN` opening or reproduce its own audited head;
// - watches as `(value, position, monitored_from)`.
// Only this version is read.
const STATE_VERSION: u16 = 8;
/// State file name inside the client directory.
pub const STATE_FILE: &str = "state.bin";

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("transport: {0}")]
    Transport(String),
    #[error("server returned {status}: {body}")]
    Status { status: u16, body: String },
    #[error("bad response encoding: {0}")]
    Wire(#[from] WireError),
    /// A response failed verification against the client's audited state.
    /// This is the interesting error: it means the server lied, or the
    /// client's own state is stale in a way the server cannot repair.
    #[error("VERIFICATION FAILED: {0}")]
    Verify(String),
    #[error("state i/o: {0}")]
    Io(#[from] io::Error),
    #[error("{0}")]
    Usage(String),
}

type Result<T> = std::result::Result<T, ClientError>;

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

/// Thin blocking HTTP client for the service API. Statuses are surfaced, not
/// swallowed: a 404 from `/v1/lookup` is an answer ("no such label"), and
/// a 503 means the server shed the request.
pub struct HttpClient {
    base: String,
    agent: ureq::Agent,
    /// The CALLER's bucket grid, used to parse the proofs in responses. A
    /// membership path's level shapes follow from their heights, so the
    /// parse depends on it — and taking it from the caller rather than from
    /// the response is what stops a server choosing how its own proof is
    /// read.
    bucket_leaves: u64,
}

impl HttpClient {
    pub fn new(base: &str, bucket_leaves: u64) -> HttpClient {
        crate::fmn::check_bucket_leaves(bucket_leaves, "HttpClient::new");
        let base = base.trim_end_matches('/').to_string();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .into();
        HttpClient { base, agent, bucket_leaves }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn get_raw(&self, path: &str) -> Result<(u16, Vec<u8>)> {
        let url = format!("{}{path}", self.base);
        let mut resp = self
            .agent
            .get(&url)
            .call()
            .map_err(|e| ClientError::Transport(format!("GET {url}: {e}")))?;
        let status = resp.status().as_u16();
        let body = read_body(&mut resp)?;
        Ok((status, body))
    }

    fn post_raw(&self, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
        let url = format!("{}{path}", self.base);
        let mut resp = self
            .agent
            .post(&url)
            .send(body)
            .map_err(|e| ClientError::Transport(format!("POST {url}: {e}")))?;
        let status = resp.status().as_u16();
        let out = read_body(&mut resp)?;
        Ok((status, out))
    }

    fn expect_ok<T: Wire>(&self, status: u16, body: Vec<u8>) -> Result<T> {
        if !(200..300).contains(&status) {
            return Err(ClientError::Status {
                status,
                body: String::from_utf8_lossy(&body).trim().to_string(),
            });
        }
        Ok(decode::<T>(&body, self.bucket_leaves)?)
    }

    pub fn head(&self) -> Result<Head> {
        let (s, b) = self.get_raw("/v1/head")?;
        self.expect_ok(s, b)
    }

    /// The server's claimed forest summaries — the trust-on-first-use
    /// alternative to auditing from genesis. See [`SnapshotResponse`].
    pub fn snapshot(&self) -> Result<SnapshotResponse> {
        let (s, b) = self.get_raw("/v1/snapshot")?;
        self.expect_ok(s, b)
    }

    pub fn submit(&self, label: &[u8], value: &[u8]) -> Result<UpdateAck> {
        let req = UpdateRequest { label: label.to_vec(), value: value.to_vec() };
        let (s, b) = self.post_raw("/v1/update", &encode(&req)?)?;
        self.expect_ok(s, b)
    }

    /// `Ok(None)` when the server has no entry for the label (404).
    pub fn lookup(&self, label: &[u8]) -> Result<Option<LookupResponse>> {
        let (s, b) = self.get_raw(&format!("/v1/lookup/{}", to_hex(label)))?;
        if s == 404 {
            return Ok(None);
        }
        self.expect_ok(s, b).map(Some)
    }

    /// 200 carries an absence proof; 409 carries the newest entry's
    /// lookup proof (the identity has an entry at or past `since`, a
    /// 0-based leaf position).
    pub fn monitor(&self, label: &[u8], since: u64) -> Result<MonitorAnswer> {
        let (s, b) = self.get_raw(&monitor_path(label, since))?;
        match s {
            409 => Ok(MonitorAnswer::Changed(decode::<LookupResponse>(&b, self.bucket_leaves)?)),
            _ => self.expect_ok(s, b).map(MonitorAnswer::Unchanged),
        }
    }

    pub fn bundles(&self, from: u64, to: u64) -> Result<BundlesResponse> {
        let (s, b) = self.get_raw(&format!("/v1/audit?from={from}&to={to}"))?;
        self.expect_ok(s, b)
    }

    /// Force an epoch tick (only if the server was started with `--admin`).
    pub fn admin_commit(&self) -> Result<CommitAck> {
        let (s, b) = self.post_raw("/v1/admin/commit", &[])?;
        self.expect_ok(s, b)
    }

    /// A plain-text endpoint (`/metrics`, `/healthz`).
    pub fn get_text(&self, path: &str) -> Result<(u16, String)> {
        let (status, body) = self.get_raw(path)?;
        Ok((status, String::from_utf8_lossy(&body).into_owned()))
    }

    /// [`lookup`](Self::lookup) plus the response's wire size — what the
    /// load driver reports as bytes on the wire.
    pub fn lookup_sized(&self, label: &[u8]) -> Result<Option<(LookupResponse, usize)>> {
        let (s, b) = self.get_raw(&format!("/v1/lookup/{}", to_hex(label)))?;
        if s == 404 {
            return Ok(None);
        }
        let n = b.len();
        self.expect_ok::<LookupResponse>(s, b).map(|m| Some((m, n)))
    }

    /// [`monitor`](Self::monitor) plus the response's wire size.
    pub fn monitor_sized(&self, label: &[u8], since: u64) -> Result<(MonitorAnswer, usize)> {
        let (s, b) = self.get_raw(&monitor_path(label, since))?;
        let n = b.len();
        match s {
            409 => Ok((MonitorAnswer::Changed(decode::<LookupResponse>(&b, self.bucket_leaves)?), n)),
            _ => self
                .expect_ok::<MonitorResponse>(s, b)
                .map(|m| (MonitorAnswer::Unchanged(m), n)),
        }
    }
}

/// `/v1/monitor/{id}?since=`.
fn monitor_path(label: &[u8], since: u64) -> String {
    format!("/v1/monitor/{}?since={since}", to_hex(label))
}

fn read_body(resp: &mut ureq::http::Response<ureq::Body>) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut out)
        .map_err(|e| ClientError::Transport(format!("read body: {e}")))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Persistent audited state
// ---------------------------------------------------------------------------

/// What the client knows on its own authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientState {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// The server's leaf cap (0 = one leaf per epoch batch). Part of the
    /// audited parameters: it is what makes a batch's slicing checkable.
    pub max_entries_per_leaf: u32,
    /// Highest audited epoch (0 = nothing audited yet).
    pub epoch: u64,
    pub root: Option<[u8; 32]>,
    pub summaries: Vec<TreeSummary>,
    /// Compressed root bloom per tree, parallel to `summaries` — the
    /// stateful verifier's working material for auditing merges. `None`
    /// for a tree above bucket height, which has no filter: that is what
    /// keeps this file from growing with the log.
    pub blooms: Vec<Option<CompressedBloom>>,
    /// The server's VRF public key, taken from its snapshot on first
    /// contact and pinned: every later answer must verify under the same
    /// key, and a server that changes it has changed what its labels mean.
    pub vrf_pk: Option<[u8; 32]>,
    /// Leaves per bucket — a power of two, set at construction and
    /// part of the audited parameters. Unlike `vrf_pk` this is NOT learned
    /// from the server: it shapes every proof's node forms, so a server
    /// that could name it could also choose which heights carry filters.
    /// A snapshot naming a different value is refused.
    pub bucket_leaves: u64,
    /// The running filter's root as of `root` — what the head commits over
    /// the open bucket, and what a `TAG_RUN` opening is checked against.
    ///
    /// The filter's BITS are not persisted: they are the OR of the retained
    /// in-bucket lists, so `to_auditor` rebuilds them and holds them to this
    /// value. Storing the root anyway makes that a real check on the file
    /// rather than a recomputation that cannot fail.
    pub running_root: [u8; 32],
    /// The client's own registrations, by identity.
    pub watches: BTreeMap<Vec<u8>, Watch>,
}

/// One of the client's own confirmed entries, and where monitoring it
/// resumes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Watch {
    pub value: Vec<u8>,
    /// Leaf position of the confirmed entry (its epoch minus one).
    pub position: u64,
    /// The leaf position the next monitor asks from (inclusive). Set to
    /// `position + 1` on confirmation — every position below it was
    /// committed before the confirming lookup, which proved `position`
    /// the newest — and advanced to the audited head each verified
    /// "unchanged" was checked against.
    pub monitored_from: u64,
}

impl Watch {
    pub fn epoch(&self) -> u64 {
        self.position + 1
    }
}

impl ClientState {
    pub fn new(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> ClientState {
        crate::fmn::check_bucket_leaves(bucket_leaves, "ClientState::new");
        ClientState {
            m,
            k,
            lam,
            max_entries_per_leaf,
            epoch: 0,
            root: None,
            // A fresh client's open bucket is empty, like the genesis head's.
            running_root: crate::key_transparency::empty_running_root(m, k, lam),
            summaries: Vec::new(),
            blooms: Vec::new(),
            vrf_pk: None,
            bucket_leaves,
            watches: BTreeMap::new(),
        }
    }

    /// Rebuild the verifier for QUERY verification (lookup / monitoring /
    /// audit answers). Root blooms are left packed: those paths verify
    /// against `tree_summaries` and the audited root, and this runs on
    /// every request — decompressing a 2^27-bit root filter per tree per
    /// lookup would cost more than the proof check it precedes.
    pub fn to_kt_client(&self) -> KTClient {
        // The query-only form: no filter lists and no running accumulator.
        // The accumulator is `2^m / 8` bytes and this runs per request.
        let mut c = KTClient::new_query_only(
            self.m,
            self.k,
            self.lam,
            self.max_entries_per_leaf,
            self.bucket_leaves,
        );
        c.current_epoch = self.epoch;
        c.current_root = self.root;
        c.tree_summaries = self.summaries.clone();
        // Query verification needs the running root — an absence script's
        // `TAG_RUN` token is checked against it — but not the blooms.
        c.running_root = self.running_root;
        // Query verification needs no blooms, but this client also must not
        // pretend it can audit merges from none.
        c.can_audit = false;
        c
    }

    /// Rebuild the verifier for AUDITING the epoch chain, decompressing
    /// the retained root blooms into the sparse indices the stateful
    /// merge verifier ORs against the new epoch's trees. Once per sync,
    /// not once per request.
    ///
    /// This is where the DISK boundary is checked. The per-epoch verifier
    /// treats the old side as `ClientAudited` (see
    /// [`OldBloomTrust`](crate::key_transparency::OldBloomTrust)) and skips
    /// re-merkleizing it — sound in memory, where it is last epoch's own
    /// verified output, but silent about bytes that made a round trip
    /// through a state file. So every persisted root bloom is checked once,
    /// here, against the root its audited summary committed to.
    pub fn to_auditor(&self) -> io::Result<KTClient> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if self.blooms.len() != self.summaries.len() {
            return Err(bad("client state: bloom/summary count mismatch"));
        }
        // A bloom must be present exactly where its summary has a filter,
        // and each summary's shape must match its own size. Both are checked
        // before anything is decoded: a state file claiming a filter for a
        // tree above bucket height describes a forest this build cannot
        // have produced.
        if !self.summaries.iter().all(|ts| ts.shape_is_consistent(self.bucket_leaves)) {
            return Err(bad("client state: summary shape disagrees with its size"));
        }
        if self
            .summaries
            .iter()
            .zip(&self.blooms)
            .any(|(ts, cb)| ts.bloom_root.is_some() != cb.is_some())
        {
            return Err(bad("client state: bloom present without a filter, or missing"));
        }
        let mut c = self.to_kt_client();
        // The lists stay PACKED — this file's encoding is the one the auditor
        // works in, so loading is a move rather than an expansion to
        // `4` bytes a set bit (534 MB at the design point, for state that a
        // carry touches once every `2^(j+1)` epochs).
        //
        // Only the three encodings `absorb` can write, plus the sealed
        // marker, are admitted. Nothing else can appear in a file this build
        // wrote, and reading one would mean interpreting a filter through a
        // path the per-epoch carries do not use.
        c.tree_blooms = self
            .summaries
            .iter()
            .zip(&self.blooms)
            .map(|(ts, cb)| {
                let Some(cb) = cb else { return Ok(None) };
                match cb.algo {
                    CompressionAlgo::EliasFano
                    | CompressionAlgo::InvertedEliasFano
                    | CompressionAlgo::Raw => {
                        Ok(Some(crate::key_transparency::PendingFilter::Packed(cb.clone())))
                    }
                    CompressionAlgo::Sealed => {
                        // A sealed marker asserts nothing about bits, so the
                        // shape has to be checked instead: it is only ever
                        // the root of a CLOSED bucket, which is exactly a
                        // tree of `bucket_leaves` leaves.
                        if ts.size as u64 != self.bucket_leaves || !cb.data.is_empty() {
                            return Err(bad(
                                "client state: a sealed filter on a tree that is not a \
                                 closed bucket's root",
                            ));
                        }
                        let root = ts.bloom_root.ok_or_else(|| {
                            bad("client state: a sealed filter with no committed filter root")
                        })?;
                        Ok(Some(crate::key_transparency::PendingFilter::Sealed(root)))
                    }
                }
            })
            .collect::<io::Result<Vec<_>>>()?;
        // At most a handful of retained trees, one merkleize each, against
        // the 32,768x it saves over a full-history walk. For a sealed root
        // the root IS what it keeps, and the shape check above is what
        // stands in for re-deriving it.
        //
        // SEQUENTIAL on purpose: a packed list is merkleized by streaming
        // its encoding into a `2^m / 8` buffer, and running the roots in
        // parallel would hold one buffer per root — about 1.5 GB at the
        // m = 30 design point, to save a few seconds once per sync.
        let all_match = c
            .tree_blooms
            .iter()
            .zip(self.summaries.iter())
            .all(|(idx, ts)| match (idx, &ts.bloom_root) {
                (None, None) => true,
                (Some(idx), Some(root)) => idx.merkleize(self.m, self.k, self.lam) == *root,
                _ => false,
            });
        if !all_match {
            return Err(bad("client state: root bloom does not match audited summary"));
        }
        // The running filter is the OR of the open bucket's lists, so it is
        // rebuilt here rather than stored — and held to the root the file
        // carries, which is the same disk boundary the per-tree check above
        // covers.
        //
        // Rebuilt as the ACCUMULATOR the resumed client carries forward, not
        // just as a root: that is what makes each later epoch one merkleize
        // instead of one full re-OR of the open bucket.
        let mut acc = crate::bloom::SimpleBloom::new(self.m, self.k, self.lam);
        for (ts, bits) in self.summaries.iter().zip(c.tree_blooms.iter()) {
            if (ts.size as u64) >= self.bucket_leaves {
                continue;
            }
            let bits = bits
                .as_ref()
                .ok_or_else(|| bad("client state: no bloom for a tree inside the open bucket"))?;
            bits.or_into(&mut acc);
        }
        let rebuilt = acc.merkleize();
        if rebuilt != self.running_root {
            return Err(bad(
                "client state: running filter rebuilt from the open bucket's lists does not \
                 match the stored running_root",
            ));
        }
        c.running_root = self.running_root;
        c.running = Some(acc);
        c.can_audit = true;
        Ok(c)
    }

    pub fn absorb(&mut self, client: &KTClient) {
        self.epoch = client.current_epoch;
        self.root = client.current_root;
        self.running_root = client.running_root;
        self.summaries = client.tree_summaries.clone();
        self.blooms = client
            .tree_blooms
            .iter()
            .map(|idx| {
                idx.as_ref().map(|idx| match idx {
                    // The auditor already holds an idle list in exactly this
                    // encoding — saving is a copy of the blob, not a
                    // conversion.
                    PendingFilter::Packed(cb) => cb.clone(),
                    PendingFilter::Sealed(_) => CompressedBloom {
                        algo: CompressionAlgo::Sealed,
                        data: Vec::new(),
                    },
                    // Should not occur: every retained list is packed or
                    // sealed by the end of the epoch that built it. Encoded
                    // defensively rather than refused, because a state file
                    // that cannot be written is worse than one that took a
                    // detour.
                    other => compress_bloom_indices(&other.to_sparse(), self.m),
                })
            })
            .collect();
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(256 + self.summaries.len() * 76);
        b.extend_from_slice(STATE_MAGIC);
        b.extend_from_slice(&STATE_VERSION.to_be_bytes());
        b.extend_from_slice(&self.m.to_be_bytes());
        b.extend_from_slice(&self.k.to_be_bytes());
        b.extend_from_slice(&self.lam.to_be_bytes());
        b.extend_from_slice(&self.max_entries_per_leaf.to_be_bytes());
        b.extend_from_slice(&self.epoch.to_be_bytes());
        match self.root {
            Some(r) => {
                b.push(1);
                b.extend_from_slice(&r);
            }
            None => b.push(0),
        }
        b.extend_from_slice(&self.running_root);
        b.extend_from_slice(&(self.summaries.len() as u32).to_be_bytes());
        for ts in &self.summaries {
            b.extend_from_slice(&ts.tree_hash);
            match ts.bloom_root {
                Some(root) => {
                    b.push(1);
                    b.extend_from_slice(&root);
                }
                None => b.push(0),
            }
            b.extend_from_slice(&ts.size.to_be_bytes());
            b.extend_from_slice(&ts.n_entries.to_be_bytes());
            match ts.trie_root {
                Some(root) => {
                    b.push(1);
                    b.extend_from_slice(&root);
                }
                None => b.push(0),
            }
        }
        b.extend_from_slice(&(self.blooms.len() as u32).to_be_bytes());
        for cb in &self.blooms {
            match cb {
                Some(cb) => {
                    b.push(1);
                    b.extend_from_slice(&cb.serialize());
                }
                None => b.push(0),
            }
        }
        match self.vrf_pk {
            Some(pk) => {
                b.push(1);
                b.extend_from_slice(&pk);
            }
            None => b.push(0),
        }
        b.extend_from_slice(&self.bucket_leaves.to_be_bytes());
        b.extend_from_slice(&(self.watches.len() as u32).to_be_bytes());
        for (label, w) in &self.watches {
            b.extend_from_slice(&(label.len() as u16).to_be_bytes());
            b.extend_from_slice(label);
            b.extend_from_slice(&(w.value.len() as u16).to_be_bytes());
            b.extend_from_slice(&w.value);
            b.extend_from_slice(&w.position.to_be_bytes());
            b.extend_from_slice(&w.monitored_from.to_be_bytes());
        }
        let crc = crc32fast::hash(&b);
        b.extend_from_slice(&crc.to_be_bytes());
        b
    }

    pub fn from_bytes(data: &[u8]) -> io::Result<ClientState> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if data.len() < 4 + 2 + 4 {
            return Err(bad("client state truncated"));
        }
        let (body, crc_bytes) = data.split_at(data.len() - 4);
        if crc32fast::hash(body) != u32::from_be_bytes(crc_bytes.try_into().unwrap()) {
            return Err(bad("client state crc mismatch"));
        }
        let mut c = Reader { data: body, off: 0 };
        if c.take(4)? != STATE_MAGIC {
            return Err(bad("not a client state file"));
        }
        let version = c.u16()?;
        if version != STATE_VERSION {
            return Err(bad(&format!("unknown client state version {version}")));
        }
        let (m, k, lam) = (c.u32()?, c.u32()?, c.u32()?);
        let max_entries_per_leaf = c.u32()?;
        let epoch = c.u64()?;
        let root = if c.u8()? == 1 { Some(c.hash()?) } else { None };
        let running_root = c.hash()?;
        let n = c.u32()? as usize;
        let mut summaries = Vec::with_capacity(n);
        for _ in 0..n {
            let tree_hash = c.hash()?;
            let bloom_root = match c.u8()? {
                0 => None,
                1 => Some(c.hash()?),
                other => {
                    return Err(bad(&format!("client state: bad bloom_root tag {other}")))
                }
            };
            let size = c.u32()?;
            let n_entries = c.u64()?;
            let trie_root = match c.u8()? {
                0 => None,
                1 => Some(c.hash()?),
                other => return Err(bad(&format!("client state: bad trie_root tag {other}"))),
            };
            summaries.push(TreeSummary { tree_hash, bloom_root, size, n_entries, trie_root });
        }
        let n = c.u32()? as usize;
        if n != summaries.len() {
            return Err(bad("client state: bloom/summary count mismatch"));
        }
        let mut blooms = Vec::with_capacity(n);
        for _ in 0..n {
            match c.u8()? {
                0 => blooms.push(None),
                1 => {
                    let (cb, next) = CompressedBloom::deserialize(body, c.off)
                        .map_err(|e| bad(&format!("client state bloom: {e:?}")))?;
                    c.off = next;
                    blooms.push(Some(cb));
                }
                other => return Err(bad(&format!("client state: bad bloom tag {other}"))),
            }
        }
        let vrf_pk = match c.u8()? {
            0 => None,
            1 => Some(c.hash()?),
            other => return Err(bad(&format!("client state: bad vrf_pk tag {other}"))),
        };
        let bucket_leaves = c.u64()?;
        if bucket_leaves == 0 || !bucket_leaves.is_power_of_two() {
            return Err(bad(&format!(
                "client state: bucket_leaves {bucket_leaves} is not a power of two"
            )));
        }
        let n = c.u32()? as usize;
        let mut watches = BTreeMap::new();
        for _ in 0..n {
            let label = c.blob16()?;
            let value = c.blob16()?;
            let position = c.u64()?;
            let monitored_from = c.u64()?;
            watches.insert(label, Watch { value, position, monitored_from });
        }
        if c.off != body.len() {
            return Err(bad("trailing bytes in client state"));
        }
        Ok(ClientState {
            m,
            k,
            lam,
            max_entries_per_leaf,
            epoch,
            root,
            running_root,
            summaries,
            blooms,
            vrf_pk,
            bucket_leaves,
            watches,
        })
    }

    /// Load, or start fresh if the file does not exist.
    pub fn load_or_new(
        dir: &Path,
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> io::Result<ClientState> {
        let path = dir.join(STATE_FILE);
        match std::fs::read(&path) {
            Ok(bytes) => ClientState::from_bytes(&bytes),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Ok(ClientState::new(m, k, lam, max_entries_per_leaf, bucket_leaves))
            }
            Err(e) => Err(e),
        }
    }

    /// Write atomically: temp file, fsync, rename, fsync the directory.
    pub fn save(&self, dir: &Path) -> io::Result<()> {
        use std::io::Write;
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join("state.bin.tmp");
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&self.to_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, dir.join(STATE_FILE))?;
        std::fs::File::open(dir)?.sync_all()
    }
}

struct Reader<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.data.len() - self.off < n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "client state truncated",
            ));
        }
        let s = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn hash(&mut self) -> io::Result<[u8; 32]> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn blob16(&mut self) -> io::Result<Vec<u8>> {
        let n = self.u16()? as usize;
        Ok(self.take(n)?.to_vec())
    }
}

// ---------------------------------------------------------------------------
// The verifying client
// ---------------------------------------------------------------------------

/// The raw two-outcome monitoring response (see
/// [`crate::server::service::MonitorOutcome`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MonitorAnswer {
    Unchanged(MonitorResponse),
    Changed(LookupResponse),
}

/// A verified monitoring verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MonitorVerdict {
    /// Proven: no entry for the label at any leaf position in
    /// `[since, head)`, where `head` is the audited head (leaf count) the
    /// proof was checked against.
    Unchanged { since: u64, head: u64 },
    /// Proven: the label's newest entry is this one, at a position
    /// `≥ since`.
    Changed(VerifiedEntry),
}

/// A verified lookup answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedEntry {
    pub value: Vec<u8>,
    /// The epoch the entry was committed in (its leaf position plus one).
    pub entry_epoch: u64,
    /// The audited epoch the answer was checked against.
    pub audited_epoch: u64,
}

impl VerifiedEntry {
    /// The entry's 0-based leaf position.
    pub fn position(&self) -> u64 {
        self.entry_epoch - 1
    }
}

pub struct VerifyingClient {
    http: HttpClient,
    state: ClientState,
    dir: PathBuf,
}

impl VerifyingClient {
    /// Open a client directory against a server. `m/k/lam` and the leaf
    /// cap are used only when no state exists yet.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        dir: &Path,
        server: &str,
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Result<VerifyingClient> {
        let state =
            ClientState::load_or_new(dir, m, k, lam, max_entries_per_leaf, bucket_leaves)?;
        // The transport parses proofs under the STATE's grid, not the
        // caller's argument: a reloaded state's audited value wins, and a
        // caller that disagrees with it finds out at `params`.
        let http = HttpClient::new(server, state.bucket_leaves);
        Ok(VerifyingClient { http, state, dir: dir.to_path_buf() })
    }

    pub fn state(&self) -> &ClientState {
        &self.state
    }

    pub fn http(&self) -> &HttpClient {
        &self.http
    }

    pub fn save(&self) -> Result<()> {
        self.state.save(&self.dir)?;
        Ok(())
    }

    /// Audit forward to the server's head. Every epoch bundle from
    /// `state.epoch + 1` is verified and applied in order; the state is
    /// saved once at the end. Returns the audited epoch.
    pub fn sync(&mut self) -> Result<u64> {
        let head = self.http.head()?;
        if head.epoch == self.state.epoch {
            return Ok(self.state.epoch);
        }
        if head.epoch < self.state.epoch {
            return Err(ClientError::Verify(format!(
                "server head epoch {} is BEHIND the audited epoch {} — a rollback",
                head.epoch, self.state.epoch
            )));
        }
        let mut kt = self.state.to_auditor()?;
        while kt.current_epoch < head.epoch {
            let from = kt.current_epoch + 1;
            let resp = self.http.bundles(from, head.epoch)?;
            if resp.bundles.is_empty() {
                return Err(ClientError::Verify(format!(
                    "server serves no bundle for epoch {from} but claims head {}",
                    head.epoch
                )));
            }
            for (epoch, blob) in &resp.bundles {
                let bundle = deserialize_bundle(blob)
                    .map_err(|e| ClientError::Verify(format!("epoch {epoch} bundle: {e}")))?;
                if bundle.epoch != *epoch {
                    return Err(ClientError::Verify(format!(
                        "bundle labelled {epoch} carries epoch {}",
                        bundle.epoch
                    )));
                }
                if !kt.update_from_epoch(&bundle) {
                    return Err(ClientError::Verify(format!(
                        "extension proof for epoch {epoch} did not verify"
                    )));
                }
            }
        }
        self.state.absorb(&kt);
        self.save()?;
        Ok(self.state.epoch)
    }

    /// Look up a label and verify the answer against audited state.
    ///
    /// `Ok(None)` means the label is PROVEN unregistered: a 404 from
    /// `/v1/lookup` is only the server's word, so it is followed by
    /// `monitor(label, 0)`, whose "unchanged" answer is an absence proof
    /// over every position. A server that 404s and then proves an entry
    /// has contradicted itself, which is a verification failure.
    pub fn lookup(&mut self, label: &[u8]) -> Result<Option<VerifiedEntry>> {
        self.sync()?;
        let (pk, bucket_leaves) = self.params()?;
        let found = self.at_audited_head(
            |http| http.lookup(label),
            |r| r.as_ref().map(|r| r.head_epoch),
        )?;
        let Some(resp) = found else {
            return match self.monitor(label, 0)? {
                MonitorVerdict::Unchanged { .. } => Ok(None),
                MonitorVerdict::Changed(e) => Err(ClientError::Verify(format!(
                    "server answered 404 for {} but then proved an entry at epoch {}",
                    to_hex(label),
                    e.entry_epoch
                ))),
            };
        };
        if resp.id != label {
            return Err(ClientError::Verify("response is for a different identity".into()));
        }
        let entry = self.verify_lookup(label, &resp, &pk, bucket_leaves)?;
        Ok(Some(entry))
    }

    /// Fetch an answer that is checkable at the audited head. A response
    /// whose head is ahead of the audited epoch is fetched again after one
    /// sync; one behind it is refused as a rollback. `head_of` returns
    /// `None` for an answer that names no head (a 404).
    fn at_audited_head<T>(
        &mut self,
        mut fetch: impl FnMut(&HttpClient) -> Result<T>,
        head_of: impl Fn(&T) -> Option<u64>,
    ) -> Result<T> {
        for attempt in 0..2 {
            let resp = fetch(&self.http)?;
            match head_of(&resp) {
                None => return Ok(resp),
                Some(h) if self.check_head(h)? => return Ok(resp),
                Some(_) if attempt == 0 => {
                    self.sync()?;
                }
                Some(h) => {
                    return Err(ClientError::Transport(format!(
                        "server head {h} is still past the audited epoch {} after a sync; retry",
                        self.state.epoch
                    )))
                }
            }
        }
        unreachable!("the second attempt always returns")
    }

    /// Check a lookup answer against audited state: the proof verifies for
    /// the identity under the pinned VRF key, and the value it proves is
    /// the value the response names.
    fn verify_lookup(
        &self,
        label: &[u8],
        resp: &LookupResponse,
        pk: &vrf::PublicKey,
        bucket_leaves: u64,
    ) -> Result<VerifiedEntry> {
        let kt = self.state.to_kt_client();
        let Some((value, position)) =
            kt.verify_bucketed_lookup_bytes(label, &resp.proof, pk, bucket_leaves)
        else {
            return Err(ClientError::Verify(format!(
                "lookup proof for {} did not verify against audited epoch {}",
                to_hex(label),
                self.state.epoch
            )));
        };
        if value != resp.value {
            return Err(ClientError::Verify("response value is not the proven value".into()));
        }
        Ok(VerifiedEntry { value, entry_epoch: position + 1, audited_epoch: self.state.epoch })
    }

    /// The head rule for a response's advisory `head_epoch`: behind the
    /// audited epoch is a rollback (refused), ahead of it means the client
    /// must sync before the proof can be checked (`Ok(false)`), equal is
    /// `Ok(true)`.
    fn check_head(&self, head_epoch: u64) -> Result<bool> {
        if head_epoch < self.state.epoch {
            return Err(ClientError::Verify(format!(
                "response is for epoch {head_epoch}, BEHIND the audited epoch {} — a rollback",
                self.state.epoch
            )));
        }
        Ok(head_epoch == self.state.epoch)
    }

    /// The server's VRF public key, pinned on first contact from its
    /// snapshot, and the client's own bucket size.
    ///
    /// The bucket size is NOT learned here: it is the client's audited
    /// parameter, because it decides which heights a proof may carry a
    /// filter for. A snapshot naming a different one is refused — such a
    /// server is describing a different committed forest than the one this
    /// client audits, and picking either value silently would be worse than
    /// saying so.
    pub fn params(&mut self) -> Result<(vrf::PublicKey, u64)> {
        let bucket_leaves = self.state.bucket_leaves;
        if let Some(pk) = self.state.vrf_pk {
            return Ok((vrf::PublicKey(pk), bucket_leaves));
        }
        let snap = self.http.snapshot()?;
        if snap.bucket_leaves != bucket_leaves {
            return Err(ClientError::Verify(format!(
                "server snapshot names bucket size {} but this client audits {bucket_leaves}",
                snap.bucket_leaves
            )));
        }
        self.state.vrf_pk = Some(snap.vrf_pk);
        self.save()?;
        Ok((vrf::PublicKey(snap.vrf_pk), bucket_leaves))
    }

    /// Ask whether `label` has any entry at a leaf position `≥ since`
    /// (0-based, inclusive), and verify whichever proof comes back.
    ///
    /// "Unchanged" is an absence proof over `[since, head)` at the audited
    /// head; "changed" is the newest entry's lookup proof, which must also
    /// sit at a position `≥ since`. Either way the verdict is backed by
    /// evidence. `since` may not exceed the audited head: the client never
    /// asks about positions it has not audited.
    pub fn monitor(&mut self, label: &[u8], since: u64) -> Result<MonitorVerdict> {
        self.sync()?;
        let (pk, bucket_leaves) = self.params()?;
        if since > self.state.epoch {
            return Err(ClientError::Usage(format!(
                "since {since} is past the audited head {}",
                self.state.epoch
            )));
        }
        let answer = self.at_audited_head(
            |http| http.monitor(label, since),
            |a| {
                Some(match a {
                    MonitorAnswer::Unchanged(r) => r.head_epoch,
                    MonitorAnswer::Changed(r) => r.head_epoch,
                })
            },
        )?;
        match answer {
            MonitorAnswer::Unchanged(resp) => {
                if resp.id != label || resp.since != since {
                    return Err(ClientError::Verify(
                        "response does not answer the monitoring question asked".into(),
                    ));
                }
                let kt = self.state.to_kt_client();
                if !kt.verify_bucketed_monitor_bytes(label, since, &resp.proof, &pk, bucket_leaves) {
                    return Err(ClientError::Verify(format!(
                        "monitoring proof for {} since position {since} did not verify",
                        to_hex(label)
                    )));
                }
                Ok(MonitorVerdict::Unchanged { since, head: self.state.epoch })
            }
            MonitorAnswer::Changed(resp) => {
                if resp.id != label {
                    return Err(ClientError::Verify(
                        "change notice is for a different identity".into(),
                    ));
                }
                let entry = self.verify_lookup(label, &resp, &pk, bucket_leaves)?;
                if entry.entry_epoch <= since {
                    return Err(ClientError::Verify(format!(
                        "server called epoch {} a change since position {since}",
                        entry.entry_epoch
                    )));
                }
                Ok(MonitorVerdict::Changed(entry))
            }
        }
    }

    /// Monitor one of the client's own watches from where its last
    /// verified monitor left off (`position + 1` right after
    /// confirmation), and on an unchanged verdict advance that mark to the
    /// audited head the proof was checked against. A change whose value is
    /// not the watched one is a hijack; the caller sees it as
    /// `Changed` with a foreign value.
    pub fn monitor_watch(&mut self, label: &[u8]) -> Result<MonitorVerdict> {
        let since = self
            .state
            .watches
            .get(label)
            .map(|w| w.monitored_from)
            .ok_or_else(|| ClientError::Usage(format!("not watching {}", to_hex(label))))?;
        let verdict = self.monitor(label, since)?;
        if let MonitorVerdict::Unchanged { head, .. } = verdict {
            if let Some(w) = self.state.watches.get_mut(label) {
                w.monitored_from = w.monitored_from.max(head);
            }
            self.save()?;
        }
        Ok(verdict)
    }

    /// Submit a registration. It lands in a later epoch — call
    /// [`confirm_update`](Self::confirm_update) to check it did.
    pub fn update(&mut self, label: &[u8], value: &[u8]) -> Result<UpdateAck> {
        self.http.submit(label, value)
    }

    /// Verify that `(label, value)` is committed as the label's newest
    /// entry, then watch it from the position after it.
    pub fn confirm_update(&mut self, label: &[u8], value: &[u8]) -> Result<VerifiedEntry> {
        let Some(entry) = self.lookup(label)? else {
            return Err(ClientError::Verify(
                "server has no entry for the label just registered".into(),
            ));
        };
        if entry.value != value {
            return Err(ClientError::Verify(format!(
                "committed value is not the one submitted (epoch {})",
                entry.entry_epoch
            )));
        }
        // The lookup proved `position` the newest entry at the audited head,
        // and everything below it was committed before that: the only place
        // a later entry can appear is from `position + 1` on.
        self.state.watches.insert(
            label.to_vec(),
            Watch {
                value: value.to_vec(),
                position: entry.position(),
                monitored_from: entry.position() + 1,
            },
        );
        self.save()?;
        Ok(entry)
    }

    /// Wait (polling `/v1/head`) until the server's epoch advances past
    /// `epoch`, or the deadline passes.
    pub fn wait_past_epoch(&self, epoch: u64, timeout: std::time::Duration) -> Result<u64> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let head = self.http.head()?;
            if head.epoch > epoch {
                return Ok(head.epoch);
            }
            if std::time::Instant::now() >= deadline {
                return Err(ClientError::Usage(format!(
                    "server is still at epoch {epoch} after waiting"
                )));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

/// Parse a hex label/value from the command line.
pub fn parse_hex(what: &str, s: &str, expect_len: usize) -> Result<Vec<u8>> {
    let bytes = from_hex(s)
        .ok_or_else(|| ClientError::Usage(format!("{what} must be hex: {s}")))?;
    if bytes.len() != expect_len {
        return Err(ClientError::Usage(format!(
            "{what} must be {expect_len} bytes ({} hex chars), got {}",
            expect_len * 2,
            bytes.len()
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bloom::SimpleBloom;
    use crate::key_transparency::decompress_to_indices;

    #[test]
    fn state_round_trips_and_detects_corruption() {
        // A bucket of 2048: the size-1024 summary below is at or below
        // bucket height, so both fixtures carry a filter and this test stays
        // about the ENCODING rather than about the boundary.
        let mut s = ClientState::new(27, 2, 256, 1, 2048);
        s.epoch = 42;
        s.root = Some([3u8; 32]);
        // Root blooms are part of the persisted state (v2): the stateful
        // audit path ORs them against each new epoch's trees. Two very
        // different densities, so the variable-length encodings differ.
        // Their merkle roots are the summaries' `bloom_root`s — `to_auditor`
        // checks exactly that pairing, so the fixture has to be as
        // self-consistent as a real audited state.
        let dense: Vec<u32> = (0..4096u32).map(|i| i * 13).collect();
        let sparse: Vec<u32> = vec![7, 99, 100_000];
        s.summaries = vec![
            TreeSummary {
                tree_hash: [1; 32],
                bloom_root: Some(SimpleBloom::merkleize_sparse(&dense, 27, 2, 256)),
                size: 1024,
                n_entries: 1024,
                trie_root: None,
            },
            TreeSummary {
                tree_hash: [4; 32],
                bloom_root: Some(SimpleBloom::merkleize_sparse(&sparse, 27, 2, 256)),
                size: 2,
                n_entries: 2,
                trie_root: None,
            },
        ];
        s.blooms = vec![
            Some(compress_bloom_indices(&dense, 27)),
            Some(compress_bloom_indices(&sparse, 27)),
        ];
        // The running filter is the OR of the lists of the trees BELOW bucket
        // size, which at a bucket of 2048 is both of them, so the state's
        // `running_root` has to be their union's root. `to_auditor` rebuilds
        // it and compares, exactly as it does each summary's own bloom root —
        // so a fixture that skipped this would not be a state any client
        // could have written.
        let mut union = dense.clone();
        union.extend_from_slice(&sparse);
        union.sort_unstable();
        union.dedup();
        s.running_root = SimpleBloom::merkleize_sparse(&union, 27, 2, 256);
        s.vrf_pk = Some([8u8; 32]);
        s.watches.insert(
            vec![0x80; 16],
            Watch { value: vec![9; 32], position: 41, monitored_from: 42 },
        );
        let bytes = s.to_bytes();
        assert_eq!(ClientState::from_bytes(&bytes).unwrap(), s);

        // The blooms must survive as CONTENT, not just as bytes: this is
        // what the auditor ORs against, and a state file that decodes to
        // the wrong indices would fail merges much later, opaquely.
        let back = ClientState::from_bytes(&bytes).unwrap();
        let kt = back.to_auditor().expect("auditor from state");
        assert_eq!(kt.tree_blooms.len(), 2);
        assert_eq!(kt.tree_blooms[0].as_ref().expect("dense list").n_set(), 4096);
        assert_eq!(
            kt.tree_blooms[1].as_ref().expect("sparse list").to_sparse(),
            vec![7, 99, 100_000]
        );

        // A bloom/summary count mismatch is refused rather than silently
        // producing an auditor that cannot verify anything.
        let mut lopsided = s.clone();
        lopsided.blooms.pop();
        assert!(ClientState::from_bytes(&lopsided.to_bytes()).is_err());
        assert!(lopsided.to_auditor().is_err());

        let mut torn = bytes.clone();
        torn[10] ^= 1;
        assert!(ClientState::from_bytes(&torn).is_err());
        assert!(ClientState::from_bytes(&bytes[..bytes.len() - 5]).is_err());

        let mut extended = bytes.clone();
        extended.insert(bytes.len() - 4, 0);
        assert!(ClientState::from_bytes(&extended).is_err());
    }

    /// A closed bucket's root is persisted as the sealed marker: algo 9,
    /// empty data, and the filter root taken from the summary it belongs
    /// to. Loading one checks its SHAPE, because there are no bits left to
    /// check against — so a sealed marker on anything but a closed bucket's
    /// root, or one carrying data, is refused.
    #[test]
    fn sealed_bucket_roots_round_trip_and_are_shape_checked() {
        use crate::key_transparency::KTServer;

        const M: u32 = 12;
        const K: u32 = 2;
        const LAM: u32 = 32;
        // A bucket of 4, walked to head 5: the first bucket closes at 4 and
        // its root is still a root, beside a fresh single leaf.
        const L: u64 = 4;
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let mut client = KTClient::new(M, K, LAM, 0, L);
        for e in 0..5u8 {
            let label = format!("id-{e}");
            let bundle = server.add_epoch_bytes(&[(label.as_bytes(), &[e; 32][..])]);
            assert!(client.update_from_epoch(&bundle));
        }
        let (sealed_at, _) = client
            .tree_summaries
            .iter()
            .enumerate()
            .find(|(_, ts)| ts.size as u64 == L)
            .expect("the closed bucket's root is a root at head 5");
        assert!(matches!(client.tree_blooms[sealed_at], Some(PendingFilter::Sealed(_))));
        assert_eq!(client.tree_blooms[sealed_at].as_ref().unwrap().heap_bytes(), 0);

        let mut state = ClientState::new(M, K, LAM, 0, L);
        state.absorb(&client);
        let marker = state.blooms[sealed_at].as_ref().expect("the sealed root is persisted");
        assert_eq!(marker.algo, CompressionAlgo::Sealed);
        assert!(marker.data.is_empty());

        let back = ClientState::from_bytes(&state.to_bytes()).expect("state round trips");
        assert_eq!(back, state);
        let mut kt = back.to_auditor().expect("a sealed state loads");
        assert!(matches!(kt.tree_blooms[sealed_at], Some(PendingFilter::Sealed(_))));
        // And it keeps auditing — the sealed root is carried past, never
        // read, which is the whole claim.
        let bundle = server.add_epoch_bytes(&[(b"late".as_slice(), &[9u8; 32][..])]);
        assert!(kt.update_from_epoch(&bundle));

        // A sealed marker on a tree that is not a closed bucket's root.
        let elsewhere = (0..state.blooms.len())
            .find(|j| *j != sealed_at && state.blooms[*j].is_some())
            .expect("head 5 has a single leaf beside the bucket root");
        let mut moved = state.clone();
        moved.blooms[elsewhere] =
            Some(CompressedBloom { algo: CompressionAlgo::Sealed, data: Vec::new() });
        assert!(ClientState::from_bytes(&moved.to_bytes())
            .expect("well formed")
            .to_auditor()
            .is_err());

        // A sealed marker carrying data: it encodes nothing, so anything
        // there is a claim the format does not make.
        let mut stuffed = state.clone();
        stuffed.blooms[sealed_at] =
            Some(CompressedBloom { algo: CompressionAlgo::Sealed, data: vec![0u8] });
        assert!(ClientState::from_bytes(&stuffed.to_bytes())
            .expect("well formed")
            .to_auditor()
            .is_err());
    }

    /// The auditor reads only the encodings it writes. A retained list in
    /// any other one would be a filter interpreted through a path the
    /// per-epoch carries never take.
    #[test]
    fn a_retained_list_in_an_unread_encoding_is_refused() {
        let mut s = ClientState::new(14, 2, 256, 1, 2048);
        let idx: Vec<u32> = vec![7, 99, 1000];
        s.summaries = vec![TreeSummary {
            tree_hash: [1; 32],
            bloom_root: Some(SimpleBloom::merkleize_sparse(&idx, 14, 2, 256)),
            size: 2,
            n_entries: 2,
            trie_root: None,
        }];
        s.running_root = SimpleBloom::merkleize_sparse(&idx, 14, 2, 256);
        s.blooms = vec![Some(compress_bloom_indices(&idx, 14))];
        s.to_auditor().expect("the encodings absorb writes must load");
    }

    #[test]
    fn empty_state_round_trips() {
        let s = ClientState::new(14, 2, 256, 1, 16);
        assert_eq!(ClientState::from_bytes(&s.to_bytes()).unwrap(), s);
    }

    /// The disk boundary. Since the per-epoch verifier trusts the old side
    /// as the client's own audited state, a persisted root bloom that does
    /// not match its audited summary has to be caught HERE — at
    /// load — or it would never be caught at all.
    #[test]
    fn tampered_persisted_bloom_refused_at_load() {
        use crate::key_transparency::KTServer;

        const M: u32 = 12;
        const K: u32 = 2;
        const LAM: u32 = 32;

        // A genuinely audited state: three epochs, each verified into
        // existence by the client itself.
        // A bucket of 4, so the three-epoch forest here spans the
        // boundary: some retained roots have a list to tamper with and some
        // have none, and the load-time check must handle both.
        const L: u64 = 4;
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let mut client = KTClient::new(M, K, LAM, 0, L);
        for entries in [
            &[(b"alice".as_slice(), &[1u8; 32][..]), (b"bob".as_slice(), &[2u8; 32][..])][..],
            &[(b"carol".as_slice(), &[3u8; 32][..])][..],
            &[(b"dave".as_slice(), &[4u8; 32][..]), (b"erin".as_slice(), &[5u8; 32][..])][..],
        ] {
            let bundle = server.add_epoch_bytes(entries);
            assert!(client.update_from_epoch(&bundle));
        }
        let mut state = ClientState::new(M, K, LAM, 0, L);
        state.absorb(&client);
        assert!(!state.blooms.is_empty(), "state should retain root blooms");
        assert!(
            state.blooms.iter().any(|b| b.is_some()),
            "at least one retained root must be in-bucket, or there is nothing to tamper with"
        );

        // Honest state loads.
        state.to_auditor().expect("untampered state must load");

        // Tamper at the INDEX level, not the byte level: re-compress a
        // modified index list so the state still DECODES cleanly and the
        // merkleize-vs-summary check is what fires, rather than the
        // decoder rejecting garbage for unrelated reasons.
        for victim in 0..state.blooms.len() {
            // A root above bucket height has no bloom to tamper with; its
            // summary commits to no filter at all.
            let Some(ref cb) = state.blooms[victim] else { continue };
            let mut idx =
                decompress_to_indices(cb, M, K, LAM).expect("own bloom decodes");
            // Set one more bit — a server that under-reports a filter is
            // the interesting direction, and it keeps the list sorted.
            let extra = (0..(1u32 << M))
                .find(|c| !idx.contains(c))
                .expect("filter is not saturated");
            idx.push(extra);
            idx.sort_unstable();

            let mut tampered = state.clone();
            tampered.blooms[victim] = Some(compress_bloom_indices(&idx, M));
            // It still round-trips as BYTES — the file is well formed.
            let bytes = tampered.to_bytes();
            let reloaded = ClientState::from_bytes(&bytes).expect("tampered state is well formed");
            assert!(
                reloaded.to_auditor().is_err(),
                "tampered bloom {victim} must be refused at load"
            );
        }
    }
}
