//! The axum layer end to end over loopback.
//!
//! The point of these tests is that HTTP adds *transport only*: every
//! response body is byte-identical to what the in-process service layer
//! produces, and a `KTClient` that has audited the epoch chain — fetched
//! over HTTP — verifies each one. The ingest path is driven the same way
//! a real client drives it: `POST /v1/update`, then an epoch tick.

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use merkle_bloom::key_transparency::KTClient;
use merkle_bloom::server::http::{router, App, HttpConfig};
use merkle_bloom::server::wire::{
    decode, encode, to_hex, BundlesResponse, CommitAck, Head, LookupResponse, MonitorResponse,
    SnapshotResponse, UpdateAck, UpdateRequest, Wire,
};
use merkle_bloom::server::KtService;
use merkle_bloom::store::epoch_log::deserialize_bundle;
use merkle_bloom::store::{StoreConfig, TierPolicy};
use merkle_bloom::vrf::PublicKey;

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf — pinned small-but-multi, like the service tests, so
/// the HTTP fixture drives a store whose two coordinate spaces differ.
const CAP: u32 = 3;
/// Leaves per bucket.
const L: u64 = 4;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-http", name)
}

fn config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(CAP)
        .with_bucket_leaves(L)
        // Floors at bucket height (log2 L = 2): above it no node carries a
        // filter, and open refuses a policy with nothing at or below it.
        .with_min_meta_level(2)
        .with_tiers(TierPolicy::full_coverage(2, 6, 3))
}

/// The config opens. Not an HTTP test, so it runs where loopback is
/// blocked — every other test here skips there, which is how a config
/// that open refuses went unnoticed until the box ran this file.
#[test]
fn config_opens() {
    let dir = test_dir("config_opens");
    let _ = std::fs::remove_dir_all(&dir);
    KtService::open(&dir, config()).expect("the test config must open");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The end-to-end test's ingest loop, in process: the same config, ops
/// and cap-sized commits through `submit` + `commit_pending`, with no
/// HTTP in between. Runs where loopback is blocked, so a service-level
/// cause of an HTTP failure shows on a laptop and not only on the box.
#[test]
fn in_process_ingest_mirrors_the_http_commit_sequence() {
    let dir = test_dir("in-process");
    let service = KtService::open(&dir, config()).expect("open");
    let mut n_commits = 0u64;
    for e in 0..3usize {
        let mut ops = Vec::new();
        for i in 0..12usize {
            let id = if e > 0 && i % 3 == 0 { i } else { e * 12 + i };
            ops.push((label_of(id), value_of(e, i)));
        }
        for chunk in common::chunk_for_cap(&ops, CAP) {
            for (label, value) in &chunk {
                service.submit(label, value).expect("submit");
            }
            // The real clock, as the HTTP handler passes it.
            let ts = merkle_bloom::server::http::unix_seconds();
            let info = service.commit_pending(ts).expect("commit").expect("queue was not empty");
            n_commits += 1;
            assert_eq!(info.epoch, n_commits, "commit {n_commits} answered epoch {}", info.epoch);
            assert_eq!(service.head().epoch, info.epoch);
        }
    }
}

fn label_of(id: usize) -> Vec<u8> {
    let mut l = vec![0x80 | (id % 64) as u8];
    l.extend_from_slice(&blake3::hash(format!("http-label-{id}").as_bytes()).as_bytes()[..15]);
    l
}

fn value_of(epoch: usize, id: usize) -> Vec<u8> {
    blake3::hash(format!("http-value-{epoch}-{id}").as_bytes())
        .as_bytes()
        .to_vec()
}

/// A running server: the app (owning the prover threads), its address,
/// and a graceful-shutdown trigger.
struct Server {
    addr: SocketAddr,
    service: Arc<KtService>,
    _app: Arc<App>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    joiner: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn start(dir: &Path, workers: usize, queue_depth: usize) -> Server {
        let service = Arc::new(KtService::open(dir, config()).expect("open service"));
        let app = App::new(
            Arc::clone(&service),
            HttpConfig { workers, queue_depth, allow_admin: true },
        );
        let (addr_tx, addr_rx) = std::sync::mpsc::channel();
        let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel();
        let serve_app = Arc::clone(&app);
        let joiner = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("runtime");
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind");
                addr_tx.send(listener.local_addr().expect("addr")).expect("send addr");
                axum::serve(listener, router(serve_app))
                    .with_graceful_shutdown(async {
                        let _ = shutdown_rx.await;
                    })
                    .await
                    .expect("serve");
            });
        });
        let addr = addr_rx.recv().expect("server address");
        Server {
            addr,
            service,
            _app: app,
            shutdown: Some(shutdown),
            joiner: Some(joiner),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(s) = self.shutdown.take() {
            let _ = s.send(());
        }
        if let Some(j) = self.joiner.take() {
            let _ = j.join();
        }
    }
}

/// Loopback binding is not available in every sandbox (and a remote VM may
/// not allow it). The HTTP tests skip rather than fail there — the
/// in-process service tests cover the same proving and verification
/// logic, and `FMN_SKIP_HTTP_TESTS=1` forces the skip.
fn loopback_available() -> bool {
    if std::env::var_os("FMN_SKIP_HTTP_TESTS").is_some() {
        eprintln!("skipping HTTP test: FMN_SKIP_HTTP_TESTS is set");
        return false;
    }
    match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(_) => true,
        Err(e) => {
            eprintln!("skipping HTTP test: cannot bind loopback ({e})");
            false
        }
    }
}

/// An HTTP agent that reports statuses instead of turning them into errors.
fn new_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .into()
}

fn get(agent: &ureq::Agent, url: &str) -> (u16, Vec<u8>) {
    let mut resp = agent.get(url).call().expect("GET");
    let status = resp.status().as_u16();
    let mut body = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut body)
        .expect("read body");
    (status, body)
}

fn post(agent: &ureq::Agent, url: &str, body: &[u8]) -> (u16, Vec<u8>) {
    let mut resp = agent.post(url).send(body).expect("POST");
    let status = resp.status().as_u16();
    let mut out = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut out)
        .expect("read body");
    (status, out)
}

fn get_msg<T: Wire>(agent: &ureq::Agent, url: &str) -> T {
    let (status, body) = get(agent, url);
    assert_eq!(status, 200, "GET {url} -> {status}");
    decode::<T>(&body, L).unwrap_or_else(|e| panic!("decode {url}: {e}"))
}


/// Submit `ops` over HTTP and commit them in cap-sized chunks (one
/// commit is one leaf); returns each chunk's ack with the ops it holds.
fn ingest_chunks(
    agent: &ureq::Agent,
    s: &Server,
    ops: &[(Vec<u8>, Vec<u8>)],
) -> Vec<(CommitAck, Vec<(Vec<u8>, Vec<u8>)>)> {
    let mut out = Vec::new();
    for chunk in common::chunk_for_cap(ops, CAP) {
        for (label, value) in &chunk {
            let req = UpdateRequest { label: label.clone(), value: value.clone() };
            let (status, body) = post(agent, &s.url("/v1/update"), &encode(&req).expect("encode"));
            assert_eq!(status, 202, "update should be accepted, not committed");
            let _ack: UpdateAck = decode(&body, L).expect("decode ack");
        }
        let (status, body) = post(agent, &s.url("/v1/admin/commit"), &[]);
        assert_eq!(status, 200);
        out.push((decode::<CommitAck>(&body, L).expect("decode commit ack"), chunk));
    }
    out
}

/// [`ingest_chunks`], returning the last commit's ack.
fn ingest(agent: &ureq::Agent, s: &Server, ops: &[(Vec<u8>, Vec<u8>)]) -> CommitAck {
    ingest_chunks(agent, s, ops).pop().expect("at least one op").0
}

#[test]
fn http_serves_verifiable_proofs_identical_to_the_service() {
    if !loopback_available() {
        return;
    }
    let dir = test_dir("end-to-end");
    let s = Server::start(&dir, 3, 64);
    let agent = new_agent();

    assert_eq!(get(&agent, &s.url("/healthz")).1, b"ok\n");

    // Three logical epochs of ops, ingested over HTTP in cap-sized
    // commits.
    let mut labels: Vec<Vec<u8>> = Vec::new();
    let mut latest: std::collections::HashMap<Vec<u8>, (Vec<u8>, u64)> = Default::default();
    let mut n_commits = 0u64;
    for e in 0..3usize {
        let mut ops = Vec::new();
        for i in 0..12usize {
            let id = if e > 0 && i % 3 == 0 { i } else { e * 12 + i };
            let label = label_of(id);
            if !labels.contains(&label) {
                labels.push(label.clone());
            }
            ops.push((label, value_of(e, i)));
        }
        // Every chunk is one commit, acknowledged with its own epoch; the
        // head, read after the whole logical epoch went in, is the last
        // commit's. (Reading it inside the loop compared every ack with
        // the final head, which failed on the box: head 4, ack 1.)
        let acks = ingest_chunks(&agent, &s, &ops);
        for (ack, chunk) in &acks {
            n_commits += 1;
            assert_eq!(ack.epoch, n_commits, "logical epoch {e}");
            assert_eq!(ack.n_ops as usize, chunk.len());
            for (label, value) in chunk {
                latest.insert(label.clone(), (value.clone(), ack.epoch));
            }
        }
        let last = &acks.last().expect("at least one chunk").0;
        let head: Head = get_msg(&agent, &s.url("/v1/head"));
        assert_eq!(head.epoch, last.epoch);
        assert_eq!(head.root, last.root);
        assert_eq!(head.n_leaves, last.n_leaves);
    }

    // A client audits the epoch chain over HTTP, then verifies answers
    // against its own state.
    let head: Head = get_msg(&agent, &s.url("/v1/head"));
    let mut client = KTClient::new(M, K, LAM, CAP, L);
    let bundles: BundlesResponse =
        get_msg(&agent, &s.url(&format!("/v1/audit?from=1&to={}", head.epoch)));
    assert_eq!(bundles.bundles.len(), head.epoch as usize);
    for (epoch, blob) in &bundles.bundles {
        let bundle = deserialize_bundle(blob).expect("bundle decodes");
        assert_eq!(bundle.epoch, *epoch);
        assert!(client.update_from_epoch(&bundle), "audit failed at epoch {epoch}");
        // The single-bundle endpoint serves the same bytes.
        let (status, raw) = get(&agent, &s.url(&format!("/v1/epochs/{epoch}/bundle")));
        assert_eq!(status, 200);
        assert_eq!(&raw, blob, "single-bundle endpoint diverged");
    }
    assert_eq!(client.current_root, Some(head.root));
    assert_eq!(client.current_epoch, head.epoch);

    // A trust-on-first-use client asks once instead of walking the chain,
    // and must land on exactly what the audit above derived.
    let snap: SnapshotResponse = get_msg(&agent, &s.url("/v1/snapshot"));
    let mut tofu = KTClient::new(M, K, LAM, CAP, L);
    assert!(tofu.adopt_head(snap.epoch, &snap.root, snap.summaries, &snap.running_root));
    assert_eq!(tofu.current_epoch, client.current_epoch);
    assert_eq!(tofu.current_root, client.current_root);
    assert_eq!(tofu.tree_summaries, client.tree_summaries);

    // The snapshot names the VRF key and bucket size answers verify under.
    let pk = PublicKey(snap.vrf_pk);
    assert_eq!(snap.bucket_leaves, L);

    for label in &labels {
        let (value, epoch) = latest.get(label).expect("known label");
        let hex = to_hex(label);

        let resp: LookupResponse = get_msg(&agent, &s.url(&format!("/v1/lookup/{hex}")));
        assert_eq!(&resp.id, label);
        assert_eq!(&resp.value, value);
        assert_eq!(resp.proof.claimed_position(head.epoch), Some(*epoch - 1));
        assert_eq!(
            tofu.verify_bucketed_lookup_bytes(label, &resp.proof, &pk, L),
            Some((value.clone(), *epoch - 1)),
            "adopted client failed to verify an HTTP lookup"
        );
        assert_eq!(
            client.verify_bucketed_lookup_bytes(label, &resp.proof, &pk, L),
            Some((value.clone(), *epoch - 1)),
            "HTTP lookup failed anchored verification"
        );
        // Byte-identical to the in-process service answer.
        let direct = s.service.lookup(label).expect("in-process lookup");
        assert_eq!(
            encode(&resp).unwrap(),
            encode(&direct).unwrap(),
            "HTTP body differs from the in-process response"
        );

        // From the position after the entry (`epoch` = p + 1): unchanged.
        let mon: MonitorResponse =
            get_msg(&agent, &s.url(&format!("/v1/monitor/{hex}?since={epoch}")));
        assert_eq!(mon.since, *epoch);
        assert_eq!(&mon.id, label);
        assert!(
            client.verify_bucketed_monitor_bytes(label, *epoch, &mon.proof, &pk, L),
            "HTTP monitor failed anchored verification"
        );
        let direct = s
            .service
            .monitor(label, *epoch)
            .expect("in-process monitor")
            .unchanged()
            .expect("nothing at or past p + 1");
        assert_eq!(encode(&mon).unwrap(), encode(&direct).unwrap());
    }

    // A label with a newer entry cannot be proved absent: monitoring
    // answers 409 with the change and its bucketed lookup proof.
    let changed_label = labels
        .iter()
        .find(|l| latest.get(*l).map(|(_, e)| *e) > Some(1))
        .cloned()
        .expect("some label was updated after epoch 1");
    let (new_value, new_epoch) = latest.get(&changed_label).unwrap().clone();
    let (status, body) = get(
        &agent,
        &s.url(&format!(
            "/v1/monitor/{}?since={}",
            to_hex(&changed_label),
            new_epoch - 1
        )),
    );
    assert_eq!(status, 409, "a changed label must not answer 200");
    let change: LookupResponse = decode(&body, L).expect("change notice decodes");
    assert_eq!(change.value, new_value);
    assert_eq!(change.id, changed_label);
    assert_eq!(
        client.verify_bucketed_lookup_bytes(&changed_label, &change.proof, &pk, L),
        Some((new_value.clone(), new_epoch - 1)),
        "change notice failed anchored verification"
    );

    // Absent label: monitoring from 0 answers with a proof, lookup 404s.
    let absent = label_of(9_999);
    let hex = to_hex(&absent);
    let (status, _) = get(&agent, &s.url(&format!("/v1/lookup/{hex}")));
    assert_eq!(status, 404);
    let mon: MonitorResponse = get_msg(&agent, &s.url(&format!("/v1/monitor/{hex}?since=0")));
    assert_eq!(mon.since, 0);
    assert!(client.verify_bucketed_monitor_bytes(&absent, 0, &mon.proof, &pk, L));
    // A bound past the head is a bad request, not a vacuous proof.
    let (status, _) =
        get(&agent, &s.url(&format!("/v1/monitor/{hex}?since={}", head.epoch + 1)));
    assert_eq!(status, 400, "since > head must be refused");
    let (status, _) = get(&agent, &s.url(&format!("/v1/monitor/{hex}?since={}", head.epoch)));
    assert_eq!(status, 200, "since == head is vacuous and true");
}

#[test]
fn http_rejects_malformed_requests() {
    if !loopback_available() {
        return;
    }
    let dir = test_dir("errors");
    let s = Server::start(&dir, 2, 16);
    let agent = new_agent();

    // Nothing committed yet: queries have nothing to anchor to.
    let label = label_of(1);
    let hex = to_hex(&label);
    assert_eq!(get(&agent, &s.url(&format!("/v1/lookup/{hex}"))).0, 503);

    ingest(&agent, &s, &[(label.clone(), value_of(0, 1))]);
    assert_eq!(get(&agent, &s.url(&format!("/v1/lookup/{hex}"))).0, 200);

    // Bad hex, wrong label width, bad query params.
    assert_eq!(get(&agent, &s.url("/v1/lookup/zzzz")).0, 400);
    assert_eq!(get(&agent, &s.url("/v1/lookup/abcd")).0, 400);
    assert_eq!(get(&agent, &s.url(&format!("/v1/monitor/{hex}?since=soon"))).0, 400);
    assert_eq!(get(&agent, &s.url("/v1/audit?from=x")).0, 400);
    assert_eq!(get(&agent, &s.url("/v1/audit?from=9&to=2")).0, 400);

    // Update bodies: not a wire message, wrong message kind, bad sizes.
    assert_eq!(post(&agent, &s.url("/v1/update"), b"garbage").0, 400);
    let wrong_kind = encode(&Head {
        epoch: 1,
        root: [0; 32],
        n_leaves: 1,
        n_entries: 1,
        n_trees: 1,
        m: M,
        k: K,
        lam: LAM,
        bucket_leaves: L,
        running_root: [0; 32],
    })
    .unwrap();
    assert_eq!(post(&agent, &s.url("/v1/update"), &wrong_kind).0, 400);
    let short = UpdateRequest { label: b"short".to_vec(), value: value_of(0, 0) };
    assert_eq!(post(&agent, &s.url("/v1/update"), &encode(&short).unwrap()).0, 400);

    // Unknown epoch.
    assert_eq!(get(&agent, &s.url("/v1/epochs/99/bundle")).0, 404);

    // Metrics report the traffic.
    let (status, body) = get(&agent, &s.url("/metrics"));
    assert_eq!(status, 200);
    let text = String::from_utf8(body).expect("metrics are utf-8");
    for key in [
        "fmn_head_epoch",
        "fmn_leaves",
        "fmn_prover_workers",
        "fmn_lookup_total{result=\"ok\"}",
        "fmn_lookup_total{result=\"client_error\"}",
        "fmn_lookup_latency_micros{quantile=\"0.99\"}",
        "fmn_monitor_latency_micros_count",
        "fmn_requests_shed_total",
    ] {
        assert!(text.contains(key), "metrics missing {key}:\n{text}");
    }
    // The malformed lookups above are the caller's fault, not the
    // server's: exactly one legitimate lookup succeeded, the wrong-width
    // one is a client error, and the pre-commit one is a server-side
    // "unavailable". Nothing here is an I/O or prover failure.
    assert!(text.contains("fmn_lookup_total{result=\"ok\"} 1"), "{text}");
    assert!(text.contains("fmn_lookup_total{result=\"client_error\"} 1"), "{text}");
    assert!(text.contains("fmn_lookup_total{result=\"server_error\"} 1"), "{text}");
}

/// Concurrent clients keep getting verifiable answers, and every request
/// is either served or explicitly shed — never silently dropped.
#[test]
fn concurrent_requests_stay_correct() {
    if !loopback_available() {
        return;
    }
    let dir = test_dir("concurrent");
    let s = Server::start(&dir, 3, 8);
    let agent = new_agent();

    let ops: Vec<(Vec<u8>, Vec<u8>)> =
        (0..24).map(|i| (label_of(i), value_of(0, i))).collect();
    ingest(&agent, &s, &ops);

    let head: Head = get_msg(&agent, &s.url("/v1/head"));
    let mut client = KTClient::new(M, K, LAM, CAP, L);
    let bundles: BundlesResponse =
        get_msg(&agent, &s.url(&format!("/v1/audit?from=1&to={}", head.epoch)));
    for (_, blob) in &bundles.bundles {
        assert!(client.update_from_epoch(&deserialize_bundle(blob).unwrap()));
    }
    let client = Arc::new(client);
    let snap: SnapshotResponse = get_msg(&agent, &s.url("/v1/snapshot"));
    let pk = PublicKey(snap.vrf_pk);

    let base = s.url("");
    let mut threads = Vec::new();
    for t in 0..6 {
        let base = base.clone();
        let client = Arc::clone(&client);
        let ops = ops.clone();
        threads.push(std::thread::spawn(move || {
            let agent = new_agent();
            let (mut ok, mut shed) = (0usize, 0usize);
            for i in 0..12 {
                let (label, value) = &ops[(t * 7 + i * 5) % ops.len()];
                let url = format!("{base}/v1/lookup/{}", to_hex(label));
                let (status, body) = get(&agent, &url);
                match status {
                    200 => {
                        let resp: LookupResponse = decode(&body, L).expect("decode");
                        assert_eq!(&resp.value, value);
                        assert_eq!(
                            client.verify_bucketed_lookup_bytes(label, &resp.proof, &pk, L).map(|(v, _)| v),
                            Some(value.clone()),
                            "concurrent lookup failed verification"
                        );
                        ok += 1;
                    }
                    503 => shed += 1,
                    other => panic!("unexpected status {other}"),
                }
            }
            (ok, shed)
        }));
    }
    let mut total_ok = 0;
    for t in threads {
        let (ok, _shed) = t.join().expect("worker thread");
        total_ok += ok;
    }
    assert!(total_ok > 0, "every concurrent request was shed");
}
