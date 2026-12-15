//! The verifying client, library and CLI.
//!
//! The client is only interesting if it refuses bad answers, so these
//! tests cover both directions: the happy path (init → update → lookup →
//! monitor, every answer verified against audited state) and the
//! anchoring discipline (a client audited against one server must not
//! accept another server's answers, however well-formed).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use merkle_bloom::client::{ClientError, ClientState, MonitorVerdict, VerifyingClient};
use merkle_bloom::server::http::{router, App, HttpConfig};
use merkle_bloom::server::wire::to_hex;
use merkle_bloom::server::KtService;
use merkle_bloom::store::{StoreConfig, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf, pinned on BOTH sides: the server's store and every
/// client that audits it. A client at a different cap rebuilds each
/// epoch's leaves with the wrong shape and rejects the extension proof.
/// 0 is also `fmn_client`'s default, which the CLI test relies on.
const CAP: u32 = 0;
/// Leaves per bucket. Small, so the short forests these tests
/// build still cross bucket height and the client audits both node forms.
const L: u64 = 4;

mod common;

fn test_dir(name: &str) -> PathBuf {
    let dir = common::scratch_dir("test-client", name);
    std::fs::create_dir_all(&dir).expect("create test dir");
    dir
}

fn config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_bucket_leaves(L)
        .with_max_entries_per_leaf(CAP)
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
    std::fs::create_dir_all(&dir).expect("create test dir");
    KtService::open(&dir, config()).expect("the test config must open");
    let _ = std::fs::remove_dir_all(&dir);
}

fn label_of(tag: &str, id: usize) -> Vec<u8> {
    blake3::hash(format!("cli-label-{tag}-{id}").as_bytes()).as_bytes()[..16].to_vec()
}

fn value_of(tag: &str, id: usize) -> Vec<u8> {
    blake3::hash(format!("cli-value-{tag}-{id}").as_bytes())
        .as_bytes()
        .to_vec()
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

/// A server with a fast epoch ticker, so `--wait` resolves quickly.
struct Server {
    addr: SocketAddr,
    service: Arc<KtService>,
    _app: Arc<App>,
    stop: Arc<AtomicBool>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    joiner: Option<std::thread::JoinHandle<()>>,
    ticker: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn start(dir: &Path) -> Server {
        let service = Arc::new(KtService::open(dir, config()).expect("open service"));
        let app = App::new(
            Arc::clone(&service),
            HttpConfig { workers: 2, queue_depth: 64, allow_admin: true },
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
                addr_tx.send(listener.local_addr().unwrap()).expect("addr");
                axum::serve(listener, router(serve_app))
                    .with_graceful_shutdown(async {
                        let _ = shutdown_rx.await;
                    })
                    .await
                    .expect("serve");
            });
        });
        let stop = Arc::new(AtomicBool::new(false));
        let ticker = {
            let service = Arc::clone(&service);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    let _ = service.commit_pending(0);
                }
            })
        };
        Server {
            addr: addr_rx.recv().expect("server address"),
            service,
            _app: app,
            stop,
            shutdown: Some(shutdown),
            joiner: Some(joiner),
            ticker: Some(ticker),
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Commit one epoch directly (bypassing the queue).
    fn commit(&self, ops: &[(Vec<u8>, Vec<u8>)]) {
        self.service.commit_epoch(ops, 0).expect("commit epoch");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.ticker.take() {
            let _ = t.join();
        }
        if let Some(s) = self.shutdown.take() {
            let _ = s.send(());
        }
        if let Some(j) = self.joiner.take() {
            let _ = j.join();
        }
    }
}

#[test]
fn client_library_audits_verifies_and_pins() {
    if !loopback_available() {
        return;
    }
    let root = test_dir("library");
    let store = root.join("store");
    let state = root.join("state");
    let s = Server::start(&store);

    let ops: Vec<(Vec<u8>, Vec<u8>)> = (0..20)
        .map(|i| (label_of("lib", i), value_of("lib", i)))
        .collect();
    s.commit(&ops[..12]);
    s.commit(&ops[12..]);

    let mut client = VerifyingClient::open(&state, &s.url(), M, K, LAM, CAP, L).expect("open client");
    assert_eq!(client.state().epoch, 0);
    assert_eq!(client.sync().expect("sync"), 2);
    assert_eq!(client.state().root, Some(s.service.head().root));

    // Verified lookup of an existing entry.
    let (label, value) = &ops[3];
    let entry = client.lookup(label).expect("lookup").expect("present");
    assert_eq!(&entry.value, value);
    assert_eq!(entry.entry_epoch, 1);
    assert_eq!(entry.audited_epoch, 2);

    // Absent labels: the 404 is followed by `monitor(label, 0)`, so `None`
    // is a PROVEN absence; the explicit monitor verifies too.
    let absent = label_of("lib", 999);
    assert!(client.lookup(&absent).expect("lookup absent").is_none());
    assert!(matches!(
        client.monitor(&absent, 0).expect("absence verifies"),
        MonitorVerdict::Unchanged { since: 0, .. }
    ));
    // The client never asks past its audited head.
    let audited = client.state().epoch;
    assert!(matches!(client.monitor(&absent, audited + 1), Err(ClientError::Usage(_))));

    // Register through the client, wait for the tick, confirm and watch.
    let (mine, my_value) = (label_of("lib", 500), value_of("lib", 500));
    let ack = client.update(&mine, &my_value).expect("update");
    client
        .wait_past_epoch(ack.head_epoch, std::time::Duration::from_secs(10))
        .expect("epoch ticks");
    let confirmed = client.confirm_update(&mine, &my_value).expect("confirm");
    assert_eq!(confirmed.value, my_value);
    let p = confirmed.position();
    let watch = client.state().watches.get(&mine).cloned().expect("watched");
    assert_eq!((watch.value.clone(), watch.position, watch.monitored_from), (my_value.clone(), p, p + 1));

    // Monitoring from p + 1: unchanged, and the mark advances to the head
    // the proof verified against.
    match client.monitor_watch(&mine).expect("monitoring my own entry verifies") {
        MonitorVerdict::Unchanged { since, head } => {
            assert_eq!(since, p + 1);
            assert_eq!(head, client.state().epoch);
            assert_eq!(client.state().watches[&mine].monitored_from, head.max(p + 1));
        }
        MonitorVerdict::Changed(e) => panic!("my own entry reported as a change: {e:?}"),
    }

    // Someone else overwrites the label. There is no absence proof to be
    // had, so the server must prove the change instead — and the client
    // verifies that proof before believing the alarm. The value is not the
    // watched one: a hijack.
    let hijacked = value_of("lib", 501);
    let mark = client.state().watches[&mine].monitored_from;
    s.commit(&[(mine.clone(), hijacked.clone())]);
    match client.monitor_watch(&mine).expect("change notice verifies") {
        MonitorVerdict::Changed(entry) => {
            assert_eq!(entry.value, hijacked);
            assert_ne!(entry.value, client.state().watches[&mine].value, "a hijack");
            assert_eq!(entry.entry_epoch, client.state().epoch);
            assert!(entry.position() > p);
        }
        MonitorVerdict::Unchanged { .. } => panic!("overwrite reported as unchanged"),
    }
    // A change does not move the mark: the alarm repeats until handled.
    assert_eq!(client.state().watches[&mine].monitored_from, mark);
    assert!(matches!(client.monitor_watch(&mine), Ok(MonitorVerdict::Changed(_))));

    // State survives a restart: reopening reads the audited head + watches.
    let reopened = ClientState::load_or_new(&state, M, K, LAM, CAP, L).expect("reload");
    assert_eq!(reopened.epoch, client.state().epoch);
    assert_eq!(reopened.watches, client.state().watches);
}

/// A client audited against one server must not accept another's answers,
/// even though both are internally consistent.
#[test]
fn audited_state_does_not_transfer_between_servers() {
    if !loopback_available() {
        return;
    }
    let root = test_dir("anchoring");
    let a = Server::start(&root.join("store-a"));
    let b = Server::start(&root.join("store-b"));
    let state = root.join("state");

    let ops_a: Vec<(Vec<u8>, Vec<u8>)> =
        (0..10).map(|i| (label_of("a", i), value_of("a", i))).collect();
    let ops_b: Vec<(Vec<u8>, Vec<u8>)> =
        (0..10).map(|i| (label_of("b", i), value_of("b", i))).collect();
    a.commit(&ops_a);
    b.commit(&ops_b);
    // Server B is one epoch ahead, so the client tries to audit forward
    // rather than seeing an obvious rollback.
    b.commit(&ops_b);

    let mut client = VerifyingClient::open(&state, &a.url(), M, K, LAM, CAP, L).expect("open");
    client.sync().expect("audit server A");
    let audited_root = client.state().root;

    let mut crossed = VerifyingClient::open(&state, &b.url(), M, K, LAM, CAP, L).expect("open on B");
    let err = crossed.sync().expect_err("server B's chain must not extend A's");
    assert!(
        matches!(err, merkle_bloom::client::ClientError::Verify(_)),
        "expected a verification failure, got {err}"
    );
    // The failed audit must not have overwritten the client's state.
    let on_disk = ClientState::load_or_new(&state, M, K, LAM, CAP, L).expect("reload");
    assert_eq!(on_disk.root, audited_root);
}

/// The CLI itself: real binary, real HTTP, real state directory.
#[test]
fn cli_end_to_end() {
    if !loopback_available() {
        return;
    }
    let root = test_dir("cli");
    let store = root.join("store");
    let state = root.join("state");
    let s = Server::start(&store);
    let ops: Vec<(Vec<u8>, Vec<u8>)> = (0..8)
        .map(|i| (label_of("cli", i), value_of("cli", i)))
        .collect();
    s.commit(&ops);

    let run = |args: &[&str]| -> (bool, i32, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_fmn_client"))
            .args([
                "--dir",
                state.to_str().unwrap(),
                "--server",
                &s.url(),
                "--m",
                &M.to_string(),
                "--k",
                &K.to_string(),
                "--lam",
                &LAM.to_string(),
                // Committed parameters: the client's defaults are the
                // deployment's (2048-leaf buckets), and it refuses a server
                // that names different ones — so the test passes the store's.
                "--bucket-leaves",
                &L.to_string(),
                "--max-entries-per-leaf",
                &CAP.to_string(),
            ])
            .args(args)
            .output()
            .expect("run fmn_client");
        (
            out.status.success(),
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };

    let (ok, _, stdout, stderr) = run(&["init"]);
    assert!(ok, "init failed: {stderr}");
    assert!(stdout.contains("audited epoch 0 -> 1"), "{stdout}");

    let (ok, _, stdout, stderr) = run(&["status"]);
    assert!(ok, "status failed: {stderr}");
    assert!(stdout.contains("audited epoch 1"), "{stdout}");

    let (label, value) = &ops[2];
    let (ok, _, stdout, stderr) = run(&["lookup", "--label", &to_hex(label)]);
    assert!(ok, "lookup failed: {stderr}");
    assert!(stdout.contains(&to_hex(value)), "{stdout}");
    assert!(stdout.contains("verified against audited epoch"), "{stdout}");

    // Register through the CLI and wait for the epoch tick.
    let mine = label_of("cli", 77);
    let my_value = value_of("cli", 77);
    let (ok, _, stdout, stderr) = run(&[
        "update",
        "--label",
        &to_hex(&mine),
        "--value",
        &to_hex(&my_value),
        "--wait",
        "--wait-secs",
        "20",
    ]);
    assert!(ok, "update failed: {stderr}");
    assert!(stdout.contains("verified: committed in epoch"), "{stdout}");

    let (ok, _, stdout, stderr) = run(&["monitor", "--label", &to_hex(&mine)]);
    assert!(ok, "monitor failed: {stderr}");
    assert!(stdout.contains("unchanged since position"), "{stdout}");

    // Absent label: the 404 is unproven, absence since epoch 0 is proven.
    let absent = to_hex(&label_of("cli", 4242));
    let (ok, _, stdout, stderr) = run(&["lookup", "--label", &absent]);
    assert!(ok, "absent lookup failed: {stderr}");
    assert!(stdout.contains("verified absent"), "{stdout}");

    // Usage errors are exit 1, not 2 (2 is reserved for the server lying).
    let (ok, code, _, _) = run(&["lookup", "--label", "not-hex"]);
    assert!(!ok);
    assert_eq!(code, 1);

    // Someone else overwrites the client's label — monitoring must
    // report the proven change and exit 3 so a cron job can alert.
    let hijacked = value_of("cli", 78);
    s.commit(&[(mine.clone(), hijacked.clone())]);
    let (ok, code, stdout, stderr) = run(&["monitor", "--label", &to_hex(&mine)]);
    assert!(!ok);
    assert_eq!(code, 3, "expected the changed-label exit: {stderr}{stdout}");
    assert!(stdout.contains("CHANGED (verified)"), "{stdout}");
    assert!(stdout.contains(&to_hex(&hijacked)), "{stdout}");
    assert!(stdout.contains("HIJACK"), "{stdout}");
}
