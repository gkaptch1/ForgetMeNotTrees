//! `fmn_client` — the verifying FMN key-transparency client.
//!
//! Every command audits the epoch chain forward from the client's own
//! state before doing anything else, and verifies every answer against
//! that state. Nothing the server says about roots, epochs, or leaf
//! counts is taken on faith.
//!
//! ```text
//! fmn_client --dir ~/.fmn --server http://localhost:8080 init
//! fmn_client --dir ~/.fmn update --label <32 hex> --value <64 hex> --wait
//! fmn_client --dir ~/.fmn lookup --label <32 hex>
//! fmn_client --dir ~/.fmn monitor --label <32 hex>
//! fmn_client --dir ~/.fmn status
//! ```
//!
//! Exit codes: 0 success, 1 usage/transport/server error, 2 VERIFICATION
//! FAILURE (the server misbehaved), 3 a monitored label CHANGED — proven,
//! not suspected, so a cron job can alert on it.

use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};
use merkle_bloom::client::{parse_hex, ClientError, MonitorVerdict, VerifyingClient};
use merkle_bloom::server::wire::to_hex;
use merkle_bloom::store::{LABEL_LEN, VALUE_LEN};

#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[derive(Parser, Debug)]
#[command(name = "fmn_client", about = "Verifying FMN key-transparency client")]
struct Args {
    /// Client state directory (audited head + this client's watches).
    #[arg(long)]
    dir: PathBuf,
    /// Server base URL.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    server: String,
    /// Bloom parameters — used only when creating fresh state.
    #[arg(long, default_value_t = 27)]
    m: u32,
    #[arg(long, default_value_t = 2)]
    k: u32,
    #[arg(long, default_value_t = 256)]
    lam: u32,
    /// The deployment's entries-per-leaf cap (0 = one leaf per epoch
    /// batch). Only used when no audited state exists yet.
    #[arg(long, default_value_t = 0)]
    max_entries_per_leaf: u32,
    /// The deployment's leaves per bucket (a power of two). Only
    /// used when no audited state exists yet; afterwards the state's own
    /// value is authoritative and a server naming a different one is
    /// refused.
    #[arg(long, default_value_t = merkle_bloom::store::DEFAULT_BUCKET_LEAVES)]
    bucket_leaves: u64,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Create state and audit the whole epoch chain from genesis.
    Init,
    /// Audit forward to the server's current head.
    Sync,
    /// Print the audited head and watched labels.
    Status,
    /// Register `label -> value` and (with --wait) verify it committed.
    Update {
        #[arg(long)]
        label: String,
        #[arg(long)]
        value: String,
        /// Wait for the next epoch, then verify the entry and watch it.
        #[arg(long)]
        wait: bool,
        /// How long to wait for the epoch tick.
        #[arg(long, default_value_t = 60)]
        wait_secs: u64,
    },
    /// Fetch and verify the current value for a label.
    Lookup {
        #[arg(long)]
        label: String,
    },
    /// Verify that no entry exists for an identity at any leaf position
    /// `>= --since` (0-based, inclusive; 0 proves "never registered").
    /// Defaults, for a watched identity, to where its last verified monitor
    /// left off (the position after the confirmed entry at first), and
    /// advances that mark on success.
    Monitor {
        #[arg(long)]
        label: String,
        #[arg(long)]
        since: Option<u64>,
    },
}

fn main() {
    let args = Args::parse();
    match run(&args) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(e @ ClientError::Verify(_)) => {
            eprintln!("fmn_client: {e}");
            std::process::exit(2);
        }
        Err(e) => {
            eprintln!("fmn_client: {e}");
            std::process::exit(1);
        }
    }
}

/// Returns the process exit code (0 unless a monitored label changed).
fn run(args: &Args) -> Result<i32, ClientError> {
    let mut client = VerifyingClient::open(
        &args.dir,
        &args.server,
        args.m,
        args.k,
        args.lam,
        args.max_entries_per_leaf,
        args.bucket_leaves,
    )?;

    match &args.command {
        Command::Init | Command::Sync => {
            let before = client.state().epoch;
            let epoch = client.sync()?;
            let root = client.state().root.map(|r| to_hex(&r)).unwrap_or_default();
            println!("audited epoch {before} -> {epoch}");
            println!("root {root}");
            println!("trees {}", client.state().summaries.len());
        }
        Command::Status => {
            let head = client.http().head()?;
            let s = client.state();
            println!("server        {}", client.http().base());
            println!("server epoch  {}", head.epoch);
            println!("audited epoch {}", s.epoch);
            if let Some(r) = s.root {
                println!("audited root  {}", to_hex(&r));
            }
            println!("trees         {}", s.summaries.len());
            println!(
                "leaves        {}",
                s.summaries.iter().map(|t| t.size as u64).sum::<u64>()
            );
            for (label, w) in &s.watches {
                println!(
                    "watch {} -> {} @ epoch {} (monitored from position {})",
                    to_hex(label),
                    to_hex(&w.value),
                    w.epoch(),
                    w.monitored_from
                );
            }
        }
        Command::Update { label, value, wait, wait_secs } => {
            let label = parse_hex("label", label, LABEL_LEN)?;
            let value = parse_hex("value", value, VALUE_LEN)?;
            let ack = client.update(&label, &value)?;
            println!("queued at head epoch {} ({} pending)", ack.head_epoch, ack.queued);
            if *wait {
                client.wait_past_epoch(ack.head_epoch, Duration::from_secs(*wait_secs))?;
                let entry = client.confirm_update(&label, &value)?;
                println!(
                    "verified: committed in epoch {} as the newest entry (audited through {})",
                    entry.entry_epoch, entry.audited_epoch
                );
            }
        }
        Command::Lookup { label } => {
            let label = parse_hex("label", label, LABEL_LEN)?;
            match client.lookup(&label)? {
                Some(entry) => {
                    println!("value {}", to_hex(&entry.value));
                    println!("entry epoch {}", entry.entry_epoch);
                    println!("verified against audited epoch {}", entry.audited_epoch);
                }
                // The client already followed the server's 404 with
                // `monitor(label, 0)`; `None` means that absence proof
                // verified (an equivocating server is an error).
                None => println!("verified absent: no entry in any epoch"),
            }
        }
        Command::Monitor { label, since } => {
            let label = parse_hex("label", label, LABEL_LEN)?;
            // On a watched identity with no explicit bound, ask from where
            // the last verified monitor left off (the position after the
            // confirmed entry at first) and advance that mark on success.
            let watched = client.state().watches.get(&label).cloned();
            let verdict = match (since, &watched) {
                (None, Some(_)) => client.monitor_watch(&label)?,
                (s, _) => client.monitor(&label, s.unwrap_or(0))?,
            };
            match verdict {
                MonitorVerdict::Unchanged { since, head } => match &watched {
                    Some(w) => println!(
                        "verified: {} still maps to {} — unchanged since position {since} \
                         (through head {head})",
                        to_hex(&label),
                        to_hex(&w.value),
                    ),
                    None => println!(
                        "verified: no entry for {} unchanged since position {since} \
                         (through head {head})",
                        to_hex(&label)
                    ),
                },
                MonitorVerdict::Changed(entry) => {
                    println!(
                        "CHANGED (verified): {} now maps to {} as of epoch {}",
                        to_hex(&label),
                        to_hex(&entry.value),
                        entry.entry_epoch,
                    );
                    if let Some(w) = &watched {
                        if w.value != entry.value {
                            println!(
                                "  HIJACK: your watched entry was {} @ epoch {}",
                                to_hex(&w.value),
                                w.epoch()
                            );
                        }
                    }
                    return Ok(3);
                }
            }
        }
    }
    Ok(0)
}
