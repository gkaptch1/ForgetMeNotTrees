//! Serving layer: proof generation decoupled from the in-RAM
//! [`FMNForest`](crate::fmn::FMNForest) via the [`prover::NodeSource`]
//! trait, so the same prover code runs against the RAM oracle and the
//! disk-backed store, plus the service around it.
//!
//! - [`prover`] — the generic provers and the in-RAM baseline source.
//! - [`disk`] — the disk-backed source: proofs from store files alone.
//! - [`wire`] — the request/response envelope.
//! - [`http`] — the axum layer: tokio for I/O, a fixed prover-thread pool
//!   for proving (one request = one core).
//! - [`service`] — [`KtService`], the in-process server: durable ingest
//!   plus queries answered from disk. The axum HTTP layer and
//!   `fmn_loadgen` both wrap it.

pub mod disk;
pub mod http;
pub mod prover;
pub mod service;
pub mod wire;

pub use disk::{DiskSource, EpochRanges};
pub use prover::{ForestSource, NodeSource};
pub use http::{App, HttpConfig};
pub use service::{CommitInfo, KtService, ServiceError};
