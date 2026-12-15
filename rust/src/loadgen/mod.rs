//! `fmn_loadgen`'s engine: realistic traffic against the service
//! layer (in-process) or a real server (HTTP), with sampled verification.
//!
//! - [`trace`] — the captured production traces the design point comes from.
//! - [`traffic`] — label universe and the update/query distributions.
//! - [`driver`] — the backends, the run loop, and sampled verification.
//! - [`stats`] — hdrhistogram latency accounting and CSV output.

pub mod driver;
pub mod stats;
pub mod trace;
pub mod traffic;

pub use driver::{Backend, Http, InProcess, RunConfig};
pub use stats::{Op, RunLabel, RunStats};

/// The VRF secret a seed-keyed run builds its store under:
/// `blake3("fmn-loadgen-vrf" ‖ seed)`. The label space is already a PRF
/// of `seed`, so keying the VRF the same way keeps a build reproducible
/// and lets a later invocation with the same seed reopen the store.
pub fn vrf_secret_from_seed(seed: u64) -> crate::vrf::SecretKey {
    crate::vrf::SecretKey::derive(b"fmn-loadgen-vrf", seed)
}
