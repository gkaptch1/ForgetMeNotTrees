//! Real-traffic traces: one row per 30-second epoch of a production key
//! directory (`rust/data/feb_1_2026.csv`, `rust/data/oct_1_2025.csv`).
//!
//! Columns: `epoch,timestamp,new_keys,updated_keys[,proof_size_kb]`.
//! February 2026 runs ≈460–510 new registrations and ≈7.6–7.8k updates
//! per epoch — about 94% updates, which is what makes the update-target
//! distribution (not the insert rate) the interesting knob.

use std::io;
use std::path::Path;

/// One epoch of the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceEpoch {
    pub epoch: u64,
    pub new_keys: u32,
    pub updated_keys: u32,
}

impl TraceEpoch {
    pub fn ops(&self) -> u64 {
        self.new_keys as u64 + self.updated_keys as u64
    }
}

/// A parsed trace, replayed in a loop for runs longer than the capture.
#[derive(Debug, Clone)]
pub struct Trace {
    pub name: String,
    pub epochs: Vec<TraceEpoch>,
}

impl Trace {
    pub fn load(path: &Path) -> io::Result<Trace> {
        let text = std::fs::read_to_string(path)?;
        let name = path
            .file_stem()
            .map_or_else(|| "trace".to_string(), |s| s.to_string_lossy().into_owned());
        Trace::parse(&name, &text)
    }

    pub fn parse(name: &str, text: &str) -> io::Result<Trace> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let mut lines = text.lines();
        let header = lines
            .next()
            .ok_or_else(|| bad("empty trace file".into()))?
            .trim();
        let cols: Vec<&str> = header.split(',').map(str::trim).collect();
        let col = |want: &str| -> io::Result<usize> {
            cols.iter()
                .position(|c| *c == want)
                .ok_or_else(|| bad(format!("trace has no `{want}` column: {header}")))
        };
        let (i_epoch, i_new, i_upd) = (col("epoch")?, col("new_keys")?, col("updated_keys")?);
        let mut epochs = Vec::new();
        for (n, line) in lines.enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split(',').collect();
            let need = i_epoch.max(i_new).max(i_upd);
            if f.len() <= need {
                return Err(bad(format!("trace line {} has {} fields", n + 2, f.len())));
            }
            let parse = |s: &str| -> io::Result<u64> {
                s.trim()
                    .parse::<u64>()
                    .map_err(|e| bad(format!("trace line {}: {e}", n + 2)))
            };
            epochs.push(TraceEpoch {
                epoch: parse(f[i_epoch])?,
                new_keys: parse(f[i_new])? as u32,
                updated_keys: parse(f[i_upd])? as u32,
            });
        }
        if epochs.is_empty() {
            return Err(bad("trace has no data rows".into()));
        }
        Ok(Trace { name: name.to_string(), epochs })
    }

    /// The `i`th epoch of a run, looping the capture.
    pub fn at(&self, i: u64) -> TraceEpoch {
        self.epochs[(i % self.epochs.len() as u64) as usize]
    }

    pub fn update_fraction(&self) -> f64 {
        let upd: u64 = self.epochs.iter().map(|e| e.updated_keys as u64).sum();
        let all: u64 = self.epochs.iter().map(|e| e.ops()).sum();
        if all == 0 {
            0.0
        } else {
            upd as f64 / all as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_shipped_trace_shape() {
        let t = Trace::parse(
            "sample",
            "epoch,timestamp,new_keys,updated_keys,proof_size_kb\n\
             1909680,2026-01-31T22:54:32.000Z,507,7601,16737.5\n\
             1909681,2026-01-31T22:55:02.000Z,460,7800,17094.3\n",
        )
        .expect("parse");
        assert_eq!(t.epochs.len(), 2);
        assert_eq!(t.at(0).new_keys, 507);
        assert_eq!(t.at(2).new_keys, 507, "trace loops");
        assert_eq!(t.at(1).ops(), 8260);
        assert!((t.update_fraction() - 0.9418).abs() < 0.001, "{}", t.update_fraction());
    }

    #[test]
    fn column_order_is_read_from_the_header() {
        let t = Trace::parse("x", "updated_keys,new_keys,epoch\n5,2,7\n").expect("parse");
        assert_eq!(t.at(0), TraceEpoch { epoch: 7, new_keys: 2, updated_keys: 5 });
    }

    #[test]
    fn rejects_malformed_traces() {
        assert!(Trace::parse("x", "").is_err());
        assert!(Trace::parse("x", "epoch,new_keys\n1,2\n").is_err());
        assert!(Trace::parse("x", "epoch,new_keys,updated_keys\n").is_err());
        assert!(Trace::parse("x", "epoch,new_keys,updated_keys\n1,x,3\n").is_err());
    }

    /// The traces the design point's update rate is derived from must stay in
    /// the repo and keep their shape (~460–510 new + ~7.6–7.8k updates).
    #[test]
    fn shipped_traces_load() {
        for name in ["feb_1_2026", "oct_1_2025"] {
            let path = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data"))
                .join(format!("{name}.csv"));
            let t = Trace::load(&path).unwrap_or_else(|e| panic!("load {name}: {e}"));
            assert!(t.epochs.len() > 1000, "{name} has {} epochs", t.epochs.len());
            assert!(
                t.update_fraction() > 0.8,
                "{name} update fraction {}",
                t.update_fraction()
            );
        }
    }
}
