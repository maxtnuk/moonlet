//! Example of a model written outside the crate: a group reduces along a binary tree and then broadcasts. In each step the whole value crosses a link.
//! It takes every sum as if its line had `order=any`.
//!
//! ```text
//! cargo run --example tree -- <system file> …
//! ```

use moonlet_cost::models::{slowest, Ring};
use moonlet_cost::{facts, table, CommFacts, ComputeFacts, CostModel, NoTime, Seconds};
use moonlet::System;

/// Latency of one step, in seconds.
struct Tree {
    latency: Seconds,
}

impl CostModel for Tree {
    fn compute(&self, _: &ComputeFacts) -> Result<Seconds, NoTime> {
        Err("this model covers communication only".into())
    }

    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        let depth = (f.group_size as f64).log2().ceil();
        let step = |bytes: u64| Ok::<_, NoTime>(self.latency + slowest(&f.links, bytes as f64)?);
        match f.kind {
            "all_reduce" => Ok(2.0 * depth * step(f.bytes_in)?),
            "broadcast" => Ok(depth * step(f.bytes_in)?),
            "send" => step(f.bytes_in),
            // gather: pieces double at each step, then the full value is broadcast
            "all_gather" => {
                let gather = (0..depth as u32).try_fold(0.0, |t, i| Ok::<_, NoTime>(t + step((f.bytes_in << i).min(f.bytes_out))?))?;
                Ok(gather + depth * step(f.bytes_out)?)
            }
            other => Err(format!("this example does not cover {other}").into()),
        }
    }
}

fn main() -> Result<(), String> {
    let mut files = vec![];
    for name in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&name).map_err(|e| format!("{name}: {e}"))?;
        let s = System::parse(&name, &text).map_err(|e| e.to_string())?;
        files.push((name, facts(&s).map_err(|e| e.to_string())?));
    }
    if files.is_empty() {
        return Err("usage: tree <system file> …".to_string());
    }
    print!("{}", table::compare(&files, &[("tree", &Tree { latency: 1e-6 }), ("ring", &Ring)]));
    Ok(())
}
