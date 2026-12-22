//! Two example models. Neither has been compared with measured times.

use crate::*;
use std::collections::BTreeMap;

/// Hardware constants. The file has one `<name> <number>` per line; `#` starts a comment (see `example.constants`).
#[derive(Debug, Clone, PartialEq)]
pub struct Constants {
    /// Multiplications per second of one device.
    pub muls_per_s: f64,
    /// Bytes per second one device reads and writes in its own memory.
    pub memory_bytes_per_s: f64,
    /// Latency of each link kind, in seconds.
    pub latency: BTreeMap<String, Seconds>,
}

impl Constants {
    /// Reads the text of a constants file.
    pub fn parse(text: &str) -> Result<Constants, String> {
        let mut all = BTreeMap::new();
        for (n, line) in text.lines().enumerate() {
            let words: Vec<_> = line.split('#').next().unwrap_or("").split_whitespace().collect();
            let bad = || format!("constants file, line {}: expected '<name> <number ≥ 0>': {line}", n + 1);
            match words[..] {
                [] => {}
                [name, x] => {
                    let x = x.parse().ok().filter(|x: &f64| x.is_finite() && *x >= 0.0).ok_or_else(bad)?;
                    if all.insert(name.to_string(), x).is_some() {
                        return Err(format!("constants file, line {}: {name} appears twice", n + 1));
                    }
                }
                _ => return Err(bad()),
            }
        }
        let mut speed = |name: &str| all.remove(name).filter(|x| *x > 0.0).ok_or(format!("the constants file must give {name}, greater than 0"));
        let (muls_per_s, memory_bytes_per_s) = (speed("muls_per_s")?, speed("memory_bytes_per_s")?);
        let latency = all.into_iter().map(|(k, x)| match k.strip_prefix("latency.") {
            Some(link) => Ok((link.to_string(), x)),
            None => Err(format!("unknown name in the constants file: {k}")),
        });
        Ok(Constants { muls_per_s, memory_bytes_per_s, latency: latency.collect::<Result<_, _>>()? })
    }
}

/// Latency + bytes × sharing ÷ bandwidth.
///
/// - Communication: bytes are those of a ring (as in [`Ring`]). For instructions without a ring formula, the input is taken to cross
///   each link once. Latency is counted once per instruction, the largest among the link kinds crossed.
/// - Compute: the longer of multiplication time and memory time. Instructions without a multiplication count use memory time only.
pub struct Basic {
    pub constants: Constants,
}

impl CostModel for Basic {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, String> {
        if f.kind == "load" {
            return Err("the constants have no bandwidth for reading from outside".to_string());
        }
        let memory = (f.bytes_read + f.bytes_written) as f64 / self.constants.memory_bytes_per_s;
        Ok(memory.max(f.muls.unwrap_or(0) as f64 / self.constants.muls_per_s))
    }

    fn comm(&self, f: &CommFacts) -> Result<Seconds, String> {
        let (k, once) = (f.group_size as f64, f.bytes_in as f64);
        let bytes = ring_bytes(f).unwrap_or(match f.kind {
            "scatter" => (k - 1.0) / k * once,
            _ => once,
        });
        let mut latency: Seconds = 0.0;
        for l in &f.links {
            latency = latency.max(*self.constants.latency.get(&l.kind).ok_or(format!("the constants have no latency.{}", l.kind))?);
        }
        Ok(latency + slowest(&f.links, bytes)?)
    }
}

/// Bandwidth only: no latency, and only all_reduce and all_gather done as a ring. Does not cover compute.
pub struct Ring;

impl CostModel for Ring {
    fn compute(&self, _: &ComputeFacts) -> Result<Seconds, String> {
        Err("the ring model does not cover compute".to_string())
    }

    fn comm(&self, f: &CommFacts) -> Result<Seconds, String> {
        slowest(&f.links, ring_bytes(f).ok_or(format!("the ring model has no formula for {}", f.kind))?)
    }
}

/// Bytes that one direction of a link carries in a ring. `None` for other instructions.
///
/// Through a switch, and on a `line`, the data goes round one ring; on a line, the way back from the last device to the first
/// takes the other direction of the same links. On a `ring` of three or more, two rings go round in opposite directions with
/// half of the data each. With `full`, every device sends its share for each other one over the link between them.
fn ring_bytes(f: &CommFacts) -> Option<f64> {
    let k = f.group_size as f64;
    let each = match (f.shape, f.group_size) {
        (Some(Shape::Ring), 3..) => (k - 1.0) / k / 2.0,
        (Some(Shape::Full), _) => 1.0 / k,
        _ => (k - 1.0) / k,
    };
    match f.kind {
        "all_reduce" => Some(2.0 * each * f.bytes_in as f64),
        "all_gather" => Some(each * f.bytes_out as f64), // bytes_out is the size after gathering
        _ => None,
    }
}

/// Time of the link that finishes last if each link carries `bytes`. `Err` if the bandwidth of a link is unknown.
pub fn slowest(links: &[LinkUse], bytes: f64) -> Result<Seconds, String> {
    links.iter().try_fold(0.0, |t: f64, l| {
        let bw = l.bw.filter(|b| *b > 0).ok_or(format!("bandwidth of {} is unknown", l.kind))?;
        Ok(t.max(bytes * l.sharing as f64 / (bw as f64 * 1e9)))
    })
}
