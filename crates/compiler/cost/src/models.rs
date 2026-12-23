//! Two example models. The README says how `Basic` compares with measured times.

use crate::{CommFacts, ComputeFacts, CostModel, LinkUse, NoTime, Seconds, Shape};
use moonlet::ops;
use std::collections::BTreeMap;
use thiserror::Error;

/// Hardware constants. The file has one `<name> <number>` per line; `#` starts a comment (see `example.constants`).
#[derive(Debug, Clone, PartialEq)]
pub struct Constants {
    /// Multiplications per second of one device.
    pub muls_per_s: f64,
    /// Bytes per second one device reads and writes in its own memory.
    pub memory_bytes_per_s: f64,
    /// Latency of each link kind, in seconds.
    pub latency: BTreeMap<String, Seconds>,
    /// Bytes per second, read and written together, of the compute instructions that have a speed of their own, and of `load`.
    pub bytes_per_s: BTreeMap<String, f64>,
}

/// What is wrong with a constants file.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ConstantsError {
    /// Lines count from 1.
    #[error("constants file, line {line}: expected '<name> <number ≥ 0>': {text}")]
    Line { line: usize, text: String },
    #[error("constants file, line {line}: {name} appears twice")]
    Twice { line: usize, name: String },
    #[error("the constants file must give {name}, greater than 0")]
    Missing { name: &'static str },
    #[error("unknown name in the constants file: {name}")]
    Unknown { name: String },
    #[error("the constants file has {name}, but no instruction has this name")]
    NoInstruction { name: String },
    #[error("the constants file must give more than 0 for {name}")]
    Zero { name: String },
}

/// Why the models of this module have no time for an instruction.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ModelError {
    #[error("the constants have no bytes_per_s.load, the speed of reading from outside")]
    Outside,
    #[error("the constants have no latency.{link}")]
    NoLatency { link: String },
    #[error("bytes_per_s.{instruction} is not used: the time of communication follows from its links")]
    Speed { instruction: &'static str },
    /// The topology does not say it.
    #[error("bandwidth of {link} is unknown")]
    NoBandwidth { link: String },
    #[error("the ring model does not cover compute")]
    Compute,
    #[error("the ring model has no formula for {instruction}")]
    NoFormula { instruction: &'static str },
}

impl Constants {
    /// Reads the text of a constants file.
    pub fn parse(text: &str) -> Result<Constants, ConstantsError> {
        let mut all = BTreeMap::new();
        for (n, line) in text.lines().enumerate() {
            let words: Vec<_> = line.split('#').next().unwrap_or("").split_whitespace().collect();
            let bad = || ConstantsError::Line { line: n + 1, text: line.to_string() };
            match words[..] {
                [] => {}
                [name, x] => {
                    let x = x.parse().ok().filter(|x: &f64| x.is_finite() && *x >= 0.0).ok_or_else(bad)?;
                    if all.insert(name.to_string(), x).is_some() {
                        return Err(ConstantsError::Twice { line: n + 1, name: name.to_string() });
                    }
                }
                _ => return Err(bad()),
            }
        }
        let mut speed = |name| all.remove(name).filter(|x| *x > 0.0).ok_or(ConstantsError::Missing { name });
        let (muls_per_s, memory_bytes_per_s) = (speed("muls_per_s")?, speed("memory_bytes_per_s")?);
        let (mut latency, mut bytes_per_s) = (BTreeMap::new(), BTreeMap::new());
        for (name, x) in all {
            if let Some(link) = name.strip_prefix("latency.") {
                latency.insert(link.to_string(), x);
            } else if let Some(instruction) = name.strip_prefix("bytes_per_s.") {
                if ops::find(instruction).is_none() {
                    return Err(ConstantsError::NoInstruction { name });
                }
                if x == 0.0 {
                    return Err(ConstantsError::Zero { name });
                }
                bytes_per_s.insert(instruction.to_string(), x);
            } else {
                return Err(ConstantsError::Unknown { name });
            }
        }
        Ok(Constants { muls_per_s, memory_bytes_per_s, latency, bytes_per_s })
    }
}

/// Latency + bytes × sharing ÷ bandwidth.
///
/// - Communication: bytes are those of [`Ring`]. For instructions without a formula there, the input is taken to cross
///   each link once. Latency is counted once per instruction, the largest among the link kinds crossed.
/// - Compute: bytes ÷ the speed of this instruction, if the constants give one. Otherwise the longer of multiplication time and memory
///   time; an instruction without a multiplication count then uses memory time only, which is too short if it computes much.
pub struct Basic {
    pub constants: Constants,
}

impl CostModel for Basic {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        let bytes = (f.bytes_read + f.bytes_written) as f64;
        if let Some(speed) = self.constants.bytes_per_s.get(f.kind) {
            return Ok(bytes / speed);
        }
        if f.kind == "load" {
            return Err(ModelError::Outside.into());
        }
        let memory = bytes / self.constants.memory_bytes_per_s;
        Ok(memory.max(f.muls.unwrap_or(0) as f64 / self.constants.muls_per_s))
    }

    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        if self.constants.bytes_per_s.contains_key(f.kind) {
            return Err(ModelError::Speed { instruction: f.kind }.into());
        }
        let (k, once) = (f.group_size as f64, f.bytes_in as f64);
        let bytes = link_bytes(f).unwrap_or(match f.kind {
            "scatter" => (k - 1.0) / k * once,
            _ => once,
        });
        let mut latency: Seconds = 0.0;
        for l in &f.links {
            latency = latency.max(*self.constants.latency.get(&l.kind).ok_or_else(|| ModelError::NoLatency { link: l.kind.clone() })?);
        }
        Ok(latency + slowest(&f.links, bytes)?)
    }
}

/// Bandwidth only: no latency, and only all_reduce and all_gather. Both are done as a ring, but an all_reduce of three or more devices
/// that promises its order is made by the first device of the group. Does not cover compute.
pub struct Ring;

impl CostModel for Ring {
    fn compute(&self, _: &ComputeFacts) -> Result<Seconds, NoTime> {
        Err(ModelError::Compute.into())
    }

    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(slowest(&f.links, link_bytes(f).ok_or(ModelError::NoFormula { instruction: f.kind })?)?)
    }
}

/// Bytes that one direction of the busiest link carries. `None` for an instruction without a formula.
fn link_bytes(f: &CommFacts) -> Option<f64> {
    // of two devices, both formulas say the same
    let promised = f.order.as_ref().is_some_and(|o| o.list().is_some());
    if f.kind == "all_reduce" && promised { Some(first_bytes(f)) } else { ring_bytes(f) }
}

/// The first device of the group receives all values, adds them, and sends the sum to each other device. The busiest link is one at
/// that device. Around a `ring` the values come from two sides, and with `full` each has a link of its own.
fn first_bytes(f: &CommFacts) -> f64 {
    let values = match f.shape {
        Some(Shape::Ring) => f.group_size / 2,
        Some(Shape::Full) => 1,
        _ => f.group_size - 1,
    };
    values as f64 * f.bytes_in as f64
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
pub fn slowest(links: &[LinkUse], bytes: f64) -> Result<Seconds, ModelError> {
    links.iter().try_fold(0.0, |t: f64, l| {
        let bw = l.bw.ok_or_else(|| ModelError::NoBandwidth { link: l.kind.clone() })?;
        Ok(t.max(bytes * l.sharing as f64 / bw.bytes_per_s()))
    })
}
