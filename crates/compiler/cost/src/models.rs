//! Two example models. `docs/benchmarks/one-device.md` says how [`Basic`] compares with measured times.

use crate::{CommFacts, ComputeFacts, CostModel, NoTime, Seconds, Shape};
use moonlet::ops;
use std::collections::BTreeMap;
use thiserror::Error;

/// Latency + bytes × sharing ÷ bandwidth.
///
/// - Communication: bytes are those of [`Ring`]. For instructions without a formula there, the input is taken to cross
///   each link once. Latency is counted once per instruction, the largest among the link kinds crossed.
/// - Compute: bytes ÷ the speed of this instruction, if the constants give one. Otherwise the longer of multiplication time and memory
///   time, which with several memories is that of the slowest; an instruction without a multiplication count then uses memory time only,
///   which is too short if it computes much.
///   A `softmax` first copies [what a product made in another order](ComputeFacts::bytes_permuted), as in PyTorch.
///   A value that is brought [into another memory](ComputeFacts::across) takes its bytes ÷ the bandwidth between the two,
///   or the time by the speed of its own that a `pad` or `trim` has, if that is longer.
///   [`Basic::step`] is added for each of the [steps](ComputeFacts::steps), and [`Basic::start`] is added to each of these, but not to a `load`.
#[derive(Debug, Clone, PartialEq)]
pub struct Basic {
    pub muls_per_s: f64,
    /// What one device reads and writes in its own memory, together. If it has several, this is the default one.
    pub memory_bytes_per_s: f64,
    /// The same for the other memories, by their names.
    pub memories: BTreeMap<String, f64>,
    /// By the kind of link.
    pub latency: BTreeMap<String, Seconds>,
    /// Read and written together, of the compute instructions that have a speed of their own, and of `load`.
    pub bytes_per_s: BTreeMap<String, f64>,
    /// What every compute instruction takes besides, however small it is. In a loop, every round has it again.
    pub start: Seconds,
    /// By the name of the instruction, what one of its [steps](ComputeFacts::steps) takes.
    pub step: BTreeMap<String, Seconds>,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ConstantsError {
    /// Lines count from 1.
    #[error("constants file, line {line}: expected `<name> <number ≥ 0>`: {text}")]
    Line { line: usize, text: String },
    #[error("constants file, line {line}: `{name}` appears twice")]
    Twice { line: usize, name: String },
    #[error("the constants must give `{name}`, greater than 0")]
    Missing { name: &'static str },
    #[error("unknown name in the constants file: `{name}`")]
    Unknown { name: String },
    #[error("the constants have `{name}`, but no instruction has this name")]
    NoInstruction { name: String },
    #[error("the constants must give more than 0 for `{name}`")]
    Zero { name: String },
    #[error("`{name}` has to be a number of seconds, 0 or more")]
    Time { name: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ModelError {
    #[error("the constants have no `bytes_per_s.load`, the speed of reading from outside")]
    Outside,
    #[error("the constants have no `latency.{link}`")]
    NoLatency { link: String },
    #[error("`bytes_per_s.{instruction}` is not used: the time of communication follows from its links")]
    Speed { instruction: &'static str },
    #[error("the constants have no `memory_bytes_per_s.{memory}`, how much a device reads and writes there in a second: add the line `memory_bytes_per_s.{memory} <bytes per second>`")]
    NoMemory { memory: String },
    #[error("the topology does not say how fast values get from `{from}` to `{memory}` and back: write `from {from} bw=<GB/s>` at the end of the line of `memory {memory}`")]
    NoMemoryBandwidth { memory: String, from: String },
    #[error("`bytes_per_s.copy` is not used: the time of a copy follows from the `bw=` between the two memories, which the topology has")]
    CopySpeed,
    #[error("bandwidth of `{link}` is unknown")]
    NoBandwidth { link: String },
    #[error("the ring model does not cover compute")]
    Compute,
    #[error("the ring model has no formula for `{instruction}`")]
    NoFormula { instruction: &'static str },
}

impl Basic {
    /// One `<name> <number>` per line; `#` starts a comment (see `example.constants`).
    pub fn parse(text: &str) -> Result<Basic, ConstantsError> {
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
        let mut speed = |name| all.remove(name).ok_or(ConstantsError::Missing { name });
        let (muls_per_s, memory_bytes_per_s) = (speed("muls_per_s")?, speed("memory_bytes_per_s")?);
        let start = all.remove("start").unwrap_or(0.0);
        let (mut memories, mut latency, mut bytes_per_s, mut step) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for (name, x) in all {
            if let Some(link) = name.strip_prefix("latency.") {
                latency.insert(link.to_string(), x);
            } else if let Some(memory) = name.strip_prefix("memory_bytes_per_s.") {
                memories.insert(memory.to_string(), x);
            } else if let Some(instruction) = name.strip_prefix("bytes_per_s.") {
                bytes_per_s.insert(instruction.to_string(), x);
            } else if let Some(instruction) = name.strip_prefix("step.") {
                step.insert(instruction.to_string(), x);
            } else {
                return Err(ConstantsError::Unknown { name });
            }
        }
        let all = Basic { muls_per_s, memory_bytes_per_s, memories, latency, bytes_per_s, start, step };
        all.check()?;
        Ok(all)
    }

    /// [`Basic::parse`] does this too; it is for constants that do not come from a file.
    pub fn check(&self) -> Result<(), ConstantsError> {
        let speed = |x: f64| x.is_finite() && x > 0.0;
        for (name, x) in [("muls_per_s", self.muls_per_s), ("memory_bytes_per_s", self.memory_bytes_per_s)] {
            if !speed(x) {
                return Err(ConstantsError::Missing { name });
            }
        }
        if let Some((memory, _)) = self.memories.iter().find(|(_, x)| !speed(**x)) {
            return Err(ConstantsError::Zero { name: format!("memory_bytes_per_s.{memory}") });
        }
        let time = |x: f64| x.is_finite() && x >= 0.0;
        if !time(self.start) {
            return Err(ConstantsError::Time { name: "start".to_string() });
        }
        if let Some((link, _)) = self.latency.iter().find(|(_, x)| !time(**x)) {
            return Err(ConstantsError::Time { name: format!("latency.{link}") });
        }
        for (instruction, x) in &self.step {
            let name = format!("step.{instruction}");
            if ops::find(instruction).is_none() {
                return Err(ConstantsError::NoInstruction { name });
            }
            if !time(*x) {
                return Err(ConstantsError::Time { name });
            }
        }
        for (instruction, x) in &self.bytes_per_s {
            let name = format!("bytes_per_s.{instruction}");
            if ops::find(instruction).is_none() {
                return Err(ConstantsError::NoInstruction { name });
            }
            if !speed(*x) {
                return Err(ConstantsError::Zero { name });
            }
        }
        Ok(())
    }
}

impl Basic {
    fn memory(&self, name: &str) -> Result<f64, ModelError> {
        self.memories.get(name).copied().ok_or_else(|| ModelError::NoMemory { memory: name.to_string() })
    }

    /// Different memories read and write at the same time.
    fn memory_time(&self, f: &ComputeFacts) -> Result<Seconds, ModelError> {
        let default = f.bytes_read + f.bytes_written - f.elsewhere.values().sum::<u64>();
        f.elsewhere.iter().try_fold(default as f64 / self.memory_bytes_per_s, |most, (name, n)| Ok(most.max(*n as f64 / self.memory(name)?)))
    }

    /// Bytes per second of the slowest memory that the instruction uses.
    fn slowest(&self, f: &ComputeFacts) -> Result<f64, ModelError> {
        let default = f.bytes_read + f.bytes_written > f.elsewhere.values().sum::<u64>();
        f.elsewhere.keys().try_fold(if default { self.memory_bytes_per_s } else { f64::INFINITY }, |least, name| Ok(least.min(self.memory(name)?)))
    }
}

impl CostModel for Basic {
    fn compute_time(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        let bytes = (f.bytes_read + f.bytes_written) as f64;
        let own = self.bytes_per_s.get(f.kind).map(|speed| bytes / speed);
        if f.kind == "load" {
            return own.ok_or_else(|| ModelError::Outside.into());
        }
        if let Some(a) = &f.across {
            if f.kind == "copy" && own.is_some() {
                return Err(ModelError::CopySpeed.into());
            }
            let bw = a.bw.ok_or_else(|| ModelError::NoMemoryBandwidth { memory: a.memory.clone(), from: a.from.clone() })?;
            return Ok(self.start + own.unwrap_or(0.0).max(a.bytes as f64 / bw.bytes_per_s()));
        }
        let all = own.map_or_else(|| Ok(self.memory_time(f)?.max(f.muls.unwrap_or(0) as f64 / self.muls_per_s)), Ok::<_, ModelError>)?;
        // the copy reads every byte and writes it
        let copy = if f.kind == "softmax" && f.bytes_permuted > 0 { 2.0 * f.bytes_permuted as f64 / self.slowest(f)? } else { 0.0 };
        Ok(self.start + all + copy + self.step.get(f.kind).map_or(0.0, |s| s * f.steps as f64))
    }

    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        if self.bytes_per_s.contains_key(f.kind) {
            return Err(ModelError::Speed { instruction: f.kind }.into());
        }
        let mut latency: Seconds = 0.0;
        for l in &f.links {
            latency = latency.max(*self.latency.get(&l.kind).ok_or_else(|| ModelError::NoLatency { link: l.kind.clone() })?);
        }
        Ok(latency + f.without_latency()?)
    }
}

/// Bandwidth only: no latency, and only all_reduce, all_gather and all_to_all. The first two are done as a ring, but an all_reduce of three or more devices
/// that promises its order is made by the first device of the group.
pub struct Ring;

impl CostModel for Ring {
    fn compute_time(&self, _: &ComputeFacts) -> Result<Seconds, NoTime> {
        Err(ModelError::Compute.into())
    }

    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(f.slowest(f.link_bytes().ok_or(ModelError::NoFormula { instruction: f.kind })?)?)
    }
}

impl CommFacts {
    /// What [`Basic`] adds to the latency. `Err` if the bandwidth of a link is unknown.
    pub fn without_latency(&self) -> Result<Seconds, ModelError> {
        let (k, once) = (self.group_size as f64, self.bytes_in as f64);
        let bytes = self.link_bytes().unwrap_or(match self.kind {
            "scatter" => (k - 1.0) / k * once,
            _ => once,
        });
        self.slowest(bytes)
    }

    /// The bytes in one direction of the busiest link. `None` for an instruction without a formula.
    fn link_bytes(&self) -> Option<f64> {
        // for two devices, both formulas give the same
        let promised = self.order.as_ref().is_some_and(|o| o.list().is_some());
        if self.kind == "all_reduce" && promised { Some(self.first_bytes()) } else { self.ring_bytes() }
    }

    /// The first device of the group receives all values, adds them, and sends the sum to each other device. The busiest link is one at
    /// that device. Around a `ring` the values come from two sides, and with `full` each has a link of its own.
    fn first_bytes(&self) -> f64 {
        let values = match self.shape {
            Some(Shape::Ring) => self.group_size / 2,
            Some(Shape::Full) => 1,
            _ => self.group_size - 1,
        };
        values as f64 * self.bytes_in as f64
    }

    /// The bytes in one direction of a link. `None` for an instruction without a formula.
    ///
    /// Through a switch, and on a `line`, the data goes round one ring; on a line, the way back from the last device to the first
    /// takes the other direction of the same links. On a `ring` of three or more, two rings go round in opposite directions with
    /// half of the data each. With `full`, every device sends its share for each other one over the link between them.
    fn ring_bytes(&self) -> Option<f64> {
        let k = self.group_size as f64;
        let each = match (self.shape, self.group_size) {
            (Some(Shape::Ring), 3..) => (k - 1.0) / k / 2.0,
            (Some(Shape::Full), _) => 1.0 / k,
            _ => (k - 1.0) / k,
        };
        match self.kind {
            "all_reduce" => Some(2.0 * each * self.bytes_in as f64),
            "all_gather" => Some(each * self.bytes_out as f64), // bytes_out is the size after gathering
            "all_to_all" => Some(self.pairs() / k * self.bytes_in as f64),
            _ => None,
        }
    }

    /// If every device has something else for each other one, the pairs whose way goes in one direction over the busiest link.
    fn pairs(&self) -> f64 {
        let k = self.group_size as f64;
        match self.shape {
            Some(Shape::Full) => 1.0,
            Some(Shape::Switch) => k - 1.0,
            // the link in the middle. No link has more on shortest ways, so it is also the answer where the shape is not known
            Some(Shape::Line) | None => (k / 2.0).floor() * (k / 2.0).ceil(),
            // the shorter way round, and half of what goes to the opposite device on each side
            Some(Shape::Ring) if self.group_size > 2 => (k * k / 4.0).floor() / 2.0,
            Some(Shape::Ring) => 1.0,
        }
    }

    /// `Err` if the bandwidth of a link is unknown.
    pub fn slowest(&self, bytes: f64) -> Result<Seconds, ModelError> {
        self.links.iter().try_fold(0.0, |t: f64, l| {
            let bw = l.bw.ok_or_else(|| ModelError::NoBandwidth { link: l.kind.clone() })?;
            Ok(t.max(bytes * l.sharing as f64 / bw.bytes_per_s()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinkUse;
    use test_case::test_case;

    /// What a file cannot say, because the parser reads no such number.
    #[test_case(1.0, 1.0, 0.0, "softmax", 1.0 => ""; "no latency")]
    #[test_case(f64::INFINITY, 1.0, 0.0, "softmax", 1.0 => "the constants must give `muls_per_s`, greater than 0"; "endless")]
    #[test_case(1.0, -1.0, 0.0, "softmax", 1.0 => "the constants must give `memory_bytes_per_s`, greater than 0"; "negative")]
    #[test_case(1.0, 1.0, -1e-6, "softmax", 1.0 => "`latency.ib` has to be a number of seconds, 0 or more"; "a negative latency")]
    #[test_case(1.0, 1.0, f64::NAN, "softmax", 1.0 => "`latency.ib` has to be a number of seconds, 0 or more"; "a latency that is no number")]
    #[test_case(1.0, 1.0, 0.0, "softmax", f64::NAN => "the constants must give more than 0 for `bytes_per_s.softmax`"; "a speed that is no number")]
    #[test_case(1.0, 1.0, 0.0, "softmx", 1.0 => "the constants have `bytes_per_s.softmx`, but no instruction has this name"; "no such instruction")]
    fn constants_that_are_values(muls_per_s: f64, memory_bytes_per_s: f64, latency: f64, instruction: &str, speed: f64) -> String {
        let one = |name: &str, x| BTreeMap::from([(name.to_string(), x)]);
        let all = Basic { muls_per_s, memory_bytes_per_s, memories: BTreeMap::new(), latency: one("ib", latency), bytes_per_s: one(instruction, speed), start: 0.0, step: BTreeMap::new() };
        all.check().map_or_else(|e| e.to_string(), |()| String::new())
    }

    #[test_case(0.0 => ""; "nothing to start")]
    #[test_case(-1e-6 => "`start` has to be a number of seconds, 0 or more"; "negative")]
    #[test_case(f64::NAN => "`start` has to be a number of seconds, 0 or more"; "no number")]
    #[test_case(f64::INFINITY => "`start` has to be a number of seconds, 0 or more"; "endless")]
    fn a_start_that_is_a_value(start: f64) -> String {
        let all = Basic { start, ..Basic::parse("muls_per_s 1\nmemory_bytes_per_s 1").unwrap() };
        all.check().map_or_else(|e| e.to_string(), |()| String::new())
    }

    #[test_case("step.softmax 0" => ""; "nothing")]
    #[test_case("step.softmx 1" => "the constants have `step.softmx`, but no instruction has this name"; "no such instruction")]
    #[test_case("step.softmax -1" => "constants file, line 3: expected `<name> <number ≥ 0>`: step.softmax -1"; "negative")]
    fn a_step_in_a_file(line: &str) -> String {
        Basic::parse(&format!("muls_per_s 1\nmemory_bytes_per_s 1\n{line}")).map_or_else(|e| e.to_string(), |_| String::new())
    }

    /// 60 bytes, 3 steps and 200 multiplications with a start of 1000 s. The first time is without the line `start`.
    #[test_case("matmul", "" => Some((20.0, 1020.0)); "the multiplications take longer")]
    #[test_case("cut", "" => Some((6.0, 1006.0)); "only the memory")]
    #[test_case("softmax", "bytes_per_s.softmax 2" => Some((38.0, 1038.0)); "a copy of 40 bytes before")]
    #[test_case("silu", "bytes_per_s.silu 2" => Some((30.0, 1030.0)); "a speed of its own")]
    #[test_case("silu", "bytes_per_s.silu 2\nstep.silu 4" => Some((42.0, 1042.0)); "steps besides")]
    #[test_case("silu", "bytes_per_s.silu 2\nstep.softmax 4" => Some((30.0, 1030.0)); "steps of another one")]
    #[test_case("load", "bytes_per_s.load 2" => Some((30.0, 30.0)); "a load starts nothing")]
    #[test_case("load", "" => None; "a load without a speed has no time")]
    fn without_a_start_and_with_one(kind: &'static str, more: &str) -> Option<(f64, f64)> {
        let f = ComputeFacts { kind, bytes_read: 40, bytes_written: 20, muls: (kind == "matmul").then_some(200), steps: 3, bytes_permuted: 40, ..Default::default() };
        let of = |start: &str| Basic::parse(&format!(r#"muls_per_s 10
memory_bytes_per_s 10
{more}
{start}"#)).unwrap().compute_time(&f).ok();
        of("").zip(of("start 1000"))
    }

    /// Every device keeps 1 of its 8 (or 5) pieces and sends the others, over the shortest way.
    #[test_case(Some(Shape::Switch), 8 => 7.0; "through a switch: all that one device sends")]
    #[test_case(None, 8 => 16.0; "not known: at most half of the devices send to the other half over one link")]
    #[test_case(Some(Shape::Full), 8 => 1.0; "a link for each pair")]
    #[test_case(Some(Shape::Line), 5 => 6.0; "two devices on one side of the middle and three on the other")]
    #[test_case(Some(Shape::Ring), 2 => 1.0; "a ring of two")]
    #[test_case(Some(Shape::Ring), 5 => 3.0; "one, two and no further")]
    #[test_case(Some(Shape::Ring), 8 => 8.0; "half of what goes to the opposite one on each side")]
    fn pieces_over_the_busiest_link(shape: Option<Shape>, group_size: usize) -> f64 {
        let bytes_in = 100 * group_size as u64;
        CommFacts { kind: "all_to_all", bytes_in, bytes_out: bytes_in, group_size, groups: 1, links: vec![], shape, order: None }.link_bytes().unwrap() / 100.0
    }

    /// 100 bytes over links with a bandwidth in GB/s, which a number of groups share.
    #[test_case(&[] => Ok(0.0); "no link")]
    #[test_case(&[(Some("50"), 1), (Some("100"), 1)] => Ok(2.0); "the one with less bandwidth")]
    #[test_case(&[(Some("50"), 1), (Some("100"), 4)] => Ok(4.0); "the one that more groups share")]
    #[test_case(&[(Some("50"), 1), (None, 1)] => Err("ib".to_string()); "one is not known")]
    fn the_slowest_link(links: &[(Option<&str>, usize)]) -> Result<f64, String> {
        let links = links.iter().map(|(bw, sharing)| LinkUse { kind: "ib".to_string(), bw: bw.map(|b| b.parse().unwrap()), sharing: *sharing, count: 1 }).collect();
        let f = CommFacts { kind: "send", bytes_in: 100, bytes_out: 100, group_size: 2, groups: 1, links, shape: None, order: None };
        f.slowest(100.0).map(|s| (s * 1e9).round()).map_err(|e| match e {
            ModelError::NoBandwidth { link } => link,
            e => panic!("{e}"),
        })
    }
}
