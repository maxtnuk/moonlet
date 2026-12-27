//! What the script gets of a plan. A field has the same name there.

use super::memories::{Fillings, Memory};
use super::rounds::Around;
use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};
use std::collections::BTreeMap;

/// Devices are counted from 0. Values and lines are named by their places here.
#[derive(Serialize)]
pub struct Plan<'a> {
    pub file: &'a str,
    /// Shorter than `file` if there are several plans.
    pub name: String,
    /// Those that not all plans of the page have. `None` if the placement of one of them is not known.
    pub own: Option<Vec<String>>,
    /// The outermost one first.
    pub levels: Vec<Level<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pairs: Vec<Pairs>,
    /// What all devices are together, such as `node`. It has no link of its own.
    pub top: Option<String>,
    /// If the page is about a file with named programs, and this is one of them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program: Option<String>,
    /// How far apart two devices are that differ by one in a digit, and how many there are of it.
    pub digits: BTreeMap<String, (usize, usize)>,
    /// The axis that is computed piece by piece.
    pub along: Option<String>,
    /// Places in `values`.
    pub returns: Vec<usize>,
    /// Who has what. The values of all layers are divided in the same few ways, and each way can have a thousand pieces, so it is there once.
    pub shares: Vec<Vec<Has>>,
    pub values: Vec<Value>,
    pub lines: Vec<Line<'a>>,
    pub clocks: &'a [Clock<'a>],
    pub measured: Option<Measured<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// `None` if there can be no estimate.
    pub speeds_by: Option<&'a str>,
    /// If this is no plan, but what the logs of a run say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run: Option<Run>,
    /// `None` if all values are in the default memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memories: Option<&'a [Memory]>,
}

#[derive(Serialize)]
pub struct Run {
    pub found: Vec<Found>,
    pub unsaid: Vec<String>,
    /// How the times were measured, if they were.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<String>,
    /// The calls of modules, if the logs name them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub modules: Vec<Module>,
}

/// One call, on all ranks that made it.
#[derive(Debug, PartialEq, Serialize)]
pub struct Module {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<usize>,
}

/// In JSON, five or more with equal steps between them are one list, `[first, step, count]`: a line on all of 1024 devices has `[[0, 1, 1024]]`.
#[derive(Clone)]
pub struct Devices(pub Vec<usize>);

impl Serialize for Devices {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        let mut out = to.serialize_seq(None)?;
        let mut rest = &self.0[..];
        while let [first, more @ ..] = rest {
            let step = more.first().and_then(|n| n.checked_sub(*first)).unwrap_or(0);
            let count = 1 + rest.windows(2).take_while(|w| step > 0 && w[1].checked_sub(w[0]) == Some(step)).count();
            if count >= SHORTER {
                out.serialize_element(&[*first, step, count])?;
                rest = &rest[count..];
            } else {
                out.serialize_element(first)?;
                rest = more;
            }
        }
        out.end()
    }
}

/// So many devices take more room than `[first, step, count]`.
const SHORTER: usize = 5;

/// Something that is hardly ever wanted.
#[derive(Serialize)]
pub struct Found {
    pub text: String,
    /// What it depends on.
    pub given: Option<String>,
    /// The first line where it is.
    pub line: Option<usize>,
    pub lines: Vec<usize>,
}

#[derive(Serialize)]
pub struct Level<'a> {
    pub name: &'a str,
    pub count: usize,
    /// What joins the devices of this level, such as `nvswitch`. `None` if the topology has no level that does.
    pub link: Option<&'a str>,
    /// In GB/s, as it is written in the topology.
    pub bw: Option<String>,
    pub shape: &'static str,
}

/// Devices with a link of their own.
#[derive(Serialize)]
pub struct Pairs {
    pub link: String,
    /// In GB/s, as it is written in the topology.
    pub bw: Option<String>,
    pub between: Vec<(usize, usize)>,
}

#[derive(Serialize)]
pub struct Value {
    pub name: String,
    /// Every round of a loop has values of its own.
    pub rounds: Around,
    /// Its name after the loop, if the loop carries it.
    pub later: Option<String>,
    #[serde(rename = "type")]
    pub ty: String,
    /// Of the whole value. `None` if a size is not known.
    pub bytes: Option<u64>,
    pub axes: Vec<Axis>,
    /// The memory that it is in, if that is not the default one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// The digits over which it is a partial sum.
    pub over: Vec<String>,
    /// If it is one of several states of a value: the name of all of them, without a round, and whether one is a part of a sum.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<(String, bool)>,
    /// A place in `shares`.
    pub has: usize,
    /// Of a run: values with the same number have the same cells at the same places. `None` if that is not known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number: Option<usize>,
    /// Of a run, if it has no memory of its own: the name of the value that has, and what was done to it, such as `t`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<(String, String)>,
}

#[derive(PartialEq, Serialize)]
pub struct Axis {
    pub name: String,
    pub size: Option<usize>,
    /// Without padding.
    pub actual: Option<usize>,
    /// Whether `actual` is only the most that there can be.
    pub bound: bool,
    /// The digits over which it is divided.
    pub over: Vec<String>,
    /// If it is a piece of another axis: of which one, from which cell on, and the size of that one.
    pub window: Option<(String, usize, usize)>,
}

/// What some devices have of a value. Those that have the same are together.
#[derive(Serialize)]
pub struct Has {
    pub devices: Devices,
    /// From where to where, on every axis. `None` if it is not known, and then `unknown` says why.
    pub cells: Option<Vec<(usize, usize)>>,
    /// Of a partial sum: the number of the part, and how many there are.
    pub part: Option<(usize, usize)>,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unknown: Option<String>,
}

pub type Divided<'a> = (&'a str, Vec<String>);

#[derive(Serialize)]
pub struct Line<'a> {
    /// `nvswitch:ar1`
    pub at: String,
    /// The outermost loop first: its line, and the round, counted from 0. Every round is a line here.
    pub rounds: Around,
    /// The first half of `at`.
    pub lane: String,
    pub text: String,
    pub op: &'a str,
    pub does: Does,
    /// The level over which the line communicates.
    pub level: Option<&'a str>,
    pub order: Option<String>,
    /// How the line cuts the values whose axes it writes.
    pub operands: Vec<(usize, Vec<Divided<'a>>)>,
    pub layer: Option<usize>,
    /// Of a run: the innermost module around it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<usize>,
    pub piece: Option<usize>,
    /// Places in `lines`.
    pub after: Vec<usize>,
    pub devices: Devices,
    /// How many devices do it together.
    pub group: usize,
    pub bytes: u64,
    pub muls: Option<u64>,
    /// Places in `values`, and so are those in `makes`.
    pub reads: Vec<usize>,
    pub makes: Vec<usize>,
    pub why: Option<&'a str>,
    /// Of a `move`: the program and its line at the other end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other: Option<(usize, usize)>,
    pub r#loop: Option<Loop<'a>>,
}

/// A loop stands after the lines of all its rounds.
#[derive(Serialize)]
pub struct Loop<'a> {
    pub name: &'a str,
    /// As in the plan: 16 for `l:16..31`.
    pub first: usize,
    pub count: usize,
    pub ahead: usize,
    /// For every round. Those that the loop carries come first, then a part of each value that it makes.
    pub yields: Vec<Vec<usize>>,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Does {
    Load,
    Compute,
    Comm,
    Loop,
}

#[derive(Serialize)]
pub struct Clock<'a> {
    pub id: &'static str,
    /// What comes after "the speeds". `None` if only the order is known.
    pub speeds: Option<&'a str>,
    pub overlap: bool,
    /// How much of the communication is hidden behind computing, from 0 to 1.
    pub hidden: Option<f64>,
    /// Only for the estimate with overlap.
    pub exposed: Option<Vec<Exposed>>,
    /// For every line that is no loop: begin, end, and the devices with these times.
    pub spans: Vec<Vec<(f64, f64, Devices)>>,
    /// What is in the memories, if there are several.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filled: Option<Fillings>,
    /// For every device a number, from 0 on in the order of the first device that has it. Those with the same one do the same at the same times, and
    /// differ at most in which piece of a value they have, so one is drawn for all. If it is `None`, the script finds it from the spans.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<usize>>,
}

#[derive(Serialize)]
pub struct Exposed {
    /// A place in `lines`.
    pub line: usize,
    pub seconds: f64,
    pub why: String,
}

/// `json` is what `moonlet run --times --json` printed into `file`.
#[derive(Clone, Copy, Serialize)]
pub struct Measured<'a> {
    pub file: &'a str,
    pub json: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(vec![] => "[]"; "nobody")]
    #[test_case(vec![3] => "[3]"; "one")]
    #[test_case(vec![0, 1, 2, 3] => "[0,1,2,3]"; "too few")]
    #[test_case((0..1024).collect() => "[[0,1,1024]]"; "all")]
    #[test_case(vec![0, 8, 16, 24, 32, 1, 9, 17, 25, 33] => "[[0,8,5],[1,8,5]]"; "groups over nodes")]
    #[test_case(vec![7, 0, 1, 2, 3, 4, 9] => "[7,[0,1,5],9]"; "some of them")]
    #[test_case(vec![5, 4, 3, 2, 1, 0] => "[5,4,3,2,1,0]"; "backwards")]
    #[test_case(vec![2, 2, 2, 2, 2] => "[2,2,2,2,2]"; "no step")]
    fn devices(all: Vec<usize>) -> String {
        serde_json::to_string(&Devices(all)).unwrap()
    }
}
