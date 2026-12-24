//! What the script gets of a plan. A field has the same name there.

use super::rounds::Around;
use serde::Serialize;
use std::collections::BTreeMap;

/// Everything that is drawn of one plan. The script counts devices from 0, and it names values and lines by their places here.
#[derive(Serialize)]
pub struct Plan<'a> {
    pub file: &'a str,
    /// What it is called on the page.
    pub name: String,
    /// The lines of its placement that not all plans of the page have. `None` if the placement of one of them is not known.
    pub own: Option<Vec<String>>,
    /// The outermost one first.
    pub levels: Vec<Level<'a>>,
    /// The outermost level, which has no link of its own.
    pub top: Option<&'a str>,
    /// How far apart two devices are that differ by one in a digit, and how many there are of it.
    pub digits: BTreeMap<String, (usize, usize)>,
    /// The axis that is computed piece by piece.
    pub along: Option<String>,
    /// Values.
    pub returns: Vec<usize>,
    pub values: Vec<Value>,
    pub lines: Vec<Line<'a>>,
    pub clocks: &'a [Clock<'a>],
    pub measured: Option<Measured<'a>>,
}

#[derive(Serialize)]
pub struct Level<'a> {
    pub name: &'a str,
    pub count: usize,
    pub link: &'a str,
    /// In GB/s, as it is written in the topology.
    pub bw: Option<String>,
    pub shape: &'static str,
}

#[derive(Serialize)]
pub struct Value {
    pub name: String,
    /// Every round of a loop has values of its own.
    pub rounds: Around,
    /// What it is called after the loop, if the loop carries it.
    pub later: Option<String>,
    #[serde(rename = "type")]
    pub ty: String,
    /// Of all of it, if its size is known.
    pub bytes: Option<u64>,
    pub axes: Vec<Axis>,
    /// The digits over which it is a partial sum.
    pub over: Vec<String>,
    /// Devices that have the same are together.
    pub has: Vec<Has>,
}

#[derive(Serialize)]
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

/// What some devices have of a value.
#[derive(Serialize)]
pub struct Has {
    pub devices: Vec<usize>,
    /// From where to where, on every axis.
    pub cells: Vec<(usize, usize)>,
    /// Of a part of a sum, its number and how many there are.
    pub part: Option<(usize, usize)>,
    pub bytes: u64,
}

/// An axis, and the digits that divide it.
pub type Divided<'a> = (&'a str, Vec<String>);

#[derive(Serialize)]
pub struct Line<'a> {
    /// `nvswitch:ar1`
    pub at: String,
    /// The loops that it is in, the outermost first: the line of each and the round, counted from 0. Every round is a line here.
    pub rounds: Around,
    /// The first half of `at`: a device or a link.
    pub lane: String,
    pub text: String,
    pub op: &'a str,
    pub does: Does,
    /// The level over which it communicates.
    pub level: Option<&'a str>,
    pub order: Option<String>,
    /// For the values whose axes the line writes, by which digits each axis is divided there.
    pub operands: Vec<(usize, Vec<Divided<'a>>)>,
    pub layer: Option<usize>,
    pub piece: Option<usize>,
    /// Lines.
    pub after: Vec<usize>,
    pub devices: Vec<usize>,
    /// How many of the devices do it together.
    pub group: usize,
    pub bytes: u64,
    pub muls: Option<u64>,
    /// Values.
    pub reads: Vec<usize>,
    pub makes: Vec<usize>,
    pub why: Option<&'a str>,
    pub r#loop: Option<Loop<'a>>,
}

/// A loop stands after the lines of all its rounds.
#[derive(Serialize)]
pub struct Loop<'a> {
    pub name: &'a str,
    /// The number of its first round in the plan.
    pub first: usize,
    pub count: usize,
    pub ahead: usize,
    /// For every round, the values that it yields: first those that the loop carries, then a part of each value that the loop makes.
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

/// When the lines run, and where that is from.
#[derive(Serialize)]
pub struct Clock<'a> {
    pub id: &'static str,
    /// The file with the speeds. `None` if only the order is known.
    pub speeds: Option<&'a str>,
    pub overlap: bool,
    /// The part of the communication that is hidden behind computing.
    pub hidden: Option<f64>,
    /// The communication that is not hidden, for the estimate with overlap.
    pub exposed: Option<Vec<Exposed>>,
    /// For every line that is no loop, when it begins and ends on which devices.
    pub spans: Vec<Vec<(f64, f64, Vec<usize>)>>,
}

#[derive(Serialize)]
pub struct Exposed {
    /// A line.
    pub line: usize,
    pub seconds: f64,
    pub why: String,
}

/// The JSON of `moonlet run --times`, which the script reads, and its file.
#[derive(Clone, Copy, Serialize)]
pub struct Measured<'a> {
    pub file: &'a str,
    pub json: &'a str,
}
