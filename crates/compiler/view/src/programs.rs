//! A file with several programs, each on its own devices: a plan for each, all on one time.
//!
//! ```text
//! program prep on cpu[0]          lines of prep    ld1  m1  mv1 (x goes to line 0 of serve)
//!   cpu:m1: … → x
//! program serve on chip[0..1]     lines of serve   mv1 (from line 2 of prep)  m2
//!   pcie:mv1: move x from=prep
//! ```
//!
//! A `move` stands only in the program that receives. Here it is a line of the other one too, since the value is read there.

use super::data::{steps, Data};
use super::json::{Clock, Devices};
use super::rounds::Rounds;
use super::{html, Error, MOST};
use moonlet::ops::Kind;
use moonlet::{Head, Name, Placed, SystemFile, ValueName};
use moonlet_cost::Times;
use std::collections::HashMap;

/// One program of the file.
pub struct Part {
    pub head: Head,
    /// Behind the lines of the program and its loops.
    pub sent: Vec<Sent>,
    /// By the line of a `move` that receives: the program and the line that send.
    pub from: HashMap<usize, (usize, usize)>,
}

/// A `move` in the program that has the value.
pub struct Sent {
    pub line: Placed,
    pub value: ValueName,
    pub bytes: u64,
    pub after: Vec<usize>,
    /// The program and the line that receive.
    pub to: (usize, usize),
}

/// The page of a file with named programs, without times: only the order is known. `why` is as for [`Page::why`](crate::Page::why), with
/// the names that lines have in such a file: `serve/nvswitch:ar1`.
///
/// ```
/// # let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  element cpu[0] device\n  edge cpu[0] — chip[c]  pcie bw=64\n\nprogram prep on cpu[0]\n  cpu:ld1: load x ← ext → x : {tok:8} f32 ^\n\nprogram serve on chip[0..1]\n  pcie:mv1: move x from=prep → x : {tok:8/chip} f32  after(prep/cpu:ld1)\n  return x\n";
/// let file = moonlet::SystemFile::parse("prep", text).unwrap();
/// let page = moonlet_view::programs("prep", &file, []).unwrap();
/// assert!(page.contains("2 programs on 3 devices: prep on cpu[0], serve on chip[0..1]. 2 lines"));
/// ```
pub fn programs(file: &str, system: &SystemFile, why: impl IntoIterator<Item = (String, String)>) -> Result<String, Error> {
    let facts = moonlet_cost::programs(system)?;
    if facts.all.len() > MOST {
        return Err(Error::TooLong { lines: facts.all.len(), most: MOST });
    }
    let flat = system.clone().unroll_layers()?;
    let why: HashMap<_, _> = why.into_iter().collect();
    let rounds: Vec<_> = flat.sections.iter().zip(&facts.each).map(|(s, p)| Rounds::new(&s.program.instrs, &p.facts)).collect();
    let mut parts = flat.sections.iter().map(|s| Some(Part { head: s.head.clone()?, sent: vec![], from: HashMap::new() })).collect::<Option<Vec<_>>>().ok_or(Error::Unnamed)?;
    for (k, p) in facts.each.iter().enumerate() {
        for (line, place) in p.places.iter().enumerate() {
            let placed = rounds[k].lines[line].placed;
            let Kind::Move { x, from } = placed.instr.op.kind() else { continue };
            let Some(sender) = flat.section(from) else { continue };
            let there = &facts.each[sender].places;
            let after = facts.all[*place].after.iter().filter_map(|a| there.iter().position(|l| l == a)).collect();
            let bytes = if let moonlet_cost::Work::Comm(c) = &p.facts[line].work { c.bytes_in } else { 0 };
            let sends = rounds[sender].lines.len() + parts[sender].sent.len();
            parts[k].from.insert(line, (sender, sends));
            parts[sender].sent.push(Sent { line: placed.clone(), value: x.clone(), bytes, after, to: (k, line) });
        }
    }
    let seconds = steps(&facts.all);
    let times = [("order", Times::new(&facts.all, &seconds, true)), ("together", Times::by_waits(&facts.all, &seconds))];
    let clocks: Vec<Vec<_>> = facts.each.iter().zip(&parts).zip(&rounds).map(|((p, part), rounds)| times.iter().map(|(id, times)| {
        let own = |place: usize| {
            times.spans(place).into_iter().filter_map(|s| {
                let devices: Vec<_> = s.devices.iter().filter(|d| p.devices.contains(d)).map(|d| d - p.devices.start).collect();
                (!devices.is_empty()).then_some((s.start, s.end, Devices(devices)))
            }).collect::<Vec<_>>()
        };
        let mut spans: Vec<_> = p.places.iter().map(|l| own(*l)).collect();
        // the script finds the times of a loop
        spans.resize(rounds.lines.len(), vec![]);
        spans.extend(part.sent.iter().map(|s| own(facts.each[s.to.0].places[s.to.1])));
        Clock { id, speeds: None, overlap: true, hidden: None, exposed: None, spans, filled: None, kinds: None }
    }).collect()).collect();
    let reasons: Vec<_> = flat.sections.iter().map(|s| of_program(&why, s.name())).collect();
    let mut all = vec![];
    for (k, ((part, clocks), section)) in parts.into_iter().zip(clocks).zip(&flat.sections).enumerate() {
        all.push(Data::of_program(file, &flat, section, flat.levels(k).map_err(moonlet_cost::Error::from)?, &facts.each[k].facts, clocks, &reasons[k], part));
    }
    let plans: Vec<_> = all.iter().map(|d| d.plan(d.head().unwrap_or_default(), None)).collect();
    let json = serde_json::to_string(&plans).expect("texts and numbers can be JSON");
    Ok(html::document(&plans, &json).into_string())
}

/// `serve/nvswitch:ar1` → `nvswitch:ar1`
fn of_program(why: &HashMap<String, String>, name: Option<&Name>) -> HashMap<String, String> {
    let start = name.map_or(String::new(), |n| format!("{n}/"));
    why.iter().filter_map(|(at, text)| Some((at.strip_prefix(&start)?.to_string(), text.clone()))).collect()
}
