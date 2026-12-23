//! What the lines inside of a loop see in one round: which pieces the digit of the loop means, which values there are, and which names the
//! round gives to files and messages.

use moonlet::{Body, Carry, Digit, InstrId, InstrRef, Layer, Name, Type, ValueName};
use moonlet_split::{Machine, Values};
use std::collections::{HashMap, HashSet};

/// What a line sees: outside of all loops, or in a round of one.
#[derive(Clone, Copy)]
pub(crate) struct Around<'a> {
    pub machine: &'a Machine,
    pub values: &'a Values<'a>,
    /// The loops around the line, outermost first.
    pub rounds: &'a [Round<'a>],
}

/// One round of a loop.
#[derive(Clone)]
pub(crate) struct Round<'a> {
    /// The name of the line.
    pub line: &'a InstrId,
    /// The name of the loop: the `i` of `loop i:4`.
    pub name: &'a Name,
    /// The number that `@i` stands for.
    pub number: usize,
}

/// `@i` as the number of the round.
fn number(layer: &Layer, rounds: &[Round]) -> Layer {
    let of = |name: &Name| rounds.iter().find(|r| r.name == name).map(|r| Layer::from(r.number));
    if let Layer::Loop(name) = layer { of(name).unwrap_or_else(|| layer.clone()) } else { layer.clone() }
}

/// The input that a `load` reads in this round: `w@2` for `w@i`.
pub(crate) fn source(v: &ValueName, rounds: &[Round]) -> ValueName {
    ValueName { layer: v.layer.as_ref().map(|l| number(l, rounds)), ..v.clone() }
}

/// The name of a line for others, who do not know the round: `lp1_2_ar1` for `ar1` in round 2 of the loop on the line `lp1`. So no two values that
/// one device sends to another one after the other have the same name.
pub(crate) fn name(id: &InstrRef, rounds: &[Round]) -> InstrRef {
    if rounds.is_empty() {
        return id.clone();
    }
    let mut text = String::new();
    for (k, r) in rounds.iter().enumerate() {
        let layer = r.line.layer.as_ref().map_or(String::new(), |l| format!("_{}", number(l, &rounds[..k])));
        text += &format!("{}{layer}_{}_", r.line.name, r.number);
    }
    InstrRef { id: InstrId { name: Name::new(&format!("{text}{}", id.id.name)).expect("names and numbers"), layer: id.id.layer.as_ref().map(|l| number(l, rounds)) }, ..id.clone() }
}

/// When the values of a round are read for the last time.
pub(crate) struct Uses<'a> {
    /// The values that belong to the round, which are those that the lines make and those that the loop carries: the number of the last line that uses
    /// each, or the number of lines if it is yielded.
    pub own: HashMap<&'a ValueName, usize>,
    /// The values from outside that the lines read. Every round needs them.
    pub outside: HashSet<&'a ValueName>,
}

impl<'a> Uses<'a> {
    pub fn of(body: &'a Body, carry: &'a [Carry]) -> Uses<'a> {
        let mut own: HashMap<_, _> = carry.iter().map(|c| (&c.name, 0)).collect();
        own.extend(body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (&o.name, k))));
        let mut outside = HashSet::new();
        let reads = body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.reads().into_iter().map(move |v| (v, k)));
        for (v, k) in reads.chain(body.yields.iter().map(|v| (v, body.lines.len()))) {
            match own.get_mut(v) {
                Some(last) => *last = k.max(*last),
                None => drop(outside.insert(v)),
            }
        }
        Uses { own, outside }
    }
}

/// Along which axes the pieces that the rounds of the loop `name` make of a value are put together. None if they are parts of a sum.
pub(crate) fn joined(ty: &Type, name: &Name) -> Vec<bool> {
    ty.axes.iter().map(|a| a.split.contains(&Digit { level: name.clone(), part: None })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Placed;
    use test_case::test_case;

    fn line(id: &str) -> InstrRef {
        let p: Placed = format!("{id}: silu x[] → y : {{}} f64").parse().unwrap();
        InstrRef { section: None, binary: p.binary, id: p.instr.id }
    }

    /// In round 2 of the loop i on the line lp1, and there in round 5 of the loop j on the line lp2@i.
    #[test_case("nvswitch:ar1", 0 => "nvswitch:ar1"; "outside of all loops")]
    #[test_case("nvswitch:ar1", 1 => "nvswitch:lp1_2_ar1"; "in a loop")]
    #[test_case("nvswitch:ar1", 2 => "nvswitch:lp1_2_lp2_2_5_ar1"; "in two loops")]
    #[test_case("nvswitch:ar1@j", 2 => "nvswitch:lp1_2_lp2_2_5_ar1@5"; "with a round in its name")]
    fn names_for_others(id: &str, loops: usize) -> String {
        let (lines, names) = (["chip:lp1", "chip:lp2@i"].map(|l| line(l).id), ["i", "j"].map(|n| Name::new(n).unwrap()));
        let rounds = [Round { line: &lines[0], name: &names[0], number: 2 }, Round { line: &lines[1], name: &names[1], number: 5 }];
        name(&line(id), &rounds[..loops]).to_string()
    }

    #[test_case("w@i" => "w@2"; "of a loop around the line")]
    #[test_case("w@7.a" => "w@7.a"; "a number")]
    #[test_case("w" => "w"; "none")]
    fn inputs(v: &str) -> String {
        let (line, i) = (line("chip:lp1").id, Name::new("i").unwrap());
        source(&v.parse().unwrap(), &[Round { line: &line, name: &i, number: 2 }]).to_string()
    }
}
