//! What the lines inside of a loop see in one round: which pieces the digit of the loop means, which values there are, and which names the
//! round gives to files and messages.

use moonlet::{Digit, InstrId, InstrRef, Name, Type, ValueName};
use crate::Block;
use moonlet_split::{Machine, Values};

/// What a line sees: outside of all loops, or in a round of one.
#[derive(Clone, Copy)]
pub(crate) struct Around<'a> {
    pub machine: &'a Machine,
    pub values: &'a Values<'a>,
    /// The loops around the line, outermost first.
    pub rounds: &'a [Round<'a>],
}

#[derive(Clone)]
pub(crate) struct Round<'a> {
    pub line: &'a InstrId,
    /// The `i` of `loop i:4`.
    pub name: &'a Name,
    /// What `@i` stands for.
    pub number: usize,
}

impl Round<'_> {
    /// `None` if no loop around the line has this name.
    pub fn number(rounds: &[Round], name: &Name) -> Option<usize> {
        rounds.iter().find(|r| r.name == name).map(|r| r.number)
    }

    /// The input that a `load` reads in this round: `w@2` for `w@i`.
    pub fn source(v: &ValueName, rounds: &[Round]) -> ValueName {
        v.in_rounds(|name| Round::number(rounds, name))
    }
}

impl Around<'_> {
    /// The name of a line for others, who do not know the round: `lp1_2_ar1` for `ar1` in round 2 of the loop on the line `lp1`. So no two values that
    /// one device sends to another one after the other have the same name.
    pub fn name(&self, id: &InstrRef) -> InstrRef {
        let rounds = self.rounds;
        if rounds.is_empty() {
            return id.clone();
        }
        let mut text = String::new();
        for (k, r) in rounds.iter().enumerate() {
            let layer = r.line.layer.as_ref().map_or(String::new(), |l| format!("_{}", l.in_rounds(|name| Round::number(&rounds[..k], name))));
            text += &format!("{}{layer}_{}_", r.line.name, r.number);
        }
        InstrRef { id: InstrId { name: Name::new(&format!("{text}{}", id.id.name)).expect("names and numbers"), layer: id.id.layer.as_ref().map(|l| l.in_rounds(|name| Round::number(rounds, name))) }, ..id.clone() }
    }
}

/// For each axis, whether the pieces of the rounds are joined along it. All `false` if they are parts of a sum.
fn joined(ty: &Type, name: &Name) -> Vec<bool> {
    ty.axes.iter().map(|a| a.split.contains(&Digit { level: name.clone(), part: None })).collect()
}

/// Where the piece of round `n` goes in the result of the loop `name`, and whether it is added to what is there. The first part of a sum is not.
pub(crate) fn cells(ty: &Type, name: &Name, n: usize, machine: &Machine) -> Result<(Block, bool), moonlet_split::Error> {
    let along = joined(ty, name);
    let cells = along.iter().zip(machine.local_shape(ty)?).map(|(cut, size)| if *cut { n * size..(n + 1) * size } else { 0..size }).collect();
    Ok((cells, n > 0 && !along.contains(&true)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Placed;
    use moonlet_split::DeviceProgram;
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
        let program = DeviceProgram::parse("t", "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\n\nprogram\n  chip:e1: position axis=a → y : {a:2} i32 ^\n  return y\n").unwrap();
        let (machine, values) = (&program.machine, program.values());
        Around { machine, values: &values, rounds: &rounds[..loops] }.name(&line(id)).to_string()
    }

    /// On a chip with 2 of the 4 cells of `a`, round `n` of `loop i:3`.
    #[test_case("{a:4/chip, t:6/i}", 0 => (vec![0..2, 0..2], false); "the first piece")]
    #[test_case("{a:4/chip, t:6/i}", 2 => (vec![0..2, 4..6], false); "the last piece")]
    #[test_case("{a:4/chip, b:3}", 0 => (vec![0..2, 0..3], false); "the first part of a sum")]
    #[test_case("{a:4/chip, b:3}", 2 => (vec![0..2, 0..3], true); "another part of a sum")]
    fn where_the_piece_of_a_round_goes(ty: &str, n: usize) -> (Block, bool) {
        let i = Name::new("i").unwrap();
        let machine = Machine::new(vec![(Name::new("chip").unwrap(), 2)], vec![]).unwrap().in_round(&i, 3, n);
        cells(&format!("{ty} f64").parse().unwrap(), &i, n, &machine).unwrap()
    }

    #[test_case("w@i" => "w@2"; "of a loop around the line")]
    #[test_case("w@7.a" => "w@7.a"; "a number")]
    #[test_case("w" => "w"; "none")]
    fn inputs(v: &str) -> String {
        let (line, i) = (line("chip:lp1").id, Name::new("i").unwrap());
        Round::source(&v.parse().unwrap(), &[Round { line: &line, name: &i, number: 2 }]).to_string()
    }
}
