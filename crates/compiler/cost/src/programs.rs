//! The facts of a file with several programs, each on its own devices.
//!
//! ```text
//! program prep on cpu[0]          devices of all      facts of all
//!   cpu:m1: … → x                 0     cpu[0]        m1 on 0
//! program serve on chip[0..1]     1, 2  chip[0..1]    mv1 on 0, 1, 2  after m1
//!   pcie:mv1: move x from=prep                        m2 on 1, 2      after mv1
//!   chip:m2: matmul x …
//! ```
//!
//! A `move` is on the device that sends too, so that [`Times`](crate::Times) lets it wait for what makes the value there.

use crate::facts::Ctx;
use crate::lines::Lines;
use crate::{Error, Fact, Work};
use moonlet::{InstrRef, SystemFile};
use std::ops::Range;

#[derive(Debug, Clone, PartialEq)]
pub struct Programs {
    /// The facts of all programs. The devices of the first program have the first numbers.
    pub all: Vec<Fact>,
    /// In the order of the file.
    pub each: Vec<Program>,
}

/// One program by itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    /// Devices and lines are counted from 0 in this program. A `move` is only on those that receive.
    pub facts: Vec<Fact>,
    /// The place of each fact in [`Programs::all`].
    pub places: Vec<usize>,
    /// Its devices in [`Programs::all`].
    pub devices: Range<usize>,
}

/// The [`facts`](crate::facts()) of every program. A file with one unnamed program gives one [`Program`].
pub fn programs(file: &SystemFile) -> Result<Programs, Error> {
    if let Some(f) = file.verify()?.violations.first() {
        return Err(Error::Violation(f.clone().into()));
    }
    let flat = file.clone().unroll_layers()?;
    let (mut each, mut done, mut first) = (vec![], vec![], 0);
    for (k, s) in flat.sections.iter().enumerate() {
        let of = Ctx::new(&flat, k)?;
        let devices = first..first + of.devices;
        first = devices.end;
        let lines = Lines::new(of).all(&s.program.instrs)?;
        each.push(Program { facts: vec![], places: vec![], devices });
        done.push(lines);
    }
    let number = |a: &InstrRef| flat.sections.iter().position(|s| s.name() == a.section.as_ref());
    // what a line waits for in another program, as (program, line)
    let waits = |k: usize, line: usize| {
        let there = done[k].outside.iter().filter(move |(l, _)| *l == line).filter_map(|(_, a)| Some((number(a)?, InstrRef { section: None, ..a.clone() })));
        there.flat_map(|(p, a)| done[p].ends.get(&a).into_iter().flatten().map(move |l| (p, *l))).collect::<Vec<_>>()
    };
    let mut all: Vec<Fact> = vec![];
    // the verifier has seen that the programs do not wait for each other in a circle (SPEC-PROVISIONAL 2)
    while let Some(k) = (0..each.len()).find(|k| {
        let next = each[*k].places.len();
        next < done[*k].facts.len() && waits(*k, next).iter().all(|(p, l)| *l < each[*p].places.len())
    }) {
        let line = each[k].places.len();
        let fact = &done[k].facts[line];
        let (devices, count) = (each[k].devices.clone(), each[k].devices.len());
        let there = |d: &usize| if *d < count { devices.start + d } else { each[d - count].devices.start };
        let after = fact.after.iter().map(|a| each[k].places[*a]).chain(waits(k, line).iter().map(|(p, l)| each[*p].places[*l])).collect();
        all.push(Fact { devices: fact.devices.iter().map(there).collect(), after, ..fact.clone() });
        each[k].places.push(all.len() - 1);
    }
    for (p, d) in each.iter_mut().zip(done) {
        p.facts = d.facts;
        for f in &mut p.facts {
            let before = f.devices.len();
            f.devices.retain(|d| *d < p.devices.len());
            if let Work::Comm(c) = &mut f.work && f.devices.len() < before {
                c.group_size = f.devices.len();
            }
        }
    }
    Ok(Programs { all, each })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Times;
    use test_case::test_case;

    fn read(name: &str) -> Programs {
        let text = std::fs::read_to_string(format!("{}/../../moonlet/tests/corpus/sections/{name}.system.moonlet", env!("CARGO_MANIFEST_DIR"))).unwrap();
        programs(&SystemFile::parse(name, &text).unwrap()).unwrap()
    }

    /// Two programs that wait for each other can only be done in turns.
    #[test_case("prep-serve" => "ld1 0; ld2 0; m1 0 after 0 1; mv1 0 1 2 after 2; ld1 1 2; m1 1 2 after 3 4; ar1 1 2 after 5"; "one gives to the other")]
    #[test_case("ping-pong" => "ld1 0; e1 0 after 0; mv1 0 1 after 1; ld1 1; e1 1 after 3; mv1 1 0 after 4; e2 0 after 1 5; e2 1 after 2 4"; "each gives to the other")]
    fn together(name: &str) -> String {
        let numbers = |all: &[usize]| all.iter().map(|n| format!(" {n}")).collect::<String>();
        let line = |f: &Fact| format!("{}{}{}", f.at.split_once(':').unwrap().1, numbers(&f.devices), if f.after.is_empty() { String::new() } else { format!(" after{}", numbers(&f.after)) });
        read(name).all.iter().map(line).collect::<Vec<_>>().join("; ")
    }

    #[test]
    fn a_move_begins_when_the_value_is_made() {
        let p = read("prep-serve");
        let seconds: Vec<_> = p.all.iter().map(|f| if f.work.kind() == "load" { 0.0 } else { 1.0 }).collect();
        let times = Times::new(&p.all, &seconds, true);
        let begins = |k: usize| p.each[k].places.iter().map(|l| times.spans(*l)[0].start).collect::<Vec<_>>();
        assert_eq!((begins(0), begins(1)), (vec![0.0, 0.0, 0.0], vec![1.0, 0.0, 2.0, 3.0]));
    }

    /// All of x leaves the cpu, 8 × 4 cells of 8 bytes, and each chip gets a half over a link of its own.
    #[test]
    fn what_a_move_carries() {
        let p = read("prep-serve");
        let of = |f: &Fact| if let Work::Comm(c) = &f.work { (c.bytes_in, c.bytes_out, c.group_size, c.links.iter().map(|l| (l.kind.clone(), l.count)).collect::<Vec<_>>()) } else { panic!("{f:?}") };
        assert_eq!(of(&p.all[3]), (256, 128, 3, vec![("pcie".to_string(), 2)]));
        let own = &p.each[1].facts[0];
        assert_eq!((of(own).2, &own.devices[..], &own.after[..]), (2, &[0, 1][..], &[][..]));
    }
}
