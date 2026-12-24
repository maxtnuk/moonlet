//! The lines of a plan with every round of its loops, and which value each of them means.
//!
//! ```text
//! chip:lp1: loop i:2 carry s=h0 → s2, y      lines   e1₀  e2₀  e1₁  e2₁  lp1
//!   chip:e1: mul x[t/i], s[h] → a            values  a₀   n₀   a₁   n₁   y
//!   chip:e2: silu s[h] → n
//!   yield n, a                               e1₁ reads n₀ as s, and s2 is n₁
//! ```
//!
//! They are found by the rounds that each [`Fact`] names, and not by their order: with `ahead` the rounds are mixed.

use moonlet::ops::Kind;
use moonlet::{Placed, Rounds as Numbers, Turns, Value, ValueName};
use moonlet_cost::Fact;
use std::collections::{BTreeSet, HashMap};

/// The loops around a line, the outermost first: the line of each, and its round, counted from 0.
pub type Around = Vec<(usize, usize)>;

pub struct Line<'a> {
    pub placed: &'a Placed,
    pub around: Around,
    /// Values. For a loop, those from outside that its rounds read by their name.
    pub reads: Vec<usize>,
    /// Values. For a loop, those that it puts together out of its rounds.
    pub makes: Vec<usize>,
    pub rounds: Option<Loop<'a>>,
}

pub struct Loop<'a> {
    pub numbers: &'a Numbers,
    /// Of every round. Those that the loop carries come first.
    pub yields: Vec<Vec<usize>>,
    inside: Vec<usize>,
    carries: usize,
}

pub struct Made<'a> {
    pub value: &'a Value,
    pub around: Around,
    /// What the lines after the loop call it, if the loop carries it.
    pub later: Option<&'a ValueName>,
}

enum Named {
    Value(usize),
    /// What a loop yields last: the line of the loop, and which of its results.
    Carried(usize, usize),
}

/// First a line for every fact, then one for every loop.
pub struct Rounds<'a> {
    pub lines: Vec<Line<'a>>,
    pub values: Vec<Made<'a>>,
    /// By the loops around the line that makes the value.
    names: HashMap<(Around, &'a ValueName), Named>,
    turns: HashMap<*const Placed, Turns<'a>>,
}

impl<'a> Rounds<'a> {
    /// `facts` are those of `program`, whose loops over layers are written out.
    pub fn new(program: &'a [Placed], facts: &[Fact]) -> Rounds<'a> {
        let mut all = Rounds { lines: vec![], values: vec![], names: HashMap::new(), turns: HashMap::new() };
        let mut loops: Vec<Line<'a>> = vec![];
        let top: HashMap<String, &'a Placed> = program.iter().map(|p| (p.at().to_string(), p)).collect();
        let mut numbers: HashMap<(Around, *const Placed), usize> = HashMap::new();
        for (k, f) in facts.iter().enumerate() {
            let mut around = vec![];
            let mut placed = top[f.rounds.first().map_or(&f.at, |r| &r.of)];
            for r in &f.rounds {
                let p = placed;
                let (Kind::Loop { rounds, carry }, [body]) = (p.instr.op.kind(), &p.instr.bodies[..]) else { unreachable!("only a loop has rounds") };
                let at = *numbers.entry((around.clone(), std::ptr::from_ref(p))).or_insert_with(|| {
                    let yields = vec![vec![]; rounds.count];
                    let rounds = Some(Loop { numbers: rounds, yields, inside: vec![], carries: carry.len() });
                    loops.push(Line { placed: p, around: around.clone(), reads: vec![], makes: vec![], rounds });
                    facts.len() + loops.len() - 1
                });
                loops[at - facts.len()].rounds.iter_mut().for_each(|l| l.inside.push(k));
                around.push((at, r.number - rounds.first));
                placed = &body.lines[r.line];
            }
            let makes = placed.instr.outs().map(|o| all.add(o, &around)).collect();
            all.lines.push(Line { placed, around, reads: vec![], makes, rounds: None });
        }
        for (k, l) in loops.iter_mut().enumerate() {
            let carries = l.rounds.as_ref().map_or(0, |r| r.carries);
            let carried = l.placed.instr.outs().take(carries).enumerate();
            all.names.extend(carried.map(|(n, o)| ((l.around.clone(), &o.name), Named::Carried(facts.len() + k, n))));
            l.makes = l.placed.instr.outs().skip(carries).map(|o| all.add(o, &l.around)).collect();
            all.turns.extend(l.placed.turns().map(|t| (std::ptr::from_ref(l.placed), t)));
        }
        all.lines.extend(loops);
        all.read();
        all
    }

    fn add(&mut self, value: &'a Value, around: &Around) -> usize {
        self.values.push(Made { value, around: around.clone(), later: None });
        self.names.insert((around.clone(), &value.name), Named::Value(self.values.len() - 1));
        self.values.len() - 1
    }

    fn read(&mut self) {
        for k in 0..self.lines.len() {
            let l = &self.lines[k];
            let Some(Loop { numbers, carries, .. }) = &l.rounds else { continue };
            let yielded = |n: usize| l.placed.instr.bodies[0].yields.iter().filter_map(|v| self.find(&[&l.around[..], &[(k, n)]].concat(), v)).collect();
            let yields: Vec<Vec<usize>> = (0..numbers.count).map(yielded).collect();
            let carried: Vec<_> = l.placed.instr.outs().take(*carries).map(|o| &o.name).zip(yields.last().into_iter().flatten().copied()).collect();
            carried.into_iter().for_each(|(name, v)| self.values[v].later = Some(name));
            self.lines[k].rounds.iter_mut().for_each(|r| r.yields.clone_from(&yields));
        }
        for k in 0..self.lines.len() {
            let l = &self.lines[k];
            // the first values of what a loop carries come first, and are not read by the loop but in its first round
            let skipped = l.rounds.as_ref().map_or(0, |r| r.carries);
            let mut reads: Vec<usize> = l.placed.instr.reads().into_iter().skip(skipped).filter_map(|v| self.find(&l.around, v)).collect();
            if l.rounds.is_some() {
                // several of its lines can read the same
                let mut seen = BTreeSet::new();
                reads.retain(|v| seen.insert(*v));
            }
            self.lines[k].reads = reads;
        }
    }

    /// The value that a line inside of these loops means by a name.
    pub fn find(&self, around: &[(usize, usize)], name: &'a ValueName) -> Option<usize> {
        let mut name = name;
        for depth in (0..around.len()).rev() {
            let (at, round) = around[depth];
            let (made, there) = self.turns[&std::ptr::from_ref(self.lines[at].placed)].value(name, round);
            name = there;
            if let Some(round) = made {
                return self.made(&[&around[..depth], &[(at, round)]].concat(), name);
            }
        }
        self.made(&[], name)
    }

    /// Only of lines directly inside of these loops.
    fn made(&self, around: &[(usize, usize)], name: &'a ValueName) -> Option<usize> {
        match *self.names.get(&(around.to_vec(), name))? {
            Named::Value(v) => Some(v),
            Named::Carried(at, n) => {
                let l = &self.lines[at];
                let last = l.rounds.as_ref()?.numbers.count.checked_sub(1)?;
                self.find(&[around, &[(at, last)]].concat(), &l.placed.instr.bodies[0].yields[n])
            }
        }
    }

    /// What a line waits for. A loop waits for what its lines wait for outside of it.
    pub fn after(&self, k: usize, facts: &[Fact]) -> Vec<usize> {
        let Some(l) = &self.lines[k].rounds else { return facts[k].after.clone() };
        let inside: BTreeSet<usize> = l.inside.iter().copied().collect();
        l.inside.iter().flat_map(|i| &facts[*i].after).filter(|a| !inside.contains(a)).copied().collect::<BTreeSet<_>>().into_iter().collect()
    }

    pub fn devices(&self, k: usize, facts: &[Fact]) -> Vec<usize> {
        let Some(l) = &self.lines[k].rounds else { return facts[k].devices.clone() };
        l.inside.iter().flat_map(|i| &facts[*i].devices).copied().collect::<BTreeSet<_>>().into_iter().collect()
    }

    /// The axis that the rounds divide.
    pub fn along(&self) -> Option<String> {
        let numbers = self.lines.iter().find_map(|l| Some(l.rounds.as_ref()?.numbers))?;
        let axes = self.values.iter().filter(|v| !v.around.is_empty()).flat_map(|v| &v.value.ty.axes);
        axes.filter(|a| a.split.iter().any(|d| d.level == numbers.name)).map(|a| a.name.to_string()).next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    /// The inner loop begins with what the outer one carries, and the outer one carries on what the inner one gives.
    const PLAN: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:8, h:4} f32 ^
  chip:ld2: load h0 ← ext → h0 : {h:4} f32 ^
  chip:lp1: loop i:2 carry s=h0 → s2 : {h:4} f32 ^, y : {t:8, h:4} f32 ^  after(chip:ld1, chip:ld2)
    chip:e1: mul x[t/i, h], x[t/i, h] → a : {t:8/i, h:4} f32 ^chip
    chip:lp2: loop j:2 carry u=s → r : {h:4} f32 ^
      chip:e2: silu u[h] → v : {h:4} f32 ^
      yield v
    yield r, a
  chip:e3: mul y[t, h], s2[h] → z : {t:8, h:4} f32 ^  after(chip:lp1)
  return z
";

    fn lines(plan: &str) -> Vec<String> {
        let system = System::parse("rounds", plan).unwrap_or_else(|e| panic!("{e}\n{plan}"));
        let facts = moonlet_cost::facts(&system).unwrap_or_else(|e| panic!("{e}\n{plan}"));
        let all = Rounds::new(&system.program.instrs, &facts);
        let low = |around: &Around| around.iter().map(|(_, n)| ["₀", "₁"][*n]).collect::<String>();
        let names = |of: &[usize]| of.iter().map(|v| format!(" {}{}", all.values[*v].value.name, low(&all.values[*v].around))).collect::<String>();
        all.lines.iter().map(|l| {
            let yields: String = l.rounds.iter().flat_map(|r| &r.yields).map(|y| format!("; yields{}", names(y))).collect();
            format!("{}{}:{} →{}{yields}", l.placed.instr.id, low(&l.around), names(&l.reads), names(&l.makes))
        }).collect()
    }

    #[test_case("e2₀₀" => " h0 → v₀₀"; "the first round of both")]
    #[test_case("e2₀₁" => " v₀₀ → v₀₁"; "what the round before gave")]
    #[test_case("e2₁₀" => " v₀₁ → v₁₀"; "what the inner loop gave in the round before")]
    #[test_case("e3" => " y v₁₁ → z"; "after both loops")]
    #[test_case("lp1" => " x → y; yields v₀₁ a₀; yields v₁₁ a₁"; "a loop reads what is from outside, but not what it begins with")]
    #[test_case("lp2₁" => " →; yields v₁₀; yields v₁₁"; "a loop in a round")]
    fn which_value(line: &str) -> String {
        let all = lines(PLAN);
        all.iter().find_map(|l| l.strip_prefix(&format!("{line}:"))).unwrap_or_else(|| panic!("{all:#?}")).to_string()
    }

    /// With `ahead` the lines of the rounds are mixed, and each still has the values of its own round.
    #[test]
    fn mixed_rounds() {
        let plan = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:8, h:4} f32 ^
  chip:lp1: loop i:2 ahead=1 → y : {t:8, h:4} f32 ^  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → a : {t:8/i, h:4/chip} f32
    nvswitch:ag1: all_gather a group=chip axis=h order=[0 1] → b : {t:8/i, h:4} f32 ^chip  after(chip:e1)
    chip:e2: silu b[t/i, h] → c : {t:8/i, h:4} f32 ^chip  after(nvswitch:ag1)
    yield c
  return y
";
        assert_eq!(lines(plan)[1..7], ["e1₀: x → a₀", "ag1₀: a₀ → b₀", "e1₁: x → a₁", "ag1₁: a₁ → b₁", "e2₀: b₀ → c₀", "e2₁: b₁ → c₁"]);
    }
}
