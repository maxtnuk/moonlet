//! Loops whose rounds go through the pieces of an axis. The name of such a loop is a digit like that of a level: `tok:256/i` is the
//! i-th piece in round i, and `+i` is a sum over the rounds (SPEC 1.7).

use crate::ops::Kind;
use crate::system::Placed;
use crate::types::{Body, Carry, Digit, FileAxis, Instr, Layer, MarkKind, Name, Operand, Type, ValueName};
use std::collections::{BTreeSet, HashMap};

impl Type {
    /// The digits that it is split or partial over.
    fn digits(&self) -> impl Iterator<Item = &Digit> {
        self.axes.iter().flat_map(|a| &a.split).chain(self.placement.marked(MarkKind::Partial))
    }
}

impl Instr {
    /// The digits with which it reads a part of its operands, or that its results are split or partial over.
    pub(crate) fn digits(&self) -> impl Iterator<Item = &Digit> {
        self.op.written_axes().iter().flat_map(|x| &x.axes).flat_map(|a| &a.split).chain(self.outs().flat_map(|o| o.ty.digits()))
    }

    /// Whether it is a loop whose rounds make pieces of a value or parts of a sum.
    pub(super) fn makes_pieces(&self) -> bool {
        matches!(self.op.kind(), Kind::Loop { rounds, .. } if self.bodies.iter().any(|b| b.makes_pieces(&rounds.name)))
    }

    /// The loops of which a `load` reads another input, or another entry, in every round.
    pub(crate) fn rounds_loaded(&self) -> impl Iterator<Item = &Name> {
        let (source, file) = if let Kind::Load { source, file, .. } = self.op.kind() { (Some(source), file) } else { (None, &[][..]) };
        let entries = file.iter().filter_map(|a| if let FileAxis::One { at, .. } = a { Some(at) } else { None });
        source.and_then(|v| v.layer.as_ref()).into_iter().chain(entries).filter_map(|l| if let Layer::Loop(l) = l { Some(l) } else { None })
    }

    /// What a line takes a piece of, or a part of a sum, and the digits that do it: the brackets around an operand say more than its type
    /// `made`. Without brackets, as in `load` and `pad`, the type of the result does.
    pub(crate) fn cuts<'a>(&'a self, made: impl Fn(&ValueName) -> Option<&'a Type>) -> Vec<(&'a ValueName, Vec<&'a Digit>)> {
        if let Kind::Load { source, .. } = self.op.kind() {
            return vec![(source, self.out.ty.digits().collect())];
        }
        let bare = self.op.written_axes().is_empty();
        let cut = |x: &'a Operand| {
            let ty = made(&x.value)?;
            let read: Vec<&Digit> = if bare { self.outs().flat_map(|o| o.ty.digits()).collect() } else { x.axes.iter().flat_map(|a| &a.split).collect() };
            Some((&x.value, read.into_iter().filter(|d| ty.digits().all(|e| e != *d)).collect()))
        };
        self.op.operands().iter().filter_map(cut).collect()
    }
}

impl Body {
    /// Whether the rounds of the loop `name`, of which these are the lines, make pieces of a value or parts of a sum.
    pub(crate) fn makes_pieces(&self, name: &Name) -> bool {
        self.lines.iter().any(|p| p.instr.digits().any(|d| d.level == *name) || p.instr.bodies.iter().any(|b| b.makes_pieces(name)))
    }
}

/// The loops of which a value is another one in every round: what a loop carries, an input with the round in its name, a piece or a
/// part of a sum, and what is computed from these.
#[derive(Debug, Clone, Default)]
pub(crate) struct Changing<'a>(HashMap<&'a ValueName, BTreeSet<&'a Name>>);

impl<'a> Changing<'a> {
    /// What the loop `name` carries is another value in every round of it, and of those loops in which `first` is.
    pub(crate) fn carry(&mut self, c: &'a Carry, name: &'a Name) {
        let first = self.0.get(&c.first).into_iter().flatten().copied();
        let all = first.chain([name]).collect();
        self.0.insert(&c.name, all);
    }

    /// Whether the value is another one in every round of the loop `name`.
    pub(crate) fn has(&self, v: &ValueName, name: &Name) -> bool {
        self.0.get(v).is_some_and(|c| c.contains(name))
    }

    /// Adds what these lines make to what is known about the values around them. `loops` are those that the lines are in. The order of the lines does not matter.
    pub(crate) fn follow(&mut self, lines: &'a [Placed], loops: &[&'a Name]) {
        let mut again = true;
        while again {
            again = false;
            for i in lines.iter().map(|p| &p.instr) {
                let results: Vec<BTreeSet<&Name>> = match i.op.kind() {
                    Kind::Loop { rounds, carry } => {
                        let Some(body) = i.bodies.first() else { continue };
                        let (mut inside, loops) = (self.clone(), [loops, &[&rounds.name]].concat());
                        for c in carry {
                            let first = self.0.get(&c.first).into_iter().flatten().copied();
                            inside.0.insert(&c.name, first.chain([&rounds.name]).collect());
                        }
                        loop {
                            inside.follow(&body.lines, &loops);
                            let next = |y| inside.0.get(y).cloned().unwrap_or_default();
                            let grown: Vec<_> = carry.iter().zip(&body.yields).map(|(c, y)| (&c.name, next(y))).filter(|(c, new)| !new.is_subset(&inside.0[c])).collect();
                            if grown.is_empty() {
                                break;
                            }
                            grown.into_iter().for_each(|(c, new)| inside.0.entry(c).or_default().extend(new));
                        }
                        // after the loop there is one value
                        let after = |y| inside.0.get(y).into_iter().flatten().copied().filter(|n| **n != rounds.name).collect();
                        body.yields.iter().map(after).collect()
                    }
                    _ => vec![self.of_line(i, loops); 1 + i.more.len()],
                };
                for (o, new) in i.outs().zip(results) {
                    let old = self.0.entry(&o.name).or_default();
                    again |= !new.is_subset(old);
                    old.extend(new);
                }
            }
        }
    }

    /// The loops of which the results of a line that is not a loop are other ones in every round.
    fn of_line(&self, i: &'a Instr, loops: &[&'a Name]) -> BTreeSet<&'a Name> {
        let named = i.rounds_loaded();
        let split = i.digits().map(|d| &d.level).filter(|n| loops.contains(n));
        i.op.inputs().into_iter().filter_map(|v| self.0.get(v)).flatten().copied().chain(named).chain(split).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::System;
    use test_case::test_case;

    /// The program with these lines.
    fn read(lines: &str) -> System {
        System::parse("x", &format!("topology\n  level core device\n  level chip = core × 2  noc bw=64\n\nprogram\n{lines}  return y\n")).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `body` is what the rounds do with x, y and z of the axis a.
    fn looped(head: &str, body: &str) -> System {
        read(&format!("  core:ld1: load x ← ext → x : {{a:4}} f32 ^\n  core:lp1: loop {head}  after(core:ld1)\n{body}"))
    }

    #[test_case("silu x[a/i] → p : {a:4/i} f32 ^core", true; "it cuts an axis")]
    #[test_case("matmul x[a/i], x[a/i] contract=a → p : {} f32 ^core +i", true; "it makes a part of a sum")]
    #[test_case("silu x[a/core] → p : {a:4/core} f32", false; "a level cuts an axis")]
    #[test_case("silu x[a] → p : {a:4} f32 ^", false; "nothing is cut")]
    fn loops_that_make_pieces(line: &str, want: bool) {
        let s = looped("i:2 → y : {a:4} f32 ^", &format!("    core:e1: {line}\n    yield p\n"));
        let lines = &s.program.instrs;
        let i = lines.iter().find(|p| !p.instr.bodies.is_empty()).unwrap();
        assert_eq!(i.instr.bodies[0].makes_pieces(&Name::new("i").unwrap()), want);
        assert!(!i.instr.bodies[0].makes_pieces(&Name::new("j").unwrap()));
    }

    #[test]
    fn pieces_that_only_an_inner_loop_reads() {
        let s = looped("i:2 → y : {a:4} f32 ^", "    core:lp2: loop j:2 → r : {a:4} f32 ^\n      core:e1: silu x[a/i] → p : {a:4} f32 ^\n      yield p\n    yield r\n");
        let body = &s.program.instrs.iter().find_map(|p| p.instr.bodies.first()).unwrap();
        assert!(body.makes_pieces(&Name::new("i").unwrap()));
    }

    #[test]
    fn the_order_of_the_lines_does_not_matter() {
        let s = read("  core:e1: silu h[a] → p : {a:4} f32 ^\n  core:e2: silu p[a] → y : {a:4} f32 ^  after(core:e1)\n");
        let (h, i): (ValueName, Name) = ("h".parse().unwrap(), Name::new("i").unwrap());
        let mut lines = s.program.instrs.clone();
        for _ in 0..2 {
            let mut known = Changing(HashMap::from([(&h, BTreeSet::from([&i]))]));
            known.follow(&lines, &[&i]);
            assert!(known.0.len() == 3 && known.0.values().all(|l| l.contains(&i)), "{known:?}");
            lines.reverse();
        }
    }

    /// The devices are the same in every round.
    #[test]
    fn pieces_change_with_the_round_and_not_with_the_device() {
        let s = looped("i:2 → y : {a:4, b:4/core} f32", "    core:e1: silu x[a/i, b/core] → p : {a:4/i, b:4/core} f32\n    yield p\n");
        let i = Name::new("i").unwrap();
        let mut known = Changing::default();
        known.follow(&s.program.instrs.iter().find_map(|p| p.instr.bodies.first()).unwrap().lines, &[&i]);
        assert_eq!(known.0.into_values().collect::<Vec<_>>(), [BTreeSet::from([&i])]);
    }

    /// Two values change places from round to round, so both change if one does, which only a second look at the body shows.
    #[test]
    fn what_changes_in_an_inner_loop_changes_what_it_makes() {
        let s = looped("i:2 carry h=x → y : {a:4} f32 ^", "    core:lp2: loop j:3 carry p=x, q=h → r : {a:4} f32 ^, s : {a:4} f32 ^
      core:e1: silu q[a] → t : {a:4} f32 ^
      core:e2: silu p[a] → u : {a:4} f32 ^
      yield t, u
    yield r\n");
        let lines = &s.program.instrs;
        let outer = &lines.iter().find(|p| !p.instr.bodies.is_empty()).unwrap().instr;
        let (h, i): (ValueName, Name) = ("h".parse().unwrap(), Name::new("i").unwrap());
        let mut known = Changing(HashMap::from([(&h, BTreeSet::from([&i]))]));
        known.follow(&outer.bodies[0].lines, &[&i]);
        // after the inner loop, its results are the same for all j
        for v in ["r", "s"] {
            assert_eq!(known.0[&v.parse::<ValueName>().unwrap()], BTreeSet::from([&i]), "{v}");
        }
        let mut around = Changing::default();
        around.follow(lines, &[]);
        assert!(around.0.values().all(|loops| loops.is_empty()), "{around:?}");
    }
}
