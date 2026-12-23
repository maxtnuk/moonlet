//! Loops whose rounds go through the pieces of an axis. The name of such a loop is a digit like that of a level: `tok:256/i` is the
//! i-th piece in round i, and `+i` is a sum over the rounds (SPEC 1.7).

use crate::ops::Kind;
use crate::system::Placed;
use crate::types::{Body, Digit, Instr, Layer, MarkKind, Name, Operand, Placement, Type, ValueName};
use std::collections::{BTreeSet, HashMap};

/// The digits that a type is split or partial over.
pub(crate) fn digits(ty: &Type) -> impl Iterator<Item = &Digit> {
    let marks = match &ty.placement {
        Placement::Full => &[][..],
        Placement::Marks(m) => m,
    };
    ty.axes.iter().flat_map(|a| &a.split).chain(marks.iter().filter(|m| m.kind == MarkKind::Partial).map(|m| &m.digit))
}

/// The digits with which a line reads a part of its operands, or that its results are split or partial over.
pub(crate) fn of_line(i: &Instr) -> impl Iterator<Item = &Digit> {
    i.op.written_axes().iter().flat_map(|x| &x.axes).flat_map(|a| &a.split).chain(i.outs().flat_map(|o| digits(&o.ty)))
}

/// Whether the rounds of the loop `name` make pieces of a value or parts of a sum.
pub(crate) fn makes(name: &Name, body: &Body) -> bool {
    body.lines.iter().any(|p| of_line(&p.instr).any(|d| d.level == *name) || p.instr.bodies.iter().any(|b| makes(name, b)))
}

/// The loops of which a value is another one in every round: what a loop carries, an input with the round in its name, a piece or a
/// part of a sum, and what is computed from these.
pub(crate) type Changing<'a> = HashMap<&'a ValueName, BTreeSet<&'a Name>>;

/// Adds what these lines make to what is known about the values around them. `loops` are those that the lines are in. The order of the lines does not matter.
pub(crate) fn follow<'a>(lines: &'a [Placed], loops: &[&'a Name], known: &mut Changing<'a>) {
    let mut again = true;
    while again {
        again = false;
        for i in lines.iter().map(|p| &p.instr) {
            let results: Vec<BTreeSet<&Name>> = match i.op.kind() {
                Kind::Loop { rounds, carry } => {
                    let Some(body) = i.bodies.first() else { continue };
                    let (mut inside, loops) = (known.clone(), [loops, &[&rounds.name]].concat());
                    for c in carry {
                        let first = known.get(&c.first).into_iter().flatten().copied();
                        inside.insert(&c.name, first.chain([&rounds.name]).collect());
                    }
                    loop {
                        follow(&body.lines, &loops, &mut inside);
                        let next = |y| inside.get(y).cloned().unwrap_or_default();
                        let grown: Vec<_> = carry.iter().zip(&body.yields).map(|(c, y)| (&c.name, next(y))).filter(|(c, new)| !new.is_subset(&inside[c])).collect();
                        if grown.is_empty() {
                            break;
                        }
                        grown.into_iter().for_each(|(c, new)| inside.entry(c).or_default().extend(new));
                    }
                    // after the loop there is one value
                    let after = |y| inside.get(y).into_iter().flatten().copied().filter(|n| **n != rounds.name).collect();
                    body.yields.iter().map(after).collect()
                }
                _ => vec![changing(i, loops, known); 1 + i.more.len()],
            };
            for (o, new) in i.outs().zip(results) {
                let old = known.entry(&o.name).or_default();
                again |= !new.is_subset(old);
                old.extend(new);
            }
        }
    }
}

/// The loops of which the results of a line that is not a loop are other ones in every round.
fn changing<'a>(i: &'a Instr, loops: &[&'a Name], known: &Changing<'a>) -> BTreeSet<&'a Name> {
    let source = if let Kind::Load { source, .. } = i.op.kind() { source.layer.as_ref() } else { None };
    let named = source.and_then(|l| if let Layer::Loop(l) = l { Some(l) } else { None });
    let split = of_line(i).map(|d| &d.level).filter(|n| loops.contains(n));
    i.op.inputs().into_iter().filter_map(|v| known.get(v)).flatten().copied().chain(named).chain(split).collect()
}

/// What a line takes a piece of, or a part of a sum, and the digits that do it: the brackets around an operand say more than its type
/// `made`. Without brackets, as in `load` and `pad`, the type of the result does.
pub(crate) fn cuts<'a>(i: &'a Instr, made: impl Fn(&ValueName) -> Option<&'a Type>) -> Vec<(&'a ValueName, Vec<&'a Digit>)> {
    if let Kind::Load { source, .. } = i.op.kind() {
        return vec![(source, digits(&i.out.ty).collect())];
    }
    let bare = i.op.written_axes().is_empty();
    let cut = |x: &'a Operand| {
        let ty = made(&x.value)?;
        let read: Vec<&Digit> = if bare { i.outs().flat_map(|o| digits(&o.ty)).collect() } else { x.axes.iter().flat_map(|a| &a.split).collect() };
        Some((&x.value, read.into_iter().filter(|d| digits(ty).all(|e| e != *d)).collect()))
    };
    i.op.operands().iter().filter_map(cut).collect()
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
        assert_eq!(makes(&Name::new("i").unwrap(), &i.instr.bodies[0]), want);
        assert!(!makes(&Name::new("j").unwrap(), &i.instr.bodies[0]));
    }

    #[test]
    fn pieces_that_only_an_inner_loop_reads() {
        let s = looped("i:2 → y : {a:4} f32 ^", "    core:lp2: loop j:2 → r : {a:4} f32 ^\n      core:e1: silu x[a/i] → p : {a:4} f32 ^\n      yield p\n    yield r\n");
        let body = &s.program.instrs.iter().find_map(|p| p.instr.bodies.first()).unwrap();
        assert!(makes(&Name::new("i").unwrap(), body));
    }

    #[test]
    fn the_order_of_the_lines_does_not_matter() {
        let s = read("  core:e1: silu h[a] → p : {a:4} f32 ^\n  core:e2: silu p[a] → y : {a:4} f32 ^  after(core:e1)\n");
        let (h, i): (ValueName, Name) = ("h".parse().unwrap(), Name::new("i").unwrap());
        let mut lines = s.program.instrs.clone();
        for _ in 0..2 {
            let mut known = Changing::from([(&h, BTreeSet::from([&i]))]);
            follow(&lines, &[&i], &mut known);
            assert!(known.len() == 3 && known.values().all(|l| l.contains(&i)), "{known:?}");
            lines.reverse();
        }
    }

    /// The devices are the same in every round.
    #[test]
    fn pieces_change_with_the_round_and_not_with_the_device() {
        let s = looped("i:2 → y : {a:4, b:4/core} f32", "    core:e1: silu x[a/i, b/core] → p : {a:4/i, b:4/core} f32\n    yield p\n");
        let i = Name::new("i").unwrap();
        let mut known = Changing::new();
        follow(&s.program.instrs.iter().find_map(|p| p.instr.bodies.first()).unwrap().lines, &[&i], &mut known);
        assert_eq!(known.into_values().collect::<Vec<_>>(), [BTreeSet::from([&i])]);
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
        let mut known = Changing::from([(&h, BTreeSet::from([&i]))]);
        follow(&outer.bodies[0].lines, &[&i], &mut known);
        // after the inner loop, its results are the same for all j
        for v in ["r", "s"] {
            assert_eq!(known[&v.parse::<ValueName>().unwrap()], BTreeSet::from([&i]), "{v}");
        }
        let mut around = Changing::new();
        follow(lines, &[], &mut around);
        assert!(around.values().all(|loops| loops.is_empty()), "{around:?}");
    }
}
