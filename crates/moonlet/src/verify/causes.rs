//! One mistake can break rules on several lines: if a line says `^` for a sum, the `all_reduce` that reads it has nothing to add up.

use super::{Rule, SystemFinding};
use crate::ops::Kind;
use crate::program::parts::Parts;
use crate::system::Placed;
use crate::types::ValueName;
use std::collections::{BTreeMap, HashMap};

struct Line<'a> {
    program: usize,
    reads: Vec<&'a ValueName>,
    /// `None` for `yield` and `return`.
    placed: Option<&'a Placed>,
    /// The line whose results it is about: for a `yield`, that of the loop.
    of: usize,
}

type Lines<'a> = BTreeMap<usize, Line<'a>>;

impl Parts<'_> {
    /// Puts the violations that can come from others behind them, and gives their number. `titles` are the lines on which the programs begin.
    pub(super) fn causes_first(&self, titles: &[usize], all: &mut Vec<SystemFinding>) -> usize {
        if all.len() < 2 {
            return 0;
        }
        let mut lines = Lines::new();
        for (program, (p, title)) in self.parts.iter().zip(titles).enumerate() {
            let end = walk(&p.program.instrs, title + 1 + p.program.splits.len(), program, &mut lines);
            lines.insert(end, Line { program, reads: p.returns.iter().collect(), placed: None, of: end });
        }
        let mut makers: HashMap<(usize, &ValueName), usize> = HashMap::new();
        for (at, l) in &lines {
            for o in l.placed.iter().flat_map(|p| p.instr.outs()) {
                makers.entry((l.program, &o.name)).or_insert(*at);
            }
        }
        let follows = |f: &SystemFinding| lines.get(&f.line).is_some_and(|l| from_another(f, l, all, &lines, &makers));
        let follow: Vec<bool> = all.iter().map(follows).collect();
        let (mut first, mut then) = (vec![], vec![]);
        for (f, follow) in std::mem::take(all).into_iter().zip(follow) {
            if follow { then.push(SystemFinding { help: None, ..f }) } else { first.push(f) }
        }
        // the other rules about types use the sizes
        first.sort_by_key(|f| f.rule != Rule::N2);
        let n = then.len();
        all.extend(first.into_iter().chain(then));
        n
    }
}

/// Whether `f`, which is about `l`, can be there only because of another of `all`.
fn from_another(f: &SystemFinding, l: &Line, all: &[SystemFinding], lines: &Lines, makers: &HashMap<(usize, &ValueName), usize>) -> bool {
    let here = |rules: &[Rule]| all.iter().any(|c| c.line == f.line && rules.contains(&c.rule));
    // the violations on other lines of this program
    let others = || all.iter().filter_map(|c| Some((c, lines.get(&c.line)?))).filter(|(_, m)| m.program == l.program);
    match f.rule {
        Rule::F4 => here(&[Rule::F3]),
        // the name in after is right, and the line that it means has the wrong binary
        Rule::F5 => others().filter(|(c, _)| c.rule == Rule::L5).filter_map(|(_, m)| m.placed).any(|m| {
            let after = l.placed.iter().flat_map(|p| &p.instr.after);
            after.into_iter().any(|r| r.id == m.instr.id && r.binary != m.binary)
        }),
        Rule::F8 => here(&[Rule::F5]),
        // the input has the name that is read
        Rule::F7 | Rule::RT3 => others().filter(|(c, _)| c.rule == Rule::LD1).filter_map(|(_, m)| m.placed).any(|m| {
            matches!(m.instr.op.kind(), Kind::Load { source, .. } if l.reads.contains(&source) && !makers.contains_key(&(l.program, source)))
        }),
        rule if !of_inputs(rule) => false,
        rule if !read_wrongly(rule) && here(&[Rule::F7, Rule::O1, Rule::O2, Rule::O3, Rule::N2]) => true,
        _ => l.reads.iter().filter_map(|v| makers.get(&(l.program, *v))).any(|m| *m < f.line && others().any(|(c, l)| l.of == *m && (of_result(c.rule) || c.rule == Rule::N1 && !only_marks(c)))),
    }
}

/// Adds these lines and those inside of them to `out`. Gives the number of the line after them.
fn walk<'a>(all: &'a [Placed], mut at: usize, program: usize, out: &mut Lines<'a>) -> usize {
    for p in all {
        out.insert(at, Line { program, reads: p.instr.reads(), placed: Some(p), of: at });
        let of = at;
        at += 1;
        for b in &p.instr.bodies {
            at = walk(&b.lines, at, program, out);
            out.insert(at, Line { program, reads: b.yields.iter().collect(), placed: None, of });
            at += 1;
        }
    }
    at
}

/// The rules about how a line writes a value that it reads.
fn read_wrongly(rule: Rule) -> bool {
    matches!(rule, Rule::F7 | Rule::O1 | Rule::O2 | Rule::O3)
}

/// Whether a line can break this rule only because a value that it reads has a wrong type.
fn of_inputs(rule: Rule) -> bool {
    use Rule::{
        DT1, DT2, DT3, F1, F2, F3, F4, F5, F6, F7, F8, GR1, GR2, GR3, GR4, GR5, GR6, L1, L10, L4, L5, L6, L7, L9, LD1, LD2, LD3, LD4, LD5, LP1, LP2, LP5, LP6, LP8, ME4, N1, N2, N3,
        Outside, RT1, RT2, RT3, SP1,
    };
    !matches!(rule, F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | N1 | N2 | N3 | LD1 | LD2 | LD3 | LD4 | LD5 | L1 | L4 | L5 | L6 | L7 | L9 | L10)
        && !matches!(rule, DT1 | DT2 | DT3 | GR1 | GR2 | GR3 | GR4 | GR5 | GR6 | RT1 | RT2 | RT3 | SP1 | LP1 | LP2 | LP5 | LP6 | LP8 | ME4 | Outside)
}

/// An N1 that gives the type is about how `^` is written, and other lines do not read that. Without it, `/` can be wrong or missing.
fn only_marks(f: &SystemFinding) -> bool {
    f.help.as_deref().is_some_and(|h| h.starts_with("write "))
}

/// Whether a line that breaks this rule can have a result with a wrong type.
fn of_result(rule: Rule) -> bool {
    of_inputs(rule) && rule != Rule::RT4 || matches!(rule, Rule::N2 | Rule::N3 | Rule::LD2 | Rule::LD4 | Rule::LD5 | Rule::DT2 | Rule::F4 | Rule::F7)
}

#[cfg(test)]
mod tests {
    use crate::System;
    use test_case::test_case;

    const LOADS: &str = "  chip:ld1: load x ← ext → x : {t:8, h:4/chip} f32\n  chip:ld2: load w ← ext → w : {h:4/chip, o:6} f32\n";

    fn product(ty: &str) -> String {
        format!("  chip:m1: matmul x[t, h/chip], w[h/chip, o] contract=h → y.p : {ty}  after(chip:ld1, chip:ld2)\n")
    }

    /// The rules in the order in which they are said, those that can come from others after `|`.
    #[test_case(&[LOADS, &product("{t:8, o:6} f32 ^"), "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8, o:6} f32 ^  after(chip:m1)\n  return y\n"] => "OP2 | AR1"; "a line that reads the result")]
    #[test_case(&[LOADS, &product("{t:8, o:6} f32 +chip"), "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {o:6, t:8} f32 ^  after(chip:m1)\n  return y\n"] => "AR2 |"; "nothing reads it")]
    #[test_case(&[LOADS, &product("{t:8, o:6} f32 ^"), "  chip:e1: silu x[t, h] → z : {t:8, h:4} f32 ^  after(chip:ld1)\n  return y.p, z\n"] => "OP2 O2 |"; "two mistakes")]
    #[test_case(&[&LOADS.replace("→ w :", "→ ww :"), &product("{t:8, o:6} f32 +chip"), "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8, o:6} f32 ^  after(chip:m1)\n  return y\n"] => "LD1 | F7"; "a load with another name")]
    #[test_case(&[&LOADS.replace("t:8", "t:9"), &product("{t:8, o:6} f32 +chip"), "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8, o:6} f32 ^  after(chip:m1)\n  chip:e1: silu y[t, o] → z : {t:8, o:6} f32 ^  after(nvswitch:ar1)\n  return z\n"] => "N2 | OP2"; "one size")]
    #[test_case(&[LOADS, "  chip:lp1: loop i:2 → y.p : {t:8, o:6} f32 ^  after(chip:ld1, chip:ld2)\n    chip:m1: matmul x[t/i, h/chip], w[h/chip, o] contract=h → y.i : {t:8/i, o:6} f32 +chip\n    yield y.i\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8, o:6} f32 ^  after(chip:lp1)\n  return y\n"] => "LP3 | AR1"; "what a loop yields is its result")]
    #[test_case(&["  chip:e1: silu b[t] → a : {t:8, o:2} f32 ^  after(chip:e2)\n  chip:e2: silu a[t, o] → b : {t:8} f32 ^  after(chip:e1)\n  return b\n"] => "F6 OP2 | OP2"; "two that read each other")]
    #[test_case(&[&LOADS.replace("o:6} f32", "o:6} f32 ^"), &product("{t:8, o:6} f32 +chip"), "  return y.p\n"] => "N1 RT4 |"; "a mark too many, which the sum does not come from")]
    #[test_case(&["  chip:ld1: load x ← ext → x : {t:8/chip} f32 ^\n  chip:e1: silu x[t/chip] → y : {t:8} f32 ^  after(chip:ld1)\n  return y\n"] => "N1 | OP2"; "a load with pieces that are the same")]
    #[test_case(&[&LOADS.replace("w : {h:4/chip, o:6}", "w : {h:4, o:6}"), &product("{t:8, o:6} f32 ^"), "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8, o:6} f32 ^  after(chip:m1)\n  return y\n"] => "N1 OP2 | AR1"; "a load without a mark that is read in pieces, and a wrong sum")]
    #[test_case(&["  chip:ld1: load x ← ext → x : {t:8} f32 ^chip\n  chip:e1: silu x[t] → y : {t:8/chip} f32  after(chip:ld1)\n  return y\n"] => "N1 OP2 |"; "only ^ is written in another way")]
    fn order(lines: &[&str]) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{}", lines.concat());
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        let mut all: Vec<String> = r.violations.iter().map(|f| f.rule.to_string()).collect();
        let at = all.len() - r.following;
        assert!(r.violations[at..].iter().all(|f| f.help.is_none()));
        all.insert(at, "|".to_string());
        all.join(" ")
    }
}
