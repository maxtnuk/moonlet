//! `all_to_all` (`SPEC.md` 3.4). The devices of a group divide a value along another axis than before.
//!
//! ```text
//! before    a : {tok:8/chip, h:4} f32                 chip 1 of 2 has the tokens 4–7 with all of h
//!           nvswitch:aa1: all_to_all a group=chip from=tok to=h order=[0 1] → b : {tok:8, h:4/chip} f32
//! after     b : {tok:8, h:4/chip} f32                 and then all tokens with the cells 2–3 of h
//! ```
//!
//! It is `all_gather` along `tok` and then cutting `h`, but a device receives only what it keeps.
//!
//! | Rule | Content |
//! |---|---|
//! | AA1 | `from` is split over the level, and `to` is another axis of the value |
//! | AA2 | Those digits disappear from `from` and are the last ones of `to`, in the same order. The rest is kept, also `+` of other levels |
//! | AA3 | They are the last (least significant) digits of `from` |
//! | AA4 | `order` contains each of 0 … n−1 once |
//! | AA5 | The device order\[k\] of the group has piece k of `from` before, and gets piece k of `to` |

use super::PieceRules;
use crate::ops::for_tools::{ForTools, MOVED};
use crate::ops::{AttrKind, Collective, Instruction, Kind, Op, Participants, Syntax};
use crate::rule::Rule;
use crate::types::{Digit, Name, Type};
use crate::verify::{join, Expected, InferredResult, Line, State};

pub(super) struct AllToAll(Syntax);

const RULES: PieceRules = PieceRules { each: Rule::AA4, place: Rule::AA5 };

pub(super) fn definition() -> AllToAll {
    let syntax = Syntax::names("all_to_all", 1).attr("group", AttrKind::Level).attr("from", AttrKind::Axis).attr("to", AttrKind::Axis);
    AllToAll(syntax.attr_under(Some(RULES.each), "order", AttrKind::Order))
}

fn axes(op: &Op) -> Option<(&Name, &Name, &Name)> {
    Some((op.level()?, op.axis("from").ok()?, op.axis("to").ok()?))
}

fn digits(op: &Op, x: &Type) -> Vec<Digit> {
    axes(op).map_or(vec![], |(level, from, _)| x.split_along(from, level))
}

impl Instruction for AllToAll {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, op: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let ((level, from, to), order) = (axes(op)?, op.order()?);
        let (mut s, moved) = (State::of(made[0]), digits(op, made[0]));
        if moved.is_empty() {
            t.bad(Rule::AA1, format!("{from} must be split over {level}: {s}"));
            return None;
        }
        if from == to || s.axis(to).is_none() {
            t.bad(Rule::AA1, format!("to={to} must be another axis of the value, which its devices divide after that: {s}"));
            return None;
        }
        for a in &mut s.axes {
            if a.name == *from {
                if !a.split.ends_with(&moved) {
                    t.bad(Rule::AA3, format!("the least significant digits go first, but in {a}, {} is not at the end", join(&moved)));
                }
                a.split.retain(|d| !moved.contains(d));
            } else if a.name == *to {
                a.split.extend(moved.iter().cloned());
            }
        }
        RULES.listed(order, moved.len(), t);
        Some(Expected::Exact(s))
    }

    fn result_rule(&self) -> Rule {
        Rule::AA2
    }

    fn for_tools(&self) -> ForTools {
        MOVED
    }
}

impl Collective for AllToAll {
    fn participants<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Pieces(digits(op, inputs[0]))
    }

    fn check_program(&self, line: &Line, t: &mut InferredResult) {
        if let (Some((level, ..)), Some(x)) = (axes(&line.instr().op), line.input(0)) {
            RULES.placed(line, level, &digits(&line.instr().op, x), t);
        }
    }

    /// L6.
    fn check_topology(&self, line: &Line, t: &mut InferredResult) {
        if let Some(x) = line.input(0) {
            RULES.long_enough(line, &digits(&line.instr().op, x), t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{broken, report};
    use test_case::test_case;

    const TWO: &str = "level node = chip × 2  nvswitch\n  level pod = node × 2  ib";
    const SPLIT: &str = "level node = chip × 6  nvswitch";

    fn lines(x: &str, all: &str) -> String {
        format!("  chip:ld1: load x ← ext → x : {x}\n  {all}  after(chip:ld1)")
    }

    #[test_case("{t:8/chip, h:4, k:3} f32 ^node", "from=t to=h order=[0 1] → y : {t:8, h:4/chip, k:3} f32 ^node" => ""; "another axis")]
    #[test_case("{t:8/(node·chip), h:4} f32", "from=t to=h order=[0 1] → y : {t:8/node, h:4/chip} f32" => ""; "the other level stays")]
    #[test_case("{t:8/chip, h:4/node} f32", "from=t to=h order=[0 1] → y : {t:8, h:4/(node·chip)} f32" => ""; "an axis that another level divides")]
    #[test_case("{t:8/chip, h:4} f32 +node", "from=t to=h order=[0 1] → y : {t:8, h:4/chip} f32 +node" => ""; "a partial sum of another level")]
    #[test_case("{t:7▹8/chip, h:3} f32 ^node", "from=h to=t order=[0 1] → y : {t:7▹8, h:3/chip} f32 ^node" => "AA1 L2"; "the axis that is whole")]
    #[test_case("{t:7▹8/chip, h:4} f32 ^node", "from=t to=h order=[0 1] → y : {t:7▹8, h:4/chip} f32 ^node" => ""; "padding stays")]
    #[test_case("{t:8/chip, h:3} f32 ^node", "from=t to=h order=[0 1] → y : {t:8, h:3/chip} f32 ^node" => "L2"; "pieces that are not equal")]
    #[test_case("{t:8/chip, h:4} f32 ^node", "from=t to=t order=[0 1] → y : {t:8/chip, h:4} f32 ^node" => "AA1"; "to itself")]
    #[test_case("{t:8/chip, h:4} f32 ^node", "from=t to=h order=[0 1] → y : {t:8, h:4} f32 ^" => "AA2"; "the result is written as whole")]
    #[test_case("{t:8/(chip·node), h:4} f32", "from=t to=h order=[0 1] → y : {t:8/node, h:4/chip} f32" => "AA3"; "not the last digit")]
    #[test_case("{t:8/chip, h:4} f32 ^node", "from=t to=h order=[0 0] → y : {t:8, h:4/chip} f32 ^node" => "AA4"; "a device twice")]
    #[test_case("{t:8/chip, h:4} f32 ^node", "from=t to=h order=[1 0] → y : {t:8, h:4/chip} f32 ^node" => "AA5"; "in reverse")]
    #[test_case("{t:8/chip, h:4} f32 ^node", "from=t to=h order=[0 1 2] → y : {t:8, h:4/chip} f32 ^node" => "L6"; "too many devices")]
    fn on_two_levels(x: &str, rest: &str) -> String {
        let r = report(TWO, &lines(x, &format!("nvswitch:aa1: all_to_all x group=chip {rest}")));
        r.violations.iter().filter(|f| f.at.as_ref().is_some_and(|at| at.binary.as_str() == "nvswitch")).map(|f| f.rule.to_string()).collect::<Vec<_>>().join(" ")
    }

    /// Both digits go to `h` in the order that they have in `t`, so one list says it for both axes.
    #[test_case("(chip⟨2⟩·chip⟨3⟩)", "[0 1 2 3 4 5]" => Vec::<String>::new(); "as in the split line")]
    #[test_case("(chip⟨3⟩·chip⟨2⟩)", "[0 3 1 4 2 5]" => Vec::<String>::new(); "the other way round")]
    #[test_case("(chip⟨3⟩·chip⟨2⟩)", "[0 1 2 3 4 5]" => vec!["AA5 the pieces are numbered by chip⟨3⟩ · chip⟨2⟩ in this order, so piece k is on the devices [0, 3, 1, 4, 2, 5] of the group, found [0, 1, 2, 3, 4, 5]".to_string()]; "by number")]
    fn two_digits_of_a_level(split: &str, order: &str) -> Vec<String> {
        let line = format!("nvswitch:aa1: all_to_all x group=chip from=t to=h order={order} → y : {{t:6, h:12/{split}}} f32");
        broken(SPLIT, &format!("  split chip = chip⟨2⟩ × chip⟨3⟩\n{}", lines(&format!("{{t:6/{split}, h:12}} f32"), &line)))
    }
}
