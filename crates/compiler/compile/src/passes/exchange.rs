//! The pass `exchange`, divided IR → divided IR: from a value that every device gets whole to one of which it gets just its piece.
//!
//! # Example
//!
//! In the program `swap` (see [`crate::passes`]) the line `a → chip: h` divides `a` again. Before:
//!
//! ```text
//! # swap after divide
//! …
//!   a.whole1 : {tok:8, h:4} f32 ^
//!       the placement says a → chip: h: all_gather of tok over chip
//! …
//! ```
//!
//! After:
//!
//! ```text
//! # swap after exchange
//! …
//!   a.again1 : {tok:8, h:4/chip} f32
//!       the placement says a → chip: h: all_to_all from tok to h over chip
//! …
//! ```
//!
//! # What is decided here
//!
//! It is an `all_to_all` if every instruction that reads the value takes only that piece. If the new pieces need padding, it is added before that,
//! while a device has all of the axis: `all_to_all` cuts equal pieces. It stays an `all_gather`
//!
//! - if anything reads all of the value or gathers it over another level, or two instructions read different pieces;
//! - if the value is returned, or read by layers;
//! - for several levels that divide the same axis before and the same one after that. One line for each level would leave the digits in the other
//!   order, `h/(chip·node)` and not `h/(node·chip)`.
//!
//! # What is not decided here
//!
//! - What is divided again: the placement. `→ whole` is done as it is written, and where no line says anything, [`crate::Gathered::less`] tells which
//!   one would help.

use crate::divided::{exchange, Divided, Step};
use crate::pass::{Context, Outcome};

pub(crate) fn run(_: &Context, mut ir: Divided) -> Outcome<Divided> {
    let ids: Vec<_> = ir.bodies.ids().collect();
    for f in ids {
        for k in 0..ir.bodies[f].steps.len() {
            // `→ whole` is done as it is written, and nothing is divided again that no line says
            let Step::Gather { asked: Some(c), .. } = ir.bodies[f].steps[k] else { continue };
            if ir.plan.changes[c].to.is_none() {
                continue;
            }
            exchange(&ir.plan, &mut ir.bodies[f], k);
        }
    }
    Ok((ir, vec![]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, divided};
    use test_case::test_case;

    fn after(nodes: usize, chips: usize, lines: &str, model: &str) -> String {
        let cx = context(nodes, chips, lines);
        let d = run(&cx, divided(&cx, model)).unwrap().0;
        d.check().unwrap();
        d.to_string()
    }

    const TWICE: &str = "f(x : {t:8, h:4, p:6}):\n  a = softmax(x, over=h)\n  return softmax(a, over=t)\n";

    #[test_case(1, "chip: t\n  a → chip: h", "all_to_all from t to h over chip"; "one level")]
    #[test_case(2, "node: p\n  chip: t\n  a → chip: h", "all_to_all from t to h over chip"; "another level divides another axis")]
    #[test_case(1, "chip: t\n  a → chip: p", "all_to_all from t to p over chip"; "with padding")]
    fn pieces_are_sent(nodes: usize, lines: &str, want: &str) {
        let text = after(nodes, 2, &format!("  {lines}"), TWICE);
        assert!(text.contains(want), "{text}");
    }

    /// The value is padded first, and then every device cuts equal pieces.
    #[test]
    fn padding_comes_first() {
        let text = after(1, 4, "  chip: t\n  a → chip: p", TWICE);
        let (pad, exchange) = (text.find("a.pad1 : {t:8/chip, h:4, p:6▹8} f32").unwrap(), text.find("a.again1 : {t:8, h:4, p:6▹8/chip} f32").unwrap());
        assert!(pad < exchange && !text.contains("all_gather of t over chip\n  a"), "{text}");
    }

    #[test_case(1, "chip: t\n  a → chip: h", "  b = softmax(a, over=t)\n  return b + softmax(a, over=h)"; "one needs all of h")]
    #[test_case(1, "chip: t\n  a → chip: h", "  return a"; "it is returned")]
    #[test_case(1, "chip: t\n  a → chip: h", "  b = softmax(a, over=t)\n  return b, a"; "it is returned too")]
    #[test_case(2, "node,chip: t\n  a → node,chip: h", "  return softmax(a, over=t)"; "two levels along the same axes")]
    #[test_case(2, "node,chip: t\n  a → chip: h", "  return softmax(a, over=t)"; "the outer level still has to be gathered")]
    fn still_gathered(nodes: usize, lines: &str, rest: &str) {
        let text = after(nodes, 2, &format!("  {lines}"), &format!("f(x : {{t:8, h:4}}, v : {{t, h}}):\n  a = silu(x)\n{rest}\n"));
        assert!(text.contains("all_gather") && !text.contains("all_to_all"), "{text}");
    }

    /// Of three cells two chips cannot have the same number, so there is padding. The other reader has none.
    #[test_case("return b, a"; "the result")]
    #[test_case("return b + softmax(a, over=h)"; "another step")]
    fn padding_for_one_of_two(rest: &str) {
        let text = after(1, 2, "  chip: t\n  a → chip: h", &format!("f(x : {{t:8, h:3}}):\n  a = silu(x)\n  b = softmax(a, over=t)\n  {rest}\n"));
        assert!(text.contains("h:3▹4") && !text.contains("all_to_all"), "{text}");
    }

    /// `x` is divided along `t`, so only a piece of `y` is read, and still the line is done as it is written.
    #[test]
    fn whole_is_whole() {
        let text = after(1, 2, "  chip: x.t, y.h\n  y → whole", "f(x : {t:8, h:4}, y : {t, h}):\n  return x + y\n");
        assert!(text.contains("the placement says y → whole: all_gather of h over chip") && !text.contains("all_to_all"), "{text}");
    }

    /// Nobody asked for it, so it is only proposed.
    #[test]
    fn what_the_compiler_gathers() {
        let (cx, model) = (context(1, 2, "  chip: x.t, y.h"), "f(x : {t:8, h:4}, y : {t, h}):\n  return x + y\n");
        assert!(!after(1, 2, "  chip: x.t, y.h", model).contains("all_to_all"));
        let (line, bytes) = divided(&cx, model).gathers()[0].less.clone().unwrap();
        assert_eq!((line.to_string().as_str(), bytes), ("y → chip: t", 32));
        let text = after(1, 2, "  chip: x.t, y.h\n  y → chip: t", model);
        assert!(text.contains("all_to_all from h to t over chip"), "{text}");
    }
}
