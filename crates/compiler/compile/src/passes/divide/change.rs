//! Values that the placement divides in another way after they are made.
//!
//! `chip: tok` divides `a`, and the line `a → chip: h` says that whoever reads it has pieces of `h` and not of `tok`. Before:
//!
//! ```text
//! a : {tok:8/chip, h:4} f32
//! ```
//!
//! After, with the instruction that reads it:
//!
//! ```text
//! a.whole1 : {tok:8, h:4} f32 ^
//! b        : {tok:8, h:4/chip} f32
//!     softmax a.whole1[tok, h/chip] over=tok
//! ```
//!
//! What stands in the way is gathered. For the pieces there is no step: a device has all of the axis, and every instruction reads
//! only its own piece ([`Work::pieces`]).

use super::gather::gathering;
use super::{Divider, Res, Work};
use crate::passes::divided::{Extent, Shape};
use crate::placement::plan::Plan;
use crate::table::{AxisId, DigitId, LevelId, ValueId};
use moonlet::Name;
use moonlet_logical::Problem;

impl<'a> Divider<'a> {
    /// Applies the line about a value of the model, if there is one.
    pub(super) fn change(&mut self, w: &mut Work<'a>, name: &'a str) -> Res<()> {
        let Some(&k) = w.changes.get(name) else { return Ok(()) };
        let Some(v) = w.known.get(name).copied().flatten() else { return Ok(()) };
        let had = w.body.values[v].shape.clone();
        let c = &self.plan.changes[k];
        let to = self.plan.changed(&had, c.levels.as_deref(), c.to.as_ref());
        if to == had {
            return Ok(());
        }
        self.done.insert(k);
        let joined = self.plan.joined(&had, &to);
        let how = match gathering(self.plan, self.links, &had, &joined) {
            Ok(how) => how,
            Err(why) => {
                let axes: Vec<Extent> = had.divided().filter(|x| !joined.axes.contains(x)).cloned().collect();
                return Err(self.mistake(w.site, format!("{}: {why}", w.function.name), "", &axes));
            }
        };
        let now = if joined == had { v } else { w.gathered(v, joined.clone(), how, Some(k)) };
        // padding takes the piece too, and what needs none is only read in pieces
        let padded = to.without_cuts(&joined);
        let now = w.padded(now, &padded);
        if padded != to {
            w.pieces.insert(now, to);
        }
        w.known.insert(name, Some(now));
        Ok(())
    }

    /// Warns of lines that say what is so without them.
    pub(super) fn useless(&self) -> Vec<Problem> {
        let open = self.plan.changes.iter().enumerate().filter(|(k, _)| !self.done.contains(k));
        open.map(|(_, c)| {
            let is = if c.to.is_some() || c.levels.is_some() { "divided like this" } else { "whole" };
            Problem { warning: true, ..Problem::error(c.pos, format!("{} is {is} already, so this changes nothing", c.of)) }
        }).collect()
    }

    /// Layers get and give values as they are. So there is nobody who would read only the pieces.
    pub(super) fn no_pieces(&mut self, w: &Work<'a>, v: ValueId, who: &str) -> Res<()> {
        let Some(shape) = w.pieces.get(&v) else { return Ok(()) };
        let axes: Vec<Extent> = shape.divided().filter(|x| w.body.values[v].shape.axis(x.axis) != Some(x)).cloned().collect();
        let message = format!("not supported yet: {}: {who} {}, of which a line of the placement asks for pieces. Only an instruction can read these", w.function.name, w.body.values[v].name);
        Err(self.mistake(w.site, message, "name a value that is made and read inside of one layer", &axes))
    }
}

impl Work<'_> {
    /// What those who read a value have of it.
    pub(super) fn has(&self, v: ValueId) -> &Shape {
        self.pieces.get(&v).unwrap_or(&self.body.values[v].shape)
    }

    /// Only the last form of the result has its name. If a line changes the value that is returned, it is first `f.s`.
    pub(super) fn name_result(&mut self) {
        let id = self.body.returned;
        let from = |v: ValueId| self.body.steps.iter().find_map(|s| s.copied(v));
        let first = std::iter::successors(Some(id), |v| from(*v)).last().filter(|v| *v != id);
        let Some(first) = first else { return };
        self.body.values[first].suffix = Name::new("s");
        if self.body.gathered.is_empty() {
            self.body.values[id].suffix = None;
        }
    }
}

impl Plan {
    /// What a line of the placement makes of this: nothing stays divided over `levels`, or over any level, but for the new pieces. If only
    /// the parts that count least go away, the padding is as before, so that nobody else has to be asked.
    pub(in crate::passes) fn changed(&self, had: &Shape, levels: Option<&[LevelId]>, to: Option<&(AxisId, Vec<DigitId>)>) -> Shape {
        let stays = |d: &DigitId| levels.is_some_and(|l| !l.contains(&self.digits[*d].level));
        let axis = |x: &Extent| {
            let mut digits: Vec<_> = x.digits.iter().copied().filter(|d| stays(d)).collect();
            if let Some((_, more)) = to.filter(|(a, _)| *a == x.axis) {
                digits.extend(more);
                // the outer level counts most, unless the axis has this division already
                digits.sort();
                if x.digits.len() == digits.len() && digits.iter().all(|d| x.digits.contains(d)) {
                    return x.clone();
                }
            }
            let padded = if !digits.is_empty() && x.digits.starts_with(&digits) { x.padded } else { self.padding(x, &digits) };
            Extent { axis: x.axis, padded, digits }
        };
        Shape { axes: had.axes.iter().map(axis).collect(), ..had.clone() }
    }

    /// As in [`Extent::padded`], for these pieces.
    fn padding(&self, x: &Extent, digits: &[DigitId]) -> Option<usize> {
        let (a, pieces) = (&self.axes[x.axis], self.pieces(digits));
        if a.bounded {
            return (pieces > 1).then_some(pieces);
        }
        a.size.filter(|n| !n.is_multiple_of(pieces)).map(|n| n.next_multiple_of(pieces))
    }

    /// What a device has after gathering and before it takes its new pieces. If only the parts that count least go away, the others can
    /// stay; an axis that changes in another way is gathered as a whole.
    fn joined(&self, had: &Shape, to: &Shape) -> Shape {
        let axis = |(x, y): (&Extent, &Extent)| match () {
            _ if x == y => x.clone(),
            _ if x.digits.starts_with(&y.digits) => y.clone(),
            _ => Extent { axis: x.axis, digits: vec![], padded: None },
        };
        Shape { axes: had.axes.iter().zip(&to.axes).map(axis).collect(), ..had.clone() }
    }
}

impl Shape {
    /// This, but an axis that needs no padding is as in `had`: a device that has all of it reads its piece.
    pub(super) fn without_cuts(&self, had: &Shape) -> Shape {
        let axis = |(y, x): (&Extent, &Extent)| if y.padded.is_none() { x.clone() } else { y.clone() };
        Shape { axes: self.axes.iter().zip(&had.axes).map(axis).collect(), ..self.clone() }
    }
}

#[cfg(test)]
mod tests {
    use crate::passes::divide;
    use crate::passes::divided::Value;
    use crate::table::{DigitId, Id};
    use crate::testing::{context, divided, extent, flat, plan, shape};
    use moonlet::Name;
    use test_case::test_case;

    type Axes<'a> = &'a [(&'a str, &'a [usize], Option<usize>)];

    /// What a device has of `x` after the line, and what it gathers for that. `node` is digit 0 and `chip` is digit 1.
    #[test_case("x → whole", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "all levels")]
    #[test_case("x → chip: h", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[0], None), ("h", &[1], None)], &[("t", &[0], None), ("h", &[], None)]; "the outer level stays")]
    #[test_case("x → node: h", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[], None)]; "the inner level stays, but its pieces are other ones")]
    #[test_case("x → chip: h", &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0, 1], None)], &[("t", &[], None), ("h", &[], None)]; "smaller pieces")]
    #[test_case("x → node: h", &[("t", &[0], None), ("h", &[1], None)], &[("t", &[], None), ("h", &[0, 1], None)], &[("t", &[], None), ("h", &[], None)]; "the outer level counts most")]
    #[test_case("x → chip: t", &[("t", &[1, 0], None), ("h", &[], None)], &[("t", &[1, 0], None), ("h", &[], None)], &[("t", &[1, 0], None), ("h", &[], None)]; "an order that stays")]
    #[test_case("x → chip: p", &[("t", &[1], None), ("p", &[], None)], &[("t", &[], None), ("p", &[1], Some(8))], &[("t", &[], None), ("p", &[], None)]; "new padding")]
    #[test_case("x → chip: h", &[("p", &[0, 1], Some(8)), ("h", &[], None)], &[("p", &[0], Some(8)), ("h", &[1], None)], &[("p", &[0], Some(8)), ("h", &[], None)]; "the padding stays")]
    #[test_case("x → node: h", &[("p", &[0, 1], Some(8)), ("h", &[], None)], &[("p", &[1], Some(8)), ("h", &[0], None)], &[("p", &[], None), ("h", &[], None)]; "the padding of other pieces")]
    #[test_case("x → chip: whole", &[("u", &[0, 1], Some(8)), ("h", &[], None)], &[("u", &[0], Some(8)), ("h", &[], None)], &[("u", &[0], Some(8)), ("h", &[], None)]; "whole over the inner level, with an upper bound")]
    #[test_case("x → chip: whole", &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0], None)]; "whole over a level, and another axis stays")]
    #[test_case("x → node: whole", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[1], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "whole over the outer level")]
    #[test_case("x → node,chip: whole", &[("t", &[0], None), ("h", &[1], None)], &[("t", &[], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "whole over all levels by name")]
    #[test_case("x → chip: h", &[("u", &[1], Some(4)), ("h", &[], None)], &[("u", &[], None), ("h", &[1], None)], &[("u", &[], None), ("h", &[], None)]; "an upper bound")]
    #[test_case("x → chip: u", &[("t", &[], None), ("u", &[], None)], &[("t", &[], None), ("u", &[1], Some(4))], &[("t", &[], None), ("u", &[], None)]; "an upper bound is always padded")]
    fn what_a_line_makes(line: &str, had: Axes, to: Axes, joined: Axes) {
        let cx = context(2, 4, &format!("  {line}"));
        let p = plan(&cx, "dim u: ..7\nf(x : {t:8, h:8, p:5, u}):\n  return silu(x)\n");
        let of = |axes: Axes| shape(axes.iter().map(|(a, d, n)| extent(&p, a, d, *n)).collect());
        assert_eq!(p.changed(&of(had), p.changes[0].levels.as_deref(), p.changes[0].to.as_ref()), of(to));
        assert_eq!(p.joined(&of(had), &of(to)), of(joined));
    }

    /// Whoever comes later sees the pieces, and a step that cannot read them has the whole value without communication.
    #[test_case("chip", "softmax(a, over=t)", "softmax a.whole1[t, h/chip] over=t", 2, 0; "reads the pieces")]
    #[test_case("chip", "softmax(a, over=h)", "softmax a.whole1[t, h] over=h", 1, 0; "needs all of it")]
    #[test_case("node,chip", "softmax(a, over=t)", "softmax a.whole2[t, h/chip] over=t", 3, 1; "needs more of another axis")]
    fn who_reads_it(levels: &str, reads: &str, want: &str, gathers: usize, told: usize) {
        let d = divided(&context(2, 4, &format!("  {levels}: t\n  a → chip: h")), &format!("f(x : {{t:8, h:4}}):\n  a = silu(x)\n  return {reads}\n"));
        let text = d.to_string();
        assert!(text.contains(want) && text.contains("the placement says a → chip: h: all_gather of t over chip\n"), "{text}");
        assert_eq!((text.matches("all_gather").count(), d.gathers().len()), (gathers, told), "{text}");
        assert!(!text.contains(".pad"), "{text}");
    }

    #[test_case("  chip: t\n  y → whole", &["f.s", "f"]; "gathered")]
    #[test_case("  node,chip: t\n  y → chip: h", &["f.s", "f.whole1"]; "and gathered again at the end")]
    #[test_case("  y → chip: p", &["f.s", "f.pad1"]; "padded")]
    #[test_case("  chip: t", &["f"]; "not changed")]
    fn names_of_the_result(lines: &str, want: &[&str]) {
        let d = divided(&context(2, 4, lines), "f(x : {t:8, h:4, p:6}):\n  y = silu(x)\n  return y\n");
        let of = |v: &Value| v.suffix.as_ref().map_or(v.name.to_string(), |s| format!("{}.{s}", v.name));
        assert_eq!(d.bodies.iter().next().unwrap().values.iter().skip(1).map(of).collect::<Vec<_>>(), want);
    }

    fn mistake(lines: &str, model: &str) -> String {
        let cx = context(1, 4, lines);
        let all = divide::run(&cx, flat(model)).unwrap_err();
        all.iter().map(|m| m.problem.message.clone()).collect::<Vec<_>>().join("; ")
    }

    const LAYERS: &str = "g(x, w):\n  a = x * w\n  return a\n\nf(x : {t:8, h:4}, w : {n:2, h}, c : {h}):\n  y = silu(x)\n  return repeat g over n (y ; w)\n";
    const SHARED: &str = "g(x, w, c):\n  a = x * w * c\n  return a\n\nf(x : {t:8, h:4}, w : {n:2, h}, c : {h}):\n  z = silu(c)\n  return repeat g over n (x ; w, z)\n";

    #[test_case(LAYERS, "  y → chip: h", "the layers read y, "; "what the first layer reads")]
    #[test_case(SHARED, "  z → chip: h", "the layers read z, "; "what all layers read")]
    #[test_case(LAYERS, "  chip: h\n  g.a → chip: t", "the next layer reads a, "; "what a layer gives")]
    fn pieces_and_layers(model: &str, lines: &str, want: &str) {
        let said = mistake(lines, model);
        assert!(said.starts_with("not supported yet: ") && said.contains(want), "{said}");
    }

    /// The name of the result would be that of the input.
    #[test]
    fn an_input_that_is_returned() {
        let said = mistake("  chip: t\n  x → whole", "f(x : {t:8}, w : {t}):\n  y = w * w\n  return x\n");
        assert!(said.contains("f returns its input x"), "{said}");
    }

    /// The line that made the pieces is told, and no other one.
    #[test]
    fn the_line_of_a_mistake() {
        let cx = context(1, 4, "  chip: t\n  y → chip: h");
        let all = divide::run(&cx, flat("f(x : {t:8, h:4}):\n  y = silu(x)\n  return flatten(y, t, h -> k)\n")).unwrap_err();
        assert_eq!(all[0].divided.iter().map(|p| p.byte()).collect::<Vec<_>>(), [Some(cx.placement.to_string().find("y →").unwrap())]);
    }

    /// A line of the model can use the name of an input again.
    #[test]
    fn an_input_and_another_value() {
        let cx = context(1, 4, "  chip: t\n  x → whole");
        let all = crate::bind(&cx.placement, &flat("f(x : {t:8, h:4}):\n  x = silu(x)\n  return silu(x)\n"), &cx.topology).unwrap_err();
        assert!(all.len() == 1 && all[0].message.starts_with("x is the name of 2 values"), "{all:?}");
    }

    #[test]
    fn an_axis_with_the_name_whole() {
        let bound = |line: &str| {
            let cx = context(1, 4, &format!("  chip: whole\n  {line}"));
            crate::bind(&cx.placement, &flat("f(x : {whole:8, h:4}):\n  return silu(x)\n"), &cx.topology).map(|_| ()).map_err(|all| all[0].message.clone())
        };
        assert_eq!(bound("x → chip: whole").unwrap_err(), "x has an axis with the name whole, so this can mean two things");
        assert_eq!((bound("x → whole"), bound("x → chip: h")), (Ok(()), Ok(())));
    }

    /// By the names of the IR, where the result is called `f`.
    #[test_case("f", "h", &[1], true; "it divides this")]
    #[test_case("f", "h", &[0], false; "over other devices")]
    #[test_case("f", "t", &[1], false; "another axis")]
    #[test_case("y", "h", &[1], false; "the name in the model")]
    fn what_a_line_divides(value: &str, axis: &str, digits: &[usize], want: bool) {
        let p = plan(&context(2, 4, "  y → chip: h"), "f(x : {t:8, h:4}):\n  y = silu(x)\n  return y\n");
        let over = p.names(&digits.iter().map(|d| DigitId::new(*d)).collect::<Vec<DigitId>>());
        assert_eq!(p.changed_by(value, &Name::new(axis).unwrap(), &over).is_some(), want);
    }

    /// Between the two trims, the result has no other suffix.
    #[test]
    fn two_axes_with_padding() {
        let cx = context(2, 4, "  node: p\n  chip: h\n  y → whole");
        let done = crate::Pipeline::standard().run(&cx, flat("f(x : {p:5, h:6}):\n  y = silu(x)\n  return y\n"), None).unwrap();
        let text = done.ir.to_string();
        assert!(text.contains(" → f.t1 : ") && text.contains("trim f.t1 "), "{text}");
    }

    #[test]
    fn lines_that_change_nothing() {
        let cx = context(1, 4, "  chip: t\n  w, y → whole\n  x → chip: t\n  z → node: whole");
        let (_, warnings) = divide::run(&cx, flat("f(x : {t:8, h:4}, w : {h}):\n  y = x * w\n  z = silu(x)\n  return y + z\n")).unwrap();
        let said: Vec<&str> = warnings.iter().map(|p| p.message.as_str()).collect();
        assert_eq!(said, ["w is whole already, so this changes nothing", "x is divided like this already, so this changes nothing", "z is divided like this already, so this changes nothing"]);
        assert!(warnings.iter().all(|p| p.warning));
    }
}
