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
//! For the pieces there is no step: a device has all of the axis, and every instruction reads only its own piece ([`Work::pieces`]).

use super::{Divider, Work};
use crate::divided::{Value, TOP};
use crate::error::{located, Res};
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::ValueId;
use crate::plan::AxisInfo;
use moonlet::Name;
use moonlet_logical::Problem;

impl<'a> Divider<'a> {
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
        let how = match self.plan.gathering(self.links, &had, &joined) {
            Ok(how) => how,
            Err(why) => {
                let axes: Vec<Extent> = had.divided().filter(|x| !joined.axes.contains(x)).cloned().collect();
                return Err(self.mistake(w.site, located(w.site, &w.function.name, None, why.to_string()), "", &axes));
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

    /// Warnings for the lines that say what is so without them.
    pub(super) fn useless(&self) -> Vec<Problem> {
        let open = self.plan.changes.iter().enumerate().filter(|(k, _)| !self.done.contains(k));
        open.map(|(_, c)| {
            let is = if c.to.is_some() || c.levels.is_some() { "divided like this" } else { "whole" };
            Problem { warning: true, ..Problem::error(c.pos, format!("`{}` is {is} already, so this changes nothing", c.of)) }
        }).collect()
    }

    /// Warnings for the axes that a line divides, but of which no value has pieces.
    ///
    /// ```text
    /// node: layer
    ///   repeat g over layer (x ; p)                   layers are divided, and never looked at here
    ///   g(g(x, p[layer=0]), p[layer=1])               no value has the axis: a warning
    ///   … and also silu(all), all : {layer:2, h}      `all` is divided: nothing is said
    /// ```
    pub(super) fn unused(&self) -> Vec<Problem> {
        let inputs = || self.plan.functions[TOP].values.iter();
        let mut all = vec![];
        for a in self.plan.axes.ids() {
            let AxisInfo { name, division: Some(d), .. } = &self.plan.axes[a] else { continue };
            let has_piece = |v: &Value| v.shape.axis(a).is_some_and(|x| x.digits.iter().any(|k| d.digits.contains(k)));
            let Some(last) = d.digits.last().filter(|_| !self.bodies.iter().flat_map(|(_, b)| b.values.iter()).any(has_piece)) else { continue };
            let device = &self.plan.levels[self.plan.digits[*last].level].name;
            let (why, help) = if inputs().any(|v| v.entries.iter().any(|e| e.0 == a)) {
                let help = format!("only layers in a loop are divided: `repeat f over {name} (x ; p)`, or in Python `for q in p: x = f(x, q)`");
                (format!("the entries of `{name}` are read one by one, by their numbers, so this changes nothing: every `{device}` has all of them"), help)
            } else if inputs().any(|v| v.axes.contains(&a)) {
                (format!("other lines divide `{name}` in every input that has it, so this changes nothing"), String::new())
            } else {
                (format!("no input has `{name}`, so this changes nothing"), "computed values are divided like the inputs they are made of".to_string())
            };
            let p = Problem { warning: true, ..Problem::error(d.pos, why) };
            all.push(if help.is_empty() { p } else { p.help(help) });
        }
        all
    }

    /// Layers get and give values as they are. So there is nobody who would read only the pieces.
    pub(super) fn no_pieces(&mut self, w: &Work<'a>, v: ValueId, who: &str) -> Res<()> {
        let Some(shape) = w.pieces.get(&v) else { return Ok(()) };
        let axes: Vec<Extent> = shape.divided().filter(|x| w.body.values[v].shape.axis(x.axis) != Some(x)).cloned().collect();
        let message = format!("not supported yet: {who} `{}`, of which a line of the placement asks for pieces. Only an instruction can read these", w.body.values[v].name);
        let message = located(w.site, &w.function.name, None, message);
        Err(self.mistake(w.site, message, "name a value that is made and read inside of one layer", &axes))
    }
}

impl Work<'_> {
    /// What those who read the value see of it.
    pub(super) fn has(&self, v: ValueId) -> &Shape {
        self.pieces.get(&v).unwrap_or(&self.body.values[v].shape)
    }

    /// Only the last form of a result has its name. If a line changes a value that is returned, it is first `f.s`.
    pub(super) fn name_result(&mut self, id: ValueId) {
        let from = |v: ValueId| self.body.steps.iter().find_map(|s| s.copied(v));
        let first = std::iter::successors(Some(id), |v| from(*v)).last().filter(|v| *v != id);
        let Some(first) = first else { return };
        self.body.values[first].suffix = Name::new("s");
        if self.body.made_whole(id).is_none() {
            self.body.values[id].suffix = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::divided::Value;
    use crate::passes::divide;
    use crate::passes::testing::{context, divided, flat, plan};
    use crate::plan::table::{DigitId, Id};
    use moonlet::Name;
    use test_case::test_case;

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

    #[test_case(LAYERS, "  y → chip: h", "the layers read `y`, "; "what the first layer reads")]
    #[test_case(SHARED, "  z → chip: h", "the layers read `z`, "; "what all layers read")]
    #[test_case(LAYERS, "  chip: h\n  g.a → chip: t", "the next layer reads `a`, "; "what a layer gives")]
    fn pieces_and_layers(model: &str, lines: &str, want: &str) {
        let said = mistake(lines, model);
        assert!(said.starts_with("not supported yet: ") && said.contains(want), "{said}");
    }

    /// The name of the result would be that of the input.
    #[test]
    fn an_input_that_is_returned() {
        let said = mistake("  chip: t\n  x → whole", "f(x : {t:8}, w : {t}):\n  y = w * w\n  return x\n");
        assert!(said.contains("`f` returns its input `x`"), "{said}");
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
        let all = cx.placement.bind(&flat("f(x : {t:8, h:4}):\n  x = silu(x)\n  return silu(x)\n"), &cx.topology).unwrap_err();
        assert!(all.len() == 1 && all[0].message.starts_with("`x` is the name of 2 values"), "{all:?}");
    }

    #[test]
    fn an_axis_with_the_name_whole() {
        let bound = |line: &str| {
            let cx = context(1, 4, &format!("  chip: whole\n  {line}"));
            cx.placement.bind(&flat("f(x : {whole:8, h:4}):\n  return silu(x)\n"), &cx.topology).map(|_| ()).map_err(|all| all[0].message.clone())
        };
        assert_eq!(bound("x → chip: whole").unwrap_err(), "`x` has an axis with the name `whole`, so this can mean two things");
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
        assert_eq!(said, ["`w` is whole already, so this changes nothing", "`x` is divided like this already, so this changes nothing", "`z` is divided like this already, so this changes nothing"]);
        assert!(warnings.iter().all(|p| p.warning));
    }

    const BY_NUMBER: &str = "the entries of `n` are read one by one, by their numbers, so this changes nothing: every `node` has all of them";

    /// The rule looks at values and not at layers, so all that is divided nowhere is told.
    #[test_case("p : P over n", "g(g(x, p[n=0]), p[n=1])", "node: n" => vec![BY_NUMBER.to_string()]; "layers called one by one")]
    #[test_case("p : P over n", "g(g(x, p[n=0]), p[n=1])", "node,chip: n" => vec![BY_NUMBER.replace("node", "chip")]; "only one warning if there are too few layers")]
    #[test_case("p : P over n", "g(g(x, p[n=0]), p[n=1])", "node: n\n  chip: h" => vec![BY_NUMBER.to_string()]; "another line divides something")]
    #[test_case("p : P over n", "repeat g over n (x ; p)", "node: n" => Vec::<String>::new(); "a loop")]
    #[test_case("p : P over n, q : P over n", "repeat g over n (g(x, q[n=0]) ; p)", "node: n" => Vec::<String>::new(); "some layers are in a loop")]
    #[test_case("p : P over n, v : {n, h}", "g(x, p[n=0]) * sum(v, over=n)", "node: n" => Vec::<String>::new(); "another input is divided")]
    #[test_case("p : P, w : {n, h}", "g(x, p) * w[n=0]", "node: n" => Vec::<String>::new(); "an input with the axis, of which an entry is read")]
    #[test_case("p : P", "g(x, p)", "chip: t\n  node: x.t" => vec!["other lines divide `t` in every input that has it, so this changes nothing".to_string()]; "every input has a line of its own")]
    #[test_case("p : P, w : {t, h}", "g(x, p) * w", "chip: t\n  node: x.t" => Vec::<String>::new(); "one input has a line of its own")]
    #[test_case("p : P", "g(softmax(x, over=t), p)", "chip: t" => Vec::<String>::new(); "gathered at once")]
    fn lines_that_divide_nothing(inputs: &str, returned: &str, lines: &str) -> Vec<String> {
        let model = format!("dim n:4\n\nparams P:\n  w : {{h}}\n\ng(x, p):\n  return x * p.w\n\nf(x : {{t:8, h:4}}, {inputs}):\n  return {returned}\n");
        let (_, warnings) = divide::run(&context(2, 4, &format!("  {lines}")), flat(&model)).unwrap();
        warnings.into_iter().map(|p| p.message).collect()
    }

    /// The function that is repeated has the axis, but no input of the one that is placed.
    #[test]
    fn an_axis_that_only_the_layers_have() {
        let model = "g(y, w):\n  return y * w\n\nf(x : {t:8, h:4}, w : {n:4, h}):\n  return repeat g over n (rename(x, t -> u) ; w)\n";
        let (_, warnings) = divide::run(&context(2, 4, "  chip: u"), flat(model)).unwrap();
        assert_eq!(warnings.iter().map(|p| p.message.as_str()).collect::<Vec<_>>(), ["no input has `u`, so this changes nothing"]);
    }

    /// With layers written out, the axis is still that of layers.
    #[test]
    fn layers_that_are_written_out() {
        let text = "g(x, w):\n  return x * w\n\nf(x : {t:8, h:4}, w : {n:4, h}):\n  return repeat g over n (x ; w)\n";
        let options = moonlet_logical::Options { unroll: true, ..Default::default() };
        let (model, _) = moonlet_logical::flatten(&text.parse().unwrap(), options).unwrap();
        assert_eq!(divide::run(&context(2, 4, "  node: n"), model).unwrap().1, vec![]);
    }
}
