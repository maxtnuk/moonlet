use super::{exchange, Again, Divided, Step, TOP};
use crate::error::in_layers;
use crate::placement::{LineKind, Target, ValueRef};
use crate::plan::Plan;
use crate::plan::results::result_names;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, FunctionId, Id, LevelId, ValueId};
use moonlet::{codes, Name};
use moonlet_logical::flat::{LineName, Site};
use moonlet_logical::{Help, Ident, Problem};
use std::collections::HashMap;
use std::fmt::{self, Display, Formatter};

/// A value that is gathered in the middle of the program, because the next step cannot read the pieces.
///
/// [`Display`] says it in a sentence, and [`Gathered::show`] also where it is in the logical file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Gathered {
    /// In the flat program.
    pub function: String,
    /// The function is that of a layer, so every layer does this.
    pub repeated: bool,
    /// The step that needs it.
    pub site: Site,
    pub step: String,
    /// Of layers that are written out one by one: which one this is.
    pub layers: Vec<(String, usize)>,
    /// As the flat program calls it.
    pub value: String,
    /// The model has this value under a name, and not only as a part of a formula.
    pub named: bool,
    pub axes: Vec<Name>,
    /// Innermost first, if the topology leaves a choice.
    pub levels: Vec<Name>,
    /// By one device, from the others.
    pub received: u64,
    /// By one device, of the value after that.
    pub held: u64,
    /// The size of an axis is known only when the program starts, so these are the most that it can be.
    pub at_most: bool,
    pub device: Name,
    /// The line of the placement that does the same: `k → whole` or `k → chip: whole`. `None` if no line can say it.
    pub line: Option<LineKind>,
    /// A line of the placement with which a device receives fewer bytes, and how many: `k → chip: tok`. Only if every step that reads the value
    /// takes the same piece of it already, so that nothing else in the program changes.
    pub less: Option<(LineKind, u64)>,
}

impl Divided {
    /// In the order of the steps. The function that is placed comes first.
    pub fn gathers(&self) -> Vec<Gathered> {
        let of = |f| self.bodies[f].steps.iter().enumerate().filter_map(move |(k, s)| self.gathered(f, k, s));
        self.bodies.ids().flat_map(of).collect()
    }

    fn gathered(&self, f: FunctionId, k: usize, s: &Step) -> Option<Gathered> {
        let Step::Gather { from, makes, how, asked: None } = s else { return None };
        let (b, plan) = (&self.bodies[f], &self.plan);
        let (had, has) = (&b.values[*from].shape, &b.values[*makes].shape);
        let (received, held) = self.bytes_gathered(f, k);
        let step = self.origin(f, k);
        Some(Gathered {
            function: plan.functions[f].name.clone(),
            repeated: f != TOP,
            site: step.site.clone(),
            step: step.to_string(),
            layers: step.layers.clone(),
            value: b.values[*from].name.to_string(),
            named: self.named(f, *from),
            axes: once(how.levels.iter().map(|(_, a)| *a)).into_iter().map(|a: AxisId| plan.axes[a].name.clone()).collect(),
            levels: once(how.levels.iter().map(|(l, _)| *l)).into_iter().map(|l: LevelId| plan.levels[l].name.clone()).collect(),
            received,
            held,
            at_most: has.axes.iter().any(|x| plan.axes[x.axis].bounded),
            device: plan.levels.iter().last().expect("a topology has levels").name.clone(),
            line: self.written(f, *from).and_then(|v| self.whole(&v, had, has)),
            less: self.written(f, *from).and_then(|v| self.less(f, k, &v)),
        })
    }

    /// What a device receives in this step, and what it holds of the value after that.
    pub(crate) fn bytes_gathered(&self, f: FunctionId, k: usize) -> (u64, u64) {
        let (b, plan) = (&self.bodies[f], &self.plan);
        let Step::Gather { from, makes, .. } = b.steps[k] else { return (0, 0) };
        let (had, has) = (&b.values[from].shape, &b.values[makes].shape);
        (plan.received(had, has), plan.bytes(has))
    }

    fn less(&self, f: FunctionId, k: usize, value: &str) -> Option<(LineKind, u64)> {
        let (plan, mut b) = (&self.plan, self.bodies[f].clone());
        let Step::Gather { from: first, .. } = b.steps[k] else { return None };
        let (sent, made) = exchange(plan, &mut b, k)?;
        let how = b.steps.iter().find_map(|s| if let Step::Gather { makes, how, .. } = s { (*makes == made).then_some(how) } else { None })?;
        // a line says one axis, over levels that it names
        let ([Again { level, from, to }], [_]) = (&how.again[..], &how.levels[..]) else { return None };
        let had = &self.bodies[f].values[first].shape;
        let digits: Vec<_> = had.axis(*from)?.digits.iter().copied().filter(|d| plan.digits[*d].level == *level).collect();
        let pieces = plan.pieces(&digits) as u64;
        let same = plan.changed(had, Some(&[*level]), Some(&(*to, digits))) == b.values[made].shape;
        let axis = Ident::new(plan.axes[*to].name.as_str())?;
        let line = LineKind::Change { values: vec![written_as(value)?], to: Target::Over { levels: plan.level_refs(&[*level]), axis: Some(axis) } };
        same.then(|| (line, plan.bytes(&b.values[sent].shape) / pieces * (pieces - 1)))
    }

    /// The line that makes the value whole in the same way. It can name the levels, but not the axis.
    fn whole(&self, value: &str, had: &Shape, has: &Shape) -> Option<LineKind> {
        let plan = &self.plan;
        let value = written_as(value)?;
        let line = |to| LineKind::Change { values: vec![value], to };
        if has.divided().next().is_none() {
            return Some(line(Target::Whole));
        }
        let over = |s: &Shape, l: LevelId| s.divided().flat_map(|x| &x.digits).any(|d| plan.digits[*d].level == l);
        let levels: Vec<LevelId> = plan.levels.ids().filter(|l| over(had, *l) && !over(has, *l)).collect();
        let to = plan.changed(had, Some(&levels), None);
        (to == *has).then(|| line(Target::Over { levels: plan.level_refs(&levels), axis: None }))
    }

    fn named(&self, f: FunctionId, v: ValueId) -> bool {
        let (value, g) = (&self.bodies[f].values[v], self.function(f));
        let made = || g.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)).any(|(o, w)| o.name == value.name.as_str() && !w.0.is_empty());
        value.suffix.is_none() && (v.index() < g.inputs.len() || made())
    }

    /// What a placement calls the value. `None` if it has no name for it.
    fn written(&self, f: FunctionId, v: ValueId) -> Option<String> {
        let (value, g, placed) = (&self.bodies[f].values[v], self.function(f), &self.plan.functions[TOP].name);
        if value.suffix.is_some() {
            return None;
        }
        let functions: Vec<_> = self.model.functions.iter().collect();
        let lines = |function: &str, name: &str| LineName::lines(&functions, function, name);
        if let Some(i) = g.inputs.get(v.index()) {
            return (f == TOP && lines(placed, &i.path) == 0).then(|| i.path.clone());
        }
        // the result has another name in the IR
        let renamed = if f == TOP { result_names(g) } else { HashMap::new() };
        let named = |n: &str| renamed.get(n).map_or(n == value.name.as_str(), |r| *r == value.name);
        let (_, all) = g.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)).find(|(o, _)| named(&o.name))?;
        let LineName { function, name, .. } = all.0.last().filter(|n| lines(&n.function, &n.name) == 1)?;
        Some(if function == placed { name.clone() } else { format!("{function}.{name}") })
    }
}

fn written_as(value: &str) -> Option<ValueRef> {
    value.split('.').map(Ident::new).collect::<Option<_>>().map(ValueRef)
}

/// Each once, in this order.
fn once<T: PartialEq>(all: impl Iterator<Item = T>) -> Vec<T> {
    let mut found = vec![];
    all.for_each(|x| if !found.contains(&x) { found.push(x) });
    found
}

impl Plan {
    /// How many bytes a device receives. The pieces of the others come with their padding, which is removed afterwards.
    fn received(&self, had: &Shape, has: &Shape) -> u64 {
        let joined = |(x, y): (&Extent, &Extent)| Extent { digits: y.digits.clone(), ..x.clone() };
        let all = Shape { axes: had.axes.iter().zip(&has.axes).map(joined).collect(), ..had.clone() };
        self.bytes(&all).saturating_sub(self.bytes(had))
    }
}

impl Gathered {
    /// The lines of the placement that do the same, or send less.
    pub fn help(&self) -> Vec<Help> {
        let less = self.less.iter().map(|(l, n)| Help::from("to send less: ").with(l).with(format!(". Each `{}` then receives {n} bytes, because all that read `{}` take only this piece", self.device, self.value)));
        self.line.iter().map(|l| Help::from("to write it in the placement: ").with(l)).chain(less).collect()
    }

    /// `file` is the name of the logical file, and `text` what was read. See [`Problem::show`].
    pub fn show(&self, file: &str, text: &str) -> String {
        Problem { calls: self.site.calls.to_vec(), help: self.help(), ..Problem::error(self.site.pos, format!("note: {self}")) }.show(file, text)
    }
}

impl Display for Gathered {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let Gathered { function, step, value, device, received, held, .. } = self;
        let (layer, most) = (if self.repeated { " in every layer" } else { "" }, if self.at_most { "at most " } else { "" });
        let (axes, levels) = (codes(&self.axes), codes(&self.levels));
        if self.site.pos.byte().is_none() {
            write!(f, "`{function}`: {axes} of `{value}` is gathered over {levels}, because `{step}` cannot read its pieces")?;
        } else {
            // a name such as `mul_2` is in no line of the model
            let of = if self.named { format!(" of `{value}`") } else { String::new() };
            write!(f, "{axes}{of} is gathered over {levels}{}, because this step cannot read its pieces", in_layers(&self.layers))?;
        }
        write!(f, ". Each `{device}` receives {most}{received} bytes{layer} and holds {most}{held}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, divided};
    use crate::{Context, Placement};
    use moonlet::Topology;
    use test_case::test_case;

    const WHOLE: &str = "f(x : {t:8, h:4}):\n  a = softmax(x, over=t)\n  return a\n";

    fn all(nodes: usize, lines: &str, model: &str) -> Vec<Gathered> {
        divided(&context(nodes, 4, lines), model).gathers()
    }

    /// 32 cells of 4 bytes, and what the others have of them.
    #[test_case(1, "  chip: t", WHOLE, "96 128"; "one level")]
    #[test_case(2, "  node,chip: t", WHOLE, "112 128"; "two levels")]
    #[test_case(2, "  chip: t\n  node: h", WHOLE, "48 64"; "another axis stays divided")]
    #[test_case(1, "  chip: t", "f(x : {t:7, h:4}):\n  a = softmax(x, over=t)\n  return a\n", "96 112"; "padding is sent and then removed")]
    #[test_case(1, "  chip: t", "dim t: ..6\nf(x : {t, h:4}):\n  a = softmax(x, over=t)\n  return a\n", "at most 96 96"; "an upper bound")]
    fn bytes(nodes: usize, lines: &str, model: &str, want: &str) {
        let [g] = &all(nodes, lines, model)[..] else { panic!("one is gathered") };
        assert_eq!(format!("{}{} {}", if g.at_most { "at most " } else { "" }, g.received, g.held), want);
    }

    #[test]
    fn a_sentence_and_its_place() {
        let g = &all(2, "  node,chip: t", WHOLE)[0];
        assert_eq!((names(&g.axes), names(&g.levels)), (vec!["t"], vec!["chip", "node"]));
        let want = "m:2:7: note: `t` of `x` is gathered over `chip`, `node`, because this step cannot read its pieces. Each `chip` receives 112 bytes and holds 128\n  | a = softmax(x, over=t)\n  |     ^\n  help: to write it in the placement: `x → whole`\n";
        assert_eq!(g.show("m", WHOLE), want);
    }

    /// Only if the line would do the same, and the model has a name for the value.
    #[test_case("  chip: t", "a = softmax(x, over=t)\n  return a", &["x → whole"]; "an input")]
    #[test_case("  chip: t", "y = silu(x)\n  return softmax(y, over=t)", &["y → whole"]; "a line")]
    #[test_case("  chip: t", "return softmax(silu(x), over=t)", &[""]; "a part of a line")]
    #[test_case("  chip: t", "return g(x)", &["g.k → whole"]; "in a function that is called")]
    #[test_case("  chip: t", "z = g(x)\n  y = softmax(z, over=t)\n  return z + y", &["g.k → whole"]; "it is gathered once")]
    #[test_case("  chip: t", "y = g(x)\n  return y", &["g.k → whole"]; "the result")]
    #[test_case("  chip: t\n  node: h", "a = softmax(x, over=t)\n  return a", &["x → chip: whole"]; "another axis stays divided")]
    #[test_case("  chip: t\n  x → chip: h", "a = softmax(x, over=t)\n  return a", &[]; "a line says it")]
    #[test_case("  chip: t", "y = silu(x)\n  y = softmax(y, over=t)\n  return y", &[""]; "a name of two values")]
    #[test_case("  chip: t", "y = softmax(x, over=t)\n  x = y + y\n  return x", &[""]; "the name of an input and of another value")]
    #[test_case("  node,chip: t\n  y → chip: h", "y = silu(x)\n  return softmax(y, over=t)", &[""]; "it was changed already")]
    fn what_to_write(lines: &str, body: &str, want: &[&str]) {
        let model = format!("dim t:8, h:4\ng(x : {{t, h}}):\n  k = silu(x)\n  return softmax(k, over=t)\n\nf(x : {{t, h}}):\n  {body}\n");
        let said: Vec<String> = all(2, lines, &model).into_iter().map(|g| g.line.map_or(String::new(), |l| l.to_string())).collect();
        assert_eq!(said, want);
    }

    /// The other axis has a part of the chips, so no level can be named, and here only one of three is.
    #[test]
    fn levels_to_write() {
        let model = "f(x : {t:8, h:4}):\n  y = silu(x)\n  return softmax(y, over=t)\n";
        let line = |lines: &str, chips: usize| {
            let topology = format!("level chip device\nlevel node = chip × {chips}  a\nlevel pod = node × 2  b\nlevel all = pod × 2  c\n");
            let place = Placement::parse(&format!("place f on G:\n{lines}")).unwrap();
            divided(&Context::new(place, Topology::parse("G", &topology).unwrap()), model).gathers()[0].line.as_ref().map(|l| l.to_string())
        };
        assert_eq!(line("  node,chip: (t:4 · h)\n", 8), None);
        assert_eq!(line("  chip: t\n  pod: h\n", 2).as_deref(), Some("y → chip: whole"));
    }

    fn names(all: &[Name]) -> Vec<&str> {
        all.iter().map(|n| n.as_str()).collect()
    }

    #[test]
    fn of_a_layer() {
        let g = all(1, "  chip: h", "g(x, w):\n  return softmax(x, over=h) * w\n\nf(x : {t:8, h:4}, w : {n:2, h}):\n  return repeat g over n (x ; w)\n");
        assert!(g.len() == 1 && g[0].repeated && g[0].to_string().ends_with("receives 96 bytes in every layer and holds 128"), "{g:?}");
    }
}
