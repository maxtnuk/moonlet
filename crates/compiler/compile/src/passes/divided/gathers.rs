//! What is gathered although the placement does not say so, for those who want to know what it costs.

use super::{Divided, Extent, Shape, Step, TOP};
use crate::placement::plan::Plan;
use crate::table::{AxisId, LevelId};
use moonlet::Name;
use moonlet_logical::flat::Site;
use moonlet_logical::Problem;
use std::fmt::{self, Display, Formatter};

/// A value that every device gets all of along some axes, because the next step cannot read its pieces.
///
/// [`Display`] says it in a sentence, and [`Gathered::show`] also where it is in the logical file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Gathered {
    /// The function of the flat program that the step is in.
    pub function: String,
    /// The function is repeated, so every layer does this.
    pub repeated: bool,
    /// The step that needs it: where it is, and its text.
    pub site: Site,
    pub step: String,
    /// The value, as the flat program calls it.
    pub value: String,
    pub axes: Vec<Name>,
    /// Innermost first, if the topology leaves a choice.
    pub levels: Vec<Name>,
    /// The bytes that one device gets from others.
    pub received: u64,
    /// The bytes that it has of the value after that.
    pub held: u64,
    /// The size of an axis is known only when the program starts, so these are the most that it can be.
    pub at_most: bool,
    /// What a device is called.
    pub device: Name,
}

impl Divided {
    /// What is gathered in the middle of the program, in the order of the steps. The function that is placed comes first.
    pub fn gathers(&self) -> Vec<Gathered> {
        let of = |f| self.bodies[f].steps.iter().enumerate().filter_map(move |(k, s)| self.gathered(f, k, s));
        self.bodies.ids().flat_map(of).collect()
    }

    fn gathered(&self, f: crate::table::FunctionId, k: usize, s: &Step) -> Option<Gathered> {
        let Step::Gather { from, makes, how } = s else { return None };
        let (b, plan) = (&self.bodies[f], &self.plan);
        let (had, has) = (&b.values[*from].shape, &b.values[*makes].shape);
        let step = self.origin(f, k);
        Some(Gathered {
            function: plan.functions[f].name.clone(),
            repeated: f != TOP,
            site: step.site.clone(),
            step: step.to_string(),
            value: b.values[*from].name.to_string(),
            axes: once(how.levels.iter().map(|(_, a)| *a)).into_iter().map(|a: AxisId| plan.axes[a].name.clone()).collect(),
            levels: once(how.levels.iter().map(|(l, _)| *l)).into_iter().map(|l: LevelId| plan.levels[l].name.clone()).collect(),
            received: received(plan, had, has),
            held: plan.bytes(has),
            at_most: has.axes.iter().any(|x| plan.axes[x.axis].bounded),
            device: plan.levels.iter().last().expect("a topology has levels").name.clone(),
        })
    }
}

/// Each once, in this order.
fn once<T: PartialEq>(all: impl Iterator<Item = T>) -> Vec<T> {
    let mut found = vec![];
    all.for_each(|x| if !found.contains(&x) { found.push(x) });
    found
}

/// The pieces of the others come with their padding, which is removed afterwards.
fn received(plan: &Plan, had: &Shape, has: &Shape) -> u64 {
    let joined = |(x, y): (&Extent, &Extent)| Extent { digits: y.digits.clone(), ..x.clone() };
    let all = Shape { axes: had.axes.iter().zip(&has.axes).map(joined).collect(), ..had.clone() };
    plan.bytes(&all).saturating_sub(plan.bytes(had))
}

impl Gathered {
    /// `file` is the name of the logical file to show, and `text` what was read. See [`Problem::show`].
    pub fn show(&self, file: &str, text: &str) -> String {
        Problem { calls: self.site.calls.to_vec(), ..Problem::error(self.site.pos, format!("note: {self}")) }.show(file, text)
    }
}

impl Display for Gathered {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let names = |all: &[Name]| all.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(", ");
        let Gathered { function, step, value, device, received, held, .. } = self;
        let (layer, most) = (if self.repeated { " in every layer" } else { "" }, if self.at_most { "at most " } else { "" });
        write!(f, "{function}: '{step}' cannot read the pieces of {value}, so {} is gathered over {}. Each {device} receives {most}{received} bytes{layer} and holds {most}{held}", names(&self.axes), names(&self.levels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, divided};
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
        let want = "m:2:7: note: f: 'a = softmax over t (x)' cannot read the pieces of x, so t is gathered over chip, node. Each chip receives 112 bytes and holds 128
  | a = softmax(x, over=t)
  |     ^
";
        assert_eq!(g.show("m", WHOLE), want);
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
