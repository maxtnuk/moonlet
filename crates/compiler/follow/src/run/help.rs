//! What is said of a run, put into an order: what is known for sure and what comes first in the logs, each once, with how to repair it.

use crate::Finding;
use crate::inputs::names::listed;
use crate::compute::Proof;
use crate::replay::Open;
use crate::run::Run;
use crate::run::end::NAMED;
use crate::run::found::{Found, Kind, wrong_order};
use std::collections::{BTreeMap, BTreeSet};

/// What the plan calls the inputs of a run, as far as that has to be said.
#[derive(Default)]
pub(super) struct Names {
    /// By the name in the run: `x[tok, hidden]`, or what there is to choose from.
    all: BTreeMap<String, String>,
    /// Those whose axes are only right in this order.
    ordered: BTreeSet<String>,
    /// What was said about them.
    texts: BTreeSet<String>,
}

impl Names {
    pub(super) fn ask(&mut self, name: &str, call: String, ordered: bool, text: &str) {
        self.all.insert(name.into(), call);
        self.texts.insert(text.into());
        if ordered {
            self.ordered.insert(name.into());
        }
    }

    fn help(&self) -> String {
        let all: Vec<String> = self.all.iter().take(NAMED).map(|(run, plan)| format!("{run:?}: {plan:?}")).collect();
        let more = if self.all.len() > NAMED { ", …" } else { "" };
        let check = if self.ordered.is_empty() { String::new() } else { format!(". Check that the axes of {} are in this order", listed(self.ordered.iter().map(|n| n.as_str()))) };
        format!("give Log names={{{}{more}}}, with the names of your program on the left{check}", all.join(", "))
    }
}

/// For each input of a run that has no partner, which inputs of the plan it can be, by their sizes in any order.
pub(super) fn partners(run: &[(String, Vec<usize>)], plan: &[(String, Vec<usize>)]) -> Vec<(String, String)> {
    let sorted = |shape: &[usize]| {
        let mut all: Vec<usize> = shape.iter().copied().filter(|n| *n > 1).collect();
        all.sort_unstable();
        all
    };
    let fits = |a: &[usize], b: &[usize]| sorted(a) == sorted(b);
    run.iter().map(|(name, shape)| {
        let own: Vec<&str> = plan.iter().filter(|(_, s)| fits(shape, s)).map(|(n, _)| n.as_str()).collect();
        let call = match &own[..] {
            [one] if run.iter().filter(|(_, s)| fits(shape, s)).count() == 1 => one.to_string(),
            [] => "<its name in the plan>".into(),
            all if all.len() > 3 => format!("<{}, or another one>", all[..3].join(", ")),
            all => format!("<{}>", all.join(" or ")),
        };
        (name.clone(), call)
    }).collect()
}

/// The same at several places is said once, with the others after it.
fn folded(found: Vec<Finding>) -> Vec<Finding> {
    let mut all: Vec<(Finding, Vec<String>)> = vec![];
    for f in found {
        let same = |x: &&mut (Finding, Vec<String>)| (&x.0.text, &x.0.ranks, x.0.sure) == (&f.text, &f.ranks, f.sure) && !f.place.is_empty();
        match all.iter_mut().find(same) {
            Some((_, places)) => places.push(f.place),
            None => all.push((f, vec![])),
        }
    }
    all.into_iter().map(|(mut f, places)| {
        if !places.is_empty() {
            let file = f.place.split_once(':').map_or("", |p| p.0);
            // `:192` in the same file
            let short = |p: &String| p.strip_prefix(file).filter(|p| p.starts_with(':')).unwrap_or(p).to_string();
            let more = if places.len() > NAMED { format!(" and {} more", places.len() - NAMED) } else { String::new() };
            f.text += &format!(". The same at {}{more}", places.iter().take(NAMED).map(short).collect::<Vec<_>>().join(", "));
        }
        f
    }).collect()
}

impl Run<'_> {
    /// What is sure comes first, and all of it as it was found. If that is only that a cell of a result differs, the first line that is not
    /// understood, or not in the plan, says more: what comes before it is known to be right.
    pub(super) fn put_causes_first(&mut self, least: Proof) {
        self.found.sort_by_key(|f| f.proof < least);
        let sure: Vec<&Found> = self.found.iter().take_while(|f| f.proof >= least).collect();
        let only_cells = !sure.is_empty() && sure.iter().all(|f| f.kind == Kind::Cell);
        let cause = self.found.iter().position(|f| matches!(f.kind, Kind::Cause { .. }));
        if let Some(k) = cause.filter(|_| only_cells) {
            self.found[..=k].rotate_right(1);
        }
        if let Some(k) = wrong_order(&self.found, least) {
            self.found[..=k].rotate_right(1);
        }
    }

    /// Without rounding, the cells would have said whether the first line is a mistake.
    pub(super) fn point_to_cause(&mut self) {
        if !self.hidden.is_empty()
            && let Some(first) = self.found.first_mut()
            && matches!(first.kind, Kind::Cause { unknown: false, .. })
        {
            first.finding.help.get_or_insert_with(|| format!("compare {} with the plan first: it can be the mistake", first.finding.place));
        }
    }

    /// How to repair what this says.
    pub(super) fn repair(&mut self, text: &str, help: &str) {
        self.found.iter_mut().filter(|f| f.finding.text == text).for_each(|f| f.finding.help = Some(help.into()));
    }

    /// Rounding could hide a difference in this result.
    pub(super) fn hide(&mut self, o: &Open) {
        let text = format!("the cells of {} were computed, and rounding could hide a difference", o.name);
        if let Some(f) = self.hidden.iter_mut().find(|f| f.place == o.place && f.text == text) {
            f.ranks.push(o.rank);
            return;
        }
        self.hidden.push(Finding { sure: false, ranks: vec![o.rank], place: o.place.clone(), text, help: Some("compare it again with f64 in the plan and in the program, or with smaller sizes: rounding hides less there".into()) });
    }

    pub(super) fn in_order(&mut self, found: Vec<Finding>) -> Vec<Finding> {
        let mut found = found;
        if let Some(first) = found.iter_mut().find(|f| self.names.texts.contains(&f.text)) {
            first.help = Some(self.names.help());
        }
        folded(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn inputs(all: &[(&str, &[usize])]) -> Vec<(String, Vec<usize>)> {
        all.iter().map(|(n, s)| (n.to_string(), s.to_vec())).collect()
    }

    #[test_case(&[("up_proj", &[16, 4])], &[("up", &[4, 16]), ("b", &[4])] => vec!["up"]; "the only one of this size")]
    #[test_case(&[("up_proj", &[8, 4]), ("down_proj", &[4, 8])], &[("up", &[8, 4]), ("down", &[8, 4])] => vec!["<up or down>"; 2]; "two of this size")]
    #[test_case(&[("a", &[8]), ("b", &[8])], &[("up", &[8])] => vec!["<up>"; 2]; "one for two")]
    #[test_case(&[("a", &[8])], &[("up", &[9])] => vec!["<its name in the plan>"]; "none of this size")]
    #[test_case(&[("a", &[8])], &[("p", &[8]), ("q", &[8]), ("r", &[8]), ("s", &[8])] => vec!["<p, q, r, or another one>"]; "many")]
    fn which_input_it_is(run: &[(&str, &[usize])], plan: &[(&str, &[usize])]) -> Vec<String> {
        partners(&inputs(run), &inputs(plan)).into_iter().map(|p| p.1).collect()
    }

    #[test]
    fn the_order_of_the_axes_of_several_inputs() {
        let mut names = Names::default();
        ["up", "down"].iter().for_each(|n| names.ask(n, format!("{n}[a, b]"), true, ""));
        assert_eq!(names.help(), r#"give Log names={"down": "down[a, b]", "up": "up[a, b]"}, with the names of your program on the left. Check that the axes of down, up are in this order"#);
    }

    #[test]
    fn pieces_that_are_gathered_twice_and_then_turned() {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:4/chip} f32\n  nvswitch:ag1: all_gather x group=chip axis=h order=[0 1] → x.g : {h:4} f32 ^  after(chip:ld1)\n  return x.g\n";
        let gather = |k: usize, id: usize| format!("begin {k} c10d::allgather_(output_tensors=[[%{id}:float32[2]&{id}, %{0}:float32[2]&{0}]], input_tensors=[%0]) group 0 [0,1] @ f.py:{1}\nwaited {k}\n", id + 1, k + 1);
        let log = |r: usize| (format!("{r}"), format!("moonlet log 1\nrank {r} of 2\ninput x %0:float32[2]&0 at [{}]\n{}{}aten::cat(tensors=[%4, %3], dim=0) -> %5:float32[4]&5 @ f.py:3\nresult %5 @ f.py:4\nfinished\n", 2 * r, gather(0, 1), gather(1, 3)));
        let said = crate::run::tests::told(system, &[log(0), log(1)]);
        let (turned, more) = (said.find("the pieces of x are joined in the order [1, 0]"), said.find("all_gather of x once more than in the plan"));
        assert!(turned.is_some() && turned < more, "{said}");
    }

    fn found(all: &[(&str, &str, usize)]) -> Vec<Finding> {
        all.iter().map(|(place, text, rank)| Finding { sure: false, ranks: vec![*rank], place: place.to_string(), text: text.to_string(), help: None }).collect()
    }

    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "x", 0), ("b.py:7", "x", 0)] => vec!["rank 0, a.py:1: x. The same at :5, b.py:7"]; "the same at three places")]
    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "y", 0)] => vec!["rank 0, a.py:1: x", "rank 0, a.py:5: y"]; "something else")]
    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "x", 1)] => vec!["rank 0, a.py:1: x", "rank 1, a.py:5: x"]; "on another rank")]
    fn said_once(all: &[(&str, &str, usize)]) -> Vec<String> {
        folded(found(all)).iter().map(|f| f.to_string()).collect()
    }
}
