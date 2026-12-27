//! What is said of a run, put into an order: what is known for sure and what comes first in the logs, each once, with how to repair it.

use crate::Finding;
use crate::inputs::names::listed;
use crate::compute::{Proof, UNKNOWN};
use crate::message::Message;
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
    /// The names whose axes must stand in the order that `all` shows.
    ordered: BTreeSet<String>,
    /// What was said about them.
    texts: Vec<Message>,
}

impl Names {
    pub(super) fn ask(&mut self, name: &str, call: String, ordered: bool, text: &Message) {
        self.all.insert(name.into(), call);
        self.texts.push(text.clone());
        if ordered {
            self.ordered.insert(name.into());
        }
    }

    fn help(&self) -> String {
        let all: Vec<String> = self.all.iter().take(NAMED).map(|(run, plan)| format!("{run:?}: {plan:?}")).collect();
        let more = if self.all.len() > NAMED { ", …" } else { "" };
        let check = if self.ordered.is_empty() { String::new() } else { format!(". Check that the axes of {} are in this order", listed(self.ordered.iter().map(|n| n.as_str()))) };
        format!("give `names={{{}{more}}}` to `Recorder`, with the names of your program on the left{check}", all.join(", "))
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

/// A finding that is there at several places is said once, with the other places after it.
fn folded(found: Vec<Finding>) -> Vec<Finding> {
    let mut all: Vec<(Finding, Vec<String>)> = vec![];
    for f in found {
        let same = |x: &&mut (Finding, Vec<String>)| (&x.0.text, &x.0.shapes, &x.0.notes, &x.0.ranks, x.0.sure) == (&f.text, &f.shapes, &f.notes, &f.ranks, f.sure) && !f.place.is_empty();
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
            f.notes.push(format!("the same at {}{more}", places.iter().take(NAMED).map(short).collect::<Vec<_>>().join(", ")));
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
            && matches!(first.kind, Kind::Cause { unknown: None, .. })
        {
            first.finding.help.get_or_insert_with(|| format!("compare {} with the plan first: it can be the mistake", first.finding.place));
        }
    }

    /// The cells differ, and nothing says why. An operation that is not known is where to look then, and no limit of this comparison.
    ///
    /// ```text
    /// f.py:3: `sort`, which is not understood here. The result `y` at f.py:9 comes from this
    /// f.py:3: `sort` reads `x` of the plan, and nothing that it makes is known as a value of the plan. The result `y` at f.py:9 comes from this
    /// ```
    pub(super) fn look_at_unknown(&mut self, least: Proof) {
        let mut sure = self.found.iter().filter(|f| f.proof >= least).peekable();
        if sure.peek().is_none() || sure.any(|f| f.kind != Kind::Cell) {
            return;
        }
        let mut told: Vec<usize> = vec![];
        for f in &mut self.found {
            let Kind::Cause { why, unknown: Some(unknown), .. } = &f.kind else { continue };
            // the reason can name what it reads already
            let Some((op, rest)) = why.text.strip_suffix(UNKNOWN).filter(|op| !op.contains(',')).zip(f.finding.text.strip_prefix(why.text.as_str())) else { continue };
            let mut names: Vec<&str> = vec![];
            for n in &unknown.reads {
                if !names.contains(&n.as_str()) {
                    names.push(n);
                }
            }
            if names.is_empty() {
                continue;
            }
            let what = if names.len() > 3 { "values".to_string() } else { names.join(", ") };
            f.finding.text = format!("{op} reads {what} of the plan, and nothing that it makes is known as a value of the plan{rest}");
            // what comes after the first one can be right
            if f.finding.ranks.iter().any(|r| !told.contains(r)) {
                f.finding.help = Some(format!("look at {} first. It is only right if the plan has what later lines make from it", f.finding.place));
                told.extend(&f.finding.ranks);
            }
        }
    }

    /// How to repair what this says.
    pub(super) fn repair(&mut self, message: &Message, help: &str) {
        self.found.iter_mut().filter(|f| f.says(message)).for_each(|f| f.finding.help = Some(help.into()));
    }

    /// Rounding could hide a difference in this result.
    pub(super) fn hide(&mut self, o: &Open) {
        let text = format!("the cells of `{}` were computed, and rounding could hide a difference", o.name);
        if let Some(f) = self.hidden.iter_mut().find(|f| f.place == o.place && f.text == text) {
            f.ranks.push(o.rank);
            return;
        }
        self.hidden.push(Finding { sure: false, ranks: vec![o.rank], place: o.place.clone(), text, shapes: vec![], notes: vec![], help: Some("compare it again with `f64` in the plan and in the program, or with smaller sizes: rounding hides less there".into()) });
    }

    pub(super) fn in_order(&mut self, found: Vec<Finding>) -> Vec<Finding> {
        let mut found = found;
        if let Some(first) = found.iter_mut().find(|f| self.names.texts.iter().any(|m| (&m.text, &m.shapes, &m.notes) == (&f.text, &f.shapes, &f.notes))) {
            first.help = Some(self.names.help());
        }
        folded(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Answer;
    use crate::replay::tests::answer;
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
        ["up", "down"].iter().for_each(|n| names.ask(n, format!("{n}[a, b]"), true, &"".into()));
        assert_eq!(names.help(), r#"give `names={"down": "down[a, b]", "up": "up[a, b]"}` to `Recorder`, with the names of your program on the left. Check that the axes of `down`, `up` are in this order"#);
    }

    #[test]
    fn pieces_that_are_gathered_twice_and_then_turned() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:4/chip} f32
  nvswitch:ag1: all_gather x group=chip axis=h order=[0 1] → x.g : {h:4} f32 ^  after(chip:ld1)
  return x.g
"#;
        let gather = |k: usize, id: usize| format!("begin {k} c10d::allgather_(output_tensors=[[%{id}:float32[2]&{id}, %{0}:float32[2]&{0}]], input_tensors=[%0]) group 0 [0,1] @ f.py:{1}\nwaited {k}\n", id + 1, k + 1);
        let log = |r: usize| (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2]&0 at [{}]
{}{}aten::cat(tensors=[%4, %3], dim=0) -> %5:float32[4]&5 @ f.py:3
result %5 @ f.py:4
finished
"#, 2 * r, gather(0, 1), gather(1, 3)));
        let said = crate::run::tests::told(system, &[log(0), log(1)]);
        let (turned, more) = (said.find("the pieces of `x` are joined in the order [1, 0]"), said.find("`all_gather` of `x` once more than in the plan"));
        assert!(turned.is_some() && turned < more, "{said}");
    }

    fn found(all: &[(&str, &str, usize)]) -> Vec<Finding> {
        all.iter().map(|(place, text, rank)| Finding { sure: false, ranks: vec![*rank], place: place.to_string(), text: text.to_string(), shapes: vec![], notes: vec![], help: None }).collect()
    }

    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "x", 0), ("b.py:7", "x", 0)] => vec!["rank 0, a.py:1: x\n  note: the same at :5, b.py:7"]; "the same at three places")]
    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "y", 0)] => vec!["rank 0, a.py:1: x", "rank 0, a.py:5: y"]; "something else")]
    #[test_case(&[("a.py:1", "x", 0), ("a.py:5", "x", 1)] => vec!["rank 0, a.py:1: x", "rank 1, a.py:5: x"]; "on another rank")]
    fn said_once(all: &[(&str, &str, usize)]) -> Vec<String> {
        folded(found(all)).iter().map(|f| f.to_string()).collect()
    }

    const SORT: &str = "sort(self=%0, dim=0, descending=false) -> [%2:T[6]&2, %3:int64[6]&3]";

    const LOOK: &str = "`sort` reads `x` of the plan, and nothing that it makes is known as a value of the plan\n  note: the result `y` at f.py:9 comes from this / look at f.py:1 first. It is only right if the plan has what later lines make from it";

    /// What is said of unknown operations, for a plan with y = x² and z = w².
    #[test_case(&[SORT, "mul(self=%1, other=%1) -> %5:T[6]&5"], "%2", "%5" => vec![LOOK]; "it makes a result")]
    #[test_case(&[SORT, "mul(self=%2, other=%2) -> %4:T[6]&4", "mul(self=%1, other=%1) -> %5:T[6]&5"], "%4", "%5" => vec![LOOK]; "a result comes from it")]
    #[test_case(&[SORT, "flip(self=%1, dims=[0]) -> %6:T[6]&6", "logcumsumexp(self=%6, dim=0) -> %5:T[6]&5"], "%2", "%5" => vec![LOOK, "`flip` reads `w` of the plan, and nothing that it makes is known as a value of the plan\n  note: the result `z` at f.py:9 comes from this"]; "help for the first one only")]
    #[test_case(&["hstack(tensors=[%0, %1]) -> %7:T[12]&7", "slice(self=%7, dim=0, start=0, end=6, step=1) -> %5:T[6]&7", SORT], "%2", "%5" => vec![LOOK, "`hstack` reads `x`, `w` of the plan, and nothing that it makes is known as a value of the plan\n  note: the result `z` at f.py:9 comes from this"]; "it reads two values")]
    #[test_case(&["mul(self=%0, other=%0) -> %8:T[6]&8", "mul(self=%1, other=%1) -> %9:T[6]&9", "hstack(tensors=[%0, %1, %8, %9]) -> %7:T[24]&7", "slice(self=%7, dim=0, start=0, end=6, step=1) -> %5:T[6]&7", SORT], "%2", "%5" => vec![LOOK, "`hstack` reads values of the plan, and nothing that it makes is known as a value of the plan\n  note: the result `z` at f.py:9 comes from this"]; "it reads four values")]
    #[test_case(&[SORT, "argmax(self=%1, dim=0, keepdim=true) -> %6:int64[1]&6", "_to_copy(self=%6, dtype=?dtype) -> %8:T[1]&8", "expand(self=%8, size=[6], implicit=false) -> %5:T[6]&8"], "%2", "%5" => vec![LOOK, "`argmax` of `w`, of which the plan has no `topk`, which is not understood here\n  note: the result `z` at f.py:9 comes from this"]; "a reason that names what it reads")]
    #[test_case(&["abs(self=%1) -> %8:T[6]&8", "hstack(tensors=[%1, %8]) -> %7:T[12]&7", "slice(self=%7, dim=0, start=6, end=12, step=1) -> %5:T[6]&7", SORT], "%2", "%5" => vec![LOOK, "`hstack`, which is not understood here\n  note: the result `z` at f.py:9 comes from this"]; "one of two is no value of the plan")]
    #[test_case(&["abs(self=%0) -> %8:T[6]&8", "sort(self=%8, dim=0, descending=false) -> [%2:T[6]&2, %3:int64[6]&3]", "mul(self=%1, other=%1) -> %5:T[6]&5"], "%2", "%5" => vec!["`abs` of `x`, of which the plan does not have the formula that is known here\n  note: the result `y` at f.py:9 comes from this"]; "it reads no value of the plan")]
    #[test_case(&[SORT, "mul(self=%1, other=%1) -> %5:T[6]&5", "abs(self=%0) -> %8:T[6]&8", "mul(self=%8, other=%8) -> %4:T[6]&4"], "%4", "%5" => vec!["`abs` of `x`, of which the plan does not have the formula that is known here\n  note: the result `y` at f.py:9 comes from this"]; "one that nothing comes from")]
    #[test_case(&[SORT, "mul(self=%1, other=3) -> %5:T[6]&5"], "%2", "%5" => vec!["`scale by=3.0` of `w`, which the plan does not compute\n  note: the result `z` at f.py:9 comes from this", "`sort`, which is not understood here\n  note: the result `y` at f.py:9 comes from this"]; "another line is wrong for sure")]
    #[test_case(&["flip(self=%0, dims=[0]) -> %6:T[6]&6", "flip(self=%6, dims=[0]) -> %8:T[6]&8", "mul(self=%8, other=%8) -> %4:T[6]&4", "mul(self=%1, other=%1) -> %5:T[6]&5"], "%4", "%5" => vec!["`flip`, which is not understood here\n  note: the result `y` at f.py:9 comes from this"]; "the cells are equal")]
    fn an_operation_that_is_not_known(run: &[&str], y: &str, z: &str) -> Vec<String> {
        let system = r#"  chip:ld1: load x ← ext → x : {t:6} ELEM ^
  chip:ld2: load w ← ext → w : {t:6} ELEM ^
  chip:e1: mul x[t], x[t] → y : {t:6} ELEM ^  after(chip:ld1)
  chip:e2: mul w[t], w[t] → z : {t:6} ELEM ^  after(chip:ld2)
  return y, z
"#;
        let results = [y, z].map(|t| format!("result {t} @ f.py:9"));
        let run = [&["input x %0:T[6]&0 at [0]", "input w %1:T[6]&1 at [0]"], run, &[&results[0], &results[1]]].concat();
        let (Answer::Different(found) | Answer::Unclear(found) | Answer::LooksEqual(found)) = answer("f32", 1, system, &run) else { return vec!["matches".into()] };
        found.iter().filter(|f| !f.text.contains("cell [")).map(|f| format!("{}{}", crate::message::tests::said(f), f.help.as_ref().map_or(String::new(), |h| format!(" / {h}")))).collect()
    }
}
