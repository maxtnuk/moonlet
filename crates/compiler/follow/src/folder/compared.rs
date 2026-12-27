//! What the comparison of a folder with a plan says.

use moonlet::codes;
use crate::{Answer, Finding, Input};
use std::collections::BTreeSet;
use std::fmt;

/// As in [`Answer`], with what is known of the cells of the inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The only one that proves something: with a condition, a rank that cut the wrong piece of a weight would pass.
    Matches,
    MatchesIf,
    Different,
    LooksEqual,
    Unclear,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Matches => "matches",
            Kind::MatchesIf => "matches if",
            Kind::Different => "different",
            Kind::LooksEqual => "looks equal",
            Kind::Unclear => "unclear",
        }
    }
}

/// `Display` gives what `moonlet follow` prints, without the last newline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compared {
    pub kind: Kind,
    /// Empty for all but [`Kind::MatchesIf`].
    pub conditions: Vec<String>,
    /// What differs or is not known.
    pub findings: Vec<Finding>,
    /// How to repair it: what to do first, and no more than three.
    pub help: Vec<String>,
    pub notes: Vec<String>,
}

impl fmt::Display for Compared {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.first())?;
        self.findings.iter().try_for_each(|x| write!(f, "\n  {}", below(&x.to_string())))?;
        self.help.iter().try_for_each(|h| write!(f, "\n  help: {h}"))?;
        self.notes.iter().try_for_each(|n| write!(f, "\n  note: {}", below(n)))
    }
}

/// With all its lines below the answer.
fn below(text: &str) -> String {
    text.replace('\n', "\n  ")
}

impl Compared {
    /// The first line: the answer without its reasons.
    pub fn first(&self) -> String {
        match self.kind {
            Kind::MatchesIf => format!("matches, if {}", self.conditions.join(", and ")),
            Kind::LooksEqual => "looks equal, for a few random inputs, which is no proof: a very small `eps` would not show".into(),
            kind => kind.name().into(),
        }
    }

    /// The answer if nothing could be compared.
    pub(super) fn unclear(why: String, help: Option<String>) -> Compared {
        Compared::of(Answer::Unclear(vec![Finding { sure: false, ranks: vec![], place: String::new(), text: why, shapes: vec![], help }]))
    }

    fn of(answer: Answer) -> Compared {
        let (kind, conditions, findings, notes) = match answer {
            Answer::Matches(notes) => (Kind::Matches, vec![], vec![], notes),
            Answer::MatchesIf(functions, notes) => (Kind::MatchesIf, functions, vec![], notes),
            Answer::Different(found) => (Kind::Different, vec![], found, vec![]),
            Answer::LooksEqual(found) => (Kind::LooksEqual, vec![], found, vec![]),
            Answer::Unclear(found) => (Kind::Unclear, vec![], found, vec![]),
        };
        let mut help: Vec<String> = vec![];
        for h in findings.iter().filter_map(|f: &Finding| f.help.clone()) {
            if help.len() < 3 && !help.contains(&h) {
                help.push(h);
            }
        }
        Compared { kind, conditions, findings, help, notes }
    }

    /// `wrong` is what the comparison of the cells found.
    pub(super) fn with_cells(answer: Answer, wrong: Vec<Finding>) -> Compared {
        Compared::of(with(answer, wrong))
    }

    /// The answer if nobody compared the cells. `by`: how the reader can do that.
    pub(super) fn without_cells(answer: Answer, inputs: &[Input], by: &str) -> Compared {
        let (mut all, taken) = (Compared::of(answer), taken(inputs, by));
        match all.kind {
            // without inputs, nothing is open about them
            Kind::Matches | Kind::MatchesIf if !inputs.is_empty() => {
                let who = if taken.is_some() { "plan" } else { "run" };
                all.kind = Kind::MatchesIf;
                all.conditions.insert(0, format!("the inputs have the cells that the {who} says"));
                all.notes.insert(0, taken.unwrap_or_else(|| not_compared(by)));
            }
            Kind::LooksEqual if !inputs.is_empty() => all.notes.push(taken.unwrap_or_else(|| not_compared(by))),
            _ => {}
        }
        all
    }
}

fn not_compared(by: &str) -> String {
    format!("the cells of the inputs were not compared. `{by}` does that")
}

const NAMED: usize = 5;

/// Said if the log leaves open which cells some of the inputs have.
fn taken(inputs: &[Input], by: &str) -> Option<String> {
    let open: BTreeSet<&str> = inputs.iter().filter(|i| !i.said).map(|i| i.name.as_str()).collect();
    let more = if open.len() > NAMED { format!(" and {} more", open.len() - NAMED) } else { String::new() };
    let names = codes(open.iter().take(NAMED));
    (!open.is_empty()).then(|| format!("the run does not say which cells of {names}{more} each rank has, and they are taken for those of the plan. `{by}` compares them"))
}

fn with(answer: Answer, cells: Vec<Finding>) -> Answer {
    let before = match answer {
        Answer::Matches(_) | Answer::MatchesIf(..) if !cells.is_empty() => vec![],
        Answer::LooksEqual(found) if !cells.is_empty() => found,
        Answer::Different(found) | Answer::Unclear(found) => found,
        matches => return matches,
    };
    let (sure, unsure): (Vec<_>, Vec<_>) = cells.into_iter().partition(|f| f.sure);
    let known = before.iter().any(|f| f.sure);
    let different = known || !sure.is_empty();
    // wrong inputs make all else wrong. The findings of the comparison are in their order already
    let all = if known { [sure, before, unsure] } else { [sure, unsure, before] }.concat();
    if different { Answer::Different(all) } else { Answer::Unclear(all) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const UNSAID: &str = "note: the run does not say which cells of `x` each rank has, and they are taken for those of the plan. `inputs=` compares them";

    #[test_case(Answer::Matches(vec![]), None => "matches"; "nothing is read")]
    #[test_case(Answer::Matches(vec![]), Some(true) => "matches, if the inputs have the cells that the run says\n  note: the cells of the inputs were not compared. `inputs=` does that"; "the recording says where")]
    #[test_case(Answer::Matches(vec!["n".into()]), Some(false) => format!("matches, if the inputs have the cells that the plan says\n  {UNSAID}\n  note: n"); "the recording does not say where")]
    #[test_case(Answer::MatchesIf(vec!["f is g".into()], vec![]), None => "matches, if f is g"; "a function")]
    #[test_case(Answer::LooksEqual(vec![]), Some(false) => format!("looks equal, for a few random inputs, which is no proof: a very small `eps` would not show\n  {UNSAID}"); "no proof")]
    #[test_case(Answer::LooksEqual(vec![]), Some(true) => "looks equal, for a few random inputs, which is no proof: a very small `eps` would not show\n  note: the cells of the inputs were not compared. `inputs=` does that"; "no proof, and the recording says where")]
    #[test_case(Answer::Unclear(vec![]), Some(false) => "unclear"; "nothing is known")]
    fn without_cells(answer: Answer, said: Option<bool>) -> String {
        let text = r#"topology
  level chip device
  level node = chip × 1  link

program
  chip:ld1: load x ← ext → x : {a:2} f32 ^
  return x
"#;
        let ty = moonlet::System::parse("s", text).unwrap().program.instrs[0].instr.out.ty.clone();
        let input = |said| Input { rank: 0, name: "x".into(), source: "x".into(), whole: ty.clone(), entry: vec![], ty: ty.clone(), block: vec![], order: vec![], said };
        Compared::without_cells(answer, &said.map(input).into_iter().collect::<Vec<_>>(), "inputs=").to_string()
    }

    #[test]
    fn no_more_than_three_helps() {
        let f = |help: Option<&str>| Finding { sure: true, ranks: vec![0], place: String::new(), text: "x".into(), shapes: vec![], help: help.map(|h| h.into()) };
        assert_eq!(Compared::of(Answer::Different([None, Some("a"), Some("b"), Some("a"), Some("c"), Some("d")].map(f).to_vec())).help, ["a", "b", "c"]);
    }

    #[test]
    fn what_is_said_together() {
        let f = |sure, text: &str| Finding { sure, ranks: vec![0], place: String::new(), text: text.into(), shapes: vec![], help: None };
        assert_eq!(with(Answer::Matches(vec!["n".into()]), vec![]), Answer::Matches(vec!["n".into()]));
        assert_eq!(with(Answer::Matches(vec![]), vec![f(false, "a")]), Answer::Unclear(vec![f(false, "a")]));
        assert_eq!(with(Answer::Unclear(vec![f(false, "a")]), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        let equal = || Answer::LooksEqual(vec![f(false, "a")]);
        assert_eq!(with(equal(), vec![]), equal());
        assert_eq!(with(equal(), vec![f(false, "b")]), Answer::Unclear(vec![f(false, "b"), f(false, "a")]));
        assert_eq!(with(equal(), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        assert_eq!(with(Answer::Different(vec![f(true, "a")]), vec![f(false, "b")]), Answer::Different(vec![f(true, "a"), f(false, "b")]));
        // the cause of a cell that differs stays in front of it
        assert_eq!(with(Answer::Different(vec![f(false, "cause"), f(true, "cell")]), vec![f(true, "a"), f(false, "b")]), Answer::Different(vec![f(true, "a"), f(false, "cause"), f(true, "cell"), f(false, "b")]));
    }
}
