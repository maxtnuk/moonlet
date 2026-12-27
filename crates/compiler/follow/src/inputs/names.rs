//! Inputs of the run and of the system that have no partner, in one sentence: the names of the layers of a model are said once.

use crate::message::Message;
use std::collections::{BTreeMap, BTreeSet};

/// `None` if all have one. `system` are the inputs that the system loads, and `run` those that the log of a rank names.
pub(crate) fn unpaired<'a>(system: impl Iterator<Item = &'a String>, run: impl Iterator<Item = &'a String>) -> Option<Message> {
    let (system, run): (BTreeSet<&str>, BTreeSet<&str>) = (system.map(|n| n.as_str()).collect(), run.map(|n| n.as_str()).collect());
    let (missing, more) = (listed(system.difference(&run).copied()), listed(run.difference(&system).copied()));
    match (missing.is_empty(), more.is_empty()) {
        (true, true) => None,
        (false, true) => Some(format!("the recording does not say which tensor is the input {missing}, or the run does not read it").into()),
        (true, false) => Some(format!("the run reads {more}, which the plan does not load").into()),
        (false, false) => Some(Message::from(format!("the run reads {more}, which the plan does not load")).note(format!("the plan loads {missing}, which the run does not name"))),
    }
}

/// For a sentence. `layers.0.up` and `layers.1.up` are `layers.{0…1}.up`.
pub(crate) fn listed<'a>(names: impl Iterator<Item = &'a str>) -> String {
    // the text between the numbers, and the numbers
    let mut all: BTreeMap<Vec<&str>, Vec<Vec<&str>>> = BTreeMap::new();
    for name in names {
        let (mut texts, mut numbers, mut rest) = (vec![], vec![], name);
        while let Some(a) = rest.find(|c: char| c.is_ascii_digit()) {
            let n = rest[a..].find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len() - a);
            texts.push(&rest[..a]);
            numbers.push(&rest[a..a + n]);
            rest = &rest[a + n..];
        }
        texts.push(rest);
        all.entry(texts).or_default().push(numbers);
    }
    let each = all.iter().map(|(texts, numbers)| {
        let mut text = texts[0].to_string();
        for (k, after) in texts[1..].iter().enumerate() {
            let mut own: Vec<&str> = numbers.iter().map(|n| n[k]).collect();
            own.sort_by_key(|n| (n.len(), *n));
            own.dedup();
            let run = own.iter().map(|n| n.parse::<usize>()).collect::<Result<Vec<_>, _>>().is_ok_and(|v| v.windows(2).all(|w| w[0] + 1 == w[1]));
            text += &match &own[..] {
                [one] => one.to_string(),
                [first, .., last] if run => format!("{{{first}…{last}}}"),
                all => format!("{{{}}}", all.join(",")),
            };
            text += after;
        }
        format!("`{text}`")
    });
    each.collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::tests::in_a_line;
    use test_case::test_case;

    #[test_case(&["x", "w"], &["w", "x"] => None; "all have one")]
    #[test_case(&["x", "w"], &["x"] => Some("the recording does not say which tensor is the input `w`, or the run does not read it".into()); "one is missing")]
    #[test_case(&["x"], &["x", "w"] => Some("the run reads `w`, which the plan does not load".into()); "one more")]
    #[test_case(&["x", "up@0", "up@1"], &["x", "l.0.up.weight", "l.1.up.weight"] => Some("the run reads `l.{0…1}.up.weight`, which the plan does not load\n  note: the plan loads `up@{0…1}`, which the run does not name".into()); "other names")]
    fn pairs(system: &[&str], run: &[&str]) -> Option<String> {
        let names = |all: &[&str]| all.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        unpaired(names(system).iter(), names(run).iter()).map(|m| in_a_line(&m.text, &m.shapes, &m.notes))
    }

    #[test_case(&["l.2.w", "l.10.w", "l.9.w"] => "`l.{2,9,10}.w`"; "not all numbers")]
    #[test_case(&["l.8.w", "l.10.w", "l.9.w"] => "`l.{8…10}.w`"; "in the order of the numbers")]
    #[test_case(&["l.0.e.3", "l.1.e.3"] => "`l.{0…1}.e.3`"; "a number that all have")]
    #[test_case(&["a", "b1", "b"] => "`a`, `b`, `b1`"; "nothing to join")]
    fn lists(names: &[&str]) -> String {
        listed(names.iter().copied())
    }
}
