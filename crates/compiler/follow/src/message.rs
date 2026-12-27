//! What is said of a run: a sentence, and what stands below it: the shapes that it compares, and why it is so.

use moonlet::shapes::Row;

/// Two are the same only if all of it is. What several ranks do is said once, so a shape or a note that is left out here would be lost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Message {
    pub(crate) text: String,
    pub(crate) shapes: Vec<Row>,
    pub(crate) notes: Vec<String>,
}

impl Message {
    pub(crate) fn new(text: impl Into<String>, shapes: Vec<Row>) -> Message {
        Message { text: text.into(), shapes, notes: vec![] }
    }

    /// The same under another sentence.
    pub(crate) fn with(&self, text: String) -> Message {
        Message { text, ..self.clone() }
    }

    pub(crate) fn note(mut self, note: impl Into<String>) -> Message {
        self.notes.push(note.into());
        self
    }
}

impl From<String> for Message {
    fn from(text: String) -> Message {
        Message::new(text, vec![])
    }
}

impl From<&str> for Message {
    fn from(text: &str) -> Message {
        text.to_string().into()
    }
}

/// Two exchanges that this rank and another one begin in different orders.
pub(crate) fn turned_round(first: &str, then: &str, other: &str) -> Message {
    Message::from(format!("begins {first} before {then}, and rank {other} begins them in the other order")).note("libraries such as NCCL can wait for ever then")
}

/// Two shapes with marks where the numbers differ. If one has more of them than the other, nothing says which belong together.
pub(crate) fn numbers(names: [&str; 2], a: &[usize], b: &[usize]) -> Vec<Row> {
    let mut rows = vec![Row::array(names[0], a), Row::array(names[1], b)];
    if a.len() == b.len() {
        let wrong: Vec<usize> = (0..a.len()).filter(|k| a[*k] != b[*k]).collect();
        rows.iter_mut().for_each(|r| r.wrong = wrong.clone());
    }
    rows
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use test_case::test_case;

    /// The shapes in the line of the text, with `^` after each axis that is marked: `another shape; run 2 3^; plan 2 4^`.
    pub(crate) fn in_a_line(text: &str, shapes: &[Row], notes: &[String]) -> String {
        let row = |r: &Row| format!("; {} {}", r.name, r.axes.iter().enumerate().map(|(k, a)| if r.wrong.contains(&k) { format!("{a}^") } else { a.clone() }).collect::<Vec<_>>().join(" "));
        text.to_string() + &shapes.iter().map(row).chain(notes.iter().map(|n| format!("\n  note: {n}"))).collect::<String>()
    }

    pub(crate) fn said(f: &crate::Finding) -> String {
        in_a_line(&f.text, &f.shapes, &f.notes)
    }

    #[test_case(&[4, 2], &[4, 8] => "  run    [4, 2]\n             ^\n  plan   [4, 8]\n             ^\n"; "one differs")]
    #[test_case(&[8], &[2, 4] => "  run    [8]\n  plan   [2, 4]\n"; "another number of them")]
    fn compared(run: &[usize], plan: &[usize]) -> String {
        moonlet::shapes::draw(&numbers(["run", "plan"], run, plan))
    }
}
