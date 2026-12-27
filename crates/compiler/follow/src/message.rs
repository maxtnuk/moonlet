//! What is said of a run: a sentence, and the shapes that it compares, which stand below it.

use moonlet::shapes::Row;

/// Two are the same only if their shapes are too. What several ranks do is said once, so a shape that is left out here would be lost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Message {
    pub(crate) text: String,
    pub(crate) shapes: Vec<Row>,
}

impl Message {
    /// The same shapes under another sentence.
    pub(crate) fn with(&self, text: String) -> Message {
        Message { text, shapes: self.shapes.clone() }
    }
}

impl From<String> for Message {
    fn from(text: String) -> Message {
        Message { text, shapes: vec![] }
    }
}

impl From<&str> for Message {
    fn from(text: &str) -> Message {
        text.to_string().into()
    }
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

    /// In one line, with `^` after each axis that is marked: `another shape; run 2 3^; plan 2 4^`.
    pub(crate) fn in_a_line(text: &str, shapes: &[Row]) -> String {
        let row = |r: &Row| format!("; {} {}", r.name, r.axes.iter().enumerate().map(|(k, a)| if r.wrong.contains(&k) { format!("{a}^") } else { a.clone() }).collect::<Vec<_>>().join(" "));
        text.to_string() + &shapes.iter().map(row).collect::<String>()
    }

    #[test_case(&[4, 2], &[4, 8] => "  run    [4, 2]\n             ^\n  plan   [4, 8]\n             ^\n"; "one differs")]
    #[test_case(&[8], &[2, 4] => "  run    [8]\n  plan   [2, 4]\n"; "another number of them")]
    fn compared(run: &[usize], plan: &[usize]) -> String {
        moonlet::shapes::draw(&numbers(["run", "plan"], run, plan))
    }
}
