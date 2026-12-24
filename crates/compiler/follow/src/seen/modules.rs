//! Which module of the program was running.

use crate::log;

/// One call of a module. A log that names none has none.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    /// `layers.0.attn`
    pub name: String,
    /// The one that was running when it began.
    pub within: Option<usize>,
}

/// The calls of modules so far.
#[derive(Default)]
pub(super) struct Modules {
    pub(super) calls: Vec<Module>,
    /// The innermost one that has not ended.
    pub(super) last: Option<usize>,
    /// How many of the lines about them are read.
    read: usize,
}

impl Modules {
    /// Up to the event with the number `at`.
    pub(super) fn until(&mut self, lines: &[log::Module], at: usize) {
        while let Some(line) = lines.get(self.read).filter(|l| l.at <= at) {
            self.read += 1;
            if line.begins {
                self.calls.push(Module { name: line.name.clone(), within: self.last });
                self.last = Some(self.calls.len() - 1);
                continue;
            }
            // one that never said that it ends must not hold what comes later
            let mut call = self.last;
            while let Some(k) = call.filter(|k| self.calls[*k].name != line.name) {
                call = self.calls[k].within;
            }
            if let Some(k) = call {
                self.last = self.calls[k].within;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The calls with the one that each is in, and the one that runs after all lines.
    #[test_case(&["in a", "in a.b", "out a.b"] => ("a, a.b in 0".into(), Some(0)); "one inside of the other")]
    #[test_case(&["in a", "out a", "in a"] => ("a, a".into(), Some(1)); "called again")]
    #[test_case(&["in a", "in a.b", "out a"] => ("a, a.b in 0".into(), None); "the inner one did not say that it ends")]
    #[test_case(&["in a", "out b"] => ("a".into(), Some(0)); "the end of one that did not begin")]
    #[test_case(&["in a", "in a", "out a"] => ("a, a in 0".into(), Some(0)); "it calls itself")]
    fn calls(lines: &[&str]) -> (String, Option<usize>) {
        let lines: Vec<_> = lines.iter().map(|l| l.split_once(' ').unwrap()).map(|(word, name)| log::Module { name: name.into(), begins: word == "in", at: 0 }).collect();
        let mut all = Modules::default();
        all.until(&lines, 0);
        let called = all.calls.iter().map(|c| c.name.clone() + &c.within.map_or(String::new(), |k| format!(" in {k}")));
        (called.collect::<Vec<_>>().join(", "), all.last)
    }

    #[test]
    fn only_what_was_before() {
        let lines = [log::Module { name: "a".into(), begins: true, at: 1 }, log::Module { name: "a".into(), begins: false, at: 2 }];
        let mut all = Modules::default();
        assert_eq!([0, 1, 1, 2].map(|at| { all.until(&lines, at); all.last }), [None, Some(0), Some(0), None]);
    }
}
