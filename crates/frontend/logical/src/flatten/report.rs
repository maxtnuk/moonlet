//! How mistakes are reported.

use super::body::{led, Scope};
use super::{Checker, Reported, Res, MAX_WORK};
use crate::error::{shape, Problem, MAX_PROBLEMS};
use crate::syntax::{Ident, Pos};
use moonlet::near;

/// A size that is not a number, for a message.
pub(super) fn quoted(symbol: &str) -> String {
    format!("'{}'", crate::reading::short(symbol))
}

impl<'a> Checker<'a> {
    pub(super) fn report(&mut self, mut p: Problem, calls: &[(String, Pos)]) -> Reported {
        // without a position, every message counts
        if self.errors < MAX_PROBLEMS && (p.pos.byte().is_none() || self.places.insert(p.pos.byte())) {
            self.errors += 1;
            p.calls = led(calls).collect();
            self.problems.push(p);
        }
        Reported
    }
    pub(super) fn fail(&mut self, sc: &Scope, pos: Pos, message: impl Into<String>) -> Reported {
        self.report(Problem::error(pos, message), &sc.calls)
    }
    pub(super) fn warn(&mut self, pos: Pos, message: String) {
        let known = self.problems.iter().any(|p| p.warning && p.pos.byte() == pos.byte() && p.message == message);
        if !known && self.problems.len() - self.errors < MAX_PROBLEMS {
            self.problems.push(Problem { warning: true, ..Problem::error(pos, message) });
        }
    }
    /// A name that does not exist among `all`.
    pub(super) fn unknown<'b>(&mut self, calls: &[(String, Pos)], pos: Pos, message: String, word: &str, all: impl Iterator<Item = &'b str>) -> Reported {
        let mut p = Problem::error(pos, message);
        if let Some(n) = near(word, all) {
            p = p.help(format!("did you mean {n}?"));
        }
        self.report(p, calls)
    }
    pub(super) fn no_axis(&mut self, sc: &Scope, a: &Ident, what: &str, axes: &[String]) -> Reported {
        let here = sc.axis(a);
        let also = if here == a.as_str() { String::new() } else { format!(" (here {here})") };
        self.unknown(&sc.calls, a.pos, format!("there is no axis {a}{also} in {what} {}", shape(axes)), &here, axes.iter().map(|x| x.as_str()))
    }
    /// Counts work, and stops when it is too much.
    pub(super) fn spend(&mut self, n: usize, sc: &Scope, pos: Pos) -> Res<()> {
        self.work = self.work.saturating_add(n);
        if self.work <= MAX_WORK {
            return Ok(());
        }
        if self.work - n <= MAX_WORK {
            let p = Problem::error(pos, format!("this model is too large: more than {MAX_WORK} computations and weights")).help("look for calls that multiply: a function that calls another one twice, and so on");
            return Err(self.report(p, &sc.calls));
        }
        Err(Reported)
    }
}
