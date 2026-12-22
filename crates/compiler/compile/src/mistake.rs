//! What stops a pass, and in which of the two texts it is.

use moonlet_logical::flat::Site;
use moonlet_logical::{Pos, Problem};
use std::fmt::Write;

/// The texts that a [`Mistake`] can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Within {
    Placement,
    /// The logical file.
    Model,
}

/// A [`Problem`] of a pass.
///
/// If a computation is the reason, it is in the model, also if the placement could be changed instead: there is always one
/// such computation, but what it gets can be divided by several lines of the placement, or by none. Those lines are in
/// `divided`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mistake {
    pub problem: Problem,
    /// The text that the positions in `problem` are in.
    pub within: Within,
    /// Lines of the placement that divide what the computation reads.
    pub divided: Vec<Pos>,
}

/// In the placement.
impl From<Problem> for Mistake {
    fn from(problem: Problem) -> Mistake {
        Mistake { problem, within: Within::Placement, divided: vec![] }
    }
}

impl Mistake {
    /// In the model, where a step or the `return` of a function is written. For a model that was built without a text this is
    /// nowhere, so `message` has to say which step it is.
    pub fn at(site: &Site, message: impl Into<String>) -> Mistake {
        let problem = Problem { calls: site.calls.to_vec(), ..Problem::error(site.pos, message) };
        Mistake { within: if site.pos.byte().is_some() { Within::Model } else { Within::Placement }, ..problem.into() }
    }
    /// Adds a line that says how to repair it.
    pub fn help(self, help: impl Into<String>) -> Mistake {
        Mistake { problem: self.problem.help(help), ..self }
    }
    /// One position for each line in `divided`, in the order of the text, which is that of the placement.
    pub fn divided_in(&self, placement: &str) -> Vec<Pos> {
        let mut all: Vec<(usize, Pos)> = self.divided.iter().filter_map(|p| Some((p.place(placement)?.line, *p))).collect();
        all.sort_by_key(|(line, p)| (*line, p.byte()));
        // a line can name several of the axes
        all.dedup_by_key(|(line, _)| *line);
        all.into_iter().map(|(_, p)| p).collect()
    }
    /// Like [`Problem::show`], and then the lines in `divided`. Both arguments are the name to show and the text.
    pub fn show(&self, placement: (&str, &str), model: (&str, &str)) -> String {
        let (file, text) = if self.within == Within::Model { model } else { placement };
        let mut s = self.problem.show(file, text);
        for (n, line) in self.divided_in(placement.1).iter().filter_map(|p| p.line(placement.1)) {
            let _ = writeln!(s, "  divided in {}:{n}: {line}", placement.0);
        }
        s
    }
}
