//! What is said about a text, with the places in it.

use crate::Place;
use moonlet::verify::SystemFinding;
use moonlet::error::OpError;
use moonlet::{Name, ParseError, ParseReason};
use moonlet_compile::Mistake;
use moonlet_logical::{Help, Pos};
use pyo3::prelude::*;

fn place(p: Pos, text: &str) -> Option<Place> {
    p.place(text).map(|p| (p.line, p.column, p.length))
}

/// A part of a help: a `str`, or a pair for a line of the placement, which Python writes as an entry of a dictionary.
#[derive(Clone, IntoPyObject)]
pub(crate) enum Words {
    Text(String),
    Line(String, String),
}

impl Words {
    fn all(help: Vec<Help>) -> Vec<Vec<Words>> {
        help.into_iter().map(|h| h.0.into_iter().map(Words::of).collect()).collect()
    }

    fn of(w: moonlet_logical::Words) -> Words {
        match w {
            moonlet_logical::Words::Text(s) => Words::Text(s),
            moonlet_logical::Words::Line { before, after } => Words::Line(before, after),
        }
    }
}

#[pyclass(frozen, get_all, module = "moonlet._native")]
pub(crate) struct Problem {
    warning: bool,
    message: String,
    place: Option<Place>,
    help: Vec<Vec<Words>>,
    /// The calls that led here, innermost first: the function called, and where.
    calls: Vec<(String, Option<Place>)>,
    /// If the mistake is in the model: the lines of the placement that divide what is computed there.
    divided: Vec<Place>,
    /// In a plan: what the line calls, if there is no such instruction and no other help.
    unknown: Option<String>,
}

/// A value that is gathered in the middle of the program, which the placement does not say.
#[pyclass(frozen, get_all, module = "moonlet._native")]
pub(crate) struct Gathered {
    message: String,
    /// The step that needs it, in the model.
    place: Option<Place>,
    /// As in `Problem`.
    calls: Vec<(String, Option<Place>)>,
    value: String,
    axes: Vec<String>,
    levels: Vec<String>,
    received: u64,
    held: u64,
    at_most: bool,
    repeated: bool,
    line: Option<Words>,
    /// The line of a placement with which less is sent.
    less: Option<Words>,
    help: Vec<Vec<Words>>,
}

impl Problem {
    /// A problem without a place.
    pub(crate) fn new(warning: bool, message: String) -> Problem {
        Problem { warning, message, place: None, help: vec![], calls: vec![], divided: vec![], unknown: None }
    }

    /// A problem that the checker found in this text.
    pub(crate) fn of(p: moonlet_logical::Problem, text: &str) -> Problem {
        Problem {
            warning: p.warning,
            message: p.message,
            place: place(p.pos, text),
            help: Words::all(p.help),
            calls: p.calls.into_iter().map(|(function, at)| (function, place(at, text))).collect(),
            divided: vec![],
            unknown: None,
        }
    }

    pub(crate) fn all(all: Vec<moonlet_logical::Problem>, text: &str) -> Vec<Problem> {
        all.into_iter().map(|p| Problem::of(p, text)).collect()
    }

    /// A mistake that the compiler found in the model.
    pub(crate) fn in_model(m: Mistake, model: &str, placement: &str) -> Problem {
        let divided = m.divided_in(placement).into_iter().filter_map(|p| place(p, placement)).collect();
        Problem { divided, ..Problem::of(m.problem, model) }
    }

    /// A problem of one line of a plan, with its name marked: `chip:m1`.
    pub(crate) fn at_line(message: String, line: usize, text: &str) -> Problem {
        let written = text.lines().nth(line.saturating_sub(1)).unwrap_or("");
        let indent = written.chars().take_while(|c| c.is_whitespace()).count();
        let name = written.trim().split(": ").next().unwrap_or("").chars().count();
        Problem { place: Some((line, indent + 1, name.max(1))), ..Problem::new(false, message) }
    }

    /// A rule that a plan breaks.
    pub(crate) fn broken(f: SystemFinding, text: &str) -> Problem {
        let help = f.help.into_iter().map(|h| vec![Words::Text(h)]).collect();
        Problem { help, ..Problem::at_line(format!("{}: {}", f.rule, f.detail), f.line, text) }
    }

    /// A text that is no plan, and the rule that says so.
    pub(crate) fn in_plan(e: ParseError, text: &str) -> Problem {
        let rule = e.rule.map_or(String::new(), |r| format!("{r}: "));
        let unknown = if let ParseReason::Op(OpError::Unknown { name }) = &e.reason { Some(name.clone()) } else { None };
        let p = Problem::in_topology(e, text);
        Problem { message: rule + &p.message, unknown, ..p }
    }

    /// A mistake in a topology, with the place that it names: a word, a whole line, or none.
    pub(crate) fn in_topology(e: ParseError, text: &str) -> Problem {
        let line = e.line.checked_sub(1).and_then(|n| text.lines().nth(n)).unwrap_or("");
        let code = line.split('#').next().unwrap_or("").trim_end();
        let word = |from: usize| line.chars().skip(from).take_while(|c| Name::allows(*c)).count().max(1);
        let place = match (e.line, e.column) {
            (0, _) => None,
            (n, 0) => {
                let indent = code.chars().take_while(|c| c.is_whitespace()).count();
                Some((n, indent + 1, (code.chars().count() - indent).max(1)))
            }
            (n, column) => Some((n, column, word(column - 1))),
        };
        let text = e.reason.to_string();
        let (what, help) = text.split_once("\n    help: ").map_or((&text[..], None), |(what, help)| (what, Some(vec![Words::Text(help.to_string())])));
        Problem { place, help: help.into_iter().collect(), ..Problem::new(false, what.to_string()) }
    }
}

impl Gathered {
    pub(crate) fn of(g: moonlet_compile::Gathered, model: &str) -> Gathered {
        let names = |all: &[Name]| all.iter().map(|n| n.to_string()).collect();
        Gathered {
            message: g.to_string(),
            help: Words::all(g.help()),
            place: place(g.site.pos, model),
            calls: g.site.calls.iter().map(|(function, at)| (function.clone(), place(*at, model))).collect(),
            axes: names(&g.axes),
            levels: names(&g.levels),
            value: g.value,
            received: g.received,
            held: g.held,
            at_most: g.at_most,
            repeated: g.repeated,
            line: g.line.as_ref().map(|l| Words::of(l.into())),
            less: g.less.as_ref().map(|(l, _)| Words::of(l.into())),
        }
    }
}
