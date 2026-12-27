//! Whether a run in another framework, such as PyTorch, did what a system IR says.
//!
//! A tensor is taken for a value of the system only if it was computed in the same way from the same values; [`moonlet_same::Whole`] decides
//! that. Names, shapes and the order of the operations are never used to guess: two weights of one shape can be exchanged by mistake, and
//! that is what this is to find. Collectives are paired as they met: by group, and by their number within it.
//!
//! An answer that something matches rests on the log: that it has all operations, and that the inputs have the cells that the program says.
//! If the program does not say which piece of an input a rank has, it is taken for the piece that the system gives this device, and
//! [`Input::said`] is `false`. Then the ranks could also have other pieces, which only their cells show.
//!
//! [`folder`] does this with the files of a run. [`seen`] reads the same logs without a system, and [`trace`] says when each operation of a log ran.
//!
//! ```
//! use moonlet_follow::{follow, Answer};
//!
//! let system = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {tok:8/chip} f32
//!   nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8} f32 ^  after(chip:ld1)
//!   return y
//! ";
//! let system = moonlet::System::parse("f", system).unwrap();
//! let log = |rank: usize, order: &str| {
//!     let text = format!("\
//! moonlet recording 1
//! rank {rank} of 2
//! input x %0:float32[4]&0 at [{}]
//! begin 0 c10d::allgather_(output_tensors=[[%1:float32[4]&1, %2:float32[4]&2]], input_tensors=[%0]) group 0 [0,1] @ f.py:3
//! waited 0
//! aten::cat(tensors=[{order}], dim=0) -> %3:float32[8]&3 @ f.py:4
//! result %3 @ f.py:5
//! finished
//! ", 4 * rank);
//!     (format!("rank{rank}.rec"), text)
//! };
//! let known = moonlet::ops::known();
//!
//! let right = [log(0, "%1, %2"), log(1, "%1, %2")];
//! assert_eq!(follow(&system, &right, &known).unwrap(), Answer::Matches(vec![]));
//!
//! let wrong = [log(0, "%1, %2"), log(1, "%2, %1")];
//! let Answer::Different(found) = follow(&system, &wrong, &known).unwrap() else { panic!() };
//! assert_eq!(found[0].to_string(), "rank 1, f.py:4: the pieces of `x` are joined in the order [1, 0]\n  note: the result `y` at f.py:5 comes from this");
//! ```

mod cells;
mod compute;
mod error;
pub mod folder;
mod inputs;
mod log;
mod message;
mod piece;
mod replay;
mod run;
pub mod seen;
mod system;
mod together;
pub mod trace;

pub use error::{Error, LogReason, ShapeReason};
pub use inputs::{inputs, Input};

use moonlet::ops::Instructions;
use moonlet::shapes::{draw, Row};
use moonlet::System;
use std::fmt;

/// What [`follow`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// Every rank computed its result as the system says, with the same communication and no other. With what is good to know.
    Matches(Vec<String>),
    /// As [`Answer::Matches`], if these hold: that a function of the run computes what the instruction does for which the program says that it stands.
    /// Its inside is not compared. Then what is good to know, with how the function was called.
    MatchesIf(Vec<String>, Vec<String>),
    /// A rank does something that the system does not say. The values can be the same by chance.
    Different(Vec<Finding>),
    /// Something is not understood, which is said here, but every result has the cells of the system for a few random inputs. That is no proof.
    LooksEqual(Vec<Finding>),
    /// It cannot be told, and why.
    Unclear(Vec<Finding>),
}

/// Something in the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Whether it is a difference, or something that is not known.
    pub sure: bool,
    /// The ranks that do it. Empty if it is not about single ones, such as a number of ranks that the plan does not have.
    pub ranks: Vec<usize>,
    /// The line of the source, such as `layer.py:12`. Empty if there is none.
    pub place: String,
    /// One line.
    pub text: String,
    /// The shapes that `text` compares, which `Display` writes below it.
    pub shapes: Vec<Row>,
    /// Why it is so, and what comes from it, each in one line. `Display` writes them below the shapes.
    pub notes: Vec<String>,
    /// How to repair it, if that can be said for sure. `Display` does not show it.
    pub help: Option<String>,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if !self.ranks.is_empty() {
            let ranks: Vec<String> = self.ranks.iter().map(|r| r.to_string()).collect();
            let place = if self.place.is_empty() { String::new() } else { format!(", {}", self.place) };
            write!(f, "rank {}{place}: ", ranks.join(" "))?;
        }
        f.write_str(&self.text)?;
        draw(&self.shapes).lines().try_for_each(|line| write!(f, "\n{line}"))?;
        self.notes.iter().try_for_each(|n| write!(f, "\n  note: {n}"))
    }
}

/// Compares the logs of all ranks, each a name for errors and a text, with a system, which must have no violations. Rank k is device k.
/// `known` are the instructions of the system.
pub fn follow(system: &System, logs: &[(String, String)], known: &Instructions) -> Result<Answer, Error> {
    follow_with(system, logs, known, vec![])
}

/// As [`follow`]. `had` are the whole numbers that the run had in its inputs.
fn follow_with(system: &System, logs: &[(String, String)], known: &Instructions, had: Vec<(Input, Vec<f64>)>) -> Result<Answer, Error> {
    let program = system::Program::of(system, known)?;
    let logs = log::Log::all(logs, Some(program.devices))?;
    let program = program.with_truths(&logs).with_functions(&logs).with_numbers_had(had);
    run::Run::new(&program, logs).answer()
}
