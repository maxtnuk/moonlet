//! What is said about the rounds of a loop that overlap, or could. Only what a plan tells: how fast the devices are is not known here, and so not how
//! much time it saves.
//!
//! ```text
//! warning: the rounds of tok do not overlap, so nothing is computed while a round communicates
//!   help: write time: tok:32 ahead=2, because a round communicates 2 times in a row. Then up to 152 MiB of hbm are used, and not 136 MiB
//!   help: if they are not to overlap, write time: tok:32 ahead=0, and nothing is said
//! ```

use super::Made;
use crate::error::Mistake;
use crate::placement::InTurn;
use moonlet::ops::Kind;
use moonlet::verify::{Peak, Rule};
use moonlet::{Placed, System};
use moonlet_logical::{Pos, Problem};
use moonlet_utils::text::{join, size};

/// The warning, if there is something to say. `with` makes the same plan with another number.
pub(super) fn said(loops: bool, asked: &InTurn, made: &Made, with: impl Fn(usize) -> Result<Option<Made>, Vec<Mistake>>) -> Result<Option<Problem>, Vec<Mistake>> {
    let say = |message: String| Problem::error(Pos::NONE, message);
    let row = in_a_row(made);
    let written = |n: usize| InTurn { ahead: Some(n), ..asked.clone() };
    let not = format!("if they are not to overlap, write {}, and nothing is said", written(0));
    match asked.ahead {
        None if !loops || row == 0 => Ok(None),
        Some(n) if !loops => Ok(Some(say(format!("ahead={n} changes nothing, because the pieces are written out")).help("only the rounds of a loop need it: moonlet compile --loops"))),
        // that is so without communication too
        Some(0) => Ok(None),
        Some(n) if row == 0 => Ok(Some(say(format!("ahead={n} changes nothing, because no round communicates")))),
        Some(_) => Ok(None),
        None => {
            let most = row.min(asked.pieces - 1);
            let message = format!("the rounds of {} do not overlap, so nothing is computed while a round communicates", asked.axis);
            let now = peaks(&made.system).unwrap_or_default();
            for n in (1..=most).rev() {
                let Some(then) = with(n)?.and_then(|m| peaks(&m.system)) else { continue };
                let times = if row == 1 { "once".to_string() } else { format!("{row} times in a row") };
                let but = match n {
                    n if n == row => "",
                    n if n == most => ", and there are no more pieces",
                    _ => ", and more does not fit into the memory",
                };
                return Ok(Some(say(message).help(format!("write {}, because a round communicates {times}{but}{}", written(n), more(&now, &then))).help(not)));
            }
            Ok(Some(say(message).help("there is not enough memory for rounds that overlap. With more pieces, each of them needs less").help(not)))
        }
    }
}

/// How many communications of a round wait for each other, in the loop over the pieces where that is most.
fn in_a_row(made: &Made) -> usize {
    let ours = |p: &&Placed| matches!(p.instr.op.kind(), Kind::Loop { rounds, .. } if rounds.name == made.round);
    made.system.program.every().into_iter().filter(ours).filter_map(|p| Some(p.turns()?.in_a_row)).max().unwrap_or(0)
}

/// The most that is used of every memory, or `None` if that is more than there is.
fn peaks(s: &System) -> Option<Vec<Peak>> {
    let r = s.verify().ok()?;
    r.violations.iter().all(|v| v.rule != Rule::ME4).then_some(r.peaks)
}

/// What is needed of the memories that more is needed of.
fn more(now: &[Peak], then: &[Peak]) -> String {
    let changed = now.iter().zip(then).filter(|(a, b)| a.bytes != b.bytes);
    let all: Vec<String> = changed.map(|(a, b)| format!("up to {} of {} are used, and not {}", bytes(b), a.memory, bytes(a))).collect();
    if all.is_empty() { String::new() } else { format!(". Then {}", join(all, "; ")) }
}

fn bytes(p: &Peak) -> String {
    let s = size(p.bytes);
    if s.contains(' ') { s } else { format!("{s} bytes") }
}
