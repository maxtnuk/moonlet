//! The pass `time`, plan → plan: from what a device computes at once to the pieces that it computes one after the other.
//!
//! # Example
//!
//! In the program `turns` (see [`crate::passes`]) the line `time: tok:2` asks for two pieces of `tok`. Before:
//!
//! ```text
//! # turns after lower
//!   chip:m1: matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden → h : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
//!   chip:m2: matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → turns.p : {tok:8, hidden:6} f32 +chip  after(chip:m1, chip:ld3)
//!   nvswitch:ar1: all_reduce turns.p group=chip op=sum order=[0 1] → turns : {tok:8, hidden:6} f32 ^  after(chip:m2)
//! ```
//!
//! After, if loops are asked for:
//!
//! ```text
//! # turns after time
//!   chip:lp1: loop i:2 → turns : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
//!     chip:m1: matmul x[tok/i, hidden], up[hidden, ffn/chip] contract=hidden → h : {tok:8/i, ffn:16/chip} f32
//!     chip:m2: matmul h[tok/i, ffn/chip], down[ffn/chip, hidden] contract=ffn → turns.p : {tok:8/i, hidden:6} f32 +chip  after(chip:m1)
//!     nvswitch:ar1: all_reduce turns.p group=chip op=sum order=[0 1] → turns.i : {tok:8/i, hidden:6} f32 ^chip  after(chip:m2)
//!     yield turns.i
//! ```
//!
//! And if not, where a chip can compute the second piece while the first one is on its way:
//!
//! ```text
//! # turns after time, without loops
//!   chip:e1: cut x[tok, hidden] tok→tok_i:4 from=0 → x.i0 : {tok_i:4, hidden:6} f32 ^  after(chip:ld1)
//!   chip:m1_i0: matmul x.i0[tok_i, hidden], up[hidden, ffn/chip] contract=hidden → h.i0 : {tok_i:4, ffn:16/chip} f32  after(chip:e1, chip:ld2)
//!   chip:m2_i0: matmul h.i0[tok_i, ffn/chip], down[ffn/chip, hidden] contract=ffn → turns.p.i0 : {tok_i:4, hidden:6} f32 +chip  after(chip:m1_i0, chip:ld3)
//!   nvswitch:ar1_i0: all_reduce turns.p.i0 group=chip op=sum order=[0 1] → turns.i0 : {tok_i:4, hidden:6} f32 ^  after(chip:m2_i0)
//!   chip:e2: cut x[tok, hidden] tok→tok_i:4 from=4 → x.i1 : {tok_i:4, hidden:6} f32 ^  after(chip:ld1)
//! …
//!   chip:e3: join turns.i0[tok_i, hidden], turns.i1[tok_i, hidden] tok_i,tok_i→tok → turns : {tok:8, hidden:6} f32 ^  after(nvswitch:ar1_i0, nvswitch:ar1_i1)
//! ```
//!
//! # What is decided here
//!
//! - Which lines are done once for each piece, and where the pieces are put together (`forms`). The pieces are like those of devices: the
//!   same rules are asked, and the only difference is that putting them together is no communication.
//! - With loops: which of these lines are one loop (`rounds`).
//! - Without: the order of the lines (`order`). It is that of the text, so it is what each device does.
//!
//! - That somebody hears of it if the rounds of a loop do not overlap (`ahead`).
//!
//! # What is not decided here
//!
//! - Whether pieces are worth it, how many, and whether they overlap: the placement says it.
//! - What the devices send to each other: `divide`. A piece sends its part of that.
//!
//! It comes after `lower` because both forms need only what a plan says, and because layers that are written out are one long program there.

mod ahead;
mod copies;
mod forms;
mod names;
mod order;
mod rounds;

use crate::error::Mistake;
use crate::pass::memory::{too_much, HELP};
use crate::pass::{Context, Outcome};
use crate::placement::{InTurn, TIME};
use forms::{Given, Time};
use moonlet::{Name, System};
use moonlet_logical::{Pos, Problem};
use names::Names;

/// Changes nothing without a line `time: …`.
pub(crate) fn run(cx: &Context, ir: System) -> Outcome<System> {
    let Some(asked) = cx.placement.time().filter(|t| t.pieces > 1) else { return Ok((ir, vec![])) };
    let here = |p: Problem| Problem { pos: asked.axis.pos, ..p };
    let wrong = |e: String| vec![Mistake::from(here(Problem::error(Pos::NONE, e)))];
    let Some(made) = written(cx, &ir, asked, asked.ahead.unwrap_or(0))? else {
        let message = format!("no instruction can be computed in pieces of {}, so the line {TIME} changes nothing", asked.axis);
        return Ok((ir, vec![here(Problem { warning: true, ..Problem::error(Pos::NONE, message) })]));
    };
    if let Some(why) = made.system.program.every().iter().find_map(|p| cx.elsewhere(p.instr.op.mnemonic())) {
        return Err(wrong(why).into_iter().map(|m| m.help(HELP)).collect());
    }
    if let Some(m) = too_much(&made.system).map_err(|e| wrong(e.to_string()))? {
        return Err(vec![m]);
    }
    let said = ahead::said(cx.loops, asked, &made, |n| written(cx, &ir, asked, n))?;
    Ok((made.system, said.map(|p| here(Problem { warning: true, ..p })).into_iter().collect()))
}

/// A plan with pieces.
struct Made {
    system: System,
    /// The name of the loops over them.
    round: Name,
}

/// The plan with the pieces, of which `ahead` can begin before one is over. `None` if no line can be computed in pieces.
fn written(cx: &Context, ir: &System, asked: &InTurn, ahead: usize) -> Result<Option<Made>, Vec<Mistake>> {
    let mistake = |p: Problem| vec![Mistake::from(Problem { pos: asked.axis.pos, ..p })];
    let wrong = |e: String| mistake(Problem::error(Pos::NONE, e));
    let levels = ir.levels().map_err(|e| wrong(e.to_string()))?;
    let mut names = Names::of(ir);
    let mut time = Time::new(ir, &levels, asked.axis.as_str(), asked.pieces, cx.loops, &mut names).map_err(mistake)?;
    time.ahead = ahead;
    let returns: Vec<_> = ir.returns.iter().collect();
    let mut made = 0;
    let write = if cx.loops { rounds::write } else { copies::write };
    let instrs = write(&time, &mut names, &ir.program.instrs, &returns, &Given::default(), None, &mut made).map_err(|e| wrong(e.to_string()))?;
    if made == 0 {
        return Ok(None);
    }
    let mut system = System::new(ir.topology.clone(), moonlet::Program { splits: ir.program.splits.clone(), instrs }, ir.returns.clone());
    system.ops = ir.ops.clone();
    Ok(Some(Made { system, round: time.round.clone() }))
}
