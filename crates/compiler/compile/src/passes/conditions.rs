//! The pass `conditions`, logical IR → logical IR: from conditions of renames to instructions that fill cells.
//!
//! # Example
//!
//! In the program `causal` (see [`crate::passes`]) a token sees only itself and those before it. Before:
//!
//! ```text
//! # causal after flatten
//!   s_t = rename k {tok → t:tok ≤ tok}
//!   s = q ·[hd] s_t
//!   causal = softmax over t (s)
//! ```
//!
//! After:
//!
//! ```text
//! # causal after conditions
//!   s_t = rename k {tok → t}
//!   s = q ·[hd] s_t
//!   tok_position = position(tok)
//!   t_position = position(t)
//!   s_causal = causal_inf(s, tok_position, t_position)
//!   causal = softmax over t (s_causal)
//! ```
//!
//! # What is decided here
//!
//! - Nothing: [`Flat::without_conditions`] does it, so that `moonlet same` compares with the same program.
//!
//! # What is not decided here
//!
//! - How the positions are divided: `divide`, which takes them like inputs.

use crate::mistake::{Mistake, Within};
use crate::pass::{Context, Outcome};
use moonlet_logical::{Flat, Problem, MAX_PROBLEMS};

pub(crate) fn run(_: &Context, ir: Flat) -> Outcome<Flat> {
    let of_model = |p: Problem| Mistake { within: if p.pos.byte().is_some() { Within::Model } else { Within::Placement }, ..p.into() };
    let made = ir.without_conditions().map_err(|all| all.into_iter().take(MAX_PROBLEMS).map(of_model).collect::<Vec<_>>())?;
    Ok((made, vec![]))
}
