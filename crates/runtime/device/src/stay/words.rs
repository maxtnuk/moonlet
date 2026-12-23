//! What the two sides tell each other.
//!
//! The device begins, and shows the key. Then:
//!
//! ```text
//! caller                                      device
//! start    carry <input> <result>  stay <input>  …one line each
//!                                             listens <address>          device 0
//! join     <address>                                                     to all others
//!                                             ready
//! run      <input> <size> <size> …            one line for each input with an upper bound
//! a value for every block that Needed::of names, in that order
//!                                             a value for everything that it returns, then: done
//! read     <input>
//!                                             a value, or none
//! ```
//!
//! Before `ready`, a device refuses what it cannot do at any size. If it cannot go on, it says why in the place of any answer.
//! When the caller closes the connection, the device ends.

use moonlet_runtime::Carry;
use moonlet_tcp::{Message, TcpError};
use std::collections::BTreeMap;

pub const START: &str = "start";
pub const LISTENS: &str = "listens";
pub const JOIN: &str = "join";
pub const READY: &str = "ready";
pub const RUN: &str = "run";
pub const DONE: &str = "done";
pub const READ: &str = "read";
pub const NONE: &str = "none";

pub fn say(what: &str, text: String) -> Message {
    Message::Say { what: what.to_string(), text }
}

/// The text of [`START`].
pub fn kept(carry: &[Carry], stay: &[String]) -> String {
    let carry = carry.iter().map(|c| format!("carry {} {}\n", c.input, c.result));
    carry.chain(stay.iter().map(|s| format!("stay {s}\n"))).collect()
}

pub fn read_kept(text: &str) -> Result<(Vec<Carry>, Vec<String>), TcpError> {
    let (mut carry, mut stay) = (vec![], vec![]);
    for line in text.lines() {
        match line.split(' ').collect::<Vec<_>>()[..] {
            ["carry", input, result] => carry.push(Carry { input: input.to_string(), result: result.to_string() }),
            ["stay", input] => stay.push(input.to_string()),
            _ => return Err(TcpError::FromCaller { what: "a line that says what is kept" }),
        }
    }
    Ok((carry, stay))
}

/// The text of [`RUN`].
pub fn shapes<'a>(all: impl IntoIterator<Item = (&'a String, &'a [usize])>) -> String {
    all.into_iter().map(|(name, shape)| format!("{name}{}\n", shape.iter().map(|n| format!(" {n}")).collect::<String>())).collect()
}

pub fn read_shapes(text: &str) -> Result<BTreeMap<String, Vec<usize>>, TcpError> {
    let line = |l: &str| {
        let mut words = l.split(' ');
        Some((words.next()?.to_string(), words.map(|n| n.parse().ok()).collect::<Option<_>>()?))
    };
    text.lines().map(line).collect::<Option<_>>().ok_or(TcpError::FromCaller { what: "a line with a shape" })
}
