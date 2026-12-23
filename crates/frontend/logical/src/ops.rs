//! The operations that a logical file can call.
//!
//! **Temporary.** This table is the only place in this crate that knows operations by name. When the IR has a registry
//! of its instructions, delete `TABLE` and let [`find`] ask the registry; [`Op`] says what the rest of the crate
//! needs to know. The basic computations (`*`, `*[…]`, `+`, `rename`, lookup and update) are grammar, not operations.

use crate::decimal::Decimal;

/// What a call looks like, and the shape of its results.
///
/// Every operation takes one value. Its results have the axes of that value, except that
/// [`new_axis`](Op::new_axis) replaces [`axis`](Op::axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Op {
    pub name: &'static str,
    /// The argument that names the axis to work along: `over` in `softmax(x, over=t)`.
    pub axis: Option<&'static str>,
    /// The argument that names the axis left instead of it, and its size: `k` in `top_k(x, over=expert, k=best:2)`.
    pub new_axis: Option<&'static str>,
    /// The argument that is a number, and its value if a call does not say it: `eps` in `rmsnorm(x, over=hidden, eps=1e-6)`.
    pub decimal: Option<(&'static str, Decimal)>,
    pub results: usize,
    /// Whether the last result says where the others were. It is of whole numbers, `i32`, and the others have the element type of the value.
    pub positions: bool,
}

const TABLE: &[Op] = &[
    Op { name: "rmsnorm", axis: Some("over"), new_axis: None, decimal: Some(("eps", Decimal::known(1e-5))), results: 1, positions: false },
    Op { name: "rotate_half", axis: Some("axis"), new_axis: None, decimal: None, results: 1, positions: false },
    Op { name: "silu", axis: None, new_axis: None, decimal: None, results: 1, positions: false },
    Op { name: "softmax", axis: Some("over"), new_axis: None, decimal: None, results: 1, positions: false },
    Op { name: "sort", axis: Some("over"), new_axis: None, decimal: None, results: 1, positions: false },
    // the values, and where they were
    Op { name: "top_k", axis: Some("over"), new_axis: Some("k"), decimal: None, results: 2, positions: true },
];

pub fn find(name: &str) -> Option<&'static Op> {
    TABLE.iter().find(|o| o.name == name)
}

pub fn all() -> &'static [Op] {
    TABLE
}

impl Op {
    /// How to call it: `softmax(x, over=<axis>)`. What is in brackets can be left out, and is this then.
    pub fn usage(&self) -> String {
        let mut s = format!("{}(x", self.name);
        self.axis.iter().for_each(|a| s += &format!(", {a}=<axis>"));
        self.new_axis.iter().for_each(|a| s += &format!(", {a}=<new axis>:<size>"));
        self.decimal.iter().for_each(|(a, n)| s += &format!("[, {a}={n}]"));
        s + ")"
    }
}
