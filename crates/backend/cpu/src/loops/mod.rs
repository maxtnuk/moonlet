//! The loops of every instruction on one device, or why it is not possible. `moonlet-codegen` writes its source from them, so that both add in
//! the same order.

pub(crate) mod cells;
pub(crate) mod lines;
pub(crate) mod lookup;
mod plan;
pub(crate) mod regroup;
pub(crate) mod select;

pub use cells::{contracted, one, renamed, three, two};
pub use lines::{applied, best, extreme, halves, over, summed, Applied, Best, Lines};
pub use lookup::{rows, written, Lookup, Update};
pub use plan::{Loop, Plan};
pub use regroup::regrouped;
pub use select::{cut, joined, selected, Selected};
