//! The IR as data. [`types`] has the names, types and instructions, [`decimal`] and [`order`] two values of attributes, and [`rule`] the
//! numbers of the rules that the IR has to keep. Nothing here reads, writes or checks. `types` uses the others, which use nothing here.

pub mod decimal;
pub mod order;
pub mod rule;
pub mod types;
