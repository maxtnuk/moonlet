//! Looking at a run from outside.

use crate::{Reason, Tensor};

/// Is told about every line that a device executes, to keep values or to measure times. `()` does nothing and costs nothing.
///
/// A line is its place in [`DeviceProgram::steps`](moonlet_split::DeviceProgram::steps).
pub trait Watch {
    /// The device is about to execute this line.
    fn before(&mut self, line: usize);

    /// The device has executed this line. `made` are the values that it has now, in the order of the results of the
    /// line; the sending side of a message makes none.
    /// An error stops the run.
    fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason>;
}

impl Watch for () {
    fn before(&mut self, _: usize) {}

    fn after(&mut self, _: usize, _: &[Tensor]) -> Result<(), Reason> {
        Ok(())
    }
}
