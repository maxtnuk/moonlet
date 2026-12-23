//! Device programs with axes whose size is known when they start.

use crate::{DeviceProgram, Step};
use moonlet::{Instr, Placed, Sizes, SizesError};

impl DeviceProgram {
    /// Its lines without where they run, also those inside of others, for [`Sizes::find`].
    pub fn instrs(&self) -> impl Iterator<Item = &Instr> {
        self.steps.iter().flat_map(|s| s.placed.every()).map(|p| &p.instr)
    }

    /// The program that runs if the axes with an upper bound have these sizes. It is not one that can be written to a file: an axis
    /// can be padded to the size that it has.
    pub fn with_sizes(&self, sizes: &Sizes) -> Result<DeviceProgram, SizesError> {
        let step = |s: &Step| Ok(Step { placed: Placed { binary: s.placed.binary.clone(), instr: sizes.instr(&s.placed.instr)? }, ..s.clone() });
        Ok(DeviceProgram { steps: self.steps.iter().map(step).collect::<Result<_, _>>()?, ..self.clone() })
    }
}
