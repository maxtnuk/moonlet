//! What has to be right about the values before another one leaves the device.

use super::call::{along, count, starts};
use crate::kernel::{Of, Rows};
use crate::CudaError;
use moonlet_runtime::{row, Compute, Reason, RowError, RowsOnce, Tensor};

/// What the numbers in an operand have to be: rows of the value that [`Rows`] names. Those of the result are written, so they have to be
/// different.
pub(super) struct Numbers {
    value: String,
    /// The number, in the whole value, of the first cell that is here, along every axis.
    starts: Vec<usize>,
    /// How many rows there are.
    count: usize,
    /// The axes that the table has too, if the rows are written: along them, other numbers are for other rows.
    once: Option<Vec<usize>>,
}

impl Numbers {
    pub(super) fn new(c: &Compute, rows: &Rows) -> Result<Numbers, Reason> {
        let (table, _) = along(c, rows.of, c.op.axis(&rows.axis)?)?;
        let value = c.inputs[rows.operand];
        let both = |a: &moonlet::Axis| table.axes.iter().any(|b| b.name == a.name);
        let once = matches!(rows.of, Of::Y(_)).then(|| value.ty.axes.iter().enumerate().filter(|(_, a)| both(a)).map(|(i, _)| i).collect());
        Ok(Numbers { value: value.name.to_string(), starts: starts(c, Of::X(rows.operand))?, count: count(c, rows.of, &rows.axis)?, once })
    }

    fn check(&self, ids: &Tensor) -> Result<(), RowError> {
        let mut written = RowsOnce::default();
        for (mut at, id) in ids.data().iter().enumerate() {
            let mut cell = self.starts.clone();
            for (i, size) in ids.shape().iter().enumerate().rev() {
                cell[i] += at % size;
                at /= size;
            }
            let name = || format!("the cell {cell:?} of {}", self.value);
            match &self.once {
                Some(beside) => written.row(*id, self.count, &beside.iter().map(|i| cell[*i]).collect::<Vec<_>>(), name)?,
                None => row(*id, self.count, name)?,
            };
        }
        Ok(())
    }
}

/// What has to be right about a value before another one leaves the device.
pub(super) enum Check {
    /// They are rows.
    Rows(Numbers),
    /// It is 0. If not, the type of a result does not have it.
    Zero(CudaError),
}

impl Check {
    pub(super) fn check(self, found: &Tensor) -> Result<(), Reason> {
        match self {
            Check::Rows(numbers) => Ok(numbers.check(found)?),
            Check::Zero(error) => if found.data().iter().all(|x| *x == 0.0) { Ok(()) } else { Err(error.into()) },
        }
    }
}
