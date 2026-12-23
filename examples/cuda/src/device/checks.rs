//! What has to be right about the values before another one leaves the device.

use crate::kernel::{Of, Rows};
use crate::CudaError;
use moonlet_runtime::{row, Compute, Reason, RowsOnce, Tensor};

/// What has to be right about a value before another one leaves the device.
pub(super) enum Check {
    /// The numbers in an operand are rows of the value that [`Rows`] names. Those of the result are written, so they have to be different.
    Rows {
        value: String,
        /// The number, in the whole value, of the first cell that is here, along every axis.
        starts: Vec<usize>,
        /// How many rows there are.
        count: usize,
        /// The axes that the table has too, if the rows are written: along them, other numbers are for other rows.
        once: Option<Vec<usize>>,
    },
    /// It is 0. If not, the type of a result does not have it.
    Zero(CudaError),
}

impl Check {
    pub(super) fn rows(c: &Compute, rows: &Rows) -> Result<Check, Reason> {
        let (table, _) = rows.of.along(c, c.op.axis(&rows.axis)?)?;
        let value = c.inputs[rows.operand];
        let both = |a: &moonlet::Axis| table.axes.iter().any(|b| b.name == a.name);
        let once = matches!(rows.of, Of::Y(_)).then(|| value.ty.axes.iter().enumerate().filter(|(_, a)| both(a)).map(|(i, _)| i).collect());
        Ok(Check::Rows { value: value.name.to_string(), starts: Of::X(rows.operand).starts(c)?, count: rows.of.axis_size(c, &rows.axis)?, once })
    }

    pub(super) fn check(self, found: &Tensor) -> Result<(), Reason> {
        let (value, starts, count, once) = match self {
            Check::Rows { value, starts, count, once } => (value, starts, count, once),
            Check::Zero(error) => return if found.data().iter().all(|x| *x == 0.0) { Ok(()) } else { Err(error.into()) },
        };
        let mut written = RowsOnce::default();
        for (mut at, id) in found.data().iter().enumerate() {
            let mut cell = starts.clone();
            for (i, size) in found.shape().iter().enumerate().rev() {
                cell[i] += at % size;
                at /= size;
            }
            let name = || format!("the cell {cell:?} of {value}");
            match &once {
                Some(beside) => written.row(*id, count, &beside.iter().map(|i| cell[*i]).collect::<Vec<_>>(), name)?,
                None => row(*id, count, name)?,
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// `w[4]` has the cells from 3 on, and there are 10 rows.
    #[test_case(&[0.0, 9.0], None => "ok"; "the first and the last row")]
    #[test_case(&[0.0, 10.0], None => matches e if e.contains("the cell [4] of w"); "behind the last one")]
    #[test_case(&[2.0, 2.0], None => "ok"; "a row that is read twice")]
    #[test_case(&[2.0, 2.0], Some(vec![]) => matches e if e.contains("[4] of w"); "a row that is written twice")]
    #[test_case(&[2.0, 2.0], Some(vec![0]) => "ok"; "the same row of two tables")]
    fn rows(ids: &[f64], once: Option<Vec<usize>>) -> String {
        let check = Check::Rows { value: "w".to_string(), starts: vec![3], count: 10, once };
        check.check(&Tensor::new(vec![ids.len()], ids.to_vec())).map_or_else(|e| e.to_string(), |()| "ok".to_string())
    }
}
