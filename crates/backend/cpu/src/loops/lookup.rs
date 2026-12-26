//! `lookup` and `update`: numbers in a value name the rows of a table that are read or written.

use super::plan::size;
use super::{Loop, Plan};
use crate::PlanError;
use moonlet::ValueName;
use moonlet_runtime::{row, Compute, RowError, RowsOnce};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    /// `ids`, the table and the value with the rows that are read or to be written, without the loop over the rows of the table. The loops over the
    /// axes of `ids` come first.
    pub cells: Plan<3>,
    /// The piece of `ids` that is read.
    pub ids: Plan<1>,
    /// The rows of the table that this device has.
    pub row: Loop<3>,
    /// How many rows the whole table has, without padding.
    pub rows: usize,
    /// The name of the value with the ids.
    pub name: ValueName,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Update {
    /// The table as it was and the result: all cells are copied first.
    pub kept: Plan<2>,
    /// The rows that are written. The table of this one is the result.
    pub written: Lookup,
    /// The axes of `ids`, by number, that the table has too.
    pub beside: Vec<usize>,
}

impl Lookup {
    pub fn of(c: &Compute) -> Result<Lookup, PlanError> {
        Lookup::by_number(c, Plan::read(c, 0)?, Plan::held(c, c.out)?)
    }

    /// `others` has the axes of the numbers instead of the one that they are along.
    fn by_number(c: &Compute, table: Plan<1>, others: Plan<1>) -> Result<Lookup, PlanError> {
        let (axis, ids) = (c.op.axis("axis")?, Plan::read(c, 1)?);
        if table.along(axis).is_none() {
            return Err(PlanError::NoTableAxis { axis: axis.clone() });
        }
        if ids.along(axis).is_some() {
            return Err(PlanError::TableAxisInIds { axis: axis.clone() });
        }
        let rows = size(c, 0, axis)?;
        let mut cells = Plan::new([ids.clone(), table, others], std::slice::from_ref(axis))?;
        let row = cells.take(axis)?;
        Ok(Lookup { cells, ids, row, rows, name: c.op.operands()[1].value.clone() })
    }

    /// `None` if this device does not have the row.
    fn here(&self, id: f64) -> Option<usize> {
        (id as usize).checked_sub(self.row.cells.start).filter(|r| *r < self.row.count)
    }

    /// `check` gets the places of all numbers. Returns the first error.
    fn checked(&self, mut check: impl FnMut(usize) -> Result<usize, RowError>) -> Result<(), RowError> {
        let mut all = Ok(());
        self.ids.each(|[i]| if all.is_ok() {
            all = check(i).map(drop);
        });
        all
    }

    /// Rows that other devices have stay 0, so the results of all devices add up to the whole one.
    pub(crate) fn lookup(&self, x: &[&[f64]], y: &mut [f64]) -> Result<(), RowError> {
        self.checked(|i| row(x[1][i], self.rows, || format!("the cell {:?} of {}", self.ids.place(i), self.name)))?;
        self.cells.each(|[i, t, k]| y[k] = self.here(x[1][i]).map_or(0.0, |r| x[0][t + r * self.row.step[1]]));
        Ok(())
    }
}

impl Update {
    pub fn of(c: &Compute) -> Result<Update, PlanError> {
        let (table, made, ids) = (Plan::read(c, 0)?, Plan::held(c, c.out)?, Plan::read(c, 1)?);
        let beside = ids.0.iter().enumerate().filter(|(_, a)| table.along(&a.name).is_some()).map(|(k, _)| k).collect();
        Ok(Update { kept: Plan::new([table, made.clone()], &[])?, written: Lookup::by_number(c, made, Plan::read(c, 2)?)?, beside })
    }

    /// All numbers are checked, also those of rows that only other devices have, so all devices find the same mistake.
    pub(crate) fn update(&self, x: &[&[f64]], y: &mut [f64]) -> Result<(), RowError> {
        self.kept.map(x, y, |v| v);
        self.put(x[1], x[2], y)
    }

    /// `y` has all other rows already.
    pub(crate) fn put(&self, ids: &[f64], value: &[f64], y: &mut [f64]) -> Result<(), RowError> {
        let (w, mut once) = (&self.written, RowsOnce::default());
        w.checked(|i| {
            let cell = w.ids.place(i);
            let beside: Vec<usize> = self.beside.iter().map(|k| cell[*k]).collect();
            once.row(ids[i], w.rows, &beside, || format!("the cell {cell:?} of {}", w.name))
        })?;
        w.cells.each(|[i, t, k]| if let Some(r) = w.here(ids[i]) {
            y[t + r * w.row.step[1]] = value[k];
        });
        Ok(())
    }
}
