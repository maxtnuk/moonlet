//! What a call says about the operands and results of a kernel: attributes, places and sizes.

use crate::kernel::Of;
use crate::CudaError;
use moonlet::Name;
use moonlet_runtime::{Compute, Reason};

/// The value of an attribute that is a number, whole or not.
pub(super) fn number(c: &Compute, key: &str) -> Result<f64, Reason> {
    Ok(c.op.decimal(key).or_else(|_| c.op.number(key).map(|n| n as f64))?)
}

/// The same for a kernel that computes with whole numbers. It never rounds one.
pub(super) fn whole<T: TryFrom<i64>>(c: &Compute, key: &str) -> Result<T, Reason> {
    let value = number(c, key)?;
    // an `f64` has every whole number up to here
    let exact = value.fract() == 0.0 && value.abs() < (1u64 << 53) as f64;
    let found = exact.then(|| T::try_from(value as i64).ok()).flatten();
    Ok(found.ok_or_else(|| CudaError::Whole { instruction: c.op.to_string(), key: key.to_string(), value, ty: c.out.elem.dtype.name().to_string() })?)
}

/// The types of the results.
pub(super) fn made<'a>(c: &Compute<'a>) -> impl Iterator<Item = &'a moonlet::Type> {
    std::iter::once(c.out).chain(c.more.iter().copied())
}

impl Of {
    fn ty<'a>(self, c: &Compute<'a>) -> &'a moonlet::Type {
        match self {
            Of::X(k) => &c.inputs[k].ty,
            Of::Y(0) => c.out,
            Of::Y(k) => c.more[k - 1],
        }
    }

    /// The type of an operand or of a result, and the place of an axis in it.
    pub(super) fn along<'a>(self, c: &Compute<'a>, axis: &Name) -> Result<(&'a moonlet::Type, usize), CudaError> {
        let what = match self {
            Of::X(k) => format!("operand {k}"),
            Of::Y(0) => "result".to_string(),
            Of::Y(k) => format!("result {k}"),
        };
        let ty = self.ty(c);
        let none = || CudaError::NoAxis { instruction: c.op.to_string(), what, axis: axis.clone() };
        ty.axes.iter().position(|a| a.name == *axis).map(|at| (ty, at)).ok_or_else(none)
    }

    /// The number, in the whole value, of the first cell that an instruction reads or writes here, along every axis.
    pub(super) fn starts(self, c: &Compute) -> Result<Vec<usize>, Reason> {
        let held = c.block(self.ty(c))?;
        Ok(match self {
            Of::X(k) => held.iter().zip(c.reads(&c.op.operands()[k])?).map(|(held, read)| held.start + read.start).collect(),
            Of::Y(_) => held.iter().map(|r| r.start).collect(),
        })
    }

    /// The same along the axis in an attribute.
    pub(super) fn first_cell(self, c: &Compute, key: &str) -> Result<usize, Reason> {
        let (_, at) = self.along(c, c.op.axis(key)?)?;
        Ok(self.starts(c)?[at])
    }

    /// How many cells the whole axis in an attribute has, on all devices and without padding.
    pub(super) fn axis_size(self, c: &Compute, key: &str) -> Result<usize, Reason> {
        let axis = c.op.axis(key)?;
        let (ty, at) = self.along(c, axis)?;
        Ok(ty.axes[at].size.actual().ok_or_else(|| CudaError::NoSize(axis.clone()))?)
    }
}
