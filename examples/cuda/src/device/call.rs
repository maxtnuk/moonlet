//! What a call says about the operands and results of a kernel: attributes, places and sizes.

use crate::kernel::{Kernel, Of, Shape};
use crate::CudaError;
use moonlet::Name;
use moonlet_runtime::{Buffer, Compute, Reason, View};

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

/// The type of an operand or of a result, and the place of an axis in it.
pub(super) fn along<'a>(c: &Compute<'a>, of: Of, axis: &Name) -> Result<(&'a moonlet::Type, usize), CudaError> {
    let (what, ty) = match of {
        Of::X(k) => (format!("operand {k}"), &c.inputs[k].ty),
        Of::Y(0) => ("result".to_string(), c.out),
        Of::Y(k) => (format!("result {k}"), c.more[k - 1]),
    };
    let none = || CudaError::NoAxis { instruction: c.op.to_string(), what, axis: axis.clone() };
    ty.axes.iter().position(|a| a.name == *axis).map(|at| (ty, at)).ok_or_else(none)
}

/// The number, in the whole value, of the first cell that an instruction reads or writes here, along every axis.
pub(super) fn starts(c: &Compute, of: Of) -> Result<Vec<usize>, Reason> {
    Ok(match of {
        Of::X(k) => c.block(&c.inputs[k].ty)?.iter().zip(c.reads(&c.op.operands()[k])?).map(|(held, read)| held.start + read.start).collect(),
        Of::Y(k) => c.block(if k == 0 { c.out } else { c.more[k - 1] })?.iter().map(|r| r.start).collect(),
    })
}

/// The same along the axis in an attribute.
pub(super) fn first(c: &Compute, of: Of, key: &str) -> Result<usize, Reason> {
    let (_, at) = along(c, of, c.op.axis(key)?)?;
    Ok(starts(c, of)?[at])
}

/// How many cells the whole axis in an attribute has, on all devices and without padding.
pub(super) fn count(c: &Compute, of: Of, key: &str) -> Result<usize, Reason> {
    let axis = c.op.axis(key)?;
    let (ty, at) = along(c, of, axis)?;
    Ok(ty.axes[at].size.actual().ok_or_else(|| CudaError::NoSize(axis.clone()))?)
}

/// Views of the sizes that an instruction gets, as if every value was in a place of its own. The steps are not those of the run.
pub(super) fn views(c: &Compute) -> Result<(Vec<View>, Vec<View>), Reason> {
    let [inputs, results] = c.shapes()?;
    let own = |ty: &moonlet::Type, sizes: &[usize]| View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(sizes.iter().copied()));
    Ok((c.inputs.iter().zip(&inputs).map(|(v, sizes)| own(&v.ty, sizes)).collect(), made(c).zip(&results).map(|(ty, sizes)| own(ty, sizes)).collect()))
}

/// Whether a kernel takes an instruction of these sizes when all cells are copied to where it needs them, and whether with zeros.
pub(super) fn takes(kernel: &Kernel, shape: &Shape, x: &[View], y: &[View]) -> Option<bool> {
    let copies: Vec<View> = kernel.all().map(|of| shape.near(x, y, of.index(x.len()), kernel.inner(of), kernel.multiple(of)).0).collect();
    let loops = || shape.loops(&copies[..x.len()], &copies[x.len()..]).ok();
    if kernel.sizes_fit(&loops()?) {
        return Some(false);
    }
    kernel.with_zeros(loops()?).filter(|l| kernel.sizes_fit(l)).map(|_| true)
}
