//! Instructions that only move cells, as views of the same or of another place.

use crate::store::{Along, View};
use crate::place::whole_shape;
use crate::{Compute, Error, PlaceError};
use moonlet::ops::{self, Attr};
use moonlet::{Name, Size, Type};
use std::ops::Range;

/// The cells that are read, and those of the result that get them. Both have the same axes. The other cells of the result are padding.
pub(crate) struct Move {
    pub from: View,
    pub to: View,
}

/// What an instruction moves, or `None` if a device has to compute it. `held` is all that this device has of every operand, and `y` all of
/// the result. Only a `join` has several moves: one for each operand.
pub(crate) fn moves(c: &Compute, held: &[View], y: &View) -> Result<Option<Vec<Move>>, Error> {
    let Some(x) = held.first() else { return Ok(None) };
    if !ops::find(c.op.mnemonic()).is_some_and(|def| &def == c.op.def()) {
        return Ok(None); // a file can define another instruction with the name of a standard one
    }
    if c.op.mnemonic() == "join" {
        let Attr::Join { from, to } = c.op.attr("")? else { return Ok(None) };
        return one_after_the_other(c, held, y, from, to).map(Some);
    }
    Ok(of_one(c, x, y)?.map(|m| vec![m]))
}

/// `join`: the cells of operand `k` along `from[k]` come behind those of the operands before it, along `to`.
fn one_after_the_other(c: &Compute, held: &[View], y: &View, from: &[Name], to: &Name) -> Result<Vec<Move>, Error> {
    let along = |v: &View, axis: &Name| v.axes.iter().position(|a| a.name == *axis).ok_or_else(|| Error::NoAxis { axis: axis.clone() });
    let whole = result(c, y)?;
    let at = along(&whole, to)?;
    let cells = whole.axes[at].size;
    let mut next = 0;
    let mut all = vec![];
    for (k, (held, axis)) in held.iter().zip(from).enumerate() {
        let mut x = operand(c, k, held)?;
        let own = along(&x, axis)?;
        x.axes[own].name = to.clone();
        let mut part: Vec<_> = whole.axes.iter().map(|a| 0..a.size).collect();
        part[at] = next..next + x.axes[own].size;
        next = part[at].end;
        if next <= cells {
            all.push(same(x, whole.part(&part))?);
        }
    }
    // or some cells of the result would have no value, or some of the operands no place
    if next == cells && all.len() == c.inputs.len() { Ok(all) } else { Err(Error::Together { axis: to.clone(), cells, together: next }) }
}

/// The same cells in the order of the result; an error if they are not the same, in both directions.
fn same(from: View, to: View) -> Result<Move, Error> {
    to.over(&from.axes)?;
    Ok(Move { from: from.over(&to.axes)?, to })
}

/// The same for an instruction that moves cells of its first operand, `x`.
fn of_one(c: &Compute, x: &View, y: &View) -> Result<Option<Move>, Error> {
    let (from, to) = match c.op.mnemonic() {
        "pad" => {
            let from = x.part(&pad_cells(c, &x.shape())?);
            let cells: Vec<_> = from.axes.iter().map(|a| 0..a.size).collect();
            return Ok(Some(Move { from, to: y.part(&cells) }));
        }
        "trim" => return Ok(Some(Move { from: x.part(&trim_cells(c, c.op.axis("axis")?, &x.shape())), to: y.clone() })),
        "copy" => (operand(c, 0, x)?, result(c, y)?),
        "rename" => {
            let Attr::Renaming { from, to, range } = c.op.attr("")? else { return Ok(None) };
            if range.is_some() {
                return Err(Error::Range);
            }
            let mut x = operand(c, 0, x)?;
            x.axes.iter_mut().filter(|a| a.name == *from).for_each(|a| a.name = to.clone());
            (x, result(c, y)?)
        }
        "select" => {
            let (axis, index) = (c.op.axis("axis")?, c.op.number("index")? as usize);
            let mut x = operand(c, 0, x)?;
            let at = x.axes.iter().position(|a| a.name == *axis).ok_or_else(|| Error::NoAxis { axis: axis.clone() })?;
            let a = x.axes.remove(at);
            if index >= a.size {
                return Err(Error::NoEntry { axis: a.name, entries: a.size, index });
            }
            x.start += index * a.step;
            (x, result(c, y)?)
        }
        "cut" => {
            let Attr::Cut { from, to, size } = c.op.attr("")? else { return Ok(None) };
            let first = c.op.number("from")? as usize;
            let mut x = operand(c, 0, x)?;
            let a = x.axes.iter_mut().find(|a| a.name == *from).ok_or_else(|| Error::NoAxis { axis: from.clone() })?;
            if first.checked_add(*size).is_none_or(|end| end > a.size) {
                return Err(Error::NoEntry { axis: from.clone(), entries: a.size, index: first.saturating_add(*size).saturating_sub(1) });
            }
            (a.name, a.size) = (to.clone(), *size);
            x.start += first * a.step;
            (x, result(c, y)?)
        }
        "unflatten" => {
            let Attr::Unflatten { from, to } = c.op.attr("")? else { return Ok(None) };
            let (held, ty) = cut(c, 0, x)?;
            let several: Vec<&Name> = to.iter().map(|(n, _)| n).collect();
            let x = apart(&held, from, first(c, &ty, &[from])?, &several, first(c, c.out, &several)?, y)?;
            // the padding of one axis is that of the first of several, so the result says which cells are actual
            let y = result(c, y)?;
            let actual: Vec<_> = x.axes.iter().map(|a| 0..y.axes.iter().find(|b| b.name == a.name).map_or(a.size, |b| b.size)).collect();
            (x.part(&actual), y)
        }
        "flatten" => {
            let Attr::Flatten { from, to } = c.op.attr("")? else { return Ok(None) };
            let (held, ty) = cut(c, 0, x)?;
            let several: Vec<&Name> = from.iter().collect();
            let result = result(c, y)?;
            let y = apart(y, to, first(c, c.out, &[to])?, &several, first(c, &ty, &several)?, &held)?;
            let x = operand(c, 0, x)?;
            if let Some(x) = joined(&x, &several, to) && let Ok(from) = x.over(&result.axes) && result.over(&x.axes).is_ok() {
                return Ok(Some(Move { from, to: result }));
            }
            let actual: Vec<_> = y.axes.iter().map(|a| 0..x.axes.iter().find(|b| b.name == a.name).map_or(a.size, |b| b.size)).collect();
            (x, y.part(&actual))
        }
        _ => return Ok(None),
    };
    same(from, to).map(Some)
}

/// What operand `k` reads of `held`, with the type of that: a device can cut its share out of an axis.
fn cut(c: &Compute, k: usize, held: &View) -> Result<(View, Type), Error> {
    let x = &c.op.operands()[k];
    let mut ty = c.inputs[k].ty.clone();
    let view = held.part(&c.reads(x)?);
    ty.axes.iter_mut().zip(&x.axes).for_each(|(a, read)| a.split = read.split.clone());
    Ok((view, ty))
}

/// The cells of `held` that operand `k` reads and that are not padding.
pub(crate) fn operand(c: &Compute, k: usize, held: &View) -> Result<View, Error> {
    let (view, ty) = cut(c, k, held)?;
    Ok(view.part(&c.actual(&ty)?))
}

fn result(c: &Compute, y: &View) -> Result<View, Error> {
    Ok(y.part(&c.actual(c.out)?))
}

/// The number that the first cell of this device has along several axes together, the first of which counts most.
fn first(c: &Compute, ty: &Type, axes: &[&Name]) -> Result<usize, Error> {
    let (sizes, block) = (whole_shape(ty)?, c.block(ty)?);
    axes.iter().try_fold(0, |n, name| {
        let at = ty.axes.iter().position(|a| a.name == **name).ok_or_else(|| Error::NoAxis { axis: (*name).clone() })?;
        Ok(n * sizes[at] + block[at].start)
    })
}

/// `view` with the axes `several` in the place of `one`, with the sizes that they have in `other`. An error if the cells do not begin at
/// the same number, or if their number differs.
fn apart(view: &View, one: &Name, starts: usize, several: &[&Name], start: usize, other: &View) -> Result<View, Error> {
    let at = view.axes.iter().position(|a| a.name == *one).ok_or_else(|| Error::NoAxis { axis: one.clone() })?;
    let size = |name: &Name| other.axes.iter().find(|a| a.name == *name).map(|a| a.size).ok_or_else(|| Error::NoAxis { axis: name.clone() });
    let sizes = several.iter().map(|n| size(n)).collect::<Result<Vec<_>, _>>()?;
    let Along { size, step, .. } = view.axes[at];
    if starts != start || sizes.iter().product::<usize>() != size {
        return Err(Error::Regrouped { axis: one.clone() });
    }
    let parts = several.iter().enumerate().map(|(k, n)| Along { name: (*n).clone(), size: sizes[k], step: step * sizes[k + 1..].iter().product::<usize>() });
    let mut view = view.clone();
    view.axes.splice(at..=at, parts);
    Ok(view)
}

/// `view` with the axis `one` in the place of `several`, if steps of one size go through all of them.
fn joined(view: &View, several: &[&Name], one: &Name) -> Option<View> {
    let (mut size, mut step) = (1, None);
    for name in several.iter().rev() {
        let a = view.axes.iter().find(|a| a.name == **name)?;
        if a.size > 1 && *step.get_or_insert(a.step) * size != a.step {
            return None;
        }
        size *= a.size;
    }
    let mut view = view.clone();
    view.axes.retain(|a| !several.contains(&&a.name));
    view.axes.push(Along { name: one.clone(), size, step: step.unwrap_or(1) });
    Some(view)
}

/// The cells of a local piece with the shape `local` that `pad` copies to the start of its result; the rest is filled.
///
/// `pad` can also cut its result into pieces, so an axis that is whole in the input is cut to this device's block of the
/// output; a device can get nothing but padding.
pub fn pad_cells(c: &Compute, local: &[usize]) -> Result<Vec<Range<usize>>, PlaceError> {
    let axes = c.inputs[0].ty.axes.iter().zip(local).zip(c.block(c.out)?);
    Ok(axes
        .map(|((held, size), block)| {
            // an axis that is split already keeps its piece
            let block = if held.split.is_empty() { block } else { 0..*size };
            block.start.min(*size)..block.end.min(*size)
        })
        .collect())
}

/// The cells of a local piece with the shape `local` that `trim` keeps: the actual ones of the padded axis.
pub fn trim_cells(c: &Compute, axis: &Name, local: &[usize]) -> Vec<Range<usize>> {
    let keep = c.inputs[0].ty.axes.iter().zip(local).map(|(a, n)| match a.size {
        Size::Padded { actual, .. } if a.name == *axis => 0..actual,
        _ => 0..*n,
    });
    keep.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Buffer;
    use test_case::test_case;

    /// The axis `b`, which begins at cell 6 of the whole axis, as `c` and `d` with these sizes, which begin at `start`.
    #[test_case(6, [2, 3] => Some(vec![(4, 30), (2, 15), (3, 5), (5, 1)]); "the same cells")]
    #[test_case(0, [2, 3] => None; "cells that begin elsewhere")]
    #[test_case(6, [2, 2] => None; "fewer cells")]
    #[test_case(6, [6, 6] => None; "more cells")]
    fn an_axis_as_several(start: usize, sizes: [usize; 2]) -> Option<Vec<(usize, usize)>> {
        let name = |n: &str| Name::new(n).unwrap();
        let view = |axes: &[(&str, usize)]| View::whole(Buffer(0), axes.iter().map(|(n, size)| (name(n), *size)));
        let x = view(&[("a", 4), ("b", 6), ("e", 5)]);
        let other = view(&[("d", sizes[1]), ("c", sizes[0])]);
        match apart(&x, &name("b"), 6, &[&name("c"), &name("d")], start, &other) {
            Ok(y) => Some(y.axes.iter().map(|a| (a.size, a.step)).collect()),
            Err(Error::Regrouped { axis }) => {
                assert_eq!(axis, name("b"));
                None
            }
            Err(e) => panic!("{e}"),
        }
    }
}
