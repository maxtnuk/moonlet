//! Instructions that only move cells, as views of the same or of another place.

use super::{Along, View};
use crate::{whole_shape, Compute, Error, PlaceError};
use moonlet::ops::{self, Attr};
use moonlet::{Name, Size, Type};
use std::ops::Range;

/// The cells that are read, and those of the result that get them. Both have the same axes. The other cells of the result are padding.
pub(crate) struct Move {
    pub from: View,
    pub to: View,
}

impl Move {
    /// The same cells in the order of the result; an error if they are not the same, in both directions.
    fn of(from: View, to: View) -> Result<Move, Error> {
        to.over(&from.axes)?;
        Ok(Move { from: from.over(&to.axes)?, to })
    }
}

impl Compute<'_> {
    /// What an instruction moves, or `None` if a device has to compute it. `held` is all that this device has of every operand, and `y` all of
    /// the result. Only a `join` has several moves: one for each operand.
    pub(crate) fn moves(&self, held: &[View], y: &View) -> Result<Option<Vec<Move>>, Error> {
        let Some(x) = held.first() else { return Ok(None) };
        if !ops::find(self.op.mnemonic()).is_some_and(|def| &def == self.op.def()) {
            return Ok(None); // a file can define another instruction with the name of a standard one
        }
        if self.op.mnemonic() == "join" {
            let Attr::Join { from, to } = self.op.attr("")? else { return Ok(None) };
            return self.one_after_the_other(held, y, from, to).map(Some);
        }
        Ok(self.of_one(x, y)?.map(|m| vec![m]))
    }

    /// `join`: the cells of operand `k` along `from[k]` come behind those of the operands before it, along `to`.
    fn one_after_the_other(&self, held: &[View], y: &View, from: &[Name], to: &Name) -> Result<Vec<Move>, Error> {
        let along = |v: &View, axis: &Name| v.axes.iter().position(|a| a.name == *axis).ok_or_else(|| Error::NoAxis { axis: axis.clone() });
        let whole = self.result(y)?;
        let at = along(&whole, to)?;
        let cells = whole.axes[at].size;
        let mut next = 0;
        let mut all = vec![];
        for (k, (held, axis)) in held.iter().zip(from).enumerate() {
            let mut x = self.operand(k, held)?;
            let own = along(&x, axis)?;
            x.axes[own].name = to.clone();
            let mut part: Vec<_> = whole.axes.iter().map(|a| 0..a.size).collect();
            part[at] = next..next + x.axes[own].size;
            next = part[at].end;
            if next <= cells {
                all.push(Move::of(x, whole.part(&part))?);
            }
        }
        // otherwise some cells of the result would have no value, or some of the operands no place
        if next == cells && all.len() == self.inputs.len() { Ok(all) } else { Err(Error::Together { axis: to.clone(), cells, together: next }) }
    }

    /// The same for an instruction that moves cells of its first operand, `x`.
    fn of_one(&self, x: &View, y: &View) -> Result<Option<Move>, Error> {
        let (from, to) = match self.op.mnemonic() {
            "pad" => {
                let from = x.part(&self.pad_cells(&x.shape())?);
                let cells: Vec<_> = from.axes.iter().map(|a| 0..a.size).collect();
                return Ok(Some(Move { from, to: y.part(&cells) }));
            }
            "trim" => return Ok(Some(Move { from: x.part(&self.trim_cells(self.op.axis("axis")?, &x.shape())), to: y.clone() })),
            "copy" => (self.operand(0, x)?, self.result(y)?),
            "rename" => {
                let Attr::Renaming { from, to, range } = self.op.attr("")? else { return Ok(None) };
                if range.is_some() {
                    return Err(Error::Range);
                }
                let mut x = self.operand(0, x)?;
                x.axes.iter_mut().filter(|a| a.name == *from).for_each(|a| a.name = to.clone());
                (x, self.result(y)?)
            }
            "select" => (self.selected(x)?, self.result(y)?),
            "cut" => {
                let Attr::Cut { from, to, size } = self.op.attr("")? else { return Ok(None) };
                (self.cut(x, from, (to, *size))?, self.result(y)?)
            }
            "unflatten" => {
                let Attr::Unflatten { from, to } = self.op.attr("")? else { return Ok(None) };
                self.unflattened(x, y, from, &to.iter().map(|(n, _)| n).collect::<Vec<_>>())?
            }
            "flatten" => {
                let Attr::Flatten { from, to } = self.op.attr("")? else { return Ok(None) };
                return self.flattened(x, y, &from.iter().collect::<Vec<_>>(), to).map(Some);
            }
            _ => return Ok(None),
        };
        Move::of(from, to).map(Some)
    }

    fn selected(&self, x: &View) -> Result<View, Error> {
        let (axis, index) = (self.op.axis("axis")?, self.op.number("index")? as usize);
        let mut x = self.operand(0, x)?;
        let at = x.axes.iter().position(|a| a.name == *axis).ok_or_else(|| Error::NoAxis { axis: axis.clone() })?;
        let a = x.axes.remove(at);
        if index >= a.size {
            return Err(Error::NoEntry { axis: a.name, entries: a.size, index });
        }
        x.start += index * a.step;
        Ok(x)
    }

    fn cut(&self, x: &View, from: &Name, (to, size): (&Name, usize)) -> Result<View, Error> {
        let first = self.op.number("from")? as usize;
        let mut x = self.operand(0, x)?;
        let a = x.axes.iter_mut().find(|a| a.name == *from).ok_or_else(|| Error::NoAxis { axis: from.clone() })?;
        if first.checked_add(size).is_none_or(|end| end > a.size) {
            return Err(Error::NoEntry { axis: from.clone(), entries: a.size, index: first.saturating_add(size).saturating_sub(1) });
        }
        (a.name, a.size) = (to.clone(), size);
        x.start += first * a.step;
        Ok(x)
    }

    /// The cells that are read, and where they go, both with the axes `several`.
    fn unflattened(&self, x: &View, y: &View, from: &Name, several: &[&Name]) -> Result<(View, View), Error> {
        let (held, ty) = self.cut_out(0, x)?;
        let x = held.apart(from, self.first(&ty, &[from])?, several, self.first(self.out, several)?, y)?;
        // the padding of one axis is that of the first of several, so the result says which cells are actual
        let y = self.result(y)?;
        let x = x.starts_of(&y);
        Ok((x, y))
    }

    /// The move has the one axis `to` if one step goes through all of `several` in the operand, and otherwise with `several`: then the result is
    /// taken apart.
    fn flattened(&self, x: &View, y: &View, several: &[&Name], to: &Name) -> Result<Move, Error> {
        let (held, ty) = self.cut_out(0, x)?;
        let result = self.result(y)?;
        let y = y.apart(to, self.first(self.out, &[to])?, several, self.first(&ty, several)?, &held)?;
        let x = self.operand(0, x)?;
        if let Some(x) = x.joined(several, to) && let Ok(from) = x.over(&result.axes) && result.over(&x.axes).is_ok() {
            return Ok(Move { from, to: result });
        }
        let y = y.starts_of(&x);
        Move::of(x, y)
    }

    /// What operand `k` reads of `held`, with its type after that: a device can cut its share out of an axis.
    fn cut_out(&self, k: usize, held: &View) -> Result<(View, Type), Error> {
        let x = &self.op.operands()[k];
        let mut ty = self.inputs[k].ty.clone();
        let view = held.part(&self.reads(x)?);
        ty.axes.iter_mut().zip(&x.axes).for_each(|(a, read)| a.split = read.split.clone());
        Ok((view, ty))
    }

    /// The cells of `held` that operand `k` reads and that are not padding.
    pub(crate) fn operand(&self, k: usize, held: &View) -> Result<View, Error> {
        let (view, ty) = self.cut_out(k, held)?;
        Ok(view.part(&self.actual(&ty)?))
    }

    /// The cells of the first result that are not padding.
    fn result(&self, y: &View) -> Result<View, Error> {
        Ok(y.part(&self.actual(self.out)?))
    }

    /// The number that the first cell of this device has along several axes together, the first of which counts most.
    fn first(&self, ty: &Type, axes: &[&Name]) -> Result<usize, Error> {
        let (sizes, block) = (whole_shape(ty)?, self.block(ty)?);
        axes.iter().try_fold(0, |n, name| {
            let at = ty.axes.iter().position(|a| a.name == **name).ok_or_else(|| Error::NoAxis { axis: (*name).clone() })?;
            Ok(n * sizes[at] + block[at].start)
        })
    }

    /// The cells of a local piece with the shape `local` that `pad` copies to the start of its result; the rest is filled.
    ///
    /// `pad` can also cut its result into pieces, so an axis that is whole in the input is cut to this device's block of the
    /// output; a device can get nothing but padding.
    pub fn pad_cells(&self, local: &[usize]) -> Result<Vec<Range<usize>>, PlaceError> {
        let axes = self.inputs[0].ty.axes.iter().zip(local).zip(self.block(self.out)?);
        Ok(axes
            .map(|((held, size), block)| {
                // an axis that is split already keeps its piece
                let block = if held.split.is_empty() { block } else { 0..*size };
                block.start.min(*size)..block.end.min(*size)
            })
            .collect())
    }

    /// The cells of a local piece with the shape `local` that `trim` keeps: the actual ones of the padded axis.
    pub fn trim_cells(&self, axis: &Name, local: &[usize]) -> Vec<Range<usize>> {
        let keep = self.inputs[0].ty.axes.iter().zip(local).map(|(a, n)| match a.size {
            Size::Padded { actual, .. } if a.name == *axis => 0..actual,
            _ => 0..*n,
        });
        keep.collect()
    }
}

impl View {
    /// This view with the axes `several` in the place of `one`, with the sizes that they have in `other`. An error if the cells do not begin at
    /// the same number, or if their number differs.
    fn apart(&self, one: &Name, starts: usize, several: &[&Name], start: usize, other: &View) -> Result<View, Error> {
        let at = self.axes.iter().position(|a| a.name == *one).ok_or_else(|| Error::NoAxis { axis: one.clone() })?;
        let size = |name: &Name| other.axes.iter().find(|a| a.name == *name).map(|a| a.size).ok_or_else(|| Error::NoAxis { axis: name.clone() });
        let sizes = several.iter().map(|n| size(n)).collect::<Result<Vec<_>, _>>()?;
        let Along { size, step, .. } = self.axes[at];
        if starts != start || sizes.iter().product::<usize>() != size {
            return Err(Error::Regrouped { axis: one.clone() });
        }
        let parts = several.iter().enumerate().map(|(k, n)| Along { name: (*n).clone(), size: sizes[k], step: step * sizes[k + 1..].iter().product::<usize>() });
        let mut view = self.clone();
        view.axes.splice(at..=at, parts);
        Ok(view)
    }

    /// As many entries of every axis as `other` has, from the first one on.
    fn starts_of(&self, other: &View) -> View {
        let size = |a: &Along| other.axes.iter().find(|b| b.name == a.name).map_or(a.size, |b| b.size);
        self.part(&self.axes.iter().map(|a| 0..size(a)).collect::<Vec<_>>())
    }

    /// This view with the axis `one` in the place of `several`, if steps of one size go through all of them.
    fn joined(&self, several: &[&Name], one: &Name) -> Option<View> {
        let (mut size, mut step) = (1, None);
        for name in several.iter().rev() {
            let a = self.axes.iter().find(|a| a.name == **name)?;
            if a.size > 1 && *step.get_or_insert(a.step) * size != a.step {
                return None;
            }
            size *= a.size;
        }
        let mut view = self.clone();
        view.axes.retain(|a| !several.contains(&&a.name));
        view.axes.push(Along { name: one.clone(), size, step: step.unwrap_or(1) });
        Some(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Buffer;
    use test_case::test_case;

    /// Two axes of a part of `{a:2, c:3, b:4}` as one: its size and its step. With one cell of `c`, the entries of `a` are still 12 cells apart.
    #[test_case(["c", "b"], [2, 3, 4] => Some((12, 1)); "neighbours")]
    #[test_case(["a", "c"], [2, 3, 4] => Some((6, 4)); "with an axis behind them")]
    #[test_case(["a", "b"], [2, 1, 4] => None; "with a gap between them")]
    #[test_case(["a", "b"], [1, 3, 4] => Some((4, 1)); "a step that is never taken")]
    #[test_case(["b", "c"], [2, 3, 4] => None; "in another order")]
    fn several_axes_as_one(several: [&str; 2], sizes: [usize; 3]) -> Option<(usize, usize)> {
        let name = |n: &str| Name::new(n).unwrap();
        let x = View::whole(Buffer(0), [("a", 2), ("c", 3), ("b", 4)].map(|(n, size)| (name(n), size))).part(&sizes.map(|n| 0..n));
        let several = several.map(name);
        x.joined(&[&several[0], &several[1]], &name("d")).map(|x| x.axes.last().map(|a| (a.size, a.step)).unwrap())
    }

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
        match x.apart(&name("b"), 6, &[&name("c"), &name("d")], start, &other) {
            Ok(y) => Some(y.axes.iter().map(|a| (a.size, a.step)).collect()),
            Err(Error::Regrouped { axis }) => {
                assert_eq!(axis, name("b"));
                None
            }
            Err(e) => panic!("{e}"),
        }
    }
}
