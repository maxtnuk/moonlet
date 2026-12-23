//! `position`, `pad` and `trim`, which are about the cells that a device has of an axis.

use super::{fits, lens, product, strings, Cases, Emit};
use crate::numbers::{spans, Formulas, Num, Span};
use crate::Error;
use moonlet::Axis;
use moonlet_split::Step;
use std::ops::Range;

impl Emit<'_> {
    /// The numbers of the cells that a device holds, counted in the whole value.
    pub(crate) fn position(&mut self, s: &Step) -> Result<(), Error> {
        let (_, shape) = self.site(s)?;
        // those that are not padding, and the piece that they are a part of
        let cells = self.cases(|d| {
            let each = self.versions(|p, s| {
                let c = p.compute(s, d)?;
                let piece = c.block(c.out)?;
                let counted = |(r, a): (&Range<usize>, &Axis)| a.size.actual().map_or(r.clone(), |n| r.start.min(n)..r.end.min(n));
                Ok((piece.iter().zip(&c.out.axes).map(counted).collect(), piece))
            })?;
            let (cells, pieces): (Vec<_>, Vec<_>) = each.into_iter().unzip();
            Ok((spans(&cells), spans(&pieces)))
        })?;
        let axis = &s.placed.instr.op.axis("axis")?;
        let range = |f: &Formulas, (cells, piece): &(Vec<Span>, Vec<Span>)| Ok(format!("{}..{}", f.least(axis, &piece[0][0], &cells[0][0])?, f.least(axis, &piece[0][1], &cells[0][1])?));
        let call = self.function(s, "Tensor", |e| {
            // here, so that the function gets the sizes that they need
            e.choose(1, "cells", &e.texts(cells, range)?);
            e.line(1, &format!("let mut y = vec![0.0; {}];", e.formulas.num(&shape[0])?));
            e.line(1, "for (y, k) in y.iter_mut().zip(cells) {");
            e.line(2, "*y = k as f64;");
            e.line(1, "}");
            e.line(1, &format!("Tensor::new(vec!{}, y)", e.formulas.list(&shape)?));
            Ok(())
        })?;
        self.put(s, &call);
        Ok(())
    }

    pub(crate) fn pad(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (_, shape) = self.site(s)?;
        let from = self.shape_of(&c.operands()[0].value)?;
        // the cells that are copied, and the piece of the result that they are a part of
        let cells = self.cases(|d| {
            let each = self.versions(|p, s| {
                let c = p.compute(s, d)?;
                Ok((c.pad_cells(&p.local_shape(&c.inputs[0].ty)?)?, c.block(c.out)?))
            })?;
            let (copied, pieces): (Vec<_>, Vec<_>) = each.into_iter().unzip();
            Ok(spans(&copied).into_iter().zip(spans(&pieces)).collect::<Vec<_>>())
        })?;
        let axes = &s.placed.instr.out.ty.axes;
        let cells = cells.into_iter().map(|(d, all)| {
            let one = |(axis, (cells, piece)): (&Axis, (Span, Span))| Ok([0, 1].map(|end| self.formulas.least(&axis.name, &piece[end], &cells[end])));
            let all = axes.iter().zip(all).map(one).map(|r: Result<_, Error>| r.and_then(|[from, to]| Ok([from?, to?]))).collect::<Result<Vec<_>, _>>()?;
            Ok((d, all))
        });
        let cells = cells.collect::<Result<_, Error>>()?;
        self.copy(s, &from, &shape, &cells)
    }

    pub(crate) fn trim(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (id, shape) = self.site(s)?;
        let (axis, from) = (c.axis("axis")?, self.shape_of(&c.operands()[0].value)?);
        let cells = self.cases(|d| {
            Ok(spans(&self.versions(|p, s| {
                let c = p.compute(s, d)?;
                Ok(c.trim_cells(axis, &p.local_shape(&c.inputs[0].ty)?))
            })?))
        })?;
        cells.iter().try_for_each(|(_, c)| fits(&id, &lens(c), &shape))?;
        let text = |all: Vec<Span>| all.iter().map(|[from, to]| Ok([self.formulas.num(from)?, self.formulas.num(to)?])).collect::<Result<Vec<_>, Error>>();
        let cells = cells.into_iter().map(|(d, all)| Ok((d, text(all)?))).collect::<Result<_, Error>>()?;
        self.copy(s, &from, &shape, &cells)
    }

    /// Copies a block of cells of the operand to the start of a new value, whose other cells are 0. Every axis has a first cell and an end.
    fn copy(&mut self, s: &Step, from: &[Num], shape: &[Num], cells: &Cases<Vec<[String; 2]>>) -> Result<(), Error> {
        let call = self.function(s, "Tensor", |e| e.copied(from, shape, cells))?;
        self.put(s, &call);
        Ok(())
    }

    fn copied(&mut self, from: &[Num], shape: &[Num], cells: &Cases<Vec<[String; 2]>>) -> Result<(), Error> {
        self.line(1, "let x = in0.data();");
        let (mut ranges, mut read, mut write) = (vec![], vec![], vec![]);
        for axis in 0..from.len() {
            let each = self.regroup(cells, |c| c[axis].clone());
            read.push(format!("i{axis}"));
            let (range, start) = match &each[..] {
                [(_, [start, end])] => (format!("{start}..{end}"), start.clone()),
                _ => {
                    self.choose(1, &format!("(from{axis}, to{axis})"), &strings(each, |[start, end]| format!("({start}, {end})")));
                    (format!("from{axis}..to{axis}"), format!("from{axis}"))
                }
            };
            write.push(match &start[..] {
                "0" => format!("i{axis}"),
                // rustc warns about parentheses around a whole index
                _ if from.len() == 1 => format!("i{axis} - {start}"),
                _ => format!("(i{axis} - {start})"),
            });
            ranges.push(range);
        }
        self.line(1, &format!("let mut y = vec![0.0; {}];", self.formulas.num(&product(shape))?));
        for (axis, r) in ranges.iter().enumerate() {
            self.line(1 + axis, &format!("for i{axis} in {r} {{"));
        }
        let texts = |all: &[Num]| all.iter().map(|n| self.formulas.num(n)).collect::<Result<Vec<_>, _>>();
        self.line(1 + from.len(), &format!("y[{}] = x[{}];", index(&write, &texts(shape)?), index(&read, &texts(from)?)));
        (1..1 + from.len()).rev().for_each(|n| self.line(n, "}"));
        self.line(1, &format!("Tensor::new(vec!{}, y)", self.formulas.list(shape)?));
                Ok(())
    }
}

/// The place of a cell in row-major order: `(i0 * 3 + i1) * 4 + i2`.
fn index(at: &[String], shape: &[String]) -> String {
    let all = at.iter().zip(shape).enumerate();
    all.fold(String::new(), |outer, (k, (i, n))| match (k, &n[..]) {
        (0, _) => i.clone(),
        (_, "1") => format!("{outer} + {i}"),
        (1, _) => format!("{outer} * {n} + {i}"),
        _ => format!("({outer}) * {n} + {i}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_of_cells() {
        let i = |n| (0..n).map(|k| format!("i{k}")).collect::<Vec<_>>();
        let n = |shape: &[usize]| shape.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(index(&i(1), &n(&[5])), "i0");
        assert_eq!(index(&i(2), &n(&[5, 1])), "i0 + i1");
        assert_eq!(index(&i(3), &n(&[2, 3, 4])), "(i0 * 3 + i1) * 4 + i2");
    }
}
