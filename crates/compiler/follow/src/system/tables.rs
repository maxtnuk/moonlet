//! The values of a system that need no input, such as `position axis=tok` and a causal mask, with all their cells.

use moonlet_same::{Expr, Id};
use std::collections::HashMap;
use crate::cells::{Cell, Cells, indices, rounding};
use crate::cells::number::{is_whole, number_of};
use crate::compute::uneven::Span;
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed, size};
use crate::system::Program;

#[derive(Debug, Clone)]
pub(crate) struct Table {
    pub(crate) axes: Vec<(String, usize)>,
    pub(crate) cells: Cells,
}

/// What a system computes without inputs.
pub(crate) struct Tables {
    values: HashMap<Id, Table>,
    /// For each `causal_inf` that sees numbers from here, which cells it hides.
    masks: HashMap<Id, Table>,
    /// Whether every mask is here and hides something. One that hides nothing is right to leave out.
    pub(crate) complete: bool,
}

impl Tables {
    pub(crate) fn none() -> Tables {
        Tables { values: HashMap::new(), masks: HashMap::new(), complete: true }
    }

    pub(crate) fn of(program: &Program) -> Tables {
        let mut all = Tables::none();
        for (id, e) in program.whole.all().iter().enumerate() {
            if e.op == "causal_inf" {
                let hidden = all.hidden(e);
                all.complete &= hidden.as_ref().is_some_and(|t| t.cells.cells.iter().any(|c| c.0 != 0.0));
                hidden.and_then(|t| all.masks.insert(id, t));
            } else if e.op != "input" && e.reads.iter().all(|r| all.values.contains_key(r)) {
                let axes: Vec<(String, usize)> = program.axes(id).into_iter().map(|(a, n)| (a.to_string(), n)).collect();
                let table = all.value(program, id, e, &axes).and_then(|c| c.put(&e.elem));
                table.and_then(|cells| all.values.insert(id, Table { axes, cells }));
            }
        }
        all
    }

    fn value(&self, program: &Program, id: Id, e: &Expr, axes: &[(String, usize)]) -> Option<Cells> {
        let digit = rounding(&e.elem)?;
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let own = Piece { of: id, dims: axes.iter().map(|(a, n)| Digit::all(a, *n)).collect(), fixed: Default::default(), sums: vec![] };
        let read = |k: usize| Cells::new(&shape, |i| self.values[&e.reads[k]].named(axes, &i));
        let by = || number_of(&e.attrs, "by");
        match (e.op.as_str(), e.reads.len()) {
            ("position", 0) => Cells::new(&shape, |i| (i[0] as f64, 0.0)),
            ("scale", 1) => read(0)?.mapped("mul", digit, by()?),
            ("offset", 1) => read(0)?.mapped("add", digit, by()?),
            ("convert" | "exp" | "log" | "erf" | "reciprocal" | "cos" | "sin", 1) => read(0)?.mapped(&e.op, digit, 0.0),
            ("clamp_min", 1) => read(0)?.mapped("maximum", digit, by()?),
            ("clamp_max", 1) => read(0)?.mapped("minimum", digit, by()?),
            ("add" | "sub" | "mul" | "div" | "maximum" | "minimum", 2) => read(0)?.both(&e.op, digit, &shape, &read(1)?),
            ("cut" | "join", _) => Table::cut_or_joined(e, axes, &e.reads.iter().map(|r| &self.values[r]).collect::<Vec<_>>()),
            // the same cells under other names
            ("rename" | "flatten" | "unflatten" | "select", 1) => program.alike(vec![own]).iter().find(|p| p.of == e.reads[0]).and_then(|p| self.cells(p)),
            _ => None,
        }
    }

    fn hidden(&self, e: &Expr) -> Option<Table> {
        let (pos, t) = (self.values.get(e.reads.get(1)?)?, self.values.get(e.reads.get(2)?)?);
        let mut axes = pos.axes.clone();
        axes.extend(t.axes.iter().filter(|a| !pos.axes.contains(a)).cloned());
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let cells = Cells::new(&shape, |i| (f64::from(t.named(&axes, &i).0 > pos.named(&axes, &i).0), 0.0))?;
        Some(Table { axes, cells })
    }

    pub(crate) fn cells(&self, p: &Piece) -> Option<Cells> {
        if p.sums.is_empty() { self.values.get(&p.of)?.piece(p, &p.shape()) } else { None }
    }

    /// The numbers of this value for each cell of `x`, with one cell along the dimensions where it does not have several.
    pub(crate) fn cells_along(&self, id: Id, x: &Piece) -> Option<Cells> {
        let t = self.values.get(&id)?;
        let few: Vec<usize> = x.dims.iter().map(|d| if d.iter().any(|d| t.axes.iter().any(|(a, _)| *a == d.axis)) { size(d) } else { 1 }).collect();
        t.piece(x, &few)
    }

    pub(crate) fn is_one(&self, id: Id) -> bool {
        self.values.get(&id).is_some_and(|t| t.cells.cells.iter().all(|c| *c == (1.0, 0.0)))
    }

    /// The last cell of a value, which is the last one in every view of it too.
    pub(crate) fn last(&self, id: Id) -> Option<f64> {
        self.values.get(&id)?.cells.last()
    }

    /// The last cell of the other half, if `half` says which half it is.
    pub(crate) fn last_but(&self, id: Id, half: &Digit) -> Option<f64> {
        let t = self.values.get(&id)?;
        let last: Vec<usize> = t.axes.iter().map(|(a, n)| n - 1 - if *a == half.axis { half.inner } else { 0 }).collect();
        Some(t.cells.at(&last).0)
    }

    /// Every value that has these cells, and every half of a table for an axis that is rotated. If there is none, those whose cells these are
    /// twice: `torch.cat((angle, angle), -1)`, and `angle.repeat_interleave(2, -1)`.
    pub(crate) fn find(&self, program: &Program, cells: &Cells, elem: &str) -> Vec<Piece> {
        let found = self.like(program, &cells.shape, elem, None, &|own| cells.is(own, elem));
        if !found.is_empty() {
            return found;
        }
        let two = |(dim, first): (usize, bool)| {
            let half = cells.half(dim, first)?;
            // only once: of zeros every half has two equal halves again, in more ways than can be tried. A single number does not say of which axis it is
            let mut all = if half.cells.len() > 1 { self.like(program, &half.shape, elem, None, &|own| half.is(own, elem)) } else { vec![] };
            for d in all.iter_mut().map(|p| &mut p.dims[dim]) {
                d.insert(if first { 0 } else { d.len() }, Digit::copies(2));
            }
            Some(all).filter(|all| !all.is_empty())
        };
        (0..cells.shape.len()).flat_map(|dim| [(dim, true), (dim, false)]).find_map(two).unwrap_or_default()
    }

    /// As `find`, for the piece that this device has of a divided axis: a program can make the numbers of its own tokens only.
    pub(crate) fn find_part(&self, program: &Program, cells: &Cells, elem: &str, device: usize) -> Vec<Piece> {
        // a single number does not say of which axis it is
        if cells.cells.len() < 2 {
            return vec![];
        }
        program.own[device].iter().flat_map(|part| self.like(program, &cells.shape, elem, Some(part), &|own| cells.is(own, elem))).collect()
    }

    /// Every value that has these cells in the rows of `span`. The cells of the padding can be anything.
    pub(crate) fn find_rows(&self, program: &Program, cells: &Cells, elem: &str, dim: usize, span: &Span) -> Vec<Piece> {
        let (mut all, mut few) = (cells.shape.clone(), cells.shape.clone());
        (all[dim], few[dim]) = (span.size, span.end() - span.start);
        let Some(mine) = Cells::new(&few, |i| cells.at(&i)) else { return vec![] };
        let same = |own: &Cells| {
            Cells::new(&few, |mut i| {
                i[dim] += span.start;
                own.at(&i)
            }).is_some_and(|own| mine.is(&own, elem))
        };
        let mut found = self.like(program, &all, elem, None, &same);
        found.retain(|p| matches!(&p.dims[dim][..], [d] if d.inner == 1 && d.count == span.size && !d.is_copy()));
        found
    }

    /// Every value with this shape whose cells are the `same`, or if a `part` of an axis is given, those that have only that part of it.
    fn like(&self, program: &Program, shape: &[usize], elem: &str, part: Option<(&Digit, &usize)>, same: &dyn Fn(&Cells) -> bool) -> Vec<Piece> {
        let mut found = vec![];
        let count: usize = shape.iter().product();
        for (id, t) in &self.values {
            let own = &program.whole.all()[*id].elem;
            let Some((axes, start)) = t.divided(part) else { continue };
            let cells: usize = axes.iter().map(|a| a.1).product();
            if own != elem && !(is_whole(own) && is_whole(elem)) {
                continue;
            }
            let mut add = |order: Vec<Digit>, fixed: Fixed| {
                let row = Piece { of: *id, dims: vec![order], fixed, sums: vec![] };
                found.extend(row.viewed(shape).filter(|p| self.cells(p).is_some_and(|own| same(&own))));
            };
            if cells == count {
                let long: Vec<Digit> = axes.iter().filter(|a| a.1 > 1).map(|(a, n)| Digit::new(a, 1, *n)).collect();
                orders(long).into_iter().for_each(|order| add(order, start.clone()));
            }
            let Some((half, n)) = axes.iter().find_map(|(a, n)| Some((program.halves.get(a)?, *n))) else { continue };
            if own != elem || cells != 2 * count || start.keys().any(|d| d.axis == half.axis) {
                continue;
            }
            // the cells before and after the digit that says which half
            let rest = [Digit::new(&half.axis, 2 * half.inner, n / (2 * half.inner)), Digit::new(&half.axis, 1, half.inner)];
            let others = axes.iter().filter(|(a, n)| *a != half.axis && *n > 1).map(|(a, n)| Digit::new(a, 1, *n));
            for order in orders(others.chain(rest).filter(|d| d.count > 1).collect()) {
                (0..2).for_each(|k| add(order.clone(), start.iter().map(|(d, k)| (d.clone(), *k)).chain([(half.clone(), k)]).collect()));
            }
        }
        // the order of a map is another one each time
        found.sort_by(|a, b| a.of.cmp(&b.of).then_with(|| a.dims.cmp(&b.dims)).then_with(|| a.fixed.cmp(&b.fixed)));
        found
    }

    /// The whole causal masks of which these can be the rows of `span`, written as they are: `True` for what is hidden, or for what is seen, and −∞ for
    /// what is hidden. The rows that a device does not have are those of the system. If there are more columns, all of them are hidden.
    pub(crate) fn whole_masks(&self, rows: &Cells, elem: &str, dim: usize, span: &Span) -> Vec<Cells> {
        // `[heads, rows, columns]` has the same mask for every head
        let long = (0..rows.shape.len()).filter(|k| *k != dim && rows.shape[*k] > 1);
        long.flat_map(|columns| self.whole_masks_along(rows, elem, (dim, columns), span)).collect()
    }

    fn whole_masks_along(&self, rows: &Cells, elem: &str, (dim, other): (usize, usize), span: &Span) -> Vec<Cells> {
        let (mut all, mut few) = (rows.shape.clone(), rows.shape.clone());
        (all[dim], few[dim]) = (span.size, span.end() - span.start);
        let mut masks: Vec<(&Id, &Table)> = self.masks.iter().filter(|(_, t)| matches!(&t.axes[..], [a, b] if a.1 == span.size && b.1 <= rows.shape[other])).collect();
        masks.sort_by_key(|m| m.0);
        let forms: &[(f64, f64)] = if elem == "bool" { &[(1.0, 0.0), (0.0, 1.0)] } else { &[(f64::NEG_INFINITY, 0.0)] };
        let mut found: Vec<Cells> = vec![];
        for ((_, t), (hidden, seen)) in masks.into_iter().flat_map(|m| forms.iter().map(move |f| (m, f))) {
            let cell = |row: usize, i: &[usize]| if i[other] >= t.axes[1].1 || t.cells.at(&[row, i[other]]).0 != 0.0 { *hidden } else { *seen };
            if indices(&few).all(|i| rows.at(&i).0 == cell(span.start + i[dim], &i)) {
                let whole = Cells::new(&all, |i| (cell(i[dim], &i), 0.0));
                // many layers have the same one
                found.extend(whole.filter(|w| found.iter().all(|f| f.cells != w.cells)));
            }
        }
        found
    }

    /// Whether a mask that hides these cells of `x` is that of this line.
    pub(crate) fn hides(&self, id: Id, x: &Piece, hidden: &Cells) -> Option<bool> {
        let mask = self.masks.get(&id)?;
        let shape = x.shape();
        let new = shape.len().checked_sub(hidden.shape.len())?;
        // where neither of them has several cells, one says it all
        let varies = |k: usize| k >= new && hidden.shape[k - new] > 1 || x.dims[k].iter().any(|d| mask.axes.iter().any(|(a, _)| *a == d.axis));
        let few: Vec<usize> = shape.iter().enumerate().map(|(k, n)| if varies(k) { *n } else { 1 }).collect();
        let own = mask.piece(x, &few)?;
        Some(indices(&few).zip(&*own.cells).all(|(i, c)| hidden.at(&i).0 == c.0))
    }
}

fn orders(all: Vec<Digit>) -> Vec<Vec<Digit>> {
    if all.len() <= 1 || all.len() > 4 {
        return vec![all];
    }
    (0..all.len()).flat_map(|k| {
        let mut rest = all.clone();
        let first = rest.remove(k);
        orders(rest).into_iter().map(move |o| [vec![first.clone()], o].concat())
    }).collect()
}

impl Table {
    /// The axes with the cells that are left of them, and the pieces that these are. `None` if this has no such part.
    fn divided(&self, part: Option<(&Digit, &usize)>) -> Option<(Vec<(String, usize)>, Fixed)> {
        let mut axes = self.axes.clone();
        let Some((d, k)) = part else { return Some((axes, Fixed::new())) };
        let (_, size) = axes.iter_mut().find(|a| a.0 == d.axis)?;
        // without its padding, a piece can still be an equal part: the last of 5 rows is a fifth
        let start = k * d.inner;
        let own = size.checked_sub(start)?.min(d.inner);
        if own == 0 || own == *size || !size.is_multiple_of(own) || !start.is_multiple_of(own) {
            return None;
        }
        let count = *size / own;
        *size = own;
        Some((axes, [(Digit::new(&d.axis, own, count), start / own)].into()))
    }

    /// The cell where the axes in `axes` have these numbers.
    pub(crate) fn named(&self, axes: &[(String, usize)], index: &[usize]) -> Cell {
        let own: Vec<usize> = self.axes.iter().map(|(a, _)| axes.iter().position(|(b, _)| a == b).map_or(0, |k| index[k])).collect();
        self.cells.at(&own)
    }

    /// What `cut` or `join` makes of these, with the `axes` of the result.
    pub(crate) fn cut_or_joined(e: &Expr, axes: &[(String, usize)], reads: &[&Table]) -> Option<Cells> {
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let place = |axis: &str| axes.iter().position(|(a, _)| a == axis);
        // the axes of the result, with the name that an operand has for the one that is cut or joined
        let named = |dim: usize, axis: &str| {
            let mut own = axes.to_vec();
            own[dim].0 = axis.to_string();
            own
        };
        if e.op == "cut" {
            let ([t], [from, to, first]) = (reads, &e.attrs[..]) else { return None };
            let (dim, first) = (place(to.split_once(':')?.0)?, first.strip_prefix("from=")?.parse::<usize>().ok()?);
            let own = named(dim, from);
            return Cells::new(&shape, |mut i| {
                i[dim] += first;
                t.named(&own, &i)
            });
        }
        let (to, from) = e.attrs.split_last()?;
        let dim = place(to)?;
        // where each begins
        let (mut parts, mut end) = (vec![], 0);
        for (t, axis) in reads.iter().zip(from) {
            parts.push((t, named(dim, axis), end));
            end += t.axes.iter().find(|(a, _)| a == axis)?.1;
        }
        Cells::new(&shape, |mut i| {
            let (t, own, first) = parts.iter().rev().find(|p| p.2 <= i[dim]).expect("the first one begins at 0");
            i[dim] -= first;
            t.named(own, &i)
        })
    }

    /// The first cells of a piece, as many as `shape` says. It can have more axes than this table, and longer ones: these are padded, with 0.
    pub(crate) fn piece(&self, p: &Piece, shape: &[usize]) -> Option<Cells> {
        let place = |d: &Digit, k: usize| self.axes.iter().position(|(a, _)| *a == d.axis).map(|x| (x, d.inner * k));
        let mut start = vec![0; self.axes.len()];
        p.fixed.iter().filter_map(|(d, k)| place(d, *k)).for_each(|(x, k)| start[x] += k);
        Cells::new(shape, |index| {
            let mut own = start.clone();
            for (dim, k) in p.dims.iter().zip(index) {
                let mut k = k;
                for d in dim.iter().rev() {
                    place(d, k % d.count).into_iter().for_each(|(x, n)| own[x] += n);
                    k /= d.count;
                }
            }
            let there = own.iter().zip(&self.axes).all(|(k, (_, n))| k < n);
            if there { self.cells.at(&own) } else { (0.0, 0.0) }
        })
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    /// `n[tok, k]` is `tok · 2 + k`, and `m` hides the later tokens.
    fn program(chips: usize, tokens: usize) -> Program {
        let all = tokens.div_ceil(chips) * chips;
        let (tok, x) = if all == tokens { (format!("{tokens}/chip"), format!("tok:{tokens}/chip")) } else { (format!("{tokens}▹{all}/chip"), format!("tok:{tokens}")) };
        let pad = if all == tokens { String::new() } else { format!("  chip:pd1: pad x axis=tok {tokens}→{all} → x.s : {{tok:{tok}, k:2}} f32  after(chip:ld1)\n") };
        let after = if pad.is_empty() { "chip:ld1" } else { "chip:pd1" };
        let (read, copy) = if pad.is_empty() { ("x", "") } else { ("x.s", " ^") };
        let text = format!("topology\n  level chip device\n  level node = chip × {chips}  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{{x}, k:2}} f32{copy}\n{pad}  \
            chip:e1: position axis=tok → p : {{tok:{tok}}} i32\n  chip:e2: position axis=k → q : {{k:2}} i32 ^\n  chip:e3: scale p[tok/chip] by=2 → r : {{tok:{tok}}} i32  after(chip:e1)\n  chip:e4: add r[tok/chip], q[k] → n : {{tok:{tok}, k:2}} i32  after(chip:e3, chip:e2)\n  \
            chip:e5: causal_inf {read}[tok/chip, k], p[tok/chip], q[k] → m : {{tok:{tok}, k:2}} f32  after({after}, chip:e1, chip:e2)\n  return m, n\n");
        Program::of(&System::parse("s", &text).unwrap(), &moonlet::ops::known()).unwrap()
    }

    fn cells(shape: &[usize], all: &[f64]) -> Cells {
        Cells::of(shape.to_vec(), all.iter().map(|n| (*n, 0.0)).collect())
    }

    /// Which part of `n` a device has: its first row, if the device made just these rows.
    #[test_case((2, 6), 1, &[6., 7., 8., 9., 10., 11.] => vec![3]; "the second half")]
    #[test_case((2, 6), 1, &[0., 1., 2., 3., 4., 5.] => Vec::<usize>::new(); "the half of another device")]
    #[test_case((2, 5), 1, &[6., 7., 8., 9.] => Vec::<usize>::new(); "no equal part")]
    #[test_case((3, 4), 1, &[4., 5., 6., 7.] => vec![2]; "a half without the padding")]
    #[test_case((3, 4), 2, &[] => Vec::<usize>::new(); "no rows")]
    #[test_case((3, 5), 2, &[8., 9.] => vec![4]; "a single row")]
    #[test_case((3, 7), 2, &[12., 13.] => vec![6]; "a single row where others have three")]
    fn parts_of_a_table((chips, tokens): (usize, usize), device: usize, all: &[f64]) -> Vec<usize> {
        let p = program(chips, tokens);
        p.tables.find_part(&p, &cells(&[all.len() / 2, 2], all), "i64", device).iter().flat_map(|p| p.fixed.iter().map(|(d, k)| d.inner * k)).collect()
    }

    /// The steps of this grow with the size of the tensor, and not with the number of ways to halve it.
    #[test]
    fn zeros_of_a_large_shape() {
        let p = program(1, 4);
        assert!(p.tables.find(&p, &cells(&[64, 64, 64], &vec![0.0; 1 << 18]), "i64").is_empty());
    }

    #[test]
    fn a_single_number_is_no_part() {
        let p = program(6, 6);
        assert!(p.tables.find_part(&p, &cells(&[1], &[3.0]), "i64", 3).is_empty());
    }

    /// Two of 5 tokens, with a row of padding.
    #[test_case(3, &[6., 7., 8., 9., 10., 11.] => 1; "with the next numbers")]
    #[test_case(3, &[6., 7., 8., 9., 0., 0.] => 1; "with zeros")]
    #[test_case(3, &[6., 7., 8., 10., 0., 0.] => 0; "another number in the last row")]
    #[test_case(2, &[6., 7., 8., 9., 10., 11.] => 0; "other rows")]
    #[test_case(5, &[1., 1., 1., 1., 1., 1.] => 1; "nothing but padding")]
    fn rows_of_a_table(start: usize, all: &[f64]) -> usize {
        let p = program(2, 5);
        p.tables.find_rows(&p, &cells(&[3, 2], all), "i64", 0, &Span::new(start, 3, 5, false)).len()
    }

    const INF: f64 = f64::NEG_INFINITY;

    /// Row 0 of the mask hides the second cell, and the others hide nothing.
    #[test_case("bool", 0, &[0., 1., 0., 0., 0., 0.] => vec![vec![0., 1., 0., 0., 0., 0., 0., 0., 0., 0.]]; "what is hidden")]
    #[test_case("bool", 0, &[1., 0., 1., 1., 1., 1.] => vec![vec![1., 0., 1., 1., 1., 1., 1., 1., 1., 1.]]; "what is seen")]
    #[test_case("f32", 0, &[0., INF, 0., 0., 0., 0.] => vec![vec![0., INF, 0., 0., 0., 0., 0., 0., 0., 0.]]; "minus infinity")]
    #[test_case("f32", 0, &[0., 1., 0., 0., 0., 0.] => Vec::<Vec<f64>>::new(); "a number that is added")]
    #[test_case("bool", 0, &[0., 0., 0., 0., 0., 0.] => Vec::<Vec<f64>>::new(); "nothing is hidden")]
    #[test_case("bool", 3, &[0., 0., 0., 0., 1., 1.] => vec![vec![0., 1., 0., 0., 0., 0., 0., 0., 0., 0.]]; "the last rows and padding")]
    #[test_case("bool", 5, &[0., 0., 0., 0., 0., 0.] => vec![vec![0., 1., 0., 0., 0., 0., 0., 0., 0., 0.], vec![1., 0., 1., 1., 1., 1., 1., 1., 1., 1.]]; "nothing but padding")]
    fn masks_from_some_rows(elem: &str, start: usize, all: &[f64]) -> Vec<Vec<f64>> {
        let p = program(2, 5);
        let masks = p.tables.whole_masks(&cells(&[3, 2], all), elem, 0, &Span::new(start, 3, 5, false));
        masks.iter().map(|m| m.cells.iter().map(|c| c.0).collect()).collect()
    }
    /// One mask for two heads, and one that differs between them.
    #[test_case(&[0., INF, 0., 0., 0., 0.] => 1; "the same")]
    #[test_case(&[0., 0., 0., 0., 0., 0.] => 0; "another one")]
    fn masks_for_each_head(second: &[f64]) -> usize {
        let p = program(2, 5);
        let all = [&[0., INF, 0., 0., 0., 0.], second].concat();
        p.tables.whole_masks(&cells(&[2, 3, 2], &all), "f32", 1, &Span::new(0, 3, 5, false)).len()
    }
}
