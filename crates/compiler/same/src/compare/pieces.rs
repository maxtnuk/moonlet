//! A value that is computed from some entries of an axis at a time, as part of the value that the same lines make of the whole axis:
//!
//! ```text
//! cut x[t, h] t→a:2 from=0 → x0                 x0 is entries 0 and 1 of x
//! cut x[t, h] t→b:2 from=2 → x1
//! matmul x0[a, h], w[h, o] contract=h → y0      y0 is entries 0 and 1 of the product of x and w, which has another axis t
//! matmul x1[b, h], w[h, o] contract=h → y1
//! join y0[a, o], y1[b, o] a,b→t → y             all entries, so y is the product of x and w
//! ```
//!
//! or, if the lines add up the axis:
//!
//! ```text
//! matmul x0[a, h], v0[a, o] contract=a → s0     the share of entries 0 and 1 in the product of x and v over t
//! matmul x1[b, h], v1[b, o] contract=b → s1
//! add s0[h, o], s1[h, o] → s                    every entry once, so s is that product
//! ```
//!
//! If the devices divide the axis too, each of them has some entries of every part. Then the axis is taken apart first, and a part is some
//! entries of one of the axes that this gives:
//!
//! ```text
//! unflatten x[t, h] t→c:2,q:4 → u               entry c·4 + q of t
//! cut u[c, q, h] q→r:2 from=0 → u0
//! flatten u0[c, r, h] c,r→a → x0                x0 is entries 0, 1, 4 and 5 of x
//! ```
//!
//! This holds for an instruction that computes every entry of the axis by itself, or adds them up. That is what its definition says of an axis
//! that devices may divide, so this relies on nothing that a placement does not rely on, and like there, a sum in another order is rounded in
//! another way. A softmax over the axis, and numbers that count its entries, end it, and so does anything that is not certain.

use super::Comparison;
use crate::expr::{attrs, Expr, Id, MOVES};
use moonlet::ops::AxisRule;
use moonlet::{Attr, Instr, Name, Type, ValueName};
use std::rc::Rc;

/// Some entries of an axis of a value, or what they add to a sum over the axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Piece {
    /// The value, or the sum of all entries.
    pub(super) of: Id,
    axis: Name,
    /// How many entries it has there.
    entries: usize,
    /// Which of them these are, in their order here. There can be others: the padding of the axis.
    cells: Rc<Vec<usize>>,
    /// The axes that the entries are along here, with their sizes, the one that counts most first. None if they are added up.
    here: Vec<(Name, usize)>,
}

fn has(ty: &Type, axis: &Name) -> bool {
    ty.axes.iter().any(|a| a.name == *axis)
}

impl Piece {
    fn along(&self, axis: &Name) -> Option<usize> {
        self.here.iter().position(|(a, _)| a == axis)
    }

    /// How many cells there are for each step before the axis `k`, and for each step of it.
    fn steps(&self, k: usize) -> (usize, usize) {
        let size = |axes: &[(Name, usize)]| axes.iter().map(|a| a.1).product::<usize>();
        (size(&self.here[k..]), size(&self.here[k + 1..]))
    }

    /// `size` entries of the axis `from` here, with a new name.
    fn cut(&self, from: &Name, to: &Name, size: usize, first: usize) -> Option<Piece> {
        let k = self.along(from)?;
        let (all, one) = self.steps(k);
        let cells = self.cells.chunks(all).map(|c| c.get(first * one..(first + size) * one)).collect::<Option<Vec<_>>>()?.concat();
        let mut here = self.here.clone();
        here[k] = (to.clone(), size);
        Some(Piece { cells: Rc::new(cells), here, ..self.clone() })
    }

    /// With several axes in the place of `from`, of which the first counts most.
    fn apart(&self, from: &Name, to: &[(Name, usize)]) -> Option<Piece> {
        let k = self.along(from)?;
        let mut here = self.here.clone();
        // padding would be in none of the new axes
        (to.iter().map(|a| a.1).product::<usize>() == here[k].1).then(|| here.splice(k..=k, to.iter().cloned()))?;
        Some(Piece { here, ..self.clone() })
    }

    /// With one axis in the place of several, which are next to each other and in this order.
    fn together(&self, from: &[Name], to: &Name) -> Option<Piece> {
        let k = self.along(from.first()?)?;
        let axes = self.here.get(k..k + from.len())?;
        let size = axes.iter().map(|a| a.1).product();
        let mut here = self.here.clone();
        axes.iter().map(|a| &a.0).eq(from).then(|| here.splice(k..k + from.len(), [(to.clone(), size)]))?;
        Some(Piece { here, ..self.clone() })
    }

    /// Pieces of one value next to each other: the axis of each, and that of all.
    fn joined(all: &[(&Piece, &Name)], to: &Name) -> Option<Piece> {
        let (first, k) = (all[0].0, all[0].0.along(all[0].1)?);
        let mut here = first.here.clone();
        here[k] = (to.clone(), 0);
        for (p, _) in all {
            let mut other = p.here.clone();
            other.get_mut(k)?.0 = to.clone();
            here[k].1 += std::mem::take(&mut other[k].1);
            if !p.same_value(first) || other.iter().enumerate().any(|(j, a)| j != k && *a != here[j]) {
                return None;
            }
        }
        let rows = first.cells.len() / first.steps(k).0.max(1);
        let row = |r: usize| all.iter().flat_map(move |(p, _)| p.cells.iter().skip(r * p.steps(k).0).take(p.steps(k).0));
        Some(Piece { cells: Rc::new((0..rows).flat_map(row).copied().collect()), here, ..first.clone() })
    }

    /// The sum of two shares in one sum.
    fn added(&self, other: &Piece) -> Option<Piece> {
        self.same_value(other).then(|| Piece { cells: Rc::new([&self.cells[..], &other.cells].concat()), ..self.clone() })
    }

    fn same_value(&self, other: &Piece) -> bool {
        (self.of, &self.axis, self.entries) == (other.of, &other.axis, other.entries)
    }

    /// Whether the entries are in the order of the axis, or none is twice in a sum. A line that makes something else is not one that a person
    /// wants to write.
    pub(super) fn is_in_order(&self) -> bool {
        let mut cells = self.cells.to_vec();
        if self.here.is_empty() {
            cells.sort_unstable();
        }
        cells.is_sorted_by(|a, b| a < b)
    }

    /// Whether it is all of the value: every entry in its place, or each once in a sum.
    fn is_all(&self) -> bool {
        // so many different ones, of which none is padding
        self.cells.len() == self.entries && self.here.len() <= 1 && self.is_in_order() && self.cells.iter().all(|c| *c < self.entries)
    }
}

impl Comparison<'_> {
    /// Notes of which value the results of a line are pieces. One with all entries is that value, unless the model has what the line says.
    pub(super) fn piece(&mut self, i: &Instr) {
        let ([out], op) = (&i.outs().collect::<Vec<_>>()[..], &i.op) else { return };
        let name = out.name.clone();
        let in_model = self.model.origins.contains_key(&self.lines.values[&name]);
        let made = match (op.mnemonic(), op.attrs()) {
            (op, _) if MOVES.contains(&op) => self.piece_of(i, 0).cloned(),
            ("cut", [Attr::Cut { from, to, size }, Attr::Number(first)]) => {
                let read = self.piece_of(i, 0).filter(|p| p.along(from).is_some()).cloned().or_else(|| self.all_of(i, from));
                usize::try_from(*first).ok().and_then(|first| read?.cut(from, to, *size, first))
            }
            ("join", [Attr::Join { from, to }]) => {
                let all = from.iter().enumerate().map(|(k, a)| Some((self.piece_of(i, k)?, a))).collect::<Option<Vec<_>>>();
                all.and_then(|all| Piece::joined(&all, to)).or_else(|| self.computed(i))
            }
            ("add", _) if let (Some(a), Some(b)) = (self.piece_of(i, 0), self.piece_of(i, 1)) && a.here.is_empty() && b.here.is_empty() => a.added(b),
            ("rename", [Attr::Renaming { from, to, range: None }]) if let Some((p, k)) = self.regrouped(i, from) => {
                let mut p = p.clone();
                p.here[k].0 = to.clone();
                Some(p)
            }
            // the model can take an axis apart itself, and then cut one of those that it gets
            ("unflatten", [Attr::Unflatten { from, to }]) if !in_model => {
                self.piece_of(i, 0).filter(|p| p.along(from).is_some()).cloned().or_else(|| self.all_of(i, from)).and_then(|p| p.apart(from, to))
            }
            ("flatten", [Attr::Flatten { from, to }]) => self.piece_of(i, 0).and_then(|p| p.together(from, to)),
            _ => self.computed(i),
        };
        // the name of the axis in the value is free
        let fits = |p: &Piece| p.here.iter().all(|a| has(&out.ty, &a.0)) && (p.along(&p.axis).is_some() || !has(&out.ty, &p.axis));
        let Some(p) = made.filter(|p| fits(p) && out.ty.elem.dtype.adds()) else { return };
        if p.is_all() && !in_model {
            let elem = out.ty.elem.to_string();
            let renamed = |here: &Name| Expr { op: "rename".into(), attrs: vec![p.axis.to_string(), here.to_string()], reads: vec![p.of], result: 0, elem };
            let whole = match &p.here[..] {
                [(here, _)] if *here != p.axis => self.exprs.add(renamed(here)),
                _ => p.of,
            };
            self.lines.values.insert(name.clone(), whole);
        }
        self.pieces.insert(name, p);
    }

    fn piece_of(&self, i: &Instr, k: usize) -> Option<&Piece> {
        self.pieces.get(&i.op.operands()[k].value)
    }

    /// The piece that the line reads, and which of its axes `axis` is.
    fn regrouped(&self, i: &Instr, axis: &Name) -> Option<(&Piece, usize)> {
        let p = self.piece_of(i, 0)?;
        Some((p, p.along(axis)?))
    }

    /// All entries of an axis of the value that the line reads.
    fn all_of(&self, i: &Instr, axis: &Name) -> Option<Piece> {
        let read = &i.op.operands()[0].value;
        let size = self.types.get(read)?.axes.iter().find(|a| a.name == *axis)?.size;
        let (entries, cells) = (size.actual()?, size.cells()?);
        Some(Piece { of: *self.lines.values.get(read)?, axis: axis.clone(), entries, cells: Rc::new((0..cells).collect()), here: vec![(axis.clone(), cells)] })
    }

    /// What the line makes of a piece, if it computes every entry of its axis by itself, or adds them up.
    fn computed(&mut self, i: &Instr) -> Option<Piece> {
        let operands = i.op.operands();
        // one that has all entries is a value like any other, such as a table that is read with some of the numbers
        let p = operands.iter().filter_map(|o| self.pieces.get(&o.value)).find(|p| !p.here.is_empty() && !p.is_all())?.clone();
        let read: Vec<&Piece> = operands.iter().filter_map(|o| self.pieces.get(&o.value)).filter(|q| q.here == p.here).collect();
        let mut names = vec![p.axis.clone()];
        for q in read {
            names.extend(self.renames.get(&(q.of, q.axis.clone())).into_iter().flatten().cloned());
        }
        // whatever the axis of the whole value is called, the entries are the same. So it gets the name with which the model has the result
        let mut found: Option<Piece> = None;
        for axis in names {
            let Some(new) = self.computed_along(i, &Piece { axis, ..p.clone() }) else { continue };
            if self.model.origins.contains_key(&new.of) {
                return Some(new);
            }
            found = found.or(Some(new));
        }
        found
    }

    /// The same, if the axis of the whole value has the name that it has in `p`.
    fn computed_along(&mut self, i: &Instr, p: &Piece) -> Option<Piece> {
        let mut reads = vec![];
        for o in i.op.operands() {
            let ty = self.types.get(&o.value)?;
            reads.push(match self.pieces.get(&o.value) {
                // the same entries
                Some(q) if q.here == p.here => self.called(q, &p.axis).filter(|_| (q.entries, &q.cells) == (p.entries, &p.cells))?,
                // the same for all entries
                _ if !p.here.iter().any(|a| has(ty, &a.0)) => self.read(&o.value)?,
                _ => return None,
            });
        }
        let regroups = i.op.attrs().iter().filter_map(|a| a.regroup()).any(|r| r.from.iter().chain(r.to.iter().map(|a| &a.0)).any(|a| p.along(a).is_some()));
        let def = i.op.def().definition()?;
        let mut rules = p.here.iter().map(|a| def.axis_rule(&i.op, &a.0));
        let rule = rules.next().filter(|r| *r != AxisRule::Whole && !regroups && rules.all(|q| q == *r))?;
        let attrs = Self::with_whole_axis(i, p)?;
        let of = *self.lines.made(self.exprs, i, attrs, &reads).first()?;
        Some(Piece { of, here: if rule == AxisRule::Sum { vec![] } else { p.here.clone() }, ..p.clone() })
    }

    /// The value that `p` is a part of, with this name for its axis. `None` if nothing makes that.
    fn called(&self, p: &Piece, axis: &Name) -> Option<Id> {
        if p.axis == *axis {
            return Some(p.of);
        }
        let elem = self.exprs.get(p.of).elem.clone();
        self.exprs.find(Expr { op: "rename".into(), attrs: vec![p.axis.to_string(), axis.to_string()], reads: vec![p.of], result: 0, elem })
    }

    fn read(&self, v: &ValueName) -> Option<Id> {
        self.lines.values.get(v).copied()
    }

    /// The attributes of the line with the axis of the value in the place of those that its entries are along here.
    /// `None` if the line says something of these axes that it would not say of the whole one: the rows of an `update` have other
    /// numbers, and `rmsnorm_apply` divides by the size of the axis.
    fn with_whole_axis(i: &Instr, p: &Piece) -> Option<Vec<String>> {
        let all = attrs(i)?;
        let op = i.op.mnemonic();
        let is_here = |a: &str| p.here.iter().any(|(h, _)| h.as_str() == a);
        if !all.iter().any(|a| is_here(a.split_once('=').map_or(a, |(_, a)| a))) {
            return Some(all);
        }
        match (op, &p.here[..]) {
            ("matmul", _) => Some(all.into_iter().filter(|a| !is_here(a)).chain([p.axis.to_string()]).collect()),
            ("sum" | "sumsq", [_]) => {
                let whole = |a: String| if a.split_once('=').is_some_and(|(_, a)| is_here(a)) { format!("over={}", p.axis) } else { a };
                Some(all.into_iter().map(whole).collect())
            }
            _ => None,
        }
    }
}
