//! A value that is computed from a part of an axis at a time, as part of the value that the same lines make of the whole axis:
//!
//! ```text
//! cut x[t, h] t→a:2 from=0 → x0                 x0 is entries 0 and 1 of x
//! cut x[t, h] t→b:2 from=2 → x1
//! matmul x0[a, h], w[h, o] contract=h → y0      y0 is entries 0 and 1 of the product of x and w, which has another axis t
//! matmul x1[b, h], w[h, o] contract=h → y1
//! join y0[a, o], y1[b, o] a,b→t → y             all entries, so y is the product of x and w
//! ```
//!
//! This holds for an instruction that computes every entry of the axis by itself. That is what its definition says of an axis that devices may
//! divide with a result that is divided too, so this relies on nothing that a placement does not rely on. A softmax over the axis, a sum over
//! it, and numbers that count its entries end it, and so does anything that is not certain.

use super::Comparison;
use crate::expr::{Expr, Id, MOVES};
use moonlet::ops::AxisRule;
use moonlet::{Attr, Instr, Name, Type};

/// The entries `first..first + size` of an axis of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) of: Id,
    axis: Name,
    /// How many entries it has there.
    entries: usize,
    first: usize,
    size: usize,
    /// The name of the axis in the piece.
    here: Name,
}

fn has(ty: &Type, axis: &Name) -> bool {
    ty.axes.iter().any(|a| a.name == *axis)
}

impl Comparison<'_> {
    /// Notes of which value the results of a line are pieces. One with all entries is that value, unless the model has what the line says.
    pub(super) fn piece(&mut self, i: &Instr) {
        let ([out], op) = (&i.outs().collect::<Vec<_>>()[..], &i.op) else { return };
        let name = out.name.clone();
        let made = match (op.mnemonic(), op.attrs()) {
            (op, _) if MOVES.contains(&op) => self.piece_of(i, 0).cloned(),
            ("cut", [Attr::Cut { from, to, size }, Attr::Number(first)]) => self.cut(i, from, to, *size, *first),
            ("rename", [Attr::Renaming { from, to, range: None }]) if self.piece_of(i, 0).is_some_and(|p| p.here == *from) => {
                self.piece_of(i, 0).map(|p| Piece { here: to.clone(), ..p.clone() })
            }
            ("join", [Attr::Join { from, to }]) => self.joined(i, from, to).or_else(|| self.alone(i)),
            _ => self.alone(i),
        };
        // the name of the axis in the value is free
        let Some(p) = made.filter(|p| has(&out.ty, &p.here) && (p.here == p.axis || !has(&out.ty, &p.axis)) && out.ty.elem.dtype.adds()) else { return };
        if p.size == p.entries && !self.model.origins.contains_key(&self.lines.values[&name]) {
            let elem = out.ty.elem.to_string();
            let renamed = || Expr { op: "rename".into(), attrs: vec![p.axis.to_string(), p.here.to_string()], reads: vec![p.of], result: 0, elem };
            let whole = if p.here == p.axis { p.of } else { self.exprs.add(renamed()) };
            self.lines.values.insert(name.clone(), whole);
        }
        self.pieces.insert(name, p);
    }

    fn piece_of(&self, i: &Instr, k: usize) -> Option<&Piece> {
        self.pieces.get(&i.op.operands()[k].value)
    }

    fn cut(&self, i: &Instr, from: &Name, to: &Name, size: usize, first: u64) -> Option<Piece> {
        let read = &i.op.operands()[0].value;
        let entries = self.types.get(read)?.axes.iter().find(|a| a.name == *from)?.size.actual()?;
        Some(Piece { of: *self.lines.values.get(read)?, axis: from.clone(), entries, first: usize::try_from(first).ok()?, size, here: to.clone() })
    }

    /// Pieces that follow each other are one.
    fn joined(&self, i: &Instr, from: &[Name], to: &Name) -> Option<Piece> {
        let mut all: Option<Piece> = None;
        for (k, axis) in from.iter().enumerate() {
            let p = self.piece_of(i, k).filter(|p| p.here == *axis)?;
            all = Some(match all {
                None => Piece { here: to.clone(), ..p.clone() },
                Some(a) if (a.of, &a.axis, a.entries, a.first + a.size) == (p.of, &p.axis, p.entries, p.first) => Piece { size: a.size + p.size, ..a },
                Some(_) => return None,
            });
        }
        all
    }

    /// What the line makes of a piece, if it computes every entry of its axis by itself.
    fn alone(&mut self, i: &Instr) -> Option<Piece> {
        let operands = i.op.operands();
        let p = (0..operands.len()).find_map(|k| self.piece_of(i, k))?.clone();
        let mut reads = vec![];
        for (k, o) in operands.iter().enumerate() {
            let ty = self.types.get(&o.value)?;
            reads.push(match self.piece_of(i, k) {
                // the same entries
                Some(q) if has(ty, &p.here) => (Piece { of: p.of, ..q.clone() } == p).then_some(q.of)?,
                // the same for all entries, and without an axis that has their name
                _ if !has(ty, &p.here) && !has(ty, &p.axis) => self.lines.read("", &o.value).ok()?,
                _ => return None,
            });
        }
        let named = i.op.attrs().iter().filter_map(|a| a.regroup()).any(|r| r.from.contains(&&p.here) || r.to.iter().any(|(a, _)| **a == p.here));
        let alone = !named && i.op.def().definition()?.axis_rule(&i.op, &p.here) == AxisRule::Keep;
        let of = *self.lines.made(self.exprs, i, &reads).filter(|_| alone)?.first()?;
        Some(Piece { of, ..p })
    }
}
