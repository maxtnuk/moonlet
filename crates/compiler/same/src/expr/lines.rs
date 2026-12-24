//! The lines of a system as expressions, whoever asks.

use super::{text, Expr, Exprs, Id};
use crate::Unclear;
use moonlet::ops::{InParts, Instructions, Kind, Regroup};
use moonlet::{Attr, Instr, Op, Placed, Size, ValueName};
use std::collections::HashMap;

/// What only moves pieces, or adds them up: the whole value stays the same.
pub(crate) const MOVES: [&str; 7] = ["all_reduce", "switch_reduce", "all_gather", "send", "copy", "pad", "trim"];

pub(crate) struct Lines {
    /// Instructions that are done in parts, by the name of the one that gives the result.
    pub(crate) parts: HashMap<&'static str, (&'static str, InParts)>,
    pub(crate) values: HashMap<ValueName, Id>,
}

impl Lines {
    pub(crate) fn new(known: &Instructions) -> Lines {
        let parts = known.names().into_iter().filter_map(|n| known.find(n)?.for_tools().parts.map(|p| (p.apply, (n, p)))).collect();
        Lines { parts, values: HashMap::new() }
    }

    pub(crate) fn read(&self, by: impl ToString, v: &ValueName) -> Result<Id, Unclear> {
        self.values.get(v).copied().ok_or_else(|| Unclear::Unread { at: by.to_string(), value: v.to_string() })
    }

    /// Notes what a line makes that computes, or that moves pieces. An error for every other line.
    pub(crate) fn step(&mut self, exprs: &mut Exprs, p: &Placed) -> Result<(), Unclear> {
        let i = &p.instr;
        let unknown = |what: String| Unclear::unknown(p.at(), what);
        match i.op.kind() {
            _ if MOVES.contains(&i.op.mnemonic()) => {
                let id = self.read(p.at(), &i.op.operands()[0].value)?;
                self.values.insert(i.out.name.clone(), id);
            }
            Kind::Compute => {
                let reads = i.op.operands().iter().map(|o| self.read(p.at(), &o.value)).collect::<Result<Vec<_>, _>>()?;
                let attrs = attrs(i).ok_or_else(|| unknown("a rename with a condition".into()))?;
                let made = self.made(exprs, i, attrs, &reads);
                self.values.extend(i.outs().map(|o| o.name.clone()).zip(made));
            }
            _ => return Err(unknown(format!("what {} does to a whole value", i.op.mnemonic()))),
        }
        Ok(())
    }

    /// The results of an instruction that computes, if it has these attributes and reads these.
    pub(crate) fn made(&self, exprs: &mut Exprs, i: &Instr, attrs: Vec<String>, reads: &[Id]) -> Vec<Id> {
        let each = i.outs().enumerate().map(|(result, o)| {
            let e = Expr { op: i.op.mnemonic().into(), attrs: attrs.clone(), reads: reads.to_vec(), result, elem: o.ty.elem.to_string() };
            let e = self.in_one(exprs, &i.op, &e).unwrap_or(e);
            exprs.add(e)
        });
        each.collect()
    }

    /// The instruction that this one is the last part of, if it reads the sum that belongs to it.
    fn in_one(&self, exprs: &Exprs, op: &Op, e: &Expr) -> Option<Expr> {
        let (whole, parts) = self.parts.get(op.mnemonic())?;
        let (sum, reads) = e.reads.split_last()?;
        let s = exprs.get(*sum);
        let fits = s.op == parts.sum && s.reads == reads && s.attrs[..] == e.attrs[..1.min(e.attrs.len())];
        fits.then(|| Expr { op: whole.to_string(), reads: reads.to_vec(), ..e.clone() })
    }
}

/// Without the padding, as [`super::model`] writes it.
fn size(s: Size) -> Option<String> {
    match s {
        Size::Exact(n) | Size::Padded { actual: n, .. } => Some(n.to_string()),
        Size::UpTo(max) | Size::PaddedUpTo { max, .. } => Some(format!("..{max}")),
        Size::Unknown => None,
    }
}

/// The attributes as [`super::model`] writes them. `None` for a rename with a condition.
pub(crate) fn attrs(i: &Instr) -> Option<Vec<String>> {
    let op = &i.op;
    Some(match op.attrs() {
        // nothing that it reads has the size
        [axis] if op.mnemonic() == "position" => vec![format!("axis={axis}"), format!("size={}", size(i.out.ty.axes.first()?.size)?)],
        [Attr::Axes(over)] if op.mnemonic() == "matmul" => text(over),
        [Attr::Axis(axis)] if ["lookup", "update"].contains(&op.mnemonic()) => vec![axis.to_string()],
        [Attr::Renaming { range: Some(_), .. }] => return None,
        [Attr::Cut { from, to, size }, Attr::Number(first)] => vec![from.to_string(), format!("{to}:{size}"), format!("from={first}")],
        [Attr::Join { from, to }] => from.iter().chain([to]).map(|a| a.to_string()).collect(),
        [attr] if let Some(Regroup { from, to }) = attr.regroup() => {
            let to = to.iter().map(|(a, n)| n.map_or(a.to_string(), |n| format!("{a}:{n}")));
            from.iter().map(|a| a.to_string()).chain(to).collect()
        }
        _ => op.named_attrs().map(|(k, a)| format!("{k}={a}")).collect(),
    })
}
