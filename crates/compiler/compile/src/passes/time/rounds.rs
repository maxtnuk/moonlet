//! The pieces as the rounds of loops. All lines between two places where the pieces have to be together are one loop.

use super::forms::{same_owner, Forms, Given, Pieced, Read, Time};
use super::names::Names;
use super::order::{Key, Lines, When};
use crate::error::LowerError;
use moonlet::ops::Kind;
use moonlet::types::{Body, Rounds};
use moonlet::{Attr, Instr, Layer, Name, Op, Operand, Placed, Size, Type, Value, ValueName};
use std::collections::{HashMap, HashSet};

/// A line that is done once. If it is a loop over layers, the lines of a layer become what `write` makes of them.
pub(super) fn inside(p: &Placed, types: &HashMap<ValueName, Type>, write: impl FnOnce(&[Placed], &[&ValueName], &Given, &Layer) -> Result<Vec<Placed>, LowerError>) -> Result<Placed, LowerError> {
    let (Kind::Loop { rounds, .. }, [body]) = (p.instr.op.kind(), &p.instr.bodies[..]) else { return Ok(p.clone()) };
    let mut around = Given(types.clone());
    around.0.extend(p.instr.carried().into_iter().map(|c| (c.name, c.ty)));
    let lines = write(&body.lines, &body.yields.iter().collect::<Vec<_>>(), &around, &Layer::Loop(rounds.name.clone()))?;
    let bodies = vec![Body { lines, yields: body.yields.clone() }];
    Ok(Placed { binary: p.binary.clone(), instr: Instr { bodies, ..p.instr.clone() } })
}

/// The lines with loops for all that can be done in pieces. `returns` are the values that are read after them, and `made` counts the lines.
pub(super) fn write(time: &Time, names: &mut Names, lines: &[Placed], returns: &[&ValueName], around: &Given, layer: Option<&Layer>, made: &mut usize) -> Result<Vec<Placed>, LowerError> {
    let forms = Forms::of(time, lines, around);
    *made += forms.pieces();
    let mut w = Writer { time, names, types: &forms.types, layer, out: Lines::default(), padded: HashMap::new() };
    let first = forms.first();
    // the lines of each loop: they are on the same devices
    let mut loops: Vec<(usize, Vec<usize>)> = vec![];
    for (line, (p, form)) in lines.iter().zip(&forms.all).enumerate() {
        if form.pieced.is_some() {
            let same = |l: &&mut (usize, Vec<usize>)| l.0 == form.level && same_owner(&lines[l.1[0]].instr.out.ty.owner, &p.instr.out.ty.owner);
            match loops.iter_mut().find(same) {
                Some(l) => l.1.push(line),
                None => loops.push((form.level, vec![line])),
            }
            continue;
        }
        let late = first.get(&form.level).is_some_and(|f| *f < line);
        let when = if matches!(p.instr.op.kind(), Kind::Load { .. }) { When::Load(line) } else { When::At(Key { level: form.level, late, line, ..Key::default() }) };
        let new = inside(p, &forms.types, |body, returns, around, layer| write(time, w.names, body, returns, around, Some(layer), made))?;
        w.out.add(when, new);
    }
    let mut readers: HashMap<&ValueName, Vec<usize>> = HashMap::new();
    for (line, p) in lines.iter().enumerate() {
        p.instr.reads().into_iter().for_each(|v| readers.entry(v).or_default().push(line));
    }
    loops.sort_by_key(|l| (l.0, l.1[0]));
    for (level, all) in loops {
        let within: HashSet<usize> = all.iter().copied().collect();
        let outside = |v: &ValueName| returns.contains(&v) || readers.get(v).is_some_and(|r| r.iter().any(|l| !within.contains(l)));
        let body: Vec<(&Placed, &Pieced)> = all.iter().filter_map(|l| Some((&lines[*l], forms.all[*l].pieced.as_ref()?))).collect();
        w.rounds(Key { level, line: all[0], ..Key::default() }, &body, outside)?;
    }
    Ok(w.out.arranged(returns))
}

struct Writer<'a, 'n> {
    time: &'a Time<'a>,
    names: &'n mut Names,
    types: &'a HashMap<ValueName, Type>,
    layer: Option<&'a Layer>,
    out: Lines,
    /// Values with the padding that the rounds need along an axis.
    padded: HashMap<(ValueName, Name), ValueName>,
}

impl Writer<'_, '_> {
    fn add(&mut self, series: &'static str, op: Op, mut outs: Vec<Value>, bodies: Vec<Body>, when: When) {
        let id = self.names.next(&self.time.leaf, series, self.layer.cloned());
        let out = outs.remove(0);
        self.out.add(when, Placed { binary: self.time.leaf.clone(), instr: Instr { id, op, out, more: outs, after: vec![], bodies } });
    }

    /// The value with an axis of this size, which is what the rounds can cut.
    fn pad(&mut self, v: &ValueName, axis: &Name, size: Size) -> Result<ValueName, LowerError> {
        let key = (v.clone(), axis.clone());
        let mut ty = self.types[v].clone();
        let Some(a) = ty.axes.iter_mut().find(|a| a.name == *axis && a.size != size) else { return Ok(v.clone()) };
        if let Some(name) = self.padded.get(&key) {
            return Ok(name.clone());
        }
        a.size = size;
        let resize = match size {
            Size::Padded { actual, to } => Attr::Resize { from: actual, to },
            Size::PaddedUpTo { max, parts } => Attr::ResizeUpTo { max, parts },
            _ => return Ok(v.clone()),
        };
        let name = self.names.value(v, "pad", self.layer);
        let op = Op::new("pad", vec![Operand { value: v.clone(), axes: vec![] }], vec![Attr::Axis(axis.clone()), resize])?;
        self.add("pd", op, vec![Value { name: name.clone(), ty }], vec![], When::Needed);
        self.padded.insert(key, name.clone());
        Ok(name)
    }

    /// One loop. `outside` says which values are read after it.
    fn rounds(&mut self, key: Key, all: &[(&Placed, &Pieced)], outside: impl Fn(&ValueName) -> bool) -> Result<(), LowerError> {
        let (mut body, mut results, mut yields) = (Lines::default(), vec![], vec![]);
        // values that have the name of the result of the loop get another one inside of it
        let mut inner: HashMap<&ValueName, ValueName> = HashMap::new();
        let used = all.iter().flat_map(|(p, _)| p.instr.outs()).any(|o| outside(&o.name));
        for (line, (p, x)) in all.iter().enumerate() {
            let mut op = x.op.clone();
            for (k, (v, how)) in p.instr.op.inputs().into_iter().zip(&x.reads).enumerate() {
                let name = match how {
                    Read::Whole => continue,
                    Read::Piece => inner.get(v).cloned().unwrap_or_else(|| v.clone()),
                    Read::Cut(c) => self.pad(v, &c.axis, c.size)?,
                };
                op.operands_mut()[k].value = name;
            }
            let mut outs = vec![];
            for (o, ty) in p.instr.outs().zip(&x.outs) {
                let mut name = o.name.clone();
                // a loop has a result, also if nobody reads it
                if outside(&o.name) || !used && results.is_empty() {
                    name = self.names.value(&o.name, self.time.round.clone().as_str(), self.layer);
                    inner.insert(&o.name, name.clone());
                    yields.push(name.clone());
                    results.push(self.result(o, ty)?);
                }
                outs.push(Value { name, ty: ty.clone() });
            }
            let out = outs.remove(0);
            let instr = Instr { id: p.instr.id.clone(), op, out, more: outs, after: vec![], bodies: vec![] };
            body.add(When::At(Key { line, ..Key::default() }), Placed { binary: p.binary.clone(), instr });
        }
        let body = Body { lines: body.arranged(&yields.iter().collect::<Vec<_>>()), yields };
        // nothing is gained by rounds that overlap if they only compute (LP8)
        let ahead = if body.lines.iter().any(|p| !p.communicates().is_empty()) { self.time.ahead } else { 0 };
        let rounds = Rounds { name: self.time.round.clone(), first: 0, count: self.time.pieces, ahead };
        let op = Op::new("loop", vec![], vec![Attr::Rounds(rounds), Attr::Carry(vec![])])?;
        self.add("lp", op, results, vec![body], When::At(key));
        Ok(())
    }

    /// The result of the loop for `o`, whose piece has the type `ty`. If the rounds needed padding, it is taken away after the loop.
    fn result(&mut self, o: &Value, ty: &Type) -> Result<Value, LowerError> {
        let Some(a) = self.time.cut_axis(ty).filter(|a| o.ty.axes.iter().any(|b| b.name == a.name && b.size != a.size)) else { return Ok(o.clone()) };
        let mut padded = Value { name: self.names.value(&o.name, "pad", self.layer), ty: o.ty.clone() };
        padded.ty.axes.iter_mut().filter(|b| b.name == a.name).for_each(|b| b.size = a.size);
        self.padded.insert((o.name.clone(), a.name.clone()), padded.name.clone());
        let op = Op::new("trim", vec![Operand { value: padded.name.clone(), axes: vec![] }], vec![Attr::Axis(a.name.clone())])?;
        self.add("tr", op, vec![o.clone()], vec![], When::Needed);
        Ok(padded)
    }
}
