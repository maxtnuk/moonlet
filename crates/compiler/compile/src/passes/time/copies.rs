//! For each piece a copy of the lines, with a `cut` before and a `join` or a sum after them.

use super::forms::{Cut, Form, Forms, Given, Pieced, Read, Time};
use super::names::Names;
use super::order::{Key, Lines, When};
use super::rounds::inside;
use crate::error::LowerError;
use moonlet::ops::Kind;
use moonlet::types::OperandAxis;
use moonlet::{Attr, Axis, Digit, Instr, Layer, Name, Op, Operand, Placed, Size, Type, Value, ValueName};
use std::collections::{HashMap, HashSet};

/// `returns` are the values that are read after the lines, and `made` counts those in pieces.
pub(super) fn write(time: &Time, names: &mut Names, lines: &[Placed], returns: &[&ValueName], around: &Given, layer: Option<&Layer>, made: &mut usize) -> Result<Vec<Placed>, LowerError> {
    let forms = Forms::of(time, lines, around);
    *made += forms.pieces();
    let mut w = Writer { time, names, types: &forms.types, layer, out: Lines::default(), cut: HashMap::new(), grids: HashMap::new(), pieces: HashMap::new() };
    let first = forms.first();
    for (line, (p, form)) in lines.iter().zip(&forms.all).enumerate() {
        match &form.pieced {
            Some(x) => w.copies(line, p, form, x)?,
            None => {
                let late = first.get(&form.level).is_some_and(|f| *f < line);
                let when = if matches!(p.instr.op.kind(), Kind::Load { .. }) { When::Load(line) } else { When::At(Key { level: form.level, late, line, ..Key::default() }) };
                let new = inside(p, &forms.types, |body, returns, around, layer| write(time, w.names, body, returns, around, Some(layer), made))?;
                w.out.add(when, new);
            }
        }
    }
    let mut whole: HashSet<&ValueName> = returns.iter().copied().collect();
    for (p, form) in lines.iter().zip(&forms.all) {
        match &form.pieced {
            Some(x) => whole.extend(p.instr.op.inputs().into_iter().zip(&x.reads).filter(|(_, r)| **r != Read::Piece).map(|(v, _)| v)),
            None => whole.extend(p.instr.reads()),
        }
    }
    for (line, (p, form)) in lines.iter().zip(&forms.all).enumerate() {
        let Some(x) = &form.pieced else { continue };
        for (o, ty) in p.instr.outs().zip(&x.outs).filter(|(o, _)| whole.contains(&o.name)) {
            match time.cut_axis(ty) {
                Some(a) => w.join(o, &a.name)?,
                None => w.sum(o, |k| Key { part: 1, ..key(line, form, x, k) })?,
            }
        }
    }
    Ok(w.out.arranged(returns))
}

fn key(line: usize, form: &Form, x: &Pieced, k: usize) -> Key {
    Key { level: form.level, late: false, turn: k + x.hops, hops: x.hops, line, part: 0 }
}

fn read(name: &ValueName, ty: &Type) -> Operand {
    Operand { value: name.clone(), axes: ty.axes.iter().map(|a| OperandAxis { name: a.name.clone(), split: a.split.clone() }).collect() }
}

/// `ty` with the axes `new` in the place of `axis`.
fn with(ty: &Type, axis: &Name, new: Vec<(Name, usize, Vec<Digit>)>) -> Type {
    let one = |a: &Axis| if a.name == *axis { new.iter().map(|(name, size, split)| Axis { name: name.clone(), size: Size::Exact(*size), split: split.clone() }).collect() } else { vec![a.clone()] };
    Type { axes: ty.axes.iter().flat_map(one).collect(), ..ty.clone() }
}

/// Axis → its name and size in a piece.
type Renamed = HashMap<Name, (Name, usize)>;

fn renamed(a: &Attr, to: &Renamed) -> Attr {
    let name = |n: &Name| to.get(n).map_or_else(|| n.clone(), |t| t.0.clone());
    let all = |ns: &[Name]| ns.iter().map(name).collect::<Vec<_>>();
    match a {
        Attr::Axis(n) => Attr::Axis(name(n)),
        Attr::Axes(ns) => Attr::Axes(all(ns)),
        Attr::Renaming { from, to, range } => Attr::Renaming { from: name(from), to: name(to), range: range.clone() },
        Attr::Unflatten { from, to: parts } => Attr::Unflatten { from: name(from), to: parts.iter().map(|(n, k)| to.get(n).cloned().unwrap_or_else(|| (n.clone(), *k))).collect() },
        Attr::Flatten { from, to } => Attr::Flatten { from: all(from), to: name(to) },
        other => other.clone(),
    }
}

struct Writer<'a, 'n> {
    time: &'a Time<'a>,
    names: &'n mut Names,
    /// The types of the whole values, not of their pieces.
    types: &'a HashMap<ValueName, Type>,
    layer: Option<&'a Layer>,
    out: Lines,
    /// (value, axis, parts, piece) → its name
    cut: HashMap<(ValueName, Name, usize, usize), ValueName>,
    /// (value, axis, parts) → the axis taken apart into the parts of the devices and the cells of each.
    grids: HashMap<(ValueName, Name, usize), (ValueName, Type)>,
    pieces: HashMap<ValueName, Vec<ValueName>>,
}

impl Writer<'_, '_> {
    fn copies(&mut self, line: usize, p: &Placed, form: &Form, x: &Pieced) -> Result<(), LowerError> {
        for k in 0..self.time.pieces {
            let mut to = Renamed::new();
            let mut op = p.instr.op.clone();
            let inputs: Vec<ValueName> = op.inputs().into_iter().cloned().collect();
            for (n, (v, how)) in inputs.iter().zip(&x.reads).enumerate() {
                let (value, axis) = match how {
                    Read::Whole => continue,
                    Read::Piece => (self.pieces[v][k].clone(), None),
                    Read::Cut(c) => (self.piece_of(v, c, k)?, Some((c.axis.clone(), c.parts))),
                };
                let ty = &self.types[v];
                // the axis that the digit of the pieces is on
                let axis = axis.or_else(|| self.made_along(p, x, n, ty));
                op.operands_mut()[n].value = value;
                let Some((axis, parts)) = axis else { continue };
                let new = self.piece_axis(ty, &axis, parts, k);
                for a in op.operands_mut()[n].axes.iter_mut().filter(|a| a.name == axis) {
                    a.name = new.0.clone();
                }
                to.insert(axis, new);
            }
            let mut outs = vec![];
            for (o, ty) in p.instr.outs().zip(&x.outs) {
                let name = self.names.value(&o.name, &format!("i{k}"), self.layer);
                let ty = match self.time.cut_axis(ty) {
                    Some(a) => {
                        let axis = o.ty.axes.iter().find(|b| b.name == a.name).map_or(1, |b| self.time.parts(&b.split).unwrap_or(1));
                        let new = self.piece_axis(&o.ty, &a.name, axis, k);
                        to.insert(a.name.clone(), new.clone());
                        self.piece_type(&o.ty, &a.name, new)
                    }
                    None => o.ty.clone(),
                };
                self.pieces.entry(o.name.clone()).or_default().push(name.clone());
                outs.push(Value { name, ty });
            }
            let attrs = op.attrs().iter().map(|a| renamed(a, &to)).collect();
            let op = Op::of(op.def().clone(), op.operands().to_vec(), attrs)?;
            let id = self.names.copy(&p.binary, &p.instr.id, &format!("i{k}"));
            let out = outs.remove(0);
            let instr = Instr { id, op, out, more: outs, after: vec![], bodies: vec![] };
            self.out.add(When::At(key(line, form, x, k)), Placed { binary: p.binary.clone(), instr });
        }
        Ok(())
    }

    /// Of operand `n`, a piece that a line has made: the axis, and the parts that the devices make of it.
    fn made_along(&self, p: &Placed, x: &Pieced, n: usize, ty: &Type) -> Option<(Name, usize)> {
        // instructions without brackets keep the axes of what they read
        let mine = |split: &[Digit]| split.iter().any(|d| d.level == self.time.round);
        let axis = match x.op.written_axes().get(n) {
            Some(o) => o.axes.iter().find(|a| mine(&a.split)).map(|a| a.name.clone()),
            None => x.outs.first().and_then(|t| self.time.cut_axis(t)).map(|a| a.name.clone()),
        }?;
        debug_assert!(p.instr.op.inputs().len() > n);
        let split = &ty.axes.iter().find(|a| a.name == axis)?.split;
        Some((axis, self.time.parts(split)?))
    }

    /// The name and the size of `axis` in piece `k`.
    fn piece_axis(&mut self, ty: &Type, axis: &Name, parts: usize, k: usize) -> (Name, usize) {
        let cells = self.cells(ty, axis) / parts;
        let size = self.time.piece(cells, k).1 * parts;
        (self.names.axis(axis, "i", size), size)
    }

    fn cells(&self, ty: &Type, axis: &Name) -> usize {
        ty.axes.iter().find(|a| a.name == *axis).and_then(|a| a.size.cells()).expect("only axes with a size are cut")
    }

    fn piece_type(&self, ty: &Type, axis: &Name, (name, size): (Name, usize)) -> Type {
        with(ty, axis, vec![(name, size, split_of(ty, axis))])
    }

    fn line(&mut self, name: &str, operands: Vec<Operand>, attrs: Vec<Attr>, out: Value, when: When) -> Result<(), LowerError> {
        let op = Op::new(name, operands, attrs)?;
        let id = self.names.next(&self.time.leaf, "e", self.layer.cloned());
        let instr = Instr { id, op, out, more: vec![], after: vec![], bodies: vec![] };
        self.out.add(when, Placed { binary: self.time.leaf.clone(), instr });
        Ok(())
    }

    /// If the devices have parts of the axis, piece `k` has a piece of every part.
    fn piece_of(&mut self, v: &ValueName, c: &Cut, k: usize) -> Result<ValueName, LowerError> {
        let key = (v.clone(), c.axis.clone(), c.parts, k);
        if let Some(name) = self.cut.get(&key) {
            return Ok(name.clone());
        }
        let whole = self.types[v].clone();
        let new = self.piece_axis(&whole, &c.axis, c.parts, k);
        let each = self.cells(&whole, &c.axis) / c.parts;
        let (from, size) = self.time.piece(each, k);
        let ty = self.piece_type(&whole, &c.axis, new.clone());
        let name = self.names.value(v, &format!("i{k}"), self.layer);
        let made = Value { name: name.clone(), ty };
        if c.parts == 1 {
            let attrs = vec![Attr::Cut { from: c.axis.clone(), to: new.0, size }, Attr::Number(from as u64)];
            self.line("cut", vec![read(v, &whole)], attrs, made, When::Needed)?;
        } else {
            self.some_of_each_part(v, c, (from, size), new.0, made)?;
        }
        self.cut.insert(key, name.clone());
        Ok(name)
    }

    /// `size` entries of the part of every device, from its entry `from` on: `x[t]` → `x.q[t_c, t_q]` → `x.i0.r[t_c, t_r]` → `x.i0[t_i]`.
    fn some_of_each_part(&mut self, v: &ValueName, c: &Cut, (from, size): (usize, usize), to: Name, made: Value) -> Result<(), LowerError> {
        let part = self.names.axis(&c.axis, "c", c.parts);
        let own = self.names.axis(&c.axis, "q", self.cells(&self.types[v], &c.axis) / c.parts);
        let few = self.names.axis(&c.axis, "r", size);
        let (apart, grid_type) = self.grid(v, c, &part, &own)?;
        let some = Value { name: self.names.value(&made.name, "r", self.layer), ty: with(&grid_type, &own, vec![(few.clone(), size, vec![])]) };
        let attrs = vec![Attr::Cut { from: own, to: few.clone(), size }, Attr::Number(from as u64)];
        self.line("cut", vec![read(&apart, &grid_type)], attrs, some.clone(), When::Needed)?;
        let attrs = vec![Attr::Flatten { from: vec![part, few], to }];
        self.line("flatten", vec![read(&some.name, &some.ty)], attrs, made, When::Needed)
    }

    /// Written once for all pieces.
    fn grid(&mut self, v: &ValueName, c: &Cut, part: &Name, own: &Name) -> Result<(ValueName, Type), LowerError> {
        let key = (v.clone(), c.axis.clone(), c.parts);
        if let Some(g) = self.grids.get(&key) {
            return Ok(g.clone());
        }
        let whole = self.types[v].clone();
        let each = self.cells(&whole, &c.axis) / c.parts;
        let ty = with(&whole, &c.axis, vec![(part.clone(), c.parts, split_of(&whole, &c.axis)), (own.clone(), each, vec![])]);
        let made = self.names.value(v, "q", self.layer);
        let attrs = vec![Attr::Unflatten { from: c.axis.clone(), to: vec![(part.clone(), c.parts), (own.clone(), each)] }];
        self.line("unflatten", vec![read(v, &whole)], attrs, Value { name: made.clone(), ty: ty.clone() }, When::Needed)?;
        self.grids.insert(key, (made.clone(), ty.clone()));
        Ok((made, ty))
    }

    fn join(&mut self, o: &Value, axis: &Name) -> Result<(), LowerError> {
        let split = split_of(&o.ty, axis);
        let parts = self.time.parts(&split).unwrap_or(1);
        let each = self.cells(&o.ty, axis) / parts;
        let (mut from, mut reads) = (vec![], vec![]);
        let part = if parts > 1 { Some(self.names.axis(axis, "c", parts)) } else { None };
        for (k, piece) in self.pieces[&o.name].clone().into_iter().enumerate() {
            let new = self.piece_axis(&o.ty, axis, parts, k);
            let ty = self.piece_type(&o.ty, axis, new.clone());
            let Some(part) = &part else {
                from.push(new.0);
                reads.push(read(&piece, &ty));
                continue;
            };
            let size = self.time.piece(each, k).1;
            let few = self.names.axis(axis, "r", size);
            let some = Value { name: self.names.value(&piece, "q", self.layer), ty: with(&o.ty, axis, vec![(part.clone(), parts, split.clone()), (few.clone(), size, vec![])]) };
            let attrs = vec![Attr::Unflatten { from: new.0, to: vec![(part.clone(), parts), (few.clone(), size)] }];
            reads.push(read(&some.name, &some.ty));
            self.line("unflatten", vec![read(&piece, &ty)], attrs, some, When::Needed)?;
            from.push(few);
        }
        let Some(part) = part else {
            return self.line("join", reads, vec![Attr::Join { from, to: axis.clone() }], o.clone(), When::Needed);
        };
        let own = self.names.axis(axis, "q", each);
        let all = Value { name: self.names.value(&o.name, "q", self.layer), ty: with(&o.ty, axis, vec![(part.clone(), parts, split), (own.clone(), each, vec![])]) };
        self.line("join", reads, vec![Attr::Join { from, to: own.clone() }], all.clone(), When::Needed)?;
        self.line("flatten", vec![read(&all.name, &all.ty)], vec![Attr::Flatten { from: vec![part, own], to: axis.clone() }], o.clone(), When::Needed)
    }

    /// In the order in which the rounds of a loop would add.
    fn sum(&mut self, o: &Value, at: impl Fn(usize) -> Key) -> Result<(), LowerError> {
        let pieces = self.pieces[&o.name].clone();
        let mut so_far = pieces[0].clone();
        for (k, piece) in pieces.iter().enumerate().skip(1) {
            let name = if k + 1 == pieces.len() { o.name.clone() } else { self.names.value(&o.name, &format!("s{k}"), self.layer) };
            self.line("add", vec![read(&so_far, &o.ty), read(piece, &o.ty)], vec![], Value { name: name.clone(), ty: o.ty.clone() }, When::At(at(k)))?;
            so_far = name;
        }
        Ok(())
    }
}

fn split_of(ty: &Type, axis: &Name) -> Vec<Digit> {
    ty.axes.iter().find(|a| a.name == *axis).map_or(vec![], |a| a.split.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    /// The first of two pieces of 8 entries, and what makes it. If each chip has 4 of them, it is entries 0, 1, 4 and 5: some of each chip.
    #[test_case("", " ^", &[
        "chip:e2: cut x[t] t→t_i:4 from=0 → x.i0 : {t_i:4} f32 ^",
        "chip:e1_i0: silu x.i0[t_i] → y.i0 : {t_i:4} f32 ^",
    ]; "every device computes all of the piece")]
    #[test_case("/chip", "", &[
        "chip:e2: unflatten x[t] t→t_c:2,t_q:4 → x.q : {t_c:2, t_q:4} f32 ^",
        "chip:e3: cut x.q[t_c, t_q] t_q→t_r:2 from=0 → x.i0.r : {t_c:2, t_r:2} f32 ^",
        "chip:e4: flatten x.i0.r[t_c, t_r] t_c,t_r→t_i → x.i0 : {t_i:4} f32 ^",
        "chip:e1_i0: silu x.i0[t_i/chip] → y.i0 : {t_i:4/chip} f32",
    ]; "every device computes a part of the piece")]
    fn the_first_piece(split: &str, marks: &str, want: &[&str]) {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:8}} f32 ^\n  chip:e1: silu x[t{split}] → y : {{t:8{split}}} f32{marks}  after(chip:ld1)\n  return y\n");
        let s = System::parse("x", &text).unwrap_or_else(|e| panic!("{e}"));
        let (levels, mut names) = (s.levels().unwrap(), Names::of(&s));
        let time = Time::new(&s, &levels, "t", 2, false, &mut names).unwrap();
        let all = write(&time, &mut names, &s.program.instrs, &s.returns.iter().collect::<Vec<_>>(), &Given::default(), None, &mut 0).unwrap();
        let until = all.iter().position(|p| p.instr.op.mnemonic() == "silu").unwrap();
        let lines: Vec<String> = all[1..=until].iter().map(|p| p.to_string().split("  after").next().unwrap().to_string()).collect();
        assert_eq!(lines, want);
    }
}
