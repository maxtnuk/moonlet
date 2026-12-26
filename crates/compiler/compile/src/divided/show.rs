use super::{Argument, Body, Divided, Gathering, Repeat, Returned, Run, Step, Why};
use crate::plan::links::Stage;
use crate::plan::shape::Extent;
use crate::plan::table::{AxisId, DigitId, FunctionId, LevelId, ValueId};
use moonlet::{counted, Name, Op, Operand, Size, Type};
use moonlet_utils::text::join;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Display, Formatter};

fn layers_from(first: usize, count: usize) -> String {
    if count == 1 { format!("layer {first}") } else { format!("layers {first} to {}", first + count - 1) }
}

/// Every divided axis → what it is divided over.
fn divisions(ty: &Type) -> BTreeMap<String, String> {
    ty.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), join(&a.split, "·"))).collect()
}

/// `x[tok, hidden/chip]` → `{hidden: chip}`
fn read_as(x: &Operand) -> BTreeMap<String, String> {
    x.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), join(&a.split, "·"))).collect()
}

impl Display for Divided {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let mut told = Told::default();
        self.plan.head(f)?;
        for id in self.bodies.ids() {
            let p = Part { ir: self, b: &self.bodies[id], id };
            writeln!(f, "\n{}", self.plan.functions[id].name)?;
            self.plan.functions[id].values.ids().try_for_each(|v| p.input(v, f))?;
            for s in &p.b.steps {
                p.step(s, &mut told, f)?;
            }
            p.end(&mut told, f)?;
        }
        if !told.levels.is_empty() {
            writeln!(f, "\nlinks (stages: devices that are joined by faster links make their sums first)")?;
        }
        told.levels.iter().try_for_each(|l| writeln!(f, "  {}: {}", self.plan.levels[*l].name, self.links.joint(*l).show()))?;
        if !told.rules.is_empty() {
            writeln!(f, "\nrules (keep: stays divided; sum: becomes a partial sum; whole: must not be divided; * without a rule: keep; linear: can read a partial sum)")?;
        }
        told.rules.values().try_for_each(|r| writeln!(f, "  {r}"))
    }
}

#[derive(Default)]
struct Told {
    /// The axis rules of the instructions that the text has, by their names.
    rules: BTreeMap<String, String>,
    /// The levels that something is sent or added up over.
    levels: BTreeSet<LevelId>,
}

struct Part<'a> {
    ir: &'a Divided,
    b: &'a Body,
    id: FunctionId,
}

impl Part<'_> {
    fn ty(&self, v: ValueId) -> Type {
        self.ir.type_of(&self.b.values[v])
    }

    fn name(&self, v: ValueId) -> String {
        let v = &self.b.values[v];
        v.suffix.as_ref().map_or(v.name.to_string(), |s| format!("{}.{s}", v.name))
    }

    fn axis(&self, a: AxisId) -> &Name {
        &self.ir.plan.axes[a].name
    }

    fn level(&self, l: LevelId) -> &Name {
        &self.ir.plan.levels[l].name
    }

    fn place(&self, v: ValueId, f: &mut Formatter) -> fmt::Result {
        let p = self.b.values[v].place;
        let on = p.group.map_or("on all devices".to_string(), |g| format!("on {}", self.ir.plan.group_name(g)));
        let why = match p.why {
            Why::Open => return Ok(()),
            Why::Layer(l) => format!("where layer {l} is"),
            Why::Reads(x) => format!("where {} is", self.b.values[x].name),
            Why::Readers => "only these read it".to_string(),
            Why::Several => "it is read in several places".to_string(),
            Why::Unread => "nothing reads it".to_string(),
            Why::Returned => "it is returned and no layer is needed for it".to_string(),
        };
        writeln!(f, "      {on}: {why}")
    }

    fn input(&self, v: ValueId, f: &mut Formatter) -> fmt::Result {
        let ty = self.ty(v);
        write!(f, "  {} : {ty}\n      ", self.name(v))?;
        if self.id != FunctionId::FIRST {
            writeln!(f, "input, as where it is called")?;
            return self.place(v, f);
        }
        let said: Vec<String> = divisions(&ty).iter().map(|(a, d)| format!("{a} over {d}")).collect();
        writeln!(f, "input: the placement divides {}", if said.is_empty() { "none of its axes".to_string() } else { said.join(", ") })?;
        match self.ir.stack(v).filter(|a| self.ir.plan.divides_layers(*a)) {
            Some(a) => writeln!(f, "      each device loads the entries for its own layers of {}", self.axis(a))?,
            None => self.place(v, f)?,
        }
        ty.axes.iter().try_for_each(|a| self.input_padding(v, a, f))
    }

    fn input_padding(&self, v: ValueId, a: &moonlet::Axis, f: &mut Formatter) -> fmt::Result {
        match a.size {
            Size::PaddedUpTo { parts, .. } => {
                writeln!(f, "      the size of {} is known when the program starts: zeros fill it up to a multiple of {parts}, and every device loads only the entries of its piece", a.name)
            }
            Size::Padded { actual, to, .. } => {
                let mine = self.b.values[v].shape.axes.iter().filter(|x| *self.axis(x.axis) == a.name);
                let pieces: usize = self.ir.plan.pieces(mine.flat_map(|x| &x.digits));
                writeln!(f, "      {actual} entries of {} do not make {pieces} equal pieces: zeros fill them up to {to}, and every device loads only the entries of its piece", a.name)
            }
            _ => Ok(()),
        }
    }

    fn step(&self, s: &Step, told: &mut Told, f: &mut Formatter) -> fmt::Result {
        let made = match s {
            Step::Pad { from, makes } => {
                self.pad(*from, *makes, f)?;
                *makes
            }
            Step::Gather { from, makes, how, asked } => {
                self.gather(*from, *makes, how, *asked, told, f)?;
                *makes
            }
            Step::Repeat(r) => {
                self.repeat(r, f)?;
                r.makes[0]
            }
            Step::Compute { op, reads, makes, part_of } => {
                self.compute(op, reads, makes, part_of.as_ref(), told, f)?;
                makes[0].0
            }
        };
        self.place(made, f)
    }

    fn pad(&self, from: ValueId, makes: ValueId, f: &mut Formatter) -> fmt::Result {
        let steps = self.b.values[from].shape.paddings(&self.b.values[makes].shape);
        let axes: Vec<&str> = steps.iter().map(|(a, _)| self.axis(*a).as_str()).collect();
        writeln!(f, "  {} : {}", self.name(makes), self.ty(makes))?;
        writeln!(f, "      {} is whole on every device, but {} is divided with padding where it is used next:", self.name(from), axes.join(", "))?;
        writeln!(f, "      every device adds the same zeros and keeps its piece")
    }

    fn gather(&self, from: ValueId, makes: ValueId, how: &Gathering, asked: Option<usize>, told: &mut Told, f: &mut Formatter) -> fmt::Result {
        told.levels.extend(how.levels.iter().map(|(l, _)| *l));
        writeln!(f, "  {} : {}", self.name(makes), self.ty(makes))?;
        let why = match asked.map(|k| &self.ir.plan.changes[k]) {
            Some(c) => format!("the placement says {}", self.ir.plan.change(c)),
            None => format!("the next step cannot read the pieces of {}", self.name(from)),
        };
        writeln!(f, "      {why}: {}", self.exchanges(how))?;
        how.trimmed.iter().try_for_each(|a| writeln!(f, "      {} is padded in it, and the added cells are not needed: trim", self.axis(*a)))
    }

    /// What is exchanged over each level, in the order in which that is done.
    fn exchanges(&self, how: &Gathering) -> String {
        if how.again.is_empty() {
            return format!("all_gather of {}", self.levels(how));
        }
        let one = |(l, a): &(LevelId, AxisId)| match how.again(*l, *a) {
            Some(to) => format!("all_to_all from {} to {} over {}", self.axis(*a), self.axis(to), self.level(*l)),
            None => format!("all_gather of {} over {}", self.axis(*a), self.level(*l)),
        };
        how.levels.iter().map(one).collect::<Vec<_>>().join(", then ")
    }

    /// `tok over chip, then tok over node`, and why in this order.
    fn levels(&self, how: &Gathering) -> String {
        let steps: Vec<String> = how.levels.iter().map(|(l, a)| format!("{} over {}", self.axis(*a), self.level(*l))).collect();
        let axes: BTreeSet<AxisId> = how.levels.iter().map(|(_, a)| *a).collect();
        let why = if steps.len() > axes.len() { " (the digit that counts least first, so that neighbouring pieces are joined)" } else { "" };
        format!("{}{why}", steps.join(", then "))
    }

    fn repeat(&self, r: &Repeat, f: &mut Formatter) -> fmt::Result {
        let Repeat { function, axis, layers, first, makes, loops, .. } = r;
        let plan = &self.ir.plan;
        let all: Vec<String> = r.results().map(|v| format!("{} : {}", self.name(v), self.ty(v))).collect();
        let from: Vec<String> = first.iter().map(|v| self.name(*v)).collect();
        writeln!(f, "  {}\n      {}, {layers} times over {}, from {}; every layer gives what it gets", all.join(", "), plan.functions[*function].name, self.axis(*axis), from.join(", "))?;
        r.joined.iter().try_for_each(|(_, v)| writeln!(f, "      {} has what every layer gives beyond that", self.name(*v)))?;
        for a in &r.others {
            if let Argument::Lookup(v) = a {
                writeln!(f, "      every layer looks up its entry of {}", self.name(*v))?;
            }
        }
        if plan.divides_layers(*axis) {
            let mut start = 0;
            for (k, n) in plan.layers.iter().flat_map(|l| l.blocks.iter().enumerate()).filter(|(_, n)| **n > 0) {
                writeln!(f, "      {}: on {}", layers_from(start, *n), plan.group_name(k))?;
                start += n;
            }
            for s in (0..layers - 1).flat_map(|l| self.b.sends.iter().filter(move |s| (s.value, s.layer) == (makes[0], Some(l)))) {
                let l = s.layer.unwrap_or_default();
                writeln!(f, "      layer {} reads the result of layer {l}: send from {} to {}", l + 1, plan.group_name(s.from), plan.group_name(s.to))?;
            }
        }
        loops.iter().try_for_each(|Run { first, count, number, .. }| writeln!(f, "      {}: written as loop {number}", layers_from(*first, *count)))
    }

    fn compute(&self, op: &Op, reads: &[ValueId], makes: &[(ValueId, Vec<DigitId>)], part_of: Option<&Name>, told: &mut Told, f: &mut Formatter) -> fmt::Result {
        if let Some(d) = op.def().definition() {
            told.rules.insert(op.mnemonic().to_string(), d.to_string());
        }
        let outs: Vec<String> = makes.iter().map(|(v, _)| format!("{} : {}", self.name(*v), self.ty(*v))).collect();
        writeln!(f, "  {}\n      {op}", outs.join(", "))?;
        if let Some(p) = part_of {
            writeln!(f, "      {p} needs all of an axis that is divided. So it is done in parts, and this is the first: a sum over the piece of each device")?;
        }
        let from: Vec<_> = reads.iter().zip(op.operands()).map(|(v, x)| (self.name(*v), read_as(x))).collect();
        for (v, (n, now)) in reads.iter().zip(&from) {
            let had = divisions(&self.ty(*v));
            for (a, d) in now.iter().filter(|(a, _)| !had.contains_key(*a)) {
                writeln!(f, "      {n} is whole on every device; only the piece {a}/{d} is read")?;
            }
        }
        for (v, partial) in makes {
            let to = divisions(&self.ty(*v));
            to.iter().try_for_each(|(a, d)| writeln!(f, "      {}", stays(&from, a, d)))?;
            if !partial.is_empty() {
                let gone: BTreeSet<&str> = from.iter().flat_map(|(_, x)| x.keys()).filter(|a| !to.contains_key(*a)).map(|a| a.as_str()).collect();
                self.reduction(&gone.into_iter().collect::<Vec<_>>().join(", "), partial, told, f)?;
            }
        }
        if makes.iter().all(|(v, partial)| partial.is_empty() && divisions(&self.ty(*v)).is_empty()) {
            writeln!(f, "      nothing that it reads is divided")?;
        }
        Ok(())
    }

    /// `gone`: the axes that are summed away.
    fn reduction(&self, gone: &str, partial: &[DigitId], told: &mut Told, f: &mut Formatter) -> fmt::Result {
        let plan = &self.ir.plan;
        let order = self.ir.links.reduction(plan, partial).map_err(|_| fmt::Error)?;
        told.levels.extend(order.iter().map(|(l, _)| *l));
        let step = |(l, stages): &(LevelId, &[Stage])| match stages.len() {
            0 => self.level(*l).to_string(),
            n => format!("{} in {}", self.level(*l), counted(n, "stage")),
        };
        let steps: Vec<String> = order.iter().map(step).collect();
        let why = if steps.len() > 1 { " (the inner level first)" } else { "" };
        writeln!(f, "      {gone} is summed away but divided, so each device has a part of the sum (+{}): all_reduce over {}{why}", join(plan.names(partial), "·"), steps.join(", then "))?;
        let part = |l: &LevelId| self.ir.links.joint(*l).staged() && plan.digits.ids().any(|d| plan.digits[d].level == *l && !partial.contains(&d));
        for (l, _) in order.iter().filter(|(l, _)| part(l)) {
            writeln!(f, "      only a part of {} is added up. The IR has stages only for all of it, so this is one step over the links of the level", self.level(*l))?;
        }
        Ok(())
    }

    fn end(&self, told: &mut Told, f: &mut Formatter) -> fmt::Result {
        let (b, plan) = (self.b, &self.ir.plan);
        for s in b.sends.iter().filter(|s| s.layer.is_none()) {
            writeln!(f, "  {} is on {}, and {} reads it too: send", self.name(s.value), plan.group_name(s.from), plan.group_name(s.to))?;
        }
        told.levels.extend(b.sends.iter().map(|s| plan.crosses(s.from, s.to)));
        for Returned { value, how, .. } in &b.returned {
            told.levels.extend(how.levels.iter().map(|(l, _)| *l));
            if !how.levels.is_empty() {
                writeln!(f, "  {} is returned, so it has to be whole: all_gather of {}", self.name(*value), self.levels(how))?;
            }
            let kept: Vec<&Extent> = b.values[*value].shape.divided().filter(|x| !how.levels.iter().any(|(_, a)| *a == x.axis)).collect();
            for x in kept {
                writeln!(f, "  {} is returned with {} divided over {}, as the placement says", self.name(*value), self.axis(x.axis), join(plan.names(&x.digits), "·"))?;
            }
            for a in &how.trimmed {
                writeln!(f, "  {} is padded in it, and the added cells do not belong to the result: trim", self.axis(*a))?;
            }
        }
        let names: Vec<String> = b.returned.iter().map(|r| r.name.to_string()).collect();
        writeln!(f, "  return {}", names.join(", "))
    }
}

/// Why the axis `a` of a result is divided over `d`. `from` says how the operands are read.
fn stays(from: &[(String, BTreeMap<String, String>)], a: &str, d: &str) -> String {
    if let Some((n, _)) = from.iter().find(|(_, x)| x.get(a).is_some_and(|y| y == d)) {
        return format!("{a} stays divided over {d}, as in {n}");
    }
    // rename gives an axis another name
    let other = from.iter().find_map(|(n, x)| Some((n, x.iter().find(|(_, y)| *y == d)?.0)));
    other.map_or(format!("{a} is divided over {d}"), |(n, b)| format!("{a} is divided over {d}, as {b} in {n}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, divided};

    #[test]
    fn one_layer_or_several() {
        assert_eq!((layers_from(3, 1), layers_from(3, 2)), ("layer 3".to_string(), "layers 3 to 4".to_string()));
    }

    #[test]
    fn what_is_gathered() {
        let d = divided(&context(2, 4, "  node,chip: h"), "f(x : {t:8, h:7}):\n  y = softmax(x, over=h)\n  return y\n");
        let want = "  x.whole1 : {t:8, h:7} f32 ^
      the next step cannot read the pieces of x: all_gather of h over chip, then h over node (the digit that counts least first, so that neighbouring pieces are joined)
      h is padded in it, and the added cells are not needed: trim
";
        assert!(d.to_string().contains(want), "{d}");
    }

    /// The operand that has the axis is named, and only if there is none one that has another axis over the same devices.
    #[test]
    fn why_an_axis_is_divided() {
        let of = |n: &str, a: &str| (n.to_string(), BTreeMap::from([(a.to_string(), "chip".to_string())]));
        let from = [of("x", "k"), of("y", "h")];
        assert_eq!(stays(&from, "h", "chip"), "h stays divided over chip, as in y");
        assert_eq!(stays(&from, "t", "chip"), "t is divided over chip, as k in x");
        assert_eq!(stays(&from, "h", "node"), "h is divided over node");
    }
}
