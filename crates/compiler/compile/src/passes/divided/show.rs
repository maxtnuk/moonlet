//! A divided program as a text for people.

use super::{Body, Divided, Step, Why};
use crate::passes::links::Stage;
use crate::table::{AxisId, Id, LevelId, ValueId};
use moonlet::{Operand, Size, Type};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Display, Formatter};

impl Divided {
    /// Which devices have a value, and why.
    fn place(&self, b: &Body, v: ValueId, f: &mut Formatter) -> fmt::Result {
        let p = b.values[v].place;
        let on = p.group.map_or("on all devices".to_string(), |g| format!("on {}", self.plan.group_name(g)));
        let why = match p.why {
            Why::Open => return Ok(()),
            Why::Layer(l) => format!("where layer {l} is"),
            Why::Reads(x) => format!("where {} is", b.values[x].name),
            Why::Readers => "only these read it".to_string(),
            Why::Several => "it is read in several places".to_string(),
            Why::Unread => "nothing reads it".to_string(),
            Why::Returned => "it is returned and no layer is needed for it".to_string(),
        };
        writeln!(f, "      {on}: {why}")
    }
}

fn layers_from(first: usize, count: usize) -> String {
    if count == 1 { format!("layer {first}") } else { format!("layers {first} to {}", first + count - 1) }
}

fn digits(all: &[moonlet::Digit]) -> String {
    all.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("·")
}

/// The axes of a type that are divided, and over what.
fn divisions(ty: &Type) -> Divisions {
    ty.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), digits(&a.split))).collect()
}

/// `x[tok, hidden/chip]` says how an operand is read; here is the same as a table.
fn read_as(x: &Operand) -> Divisions {
    x.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), digits(&a.split))).collect()
}

/// The axes that are divided, by name.
type Divisions = BTreeMap<String, String>;

impl Display for Divided {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let mut rules: BTreeMap<String, String> = BTreeMap::new();
        let mut used: BTreeSet<LevelId> = BTreeSet::new();
        self.plan.head(f)?;
        for id in self.bodies.ids() {
            let (b, function) = (&self.bodies[id], &self.plan.functions[id]);
            writeln!(f, "\n{}", function.name)?;
            let ty = |v: ValueId| self.type_of(&b.values[v]);
            let name = |v: ValueId| b.values[v].suffix.as_ref().map_or(b.values[v].name.to_string(), |s| format!("{}.{s}", b.values[v].name));
            let repeated = id.index() > 0;
            let place = |v: ValueId, f: &mut Formatter| self.place(b, v, f);
            // each is told where it is first needed
            let sent = |v: ValueId, layer: Option<usize>| b.sends.iter().filter(move |s| (s.value, s.layer) == (v, layer));
            for v in function.values.ids() {
                let of = divisions(&ty(v));
                let said: Vec<String> = of.iter().map(|(a, d)| format!("{a} over {d}")).collect();
                let why = match (repeated, said.is_empty()) {
                    (true, _) => "input, as where it is called".to_string(),
                    (false, true) => "input: the placement divides none of its axes".to_string(),
                    (false, false) => format!("input: the placement divides {}", said.join(", ")),
                };
                writeln!(f, "  {} : {}\n      {why}", name(v), ty(v))?;
                match b.steps.iter().find_map(|s| self.divided_entry(s, v)) {
                    Some(axis) if !repeated => writeln!(f, "      each device loads the entries for its own layers of {axis}")?,
                    _ => place(v, f)?,
                }
                for a in ty(v).axes.iter().filter(|_| !repeated) {
                    if let Size::PaddedUpTo { parts, .. } = a.size {
                        writeln!(f, "      the size of {} is known when the program starts: every device loads all entries, adds zeros up to a multiple of {parts}, and keeps its piece", a.name)?;
                    }
                    let Size::Padded { actual, to, .. } = a.size else { continue };
                    let mine = b.values[v].shape.axes.iter().filter(|x| self.plan.axes[x.axis].name == a.name);
                    let pieces: usize = mine.flat_map(|x| &x.digits).map(|d| self.plan.digits[*d].count).product();
                    writeln!(f, "      {actual} entries of {} do not make {pieces} equal pieces: every device loads all of them, adds zeros up to {to}, and keeps its piece", a.name)?;
                }
            }
            for s in &b.steps {
                let (op, reads, makes, part_of) = match s {
                    Step::Compute { op, reads, makes, part_of } => (op, reads, makes, part_of),
                    Step::Pad { from, makes } => {
                        let steps = b.values[*from].shape.paddings(&b.values[*makes].shape);
                        let axes: Vec<&str> = steps.iter().map(|(a, _)| self.plan.axes[*a].name.as_str()).collect();
                        writeln!(f, "  {} : {}", name(*makes), ty(*makes))?;
                        writeln!(f, "      {} is whole on every device, but {} is divided with padding where it is used next:", name(*from), axes.join(", "))?;
                        writeln!(f, "      every device adds the same zeros and keeps its piece")?;
                        place(*makes, f)?;
                        continue;
                    }
                    Step::Repeat { function, axis, layers, first, makes, loops, .. } => {
                        let (g, a) = (&self.plan.functions[*function].name, &self.plan.axes[*axis].name);
                        writeln!(f, "  {} : {}\n      {g}, {layers} times over {a}, from {}; every layer gives what it gets", name(*makes), ty(*makes), name(*first))?;
                        if self.plan.divides_layers(*axis) {
                            let mut start = 0;
                            for (k, n) in self.plan.layers.iter().flat_map(|l| l.blocks.iter().enumerate()).filter(|(_, n)| **n > 0) {
                                writeln!(f, "      {}: on {}", layers_from(start, *n), self.plan.group_name(k))?;
                                start += n;
                            }
                            for l in 0..layers - 1 {
                                for s in sent(*makes, Some(l)) {
                                    writeln!(f, "      layer {} reads the result of layer {l}: send from {} to {}", l + 1, self.plan.group_name(s.from), self.plan.group_name(s.to))?;
                                }
                            }
                        }
                        for r in loops {
                            writeln!(f, "      {}: written as loop {}", layers_from(r.first, r.count), r.number)?;
                        }
                        place(*makes, f)?;
                        continue;
                    }
                };
                if let Some(d) = op.def().definition() {
                    rules.insert(op.mnemonic().to_string(), d.to_string());
                }
                let outs: Vec<String> = makes.iter().map(|(v, _)| format!("{} : {}", name(*v), ty(*v))).collect();
                writeln!(f, "  {}\n      {op}", outs.join(", "))?;
                if let Some(p) = part_of {
                    writeln!(f, "      {p} needs all of an axis that is divided. So it is done in parts, and this is the first: a sum over the piece of each device")?;
                }
                let from: Vec<(String, Divisions)> = reads.iter().zip(op.operands()).map(|(v, x)| (name(*v), read_as(x))).collect();
                for (v, (n, now)) in reads.iter().zip(&from) {
                    let had = divisions(&ty(*v));
                    for (a, d) in now.iter().filter(|(a, _)| !had.contains_key(*a)) {
                        writeln!(f, "      {n} is whole on every device; only the piece {a}/{d} is read")?;
                    }
                }
                let mut quiet = true;
                for (v, partial) in makes {
                    let to = divisions(&ty(*v));
                    for (a, d) in &to {
                        quiet = false;
                        let whose = from.iter().find(|(_, x)| x.get(a) == Some(d)).map(|(n, _)| format!("{a} stays divided over {d}, as in {n}"));
                        // rename gives an axis another name
                        let other = || from.iter().find_map(|(n, x)| Some(format!("{a} is divided over {d}, as {} in {n}", x.iter().find(|(_, y)| *y == d)?.0)));
                        writeln!(f, "      {}", whose.or_else(other).unwrap_or_else(|| format!("{a} is divided over {d}")))?;
                    }
                    if !partial.is_empty() {
                        quiet = false;
                        let over = self.plan.names(partial);
                        let gone: Vec<&str> = from.iter().flat_map(|(_, x)| x.keys()).filter(|a| !to.contains_key(*a)).map(|a| a.as_str()).collect::<BTreeSet<_>>().into_iter().collect();
                        let order = self.links.reduction(&self.plan, partial).map_err(|_| fmt::Error)?;
                        used.extend(order.iter().map(|(l, _)| *l));
                        let step = |(l, stages): &(LevelId, &[Stage])| match stages.len() {
                            0 => self.plan.levels[*l].name.to_string(),
                            n => format!("{} in {n} stages", self.plan.levels[*l].name),
                        };
                        let steps: Vec<String> = order.iter().map(step).collect();
                        let why = if steps.len() > 1 { " (the inner level first)" } else { "" };
                        writeln!(f, "      {} is summed away but divided, so each device has a part of the sum (+{}): all_reduce over {}{why}", gone.join(", "), digits(&over), steps.join(", then "))?;
                        let part = |l: &LevelId| self.links.joint(*l).staged() && self.plan.digits.ids().any(|d| self.plan.digits[d].level == *l && !partial.contains(&d));
                        for (l, _) in order.iter().filter(|(l, _)| part(l)) {
                            writeln!(f, "      only a part of {} is added up. The IR has stages only for all of it, so this is one step over the links of the level", self.plan.levels[*l].name)?;
                        }
                    }
                }
                if quiet {
                    writeln!(f, "      nothing that it reads is divided")?;
                }
                place(makes[0].0, f)?;
            }
            for s in b.sends.iter().filter(|s| s.layer.is_none()) {
                writeln!(f, "  {} is on {}, and {} reads it too: send", name(s.value), self.plan.group_name(s.from), self.plan.group_name(s.to))?;
            }
            used.extend(b.sends.iter().map(|s| self.plan.crosses(s.from, s.to)));
            if !b.gathered.is_empty() {
                used.extend(b.gathered.iter().map(|(l, _)| *l));
                let steps: Vec<String> = b.gathered.iter().map(|(l, a)| format!("{} over {}", self.plan.axes[*a].name, self.plan.levels[*l].name)).collect();
                let axes: BTreeSet<AxisId> = b.gathered.iter().map(|(_, a)| *a).collect();
                let why = if steps.len() > axes.len() { " (the digit that counts least first, so that neighbouring pieces are joined)" } else { "" };
                writeln!(f, "  {} is returned, so it has to be whole: all_gather of {}{why}", name(b.returned), steps.join(", then "))?;
            }
            for a in &b.trimmed {
                writeln!(f, "  {} is padded in it, and the added cells do not belong to the result: trim", self.plan.axes[*a].name)?;
            }
            writeln!(f, "  return {}", name(b.returned))?;
        }
        if !used.is_empty() {
            writeln!(f, "\nlinks (stages: devices that are joined by faster links make their sums first)")?;
        }
        used.iter().try_for_each(|l| writeln!(f, "  {}: {}", self.plan.levels[*l].name, self.links.joint(*l).show()))?;
        if !rules.is_empty() {
            writeln!(f, "\nrules (keep: stays divided; sum: becomes a partial sum; whole: must not be divided; * without a rule: keep)")?;
        }
        rules.values().try_for_each(|r| writeln!(f, "  {r}"))
    }
}
