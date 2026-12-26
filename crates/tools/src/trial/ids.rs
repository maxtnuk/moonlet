//! The inputs that are numbers of rows, and how large such a number can be.

use moonlet::{Instr, InstrId, Layer, Name, Rounds, Type, ValueName};
use moonlet::ops::Kind;
use moonlet_split::DeviceProgram;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ids {
    /// The rows of the table, without padding.
    pub rows: usize,
    /// No number is there twice, because `update` writes the rows.
    pub once: bool,
}

impl Ids {
    /// A row for every number between −1 and 1. If the rows must differ but there are more numbers than rows, they begin again.
    /// Four times −1 with 3 rows are `0 0 0 0`, and `0 2 1 0` if the rows must differ.
    pub fn numbers(self, drawn: &[f64]) -> Vec<f64> {
        // the largest number below 1 can be rounded up to n
        let below = |x: f64, n: usize| ((x + 1.0) / 2.0 * n as f64).floor().min(n as f64 - 1.0) as usize;
        if !self.once {
            return drawn.iter().map(|x| below(*x, self.rows) as f64).collect();
        }
        let mut left: Vec<usize> = vec![];
        let one = |x: &f64| {
            if left.is_empty() {
                left.extend(0..self.rows);
            }
            left.swap_remove(below(*x, left.len())) as f64
        };
        drawn.iter().map(one).collect()
    }

    /// For two tables: a smaller number is a row of both.
    pub fn and(self, other: Ids) -> Ids {
        Ids { rows: self.rows.min(other.rows), once: self.once || other.once }
    }
}

/// The program, the lines of the loops that the value is in, and its name. Two loops can use the same names.
type Key<'a> = (Option<&'a Name>, Vec<&'a InstrId>, &'a ValueName);

#[derive(Default)]
pub struct Origins<'a> {
    from: BTreeMap<Key<'a>, ComesFrom<'a>>,
    types: BTreeMap<Key<'a>, &'a Type>,
    /// For every `lookup` and `update`: the table, the numbers, the axis, and whether it is an `update`.
    tables: Vec<(Key<'a>, Key<'a>, &'a Name, bool)>,
}

enum ComesFrom<'a> {
    /// The names of the inputs. Several if every round of a loop loads another one.
    Inputs(Vec<String>),
    Value(Key<'a>),
}

impl<'a> Origins<'a> {
    pub fn of(programs: impl Iterator<Item = &'a DeviceProgram>) -> Origins<'a> {
        // the same line is in the programs of several devices, and says the same in all of them
        let mut origins = Origins::default();
        for (p, s) in programs.flat_map(|p| p.steps.iter().map(move |s| (p, s))) {
            origins.add(p, s.section.as_ref(), &mut vec![], &s.placed.instr);
        }
        origins
    }

    /// For all tables that an input is used for.
    ///
    /// An input can be padded, renamed, converted, gathered and sent on the way
    /// ([`cells_of`](moonlet::ops::ForTools::cells_of)). If anything else is computed from it, the numbers that arrive
    /// at the instruction are not those of the input, and nothing is known about them here.
    pub fn ids(&self) -> BTreeMap<String, Ids> {
        let mut all: BTreeMap<String, Ids> = BTreeMap::new();
        for (table, ids, axis, once) in &self.tables {
            let size = self.types.get(&self.find(table)).and_then(|t| t.axes.iter().find(|a| a.name == **axis)).and_then(|a| a.size.actual());
            for (rows, name) in size.into_iter().flat_map(|n| self.inputs(ids).iter().map(move |name| (n, name))) {
                let one = Ids { rows, once: *once };
                all.entry(name.clone()).and_modify(|n| *n = n.and(one)).or_insert(one);
            }
        }
        all
    }

    fn add(&mut self, p: &DeviceProgram, section: Option<&'a Name>, loops: &mut Vec<(&'a InstrId, &'a Rounds)>, i: &'a Instr) {
        let path = |loops: &[(&'a InstrId, &'a Rounds)]| loops.iter().map(|l| l.0).collect::<Vec<_>>();
        let here = |v: &'a ValueName| (section, path(loops), v);
        self.types.extend(i.outs().map(|o| (here(&o.name), &o.ty)));
        for (name, once) in [("lookup", false), ("update", true)] {
            if let Some(op) = i.op.computes(name) && let (Ok(axis), [table, ids, ..]) = (op.axis("axis"), op.operands()) {
                self.tables.push((here(&table.value), here(&ids.value), axis, once));
            }
        }
        let source = match i.op.kind() {
            // the sender of a move has lines of other programs, but no loads of them
            Kind::Load { source, .. } => {
                let of = loops.iter().find(|l| matches!(&source.layer, Some(Layer::Loop(n)) if *n == l.1.name)).map(|l| l.1);
                let each = of.map(|r| (r.first..r.first + r.count).map(|n| ValueName { layer: Some(n.into()), ..source.clone() }).collect());
                ComesFrom::Inputs(each.unwrap_or_else(|| vec![source.clone()]).iter().map(|v| p.input_name(v)).collect())
            }
            Kind::Send { x, .. } => ComesFrom::Value(here(x)),
            Kind::Move { x, from } => ComesFrom::Value((Some(from), vec![], x)),
            Kind::Loop { rounds, carry } => {
                let Some(body) = i.bodies.first() else { return };
                let firsts: Vec<_> = carry.iter().map(|c| (&c.name, here(&c.first))).collect();
                let results: Vec<_> = i.outs().map(|o| here(&o.name)).collect();
                loops.push((&i.id, rounds));
                self.from.extend(firsts.into_iter().map(|(v, first)| ((section, path(loops), v), ComesFrom::Value(first))));
                self.types.extend(carry.iter().zip(i.outs()).map(|(c, o)| ((section, path(loops), &c.name), &o.ty)));
                body.lines.iter().for_each(|l| self.add(p, section, loops, &l.instr));
                self.from.extend(results.into_iter().zip(&body.yields).map(|(r, v)| (r, ComesFrom::Value((section, path(loops), v)))));
                loops.pop();
                return;
            }
            _ => match i.op.def().for_tools().cells_of.and_then(|k| i.op.operands().get(k)) {
                Some(x) => ComesFrom::Value(here(&x.value)),
                None => return,
            },
        };
        self.from.insert(here(&i.out.name), source);
    }

    /// The key under which the value is known: it can be from outside of the loop that the line is in.
    fn find(&self, v: &Key<'a>) -> Key<'a> {
        let mut key = v.clone();
        while !self.types.contains_key(&key) && key.1.pop().is_some() {}
        key
    }

    /// The inputs whose cells the value has. Empty if anything was computed from them.
    fn inputs(&self, v: &Key<'a>) -> &[String] {
        let mut key = self.find(v);
        // a longer way would be a circle
        for _ in 0..=self.from.len() {
            match self.from.get(&key) {
                Some(ComesFrom::Inputs(names)) => return names,
                Some(ComesFrom::Value(k)) => key = self.find(k),
                None => return &[],
            }
        }
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(false, [-1.0; 4] => vec![0.0; 4]; "the same row")]
    #[test_case(true, [-1.0; 4] => vec![0.0, 2.0, 1.0, 0.0]; "other rows, until there are none")]
    #[test_case(false, [1f64.next_down(); 4] => vec![2.0; 4]; "the largest number is the last row")]
    fn numbers_of_3_rows(once: bool, drawn: [f64; 4]) -> Vec<f64> {
        Ids { rows: 3, once }.numbers(&drawn)
    }
}
