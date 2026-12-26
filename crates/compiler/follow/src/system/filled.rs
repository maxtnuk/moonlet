//! The cells of the values of a system for random inputs.
//!
//! ```text
//! x = [[0.7, -1.2], [2.1, 0.4]], w = [3.0, -0.6]
//! y = matmul x[tok, h], w[h] contract=h        [2.82, 6.06]
//! ```
//!
//! Only inputs get random numbers. If a run is followed from the values in the middle, these have the cells that the system computes for them,
//! because two of them can belong together: a value and twice that value.

use moonlet_same::{Expr, Id};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use crate::cells::{Cell, Cells, rounded, rounding};
use crate::cells::arith::{Budget, best, highest, largest, softmax, summed};
use crate::cells::number::{is_whole, number_of};
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::Program;
use crate::system::tables::Table;

/// Which numbers the inputs get. All of them have few digits, so that every type has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Size {
    Normal,
    /// No root and no logarithm of a negative number, and a softmax in which every cell counts.
    Positive,
    /// Such small numbers show an eps.
    Small,
    /// Such large numbers show a bound.
    Large,
    /// Every second input is large and the others are small, so that `maximum x, w` is not always x.
    Even,
    /// As `Even`, with the small inputs large and the large ones small.
    Odd,
    /// The largest cell of a line and a sum are negative too. In every second round every second input is positive, so that a product is negative.
    Negative,
}

impl Size {
    pub(crate) const ALL: [Size; 7] = [Size::Normal, Size::Positive, Size::Small, Size::Large, Size::Even, Size::Negative, Size::Odd];

    /// Whether a result can only be called equal if it was seen with these numbers. Not so for the negative ones: `max(x, 0)` is 0 everywhere then,
    /// and a right run would stay unclear. In [`Size::ALL`] they still come before the last needed ones, so that they are never skipped for want of
    /// steps in a run that is called equal.
    pub(crate) fn needed(self) -> bool {
        self != Size::Negative
    }

    pub(crate) fn text(self) -> &'static str {
        match self {
            Size::Normal => "random inputs that follow makes",
            Size::Positive => "random inputs between 0 and 1 that follow makes",
            Size::Small => "random inputs near 0.001 that follow makes",
            Size::Large => "random inputs near 1000 that follow makes",
            Size::Even | Size::Odd => "random inputs that follow makes, of which some are large and others small",
            Size::Negative => "negative random inputs that follow makes",
        }
    }
}

/// Numbers that look random, and are the same each time. A set has no more than 2²⁰ cells of an input.
fn random(id: Id, set: usize, k: usize) -> u64 {
    let mut x = ((id as u64) << 32) + ((set as u64) << 20) + k as u64 + 1;
    for _ in 0..3 {
        x = (x ^ (x >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    x >> 20
}

pub(crate) struct Filled<'a> {
    program: &'a Program,
    size: Size,
    /// How many sets of this size came before. Each round has other numbers.
    round: usize,
    /// The number that every input without axes gets, instead of a random one.
    number: Option<f64>,
    /// Whole numbers that these inputs get, instead of random ones.
    had: Option<&'a BTreeMap<Id, (String, Table)>>,
    budget: &'a Budget,
    /// `None` for those that cannot be computed.
    values: RefCell<HashMap<Id, Option<Table>>>,
}

/// So many sets of whole numbers are tried, to see whether a run is right for any of them.
const TRIED: usize = 64;

/// Everything that `from` needs, itself included, in the order of the numbers.
pub(crate) fn needed(from: usize, reads: impl Fn(usize) -> Vec<usize>) -> BTreeSet<usize> {
    let (mut all, mut next) = (BTreeSet::new(), vec![from]);
    while let Some(k) = next.pop() {
        if all.insert(k) {
            next.extend(reads(k));
        }
    }
    all
}

impl<'a> Filled<'a> {
    pub(crate) fn new(program: &'a Program, (size, round): (Size, usize), number: Option<f64>, budget: &'a Budget) -> Filled<'a> {
        Filled { program, size, round, number, had: None, budget, values: RefCell::new(HashMap::new()) }
    }

    pub(crate) fn with_numbers(self, had: &'a BTreeMap<Id, (String, Table)>) -> Filled<'a> {
        Filled { had: Some(had), ..self }
    }

    /// All numbers that these inputs can have together. `None` if these are too many.
    pub(crate) fn all_numbers(&self, inputs: &[Id]) -> Option<Vec<BTreeMap<Id, (String, Table)>>> {
        let mut all = vec![BTreeMap::new()];
        for id in inputs {
            let axes: Vec<(String, usize)> = self.program.axes(*id).into_iter().map(|(a, n)| (a.to_string(), n)).collect();
            let (shape, rows) = (axes.iter().map(|a| a.1).collect::<Vec<_>>(), self.rows(*id));
            let mut each = vec![vec![]];
            for _ in 0..shape.iter().product() {
                each = each.into_iter().flat_map(|c: Vec<Cell>| (0..rows).map(move |n| [&c[..], &[(n as f64, 0.0)]].concat())).collect();
                if each.len() * all.len() > TRIED {
                    return None;
                }
            }
            // an update of one row twice has no value
            let once = self.with_rows_of(*id).any(|e| e.op == "update" && e.reads[1] == *id);
            each.retain(|c| !once || c.iter().enumerate().all(|(k, n)| !c[..k].contains(n)));
            let with = |before: BTreeMap<Id, (String, Table)>| {
                let table = |cells: &Vec<Cell>| Table { axes: axes.clone(), cells: Cells::of(shape.clone(), cells.clone()) };
                each.iter().map(|c| before.clone().into_iter().chain([(*id, (String::new(), table(c)))]).collect()).collect::<Vec<_>>()
            };
            all = all.into_iter().flat_map(with).collect();
        }
        Some(all)
    }

    pub(crate) fn piece(&self, p: &Piece) -> Option<Cells> {
        if !p.sums.is_empty() {
            return None;
        }
        let all = self.program.whole.all();
        for id in needed(p.of, |id| if self.values.borrow().contains_key(&id) { vec![] } else { all[id].reads.clone() }) {
            if !self.values.borrow().contains_key(&id) {
                let made = self.value(id, &all[id]);
                self.values.borrow_mut().insert(id, made);
            }
        }
        self.budget.take(p.shape().iter().product())?;
        self.values.borrow().get(&p.of)?.as_ref()?.piece(p, &p.shape())
    }

    /// The lines that read or write rows of a table whose numbers this input says.
    fn with_rows_of(&self, id: Id) -> impl Iterator<Item = &'a Expr> {
        let all = self.program.whole.all();
        all.iter().filter(move |e| matches!(e.op.as_str(), "lookup" | "update") && needed(e.reads[1], |k| all[k].reads.clone()).contains(&id))
    }

    /// How many rows the smallest table has in which this input says the row. 4 if it says none.
    fn rows(&self, id: Id) -> usize {
        let size = |e: &Expr| self.program.axes(e.reads[0]).into_iter().find(|(a, _)| *a == e.attrs[0]).map(|a| a.1);
        self.with_rows_of(id).filter_map(size).min().unwrap_or(4)
    }

    fn random(&self, id: Id, k: usize) -> u64 {
        random(id, self.round * Size::ALL.len() + self.size as usize, k)
    }

    /// The numbers at which a mistake shows first: the last row, the first one, and those around each bound. `clamp_max ids by=3` and one by 2 differ
    /// only from 3 on. A number that the tables do not have is there only if every table is read behind a bound.
    fn ends(&self, id: Id, rows: usize) -> Vec<usize> {
        let all = self.program.whole.all();
        // the operations with a number between this input and a value, the first one first. `None` if there are others
        let steps = |mut at: Id| {
            let mut steps = vec![];
            while at != id {
                let e = &all[at];
                let by = number_of(&e.attrs, "by").filter(|_| matches!(e.op.as_str(), "offset" | "scale" | "clamp_min" | "clamp_max"))?;
                steps.push((e.op.as_str(), by));
                at = e.reads[0];
            }
            steps.reverse();
            Some(steps)
        };
        let value = |steps: &[(&str, f64)], n: f64| steps.iter().fold(n, |n, (op, by)| match *op {
            "offset" => n + by,
            "scale" => n * by,
            "clamp_min" => n.max(*by),
            _ => n.min(*by),
        });
        let lookups: Vec<_> = self.with_rows_of(id).map(|e| {
            let size = self.program.axes(e.reads[0]).into_iter().find(|(a, _)| *a == e.attrs[0]).map_or(0, |a| a.1);
            (steps(e.reads[1]), size as f64)
        }).collect();
        let there = |n: f64| n >= 0.0 && ((n as usize) < rows || lookups.iter().all(|(steps, size)| steps.as_ref().is_some_and(|s| (0.0..*size).contains(&value(s, n)))));
        let bounds = all.iter().enumerate().filter(|(_, e)| matches!(e.op.as_str(), "clamp_min" | "clamp_max")).filter_map(|(k, _)| {
            let steps = steps(k)?;
            let ((_, bound), before) = steps.split_last()?;
            // the number of the input that comes to this bound
            Some(before.iter().rev().fold(*bound, |n, (op, by)| match *op {
                "offset" => n - by,
                "scale" => (n / by).floor(),
                _ => n,
            }))
        });
        let mut ends = vec![rows - 1, 0];
        for n in bounds.flat_map(|n| [n, n + 1.0, n - 1.0]).filter(|n| n.is_finite() && there(*n)) {
            if !ends.contains(&(n as usize)) {
                ends.push(n as usize);
            }
        }
        ends.dedup();
        ends
    }

    /// Numbers of rows. For some sizes without the last ones, so that a row that is one off is there too. For sizes that are needed first the ends, and
    /// then all others from the last one on, if there are enough cells: a rank that has the rows up to 8 and looks up those up to 7 is right for all others.
    fn whole(&self, id: Id, n: usize) -> Vec<usize> {
        let rows = self.rows(id);
        // an update of one row twice has no value
        if matches!(self.size, Size::Normal | Size::Small | Size::Negative) && self.with_rows_of(id).any(|e| e.op == "update") {
            let mut order: Vec<usize> = (0..rows).collect();
            order.sort_by_key(|k| self.random(id, *k));
            return order.into_iter().cycle().take(n).collect();
        }
        let before = 4 * n * self.round + match self.size {
            Size::Normal | Size::Small | Size::Negative => return (0..n).map(|k| self.random(id, k) as usize % (rows - rows / 4)).collect(),
            Size::Positive => 0,
            Size::Large => n,
            Size::Even => 2 * n,
            Size::Odd => 3 * n,
        };
        // in another order for each input
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|k| self.random(id, *k));
        let ends = self.ends(id, rows);
        let rest = (0..rows).rev().filter(|k| !ends.contains(k));
        let these: Vec<usize> = ends.iter().copied().chain(rest).cycle().skip(before).take(n).collect();
        order.into_iter().map(|k| these[k]).collect()
    }

    fn input(&self, id: Id, e: &Expr, shape: &[usize]) -> Option<Cells> {
        self.budget.take(shape.iter().product())?;
        let mut k = 0;
        let mut next = || {
            k += 1;
            self.random(id, k)
        };
        if self.program.truths.contains(&id) {
            // mostly 1 or mostly 0: a mask that hides all of a row gives no number
            let many = self.round.is_multiple_of(2);
            return Cells::new(shape, |_| (f64::from(next().is_multiple_of(4) != many), 0.0));
        }
        if is_whole(&e.elem) {
            return Some(Cells::of(shape.to_vec(), self.whole(id, shape.iter().product()).into_iter().map(|n| (n as f64, 0.0)).collect()));
        }
        if !matches!(e.elem.as_str(), "f64" | "f32" | "bf16" | "f16") || e.elem == "f16" && !matches!(self.size, Size::Normal | Size::Positive) {
            return None;
        }
        let second = self.program.whole.all()[..id].iter().filter(|e| e.op == "input").count() % 2 == 1;
        // mostly a scale or a temperature, and max(x ⊙ n) is max(x) ⊙ n only if n is not negative
        let alone = shape.is_empty();
        if let Some(n) = self.number.filter(|_| alone) {
            return Some(Cells::of(vec![], vec![(n, 0.0)]));
        }
        Cells::new(shape, |_| {
            let n = next();
            let v = (16 + n % 240) as f64 / 64.0;
            let negative = match self.size {
                Size::Positive => false,
                Size::Negative => !second || self.round.is_multiple_of(2),
                _ => n >> 10 & 1 == 1,
            };
            let v = if negative && !alone { -v } else { v };
            (match self.size {
                Size::Small => v / 1024.0,
                Size::Large => v * 1024.0,
                Size::Positive => v / 8.0,
                Size::Even | Size::Odd => if second == (self.size == Size::Odd) { v * 32.0 } else { v / 32.0 },
                Size::Negative => if (self.round / 2).is_multiple_of(2) { v * 4.0 } else { v },
                Size::Normal => v,
            }, 0.0)
        })
    }

    fn value(&self, id: Id, e: &Expr) -> Option<Table> {
        if let Some((_, table)) = self.had.and_then(|had| had.get(&id)) {
            return Some(table.clone());
        }
        let axes: Vec<(String, usize)> = self.program.axes(id).into_iter().map(|(a, n)| (a.to_string(), n)).collect();
        let cells = self.cells(id, e, &axes)?;
        Some(Table { axes, cells: cells.put(&e.elem)? })
    }

    fn cells(&self, id: Id, e: &Expr, axes: &[(String, usize)]) -> Option<Cells> {
        let digit = rounding(&e.elem)?;
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let values = self.values.borrow();
        let table = |k: usize| values.get(e.reads.get(k)?)?.as_ref();
        // with the axes of the result, and one cell along those that it does not have
        let read = |k: usize| {
            let t = table(k)?;
            let own: Vec<usize> = axes.iter().map(|(a, n)| if t.axes.iter().any(|(b, _)| a == b) { *n } else { 1 }).collect();
            self.budget.take(own.iter().product())?;
            Cells::new(&own, |i| t.named(axes, &i))
        };
        let text = |name: &str| e.attrs.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
        let by = |name: &str| number_of(&e.attrs, name);
        let one = |n: f64| Cells::text(n, digit);
        let along = |t: &Table, axis: &str| t.axes.iter().position(|(a, _)| a == axis);
        // the axes of a table in the order of the result, if one of them is gone or stays in its place
        let sorted = |made: Cells, own: Vec<(String, usize)>| {
            let t = Table { axes: own, cells: made };
            Cells::new(&shape, |i| t.named(axes, &i))
        };
        match (e.op.as_str(), e.reads.len()) {
            ("input", 0) => self.input(id, e, &shape),
            ("position", 0) => Cells::new(&shape, |i| (i[0] as f64, 0.0)),
            ("mul" | "add" | "sub" | "div" | "maximum" | "minimum", 2) => read(0)?.both_within(&e.op, digit, &shape, &read(1)?, self.budget),
            ("scale", 1) => read(0)?.both_within("mul", digit, &shape, &one(by("by")?), self.budget),
            ("offset", 1) => read(0)?.both_within("add", digit, &shape, &one(by("by")?), self.budget),
            ("clamp_min", 1) => read(0)?.both_within("maximum", digit, &shape, &one(by("by")?), self.budget),
            ("clamp_max", 1) => read(0)?.both_within("minimum", digit, &shape, &one(by("by")?), self.budget),
            ("convert", 1) if is_whole(&e.elem) && !is_whole(&self.program.whole.all()[e.reads[0]].elem) => None,
            ("convert" | "silu" | "sqrt" | "exp" | "log" | "erf" | "reciprocal" | "cos" | "sin", 1) => read(0)?.both_within(&e.op, digit, &shape, &one(0.0), self.budget),
            ("matmul", 2) => self.product(e, axes, [table(0)?, table(1)?], digit),
            ("sum" | "sumsq" | "amax", 1) => {
                let t = table(0)?;
                let dim = along(t, text("over")?)?;
                let squares = if e.op == "sumsq" { Some(t.cells.both_within("mul", digit, &t.cells.shape, &t.cells, self.budget)?) } else { None };
                let made = squares.as_ref().unwrap_or(&t.cells).lines(dim, self.budget, |l| Some(vec![if e.op == "amax" { largest(l)? } else { summed(l, digit) }]))?;
                let mut own = t.axes.clone();
                own[dim].1 = 1;
                sorted(made, own)
            }
            ("topk", 1) => {
                let (t, (name, k)) = (table(0)?, text("k")?.split_once(':')?);
                let (dim, k) = (along(t, text("over")?)?, k.parse().ok()?);
                let made = t.cells.lines(dim, self.budget, |l| if e.result == 0 { highest(l, k) } else { best(l, k) })?;
                let mut own = t.axes.clone();
                own[dim] = (name.to_string(), k);
                sorted(made, own)
            }
            ("cut" | "join", _) => {
                self.budget.take(shape.iter().product())?;
                Table::cut_or_joined(e, axes, &(0..e.reads.len()).map(table).collect::<Option<Vec<_>>>()?)
            }
            ("softmax" | "rmsnorm", 1) => {
                let t = table(0)?;
                let eps = if e.op == "rmsnorm" { by("eps")? } else { 0.0 };
                let made = t.cells.lines(along(t, text("over")?)?, self.budget, |l| if e.op == "softmax" { Some(softmax(l, digit)) } else { rmsnorm(l, eps, digit) })?;
                sorted(made, t.axes.clone())
            }
            ("rotate_half", 1) => {
                let axis = text("axis")?;
                rotated(&read(0)?, &shape, axes.iter().position(|(a, _)| a == axis)?)
            }
            ("causal_inf" | "causal_zero", 3) => {
                let (x, pos, t) = (read(0)?, read(1)?, read(2)?);
                let hidden = if e.op == "causal_inf" { f64::NEG_INFINITY } else { 0.0 };
                Cells::new(&shape, |i| if t.at(&i).0 > pos.at(&i).0 { (hidden, 0.0) } else { x.at(&i) })
            }
            ("lookup", 2) => {
                let (t, ids) = (table(0)?, table(1)?);
                let dim = along(t, e.attrs.first()?)?;
                if t.axes.iter().any(|a| ids.axes.iter().any(|b| a.0 == b.0)) {
                    return self.looked_up_in_each(t, ids, dim, axes);
                }
                let mut own = t.axes.clone();
                own.splice(dim..=dim, ids.axes.iter().cloned());
                sorted(t.cells.taken(dim, &ids.cells, self.budget)?, own)
            }
            ("update", 3) => {
                let (t, ids, x) = (table(0)?, table(1)?, table(2)?);
                let dim = along(t, e.attrs.first()?)?;
                if t.axes.iter().any(|a| ids.axes.iter().any(|b| a.0 == b.0)) {
                    return None;
                }
                let mut own = t.axes.clone();
                own.splice(dim..=dim, ids.axes.iter().cloned());
                let from = Cells::new(&own.iter().map(|a| a.1).collect::<Vec<_>>(), |i| x.named(&own, &i))?;
                sorted(t.cells.with_rows(dim, &ids.cells, &from, false, digit, self.budget)?, t.axes.clone())
            }
            // the same cells under other names
            ("rename" | "flatten" | "unflatten" | "select", 1) => {
                let own = Piece { of: id, dims: axes.iter().map(|(a, n)| Digit::all(a, *n)).collect(), fixed: Default::default(), sums: vec![] };
                let there = self.program.alike(vec![own]).into_iter().find(|p| p.of == e.reads[0])?;
                self.budget.take(shape.iter().product())?;
                table(0)?.piece(&there, &shape)
            }
            _ => None,
        }
    }

    /// `None` if the axes that the result does not have are not those that the line sums over.
    fn product(&self, e: &Expr, axes: &[(String, usize)], [x, y]: [&Table; 2], digit: f64) -> Option<Cells> {
        let mut names: Vec<&String> = axes.iter().map(|a| &a.0).collect();
        x.axes.iter().chain(&y.axes).for_each(|(a, _)| if !names.contains(&a) { names.push(a) });
        let summed = &names[axes.len()..];
        if summed.len() != e.attrs.len() || !summed.iter().all(|n| e.attrs.contains(n)) {
            return None;
        }
        let labels = |t: &Table| t.axes.iter().map(|(a, _)| names.iter().position(|n| *n == a).expect("all names are there")).collect::<Vec<_>>();
        let out: Vec<usize> = (0..axes.len()).collect();
        Cells::product((&x.cells, &labels(x)), (&y.cells, &labels(y)), &out, digit, self.budget)
    }

    /// A lookup in which the table and the numbers have an axis `b` in common: `y[b, q] = t[b, ids[b, q]]`. `dim` is the dimension of the rows.
    fn looked_up_in_each(&self, t: &Table, ids: &Table, dim: usize, axes: &[(String, usize)]) -> Option<Cells> {
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        self.budget.take(shape.iter().product())?;
        let is_row = |c: &Cell| c.1 == 0.0 && c.0.fract() == 0.0 && c.0 >= 0.0 && c.0 < t.axes[dim].1 as f64;
        ids.cells.cells.iter().all(is_row).then_some(())?;
        Cells::new(&shape, |i| {
            let row = ids.named(axes, &i).0 as usize;
            let own = |(a, _): &(String, usize)| axes.iter().position(|(b, _)| a == b).map_or(0, |k| i[k]);
            t.cells.at(&t.axes.iter().enumerate().map(|(k, a)| if k == dim { row } else { own(a) }).collect::<Vec<_>>())
        })
    }
}

/// `[1, 2, 3, 4]` is `[-3, -4, 1, 2]`.
fn rotated(x: &Cells, shape: &[usize], dim: usize) -> Option<Cells> {
    let half = shape[dim] / 2;
    Cells::new(shape, |mut i| {
        let first = i[dim] < half;
        i[dim] = if first { i[dim] + half } else { i[dim] - half };
        let (v, off) = x.at(&i);
        (if first { -v } else { v }, off)
    })
}

fn rmsnorm(line: &[(f64, f64)], eps: f64, digit: f64) -> Option<Vec<(f64, f64)>> {
    let of = |op: &str, x, y| crate::cells::arith::cell(op, digit, x, y);
    let squares: Vec<_> = line.iter().map(|c| of("mul", *c, *c)).collect::<Option<_>>()?;
    let mean = of("div", summed(&squares, digit), (line.len() as f64, 0.0))?;
    let root = of("sqrt", of("add", mean, (eps, rounded(eps, digit)))?, (0.0, 0.0))?;
    line.iter().map(|c| of("div", *c, root)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const HEAD: &str = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {t:2, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, f:3} f32 ^\n  chip:ld3: load ids ← ext → ids : {q:3} i64 ^\n";

    /// The inputs and the value `y` of a system.
    fn made(line: &str, budget: usize) -> Option<[Cells; 3]> {
        let text = format!("{HEAD}  chip:e1: {line}  after(chip:ld1, chip:ld2, chip:ld3)\n  return y\n");
        let system = moonlet::System::parse("s", &text).unwrap();
        let program = Program::of(&system, &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(budget);
        let filled = Filled::new(&program, (Size::Normal, 0), None, &budget);
        let whole = |id: Id| Piece { of: id, dims: program.axes(id).into_iter().map(|(a, n)| Digit::all(a, n)).collect(), fixed: Default::default(), sums: vec![] };
        let input = |name: &str| filled.piece(&whole(program.loads[name][0].0));
        Some([input("x")?, input("w")?, filled.piece(&whole(program.returns[0].0))?])
    }

    /// Tables of `rows` with a number for each token, for one input or for two of them.
    #[test_case(1, 5, &["ids"] => Some(5); "each row")]
    #[test_case(2, 8, &["ids"] => Some(64); "as many as are tried")]
    #[test_case(2, 9, &["ids"] => None; "too many")]
    #[test_case(1, 8, &["ids", "pos"] => Some(64); "two inputs")]
    #[test_case(1, 9, &["ids", "pos"] => None; "too many together")]
    fn numbers_that_are_tried(tok: usize, rows: usize, inputs: &[&str]) -> Option<usize> {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  link\n\nprogram\n  chip:ld1: load ids ← ext → ids : {{tok:{tok}}} i32 ^\n  chip:ld2: load pos ← ext → pos : {{tok:{tok}}} i32 ^\n  chip:ld3: load t ← ext → t : {{v:{rows}}} f32 ^
  chip:e1: lookup t[v], ids[tok] axis=v → a : {{tok:{tok}}} f32 ^  after(chip:ld1, chip:ld3)\n  chip:e2: lookup t[v], pos[tok] axis=v → b : {{tok:{tok}}} f32 ^  after(chip:ld2, chip:ld3)\n  return a, b\n");
        let program = Program::of(&moonlet::System::parse("s", &text).unwrap(), &moonlet::ops::known()).unwrap();
        let ids: Vec<Id> = inputs.iter().map(|n| program.loads[*n][0].0).collect();
        let budget = Budget::new(1 << 20);
        let all = Filled::new(&program, (Size::Normal, 0), None, &budget).all_numbers(&ids)?;
        let each: BTreeSet<String> = all.iter().map(|had| ids.iter().map(|id| format!("{:?} ", had[id].1.cells.cells)).collect()).collect();
        Some(each.len())
    }

    #[test_case("matmul x[t, h], w[h, f] contract=h → y : {t:2, f:3} f32 ^", |x, w, i| (0..4).map(|h| x[i[0] * 4 + h] * w[h * 3 + i[1]]).sum(); "matmul")]
    #[test_case("sum x[t, h] over=t → y : {h:4} f32 ^", |x, _, i| x[i[0]] + x[4 + i[0]]; "sum")]
    #[test_case("sumsq x[t, h] over=t → y : {h:4} f32 ^", |x, _, i| x[i[0]].powi(2) + x[4 + i[0]].powi(2); "sumsq")]
    #[test_case("cut x[t, h] h→r:3 from=1 → y : {t:2, r:3} f32 ^", |x, _, i| x[i[0] * 4 + i[1] + 1]; "cut")]
    #[test_case("join x[t, h], w[h, f] t,f→r → y : {r:5, h:4} f32 ^", |x, w, i| if i[0] < 2 { x[i[0] * 4 + i[1]] } else { w[i[1] * 3 + i[0] - 2] }; "join")]
    #[test_case("amax x[t, h] over=t → y : {h:4} f32 ^", |x, _, i| x[i[0]].max(x[4 + i[0]]); "amax")]
    #[test_case("clamp_min x[t, h] by=0.5 → y : {t:2, h:4} f32 ^", |x, _, i| x[i[0] * 4 + i[1]].max(0.5); "a bound")]
    #[test_case("softmax x[t, h] over=t → y : {t:2, h:4} f32 ^", |x, _, i| x[i[0] * 4 + i[1]].exp() / (x[i[1]].exp() + x[4 + i[1]].exp()); "softmax")]
    #[test_case("rmsnorm x[t, h] over=t eps=0.5 → y : {t:2, h:4} f32 ^", |x, _, i| x[i[0] * 4 + i[1]] / ((x[i[1]].powi(2) + x[4 + i[1]].powi(2)) / 2.0 + 0.5).sqrt(); "rmsnorm")]
    #[test_case("rotate_half x[t, h] axis=h → y : {t:2, h:4} f32 ^", |x, _, i| if i[1] < 2 { -x[i[0] * 4 + i[1] + 2] } else { x[i[0] * 4 + i[1] - 2] }; "rotate_half")]
    #[test_case("flatten x[t, h] t,h→g → y : {g:8} f32 ^", |x, _, i| x[i[0]]; "flatten")]
    #[test_case("select x[t, h] axis=t index=1 → y : {h:4} f32 ^", |x, _, i| x[4 + i[0]]; "select")]
    fn values(line: &str, want: fn(&[f64], &[f64], &[usize]) -> f64) {
        let [x, w, y] = made(line, 1000).unwrap().map(|c| (c.shape.clone(), c.cells.iter().map(|c| c.0).collect::<Vec<_>>()));
        for (k, v) in y.1.iter().enumerate() {
            let at = if y.0.len() == 2 { vec![k / y.0[1], k % y.0[1]] } else { vec![k] };
            assert!((want(&x.1, &w.1, &at) - v).abs() < 1e-9, "{at:?}");
        }
    }

    #[test]
    fn rows_of_a_table() {
        let [_, w, y] = made("lookup w[h, f], ids[q] axis=h → y : {q:3, f:3} f32 ^", 1000).unwrap();
        for row in y.cells.chunks(3) {
            assert!(w.cells.chunks(3).any(|r| r == row));
        }
    }

    /// The table, the rows, what is written there, and the table after it.
    fn written(size: Size, round: usize) -> [Option<Cells>; 4] {
        let text = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load t ← ext → t : {v:4, h:2} f32 ^
  chip:ld2: load ids ← ext → ids : {q:3} i64 ^\n  chip:ld3: load x ← ext → x : {q:3, h:2} f32 ^\n  chip:e1: update t[v, h], ids[q], x[q, h] axis=v → y : {v:4, h:2} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)\n  return t, ids, x, y\n";
        let program = Program::of(&moonlet::System::parse("s", text).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(10000);
        let filled = Filled::new(&program, (size, round), None, &budget);
        [0, 1, 2, 3].map(|k| {
            let id = program.returns[k].0;
            filled.piece(&Piece { of: id, dims: program.axes(id).into_iter().map(|(a, n)| Digit::all(a, n)).collect(), fixed: Default::default(), sums: vec![] })
        })
    }

    /// Three rows of four are written in every set, so no row twice.
    #[test]
    fn rows_that_are_written() {
        for size in Size::ALL {
            for round in 0..3 {
                let [t, ids, x, y] = written(size, round).map(Option::unwrap);
                let from = |v: usize| (0..3).find(|q| ids.at(&[*q]).0 as usize == v);
                assert!((0..4).filter(|v| from(*v).is_some()).count() == 3, "{ids:?}");
                let want: Vec<Cell> = (0..8).map(|k| from(k / 2).map_or(t.at(&[k / 2, k % 2]), |q| x.at(&[q, k % 2]))).collect();
                assert_eq!(y.cells[..], want);
            }
        }
    }

    #[test]
    fn rows_for_each_column() {
        let text = format!("{HEAD}  chip:e1: rename ids[q] q→f → at : {{f:3}} i64 ^  after(chip:ld3)\n  chip:e2: lookup w[h, f], at[f] axis=h → y : {{f:3}} f32 ^  after(chip:ld2, chip:e1)\n  return at, y, w\n");
        let program = Program::of(&moonlet::System::parse("s", &text).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(1000);
        let filled = Filled::new(&program, (Size::Positive, 0), None, &budget);
        let [at, y, w] = [0, 1, 2].map(|k| {
            let id = program.returns[k].0;
            let dims = program.axes(id).into_iter().map(|(a, n)| Digit::all(a, n)).collect();
            filled.piece(&Piece { of: id, dims, fixed: Default::default(), sums: vec![] }).unwrap()
        });
        let want: Vec<Cell> = (0..3).map(|f| w.at(&[at.at(&[f]).0 as usize, f])).collect();
        assert_eq!(y.cells[..], want);
        assert!(at.cells.iter().any(|row| row.0 != 0.0));
    }

    /// A lookup in 8 rows behind these lines. The numbers of the input that every run gets first.
    #[test_case(&[] => vec![7, 0]; "no bound")]
    #[test_case(&["clamp_max ids[q] by=3 → a"] => vec![7, 0, 3, 4, 2]; "a bound")]
    #[test_case(&["clamp_max ids[q] by=7 → a"] => vec![7, 0, 8, 6]; "numbers that only the bound makes rows")]
    #[test_case(&["offset ids[q] by=-9 → b", "clamp_max b[q] by=2 → c", "clamp_min c[q] by=0 → a"] => vec![7, 0, 11, 12, 10, 9, 8]; "behind an offset")]
    #[test_case(&["scale ids[q] by=2 → b", "clamp_max b[q] by=5 → a"] => vec![7, 0, 2, 3, 1]; "behind a factor")]
    #[test_case(&["clamp_max ids[q] by=9 → b", "offset b[q] by=-2 → a"] => vec![7, 0, 9, 10, 8]; "an offset behind the bound")]
    #[test_case(&["clamp_max ids[q] by=9 → a"] => vec![7, 0]; "a bound that the table does not have")]
    fn ends_of_an_input(lines: &[&str]) -> Vec<usize> {
        let lines: String = lines.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} : {{q:4}} i64 ^  after(chip:ld2{})\n", if k > 0 { format!(", chip:e{}", k - 1) } else { String::new() })).collect();
        let (read, after) = if lines.is_empty() { ("ids", String::new()) } else { ("a", format!(", chip:e{}", lines.lines().count() - 1)) };
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load t ← ext → t : {{v:8, h:2}} f32 ^\n  chip:ld2: load ids ← ext → ids : {{q:4}} i64 ^\n{lines}  chip:e9: lookup t[v, h], {read}[q] axis=v → y : {{q:4, h:2}} f32 ^  after(chip:ld1, chip:ld2{after})\n  return y\n");
        let program = Program::of(&moonlet::System::parse("s", &system).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(1000);
        let (filled, id) = (Filled::new(&program, (Size::Positive, 0), None, &budget), program.loads["ids"][0].0);
        filled.ends(id, filled.rows(id))
    }

    /// Sets without the last quarter, and two that have every row between them, if there are enough cells.
    #[test_case(Size::Normal => BTreeSet::from([0, 1, 2, 3, 4, 5]); "without the last ones")]
    #[test_case(Size::Negative => BTreeSet::from([0, 1, 2, 3, 4, 5]); "also without the last ones")]
    #[test_case(Size::Positive => BTreeSet::from([0, 5, 6, 7]); "the first one, and from the last one on")]
    #[test_case(Size::Large => BTreeSet::from([1, 2, 3, 4]); "the others")]
    fn rows_that_are_looked_up(size: Size) -> BTreeSet<usize> {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load t ← ext → t : {v:8, h:2} f32 ^\n  chip:ld2: load ids ← ext → ids : {q:4} i64 ^
  chip:e1: lookup t[v, h], ids[q] axis=v → y : {q:4, h:2} f32 ^  after(chip:ld1, chip:ld2)\n  return y\n";
        let program = Program::of(&moonlet::System::parse("s", system).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(1000);
        let rows = Filled::new(&program, (size, 0), None, &budget).whole(program.loads["ids"][0].0, 4);
        let all: BTreeSet<usize> = rows.iter().copied().collect();
        if matches!(size, Size::Normal | Size::Negative) {
            assert!(rows.iter().all(|r| *r < 6), "{rows:?}");
            return (0..6).collect();
        }
        assert_eq!(all.len(), 4);
        all
    }

    /// Whether all cells of x and of w are negative.
    #[test_case(Size::Negative, 0 => [true, true]; "all of them")]
    #[test_case(Size::Negative, 1 => [true, false]; "every second input")]
    #[test_case(Size::Negative, 2 => [true, true]; "smaller ones")]
    #[test_case(Size::Normal, 0 => [false, false]; "some cells")]
    #[test_case(Size::Positive, 0 => [false, false]; "none")]
    fn negative_inputs(size: Size, round: usize) -> [bool; 2] {
        let system = moonlet::System::parse("s", &format!("{HEAD}  chip:e1: matmul x[t, h], w[h, f] contract=h → y : {{t:2, f:3}} f32 ^  after(chip:ld1, chip:ld2)\n  return y\n")).unwrap();
        let program = Program::of(&system, &moonlet::ops::known()).ok().unwrap();
        let budget = Budget::new(1000);
        let filled = Filled::new(&program, (size, round), None, &budget);
        ["x", "w"].map(|name| {
            let of = program.loads[name][0].0;
            let whole = Piece { of, dims: program.axes(of).into_iter().map(|(a, n)| Digit::all(a, n)).collect(), fixed: Default::default(), sums: vec![] };
            filled.piece(&whole).unwrap().cells.iter().all(|c| c.0 < 0.0)
        })
    }

    #[test]
    fn more_than_is_computed() {
        assert!(made("matmul x[t, h], w[h, f] contract=h → y : {t:2, f:3} f32 ^", 30).is_none());
    }

    #[test]
    fn what_comes_before() {
        let reads = |k: usize| if k < 2 { vec![] } else { vec![k - 1, k - 2] };
        assert_eq!(needed(3, reads).into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
}
