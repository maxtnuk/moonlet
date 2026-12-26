//! The values of a run, numbered by how they were computed, because no plan has numbers for them.
//!
//! ```text
//! rank 0: mm(x, w[0..8])   → value 5, its cells 0..8
//! rank 1: mm(x, w[8..16])  → value 5, its cells 8..16
//! rank 1: mm(x, w[0..8])   → value 5, its cells 0..8 once more
//! ```
//!
//! One number has to mean one value, so whatever can change the cells is a part of the key: the settings, the type, and which axes of the
//! operands go together. What cannot be said for the whole value is a value of its own, of just the cells that a rank has.

use std::collections::{BTreeSet, HashMap};
use moonlet_same::Id;
use crate::piece::Piece;
use crate::piece::digit::{cut, merged, merged_fixed, Digit, Dim, Fixed};
use crate::seen::rows::Fact;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Axis {
    pub(super) name: String,
    /// As the program calls it.
    pub(super) shown: String,
    pub(super) size: usize,
    /// How many of its cells in a row an input has on one rank. Cells apart by less than this are apart in the program, and not on two ranks.
    pub(super) piece: usize,
}

/// Why cells of two ranks are taken for the same ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Basis {
    /// The log says where the pieces begin.
    Said,
    /// The saved cells are the same.
    Saved,
    /// All got them from this collective.
    Met,
}

/// Whether it is known where a rank's cells are in the whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Place {
    Known,
    /// Not after the operation that makes this value, which nobody has named yet.
    Lost,
    /// Why not.
    Unknown(String),
}

#[derive(Debug)]
pub(super) struct Value {
    pub(super) axes: Vec<Axis>,
    pub(super) place: Place,
    pub(super) basis: BTreeSet<(Basis, String)>,
}

#[derive(Debug, Default)]
pub(super) struct Values {
    all: Vec<Value>,
    facts: HashMap<Id, Fact>,
    ids: HashMap<(String, Vec<Id>), Id>,
}

/// Cells `lo_b · k` of an axis of the second operand that go with the cells `lo_a · k` of one of the first, for `k` below `count`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Match {
    a: String,
    b: String,
    lo_a: usize,
    lo_b: usize,
    count: usize,
}

impl Values {
    pub(super) fn get(&self, id: Id) -> &Value {
        &self.all[id]
    }

    pub(super) fn fact(&self, id: Id) -> Option<&Fact> {
        self.facts.get(&id)
    }

    pub(super) fn know(&mut self, id: Id, fact: Fact) {
        self.facts.insert(id, fact);
    }

    pub(super) fn add(&mut self, key: (String, Vec<Id>), value: impl FnOnce(&Values, Id) -> Value) -> Id {
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        let id = self.all.len();
        let value = value(self, id);
        self.all.push(value);
        self.ids.insert(key, id);
        id
    }

    pub(super) fn basis(&self, reads: &[Id]) -> BTreeSet<(Basis, String)> {
        reads.iter().flat_map(|r| self.all[*r].basis.iter().cloned()).collect()
    }

    /// The place of what is computed from `reads`: if some of them are unknown, it is unknown for the reason of the first one.
    pub(super) fn place(&self, reads: &[Id]) -> Place {
        reads.iter().map(|r| &self.all[*r].place).find(|p| **p != Place::Known).cloned().unwrap_or(Place::Known)
    }

    pub(super) fn place_after(&self, reads: &[Id], is_kept: bool) -> Place {
        match self.place(reads) {
            Place::Known if !is_kept => Place::Lost,
            place => place,
        }
    }

    /// Names the operation, such as `aten::sort at f.py:3`, if its operands had a place and this result of it has none.
    pub(super) fn made_by(&mut self, id: Id, what: impl Fn() -> String) {
        if self.all[id].place == Place::Lost {
            self.all[id].place = Place::Unknown(format!("its place in the whole is not known after {}", what()));
        }
    }

    /// An input of this shape. `key` says what makes it another one than others of its name.
    pub(super) fn input(&mut self, key: String, shape: &[usize], shown: impl Fn(usize) -> String, place: Place, basis: Option<(Basis, String)>) -> Piece {
        let id = self.add((format!("input {key}"), vec![]), |_, id| Value { axes: fresh(id, shape, shown), place, basis: basis.into_iter().collect() });
        self.whole(id, shape)
    }

    /// Every rank has pieces of this shape of an input.
    pub(super) fn divided(&mut self, id: Id, shape: &[usize]) {
        self.all[id].axes.iter_mut().zip(shape).for_each(|(a, n)| a.piece = *n);
    }

    /// Whether all numbers of this digit are in each piece of the inputs, so that it is the program that chose one and not the rank.
    pub(super) fn is_within_a_piece(&self, of: Id, d: &Digit) -> bool {
        self.axis(of, &d.axis).is_some_and(|a| d.inner * d.count <= a.piece)
    }

    pub(super) fn whole(&self, id: Id, shape: &[usize]) -> Piece {
        Piece { of: id, dims: self.all[id].axes.iter().zip(shape).map(|(a, n)| Digit::all(&a.name, *n)).collect(), fixed: Fixed::new(), sums: vec![] }
    }

    /// For each id a cell for each of `n` rows, which is 1 for the row that it asks for and 0 for all others.
    pub(super) fn one_hot(&mut self, ids: &Piece, n: usize) -> Piece {
        let row = |id: Id| format!("{id}.row");
        let of = self.add((format!("one_hot {n}"), vec![ids.of]), |all, id| {
            let of = &all.all[ids.of];
            let axes = of.axes.iter().cloned().chain([Axis { name: row(id), shown: "row".into(), size: n, piece: n }]).collect();
            Value { axes, place: of.place.clone(), basis: of.basis.clone() }
        });
        let mut p = Piece { of, ..ids.clone() };
        p.dims.push(Digit::all(&row(of), n));
        p
    }

    /// What is only known as this result of these very cells.
    pub(super) fn alone(&mut self, how: &str, reads: &[Piece], shape: &[usize]) -> Piece {
        let ids: Vec<Id> = reads.iter().map(|p| p.of).collect();
        let id = self.add((format!("alone {how} {reads:?} {shape:?}"), ids.clone()), |all, id| {
            let is_whole = reads.iter().all(|p| p.sums.is_empty() && p.fixed.keys().all(|d| all.is_within_a_piece(p.of, d)));
            Value { axes: fresh(id, shape, |k| format!("dim {k}")), place: all.place_after(&ids, is_whole), basis: all.basis(&ids) }
        });
        self.whole(id, shape)
    }

    /// As `alone`, for an operation that is linear in all `reads` that are parts of a sum: they and the result are the same part, each of its own sum.
    pub(super) fn alone_in_parts(&mut self, how: &str, reads: &[Piece], shape: &[usize]) -> Option<Piece> {
        let from = reads.iter().find(|p| !p.sums.is_empty())?;
        if reads.iter().any(|p| !p.sums.is_empty() && p.sums != from.sums) {
            return None;
        }
        let terms: Vec<&Digit> = from.sums.iter().flat_map(|s| s.keys()).collect();
        let own = terms.iter().map(|d| self.axis(from.of, &d.axis)).collect::<Option<Vec<_>>>()?;
        let whole: Vec<Piece> = reads.iter().map(|p| Piece { sums: vec![], ..p.clone() }).collect();
        let mut made = self.alone(&format!("{how} in parts {terms:?} {:?}", reads.iter().map(|p| p.sums.is_empty()).collect::<Vec<_>>()), &whole, shape);
        let axes = &mut self.all[made.of].axes;
        for a in own {
            if axes.iter().all(|x| x.name != a.name) {
                axes.push(a);
            }
        }
        made.sums.clone_from(&from.sums);
        Some(made)
    }

    /// As `alone`, for what a collective gives to all ranks, whatever each of them had.
    pub(super) fn met(&mut self, how: &str, at: &str, reads: &[Piece], shape: &[usize]) -> Piece {
        let p = self.alone(how, reads, shape);
        self.all[p.of].basis = [(Basis::Met, at.to_string())].into();
        self.made_by(p.of, || at.to_string());
        p
    }

    /// One operation is done to each cell, or along the digits that `how` has.
    pub(super) fn each(&mut self, how: &str, x: &Piece) -> Piece {
        let of = self.add((format!("each {how}"), vec![x.of]), |all, _| Value { axes: all.all[x.of].axes.clone(), place: all.place(&[x.of]), basis: all.basis(&[x.of]) });
        Piece { of, ..x.clone() }
    }

    /// `x[:, :4].sum(1)` is a part of the sum of all columns, and if the program chose these columns, also a value like any other. Then it is taken
    /// for that, and is no part of a sum any more.
    pub(super) fn settled(&mut self, x: &Piece) -> Piece {
        let [term] = &x.sums[..] else { return x.clone() };
        if !term.keys().all(|d| self.is_within_a_piece(x.of, d)) {
            return x.clone();
        }
        let key = (format!("term {:?}", term.keys().collect::<Vec<_>>()), vec![x.of]);
        let of = self.add(key, |all, _| Value { axes: all.all[x.of].axes.clone(), place: all.place(&[x.of]), basis: all.basis(&[x.of]) });
        Piece { of, dims: x.dims.clone(), fixed: merged_fixed(x.fixed.clone().into_iter().chain(term.clone())), sums: vec![] }
    }

    /// Dimensions become one cell each. `adds`: they are added up, so that ranks which divide them have parts of a sum.
    pub(super) fn along(&mut self, how: &str, x: &Piece, dims: &[usize], keep: bool, adds: bool) -> Option<Piece> {
        let x = &if adds { x.clone() } else { self.settled(x) };
        let gone: Dim = dims.iter().flat_map(|k| x.dims[*k].clone()).collect();
        if gone.iter().any(Digit::is_copy) || !adds && !x.sums.is_empty() {
            return None;
        }
        let kept: Vec<Dim> = x.dims.iter().enumerate().filter(|(k, _)| keep || !dims.contains(k)).map(|(k, d)| if dims.contains(&k) { vec![] } else { d.clone() }).collect();
        let (terms, fixed) = if adds { terms(&kept, &gone, x.fixed.clone())? } else { (Fixed::new(), x.fixed.clone()) };
        let how = format!("along {how} {:?}", canonical(&gone, &terms));
        let made = Piece { of: 0, dims: kept, fixed, sums: with_terms(x.sums.clone(), &terms)? };
        let axes = self.axes_of(&made, |name| self.axis(x.of, name))?;
        let of = self.add((how, vec![x.of]), |all, _| Value { axes, place: all.place(&[x.of]), basis: all.basis(&[x.of]) });
        Some(Piece { of, ..made })
    }

    fn axis(&self, of: Id, name: &str) -> Option<Axis> {
        self.all[of].axes.iter().find(|a| a.name == name).cloned()
    }

    fn axes_of(&self, p: &Piece, axis: impl Fn(&str) -> Option<Axis>) -> Option<Vec<Axis>> {
        names(p).into_iter().map(|n| axis(&n)).collect()
    }

    /// An operation of two operands. `letters`: which dimensions of both and of the result belong together. One that the result does not have is
    /// summed. `None` if this cannot be said for whole values, such as for cells 0..4 of one operand with cells 4..8 of the other.
    pub(super) fn pair(&mut self, op: &str, how: &str, a: &Piece, b: &Piece, [la, lb, lo]: [&str; 3]) -> Option<Piece> {
        let fits = |a: &Piece, b: &Piece| {
            let parts = [a, b].map(|p| !p.sums.is_empty());
            parts == [false; 2] || matches!(op, "mul" | "matmul") && parts != [true; 2] || op == "div" && parts == [true, false]
        };
        let (a, b) = &if fits(a, b) { (a.clone(), b.clone()) } else { (self.settled(a), self.settled(b)) };
        if !fits(a, b) {
            return None;
        }
        // x @ x.t() has the rows of x twice, and these are two axes
        let mut used: BTreeSet<String> = self.all[a.of].axes.iter().map(|x| x.name.clone()).chain(names(a)).collect();
        let mut own = vec![];
        for n in self.all[b.of].axes.iter().map(|x| x.name.clone()).chain(names(b)).collect::<BTreeSet<_>>() {
            let mut new = n.clone();
            while used.contains(&new) {
                new.push('\'');
            }
            used.insert(new.clone());
            own.push((n, new));
        }
        let renamed = |d: &Digit| Digit { axis: own.iter().find(|(n, _)| *n == d.axis).map_or_else(String::new, |x| x.1.clone()), ..*d };
        let fixed = |f: &Fixed| f.iter().map(|(d, n)| (renamed(d), *n)).collect::<Fixed>();
        let b_of = b.of;
        let b = Piece { of: b.of, dims: b.dims.iter().map(|d| d.iter().map(renamed).collect()).collect(), fixed: fixed(&b.fixed), sums: b.sums.iter().map(fixed).collect() };
        let axis = |name: &str| {
            self.axis(a.of, name).or_else(|| own.iter().find(|x| x.1 == name).and_then(|x| {
                let own = self.axis(b_of, &x.0)?;
                Some(Axis { name: name.into(), shown: own.shown.clone() + &"'".repeat(x.1.len() - x.0.len()), ..own })
            }))
        };

        let dim = |p: &Piece, letters: &str, l: char| letters.find(l).map_or(vec![], |k| p.dims[k].clone());
        let (mut pairs, mut gone, mut kept) = (vec![], vec![], vec![vec![]; lo.len()]);
        for l in la.chars().chain(lb.chars().filter(|l| !la.contains(*l))) {
            let (x, y) = (dim(a, la, l), dim(&b, lb, l));
            let (cells, matched) = matched(x, y)?;
            match lo.find(l) {
                Some(k) => kept[k] = merged(cells),
                // a cell that is repeated is added up several times
                None if matched.len() != cells.len() => return None,
                None => gone.extend(cells),
            }
            pairs.extend(matched);
        }
        // row 2 of x and what is computed from row 2 of x have one row in common. As two, they would be 2^n after n layers of x + f(x)
        for (n, new) in &own {
            let of = |p: &Piece, n: &str| p.fixed.iter().filter(|(d, _)| d.axis == n).map(|(d, k)| ((d.inner, d.count), *k)).collect::<Vec<_>>();
            let only_fixed = |p: &Piece, n: &str| p.dims.iter().flatten().chain(p.sums.iter().flat_map(|s| s.keys())).all(|d| d.axis != *n);
            let (x, y) = (of(a, n), of(&b, new));
            if let Some(((inner, count), _)) = x.first() && x == y && only_fixed(a, n) && only_fixed(&b, new) {
                pairs.push((Digit::new(n, *inner, *count), Digit::new(new, *inner, *count)));
            }
        }
        let mut matches = pairs.iter().map(|(x, y)| Match::of(x, y, axis(&x.axis)?.size, axis(&y.axis)?.size)).collect::<Option<Vec<_>>>()?;
        matches.sort();
        matches.dedup();
        // `[heads, per]` of both go together as one axis
        let all = matches.clone();
        matches.retain(|m| !all.iter().any(|x| x != m && x.covers(m)));
        // the heads of one axis and what is below them of another, with one axis of the other operand
        let all = matches.clone();
        for m in &mut matches {
            m.count = all.iter().filter_map(|x| m.below(x)).fold(m.count, usize::min);
        }
        let cross = |(lo, n): (usize, usize), (other, m): (usize, usize)| lo < other * m && other < lo * n;
        let twice = |x: &Match, y: &Match| x.a == y.a && cross((x.lo_a, x.count), (y.lo_a, y.count)) || x.b == y.b && cross((x.lo_b, x.count), (y.lo_b, y.count));
        if matches.iter().enumerate().any(|(k, x)| matches[..k].iter().any(|y| twice(x, y))) {
            return None;
        }
        let mut rest = b.fixed.clone();
        for m in &mut matches {
            // the heads of a rank and `cos[:2]` have no digit in common above the 2 cells, so only these go together. A rank that has two halves of
            // one value chose them too
            let of_b = own.iter().find(|x| x.1 == m.b).map_or("", |x| &x.0);
            let chosen = |p: &Piece, axis: &str, own: &str, lo: usize| {
                let all = p.fixed.keys().filter(|d| d.axis == axis && d.inner > lo && (m.a == of_b || self.is_within_a_piece(p.of, &Digit::new(own, d.inner, d.count))));
                all.map(|d| d.inner / lo).min()
            };
            let less = [chosen(a, &m.a, &m.a, m.lo_a), chosen(&b, &m.b, of_b, m.lo_b)].into_iter().flatten().fold(m.count, usize::min);
            rest = match apart(a, &b, &rest, m) {
                Some(rest) => rest,
                None => {
                    m.count = less;
                    apart(a, &b, &rest, m)?
                }
            };
        }
        // of `x[:, :48] @ w` with 48 rows of w, all is summed, and which 48 columns these are is no part of that
        let beyond = |d: &Digit| matches.iter().any(|m| m.a == d.axis && d.inner >= m.lo_a * m.count && gone.iter().any(|g| g.axis == m.a && g.inner >= m.lo_a));
        let (free, summed): (Fixed, Fixed) = merged_fixed(a.fixed.clone().into_iter().chain(rest)).into_iter().partition(|(d, _)| beyond(d));
        let (terms, fixed) = terms(&kept, &gone, summed)?;
        let fixed: Fixed = fixed.into_iter().chain(free).collect();
        let all: Vec<&Digit> = kept.iter().flatten().chain(&gone).chain(fixed.keys()).chain(terms.keys()).filter(|d| !d.is_copy()).collect();
        if all.iter().enumerate().any(|(k, x)| all[..k].iter().any(|y| x.axis == y.axis && cross((x.inner, x.count), (y.inner, y.count)))) {
            return None;
        }
        let sums = if a.sums.is_empty() { b.sums } else { a.sums.clone() };
        let made = Piece { of: 0, dims: kept, fixed, sums: with_terms(sums, &terms)? };
        let axes = told_apart(self.axes_of(&made, axis)?);
        let key = (format!("pair {op} {how} {own:?} {matches:?} {:?}", canonical(&gone, &terms)), vec![a.of, b_of]);
        let of = self.add(key, |all, _| Value { axes, place: all.place(&[a.of, b_of]), basis: all.basis(&[a.of, b_of]) });
        Some(Piece { of, ..made })
    }
}

/// What of `rest`, which is fixed in `b`, does not go with something in `a`. `None` if these are not the same cells.
fn apart(a: &Piece, b: &Piece, rest: &Fixed, m: &Match) -> Option<Fixed> {
    let of_a = within(&a.fixed, &m.a, m.lo_a, m.count)?.0;
    let (of_b, others) = within(rest, &m.b, m.lo_b, m.count)?;
    let moved = of_b.into_iter().map(|(d, n)| (Digit::new(&m.a, d.inner / m.lo_b * m.lo_a, d.count), n));
    let same = merged_fixed(moved) == merged_fixed(of_a) && cells_within(a, &m.a, m.lo_a, m.count)? == cells_within(b, &m.b, m.lo_b, m.count)?;
    same.then_some(others)
}

impl Match {
    /// Also of the digits above: two halves that go together are halves of wholes that do, if both are the same half. Those below can be other ones:
    /// `[heads, per]` of one operand and only the heads of the other.
    fn of(a: &Digit, b: &Digit, size_a: usize, size_b: usize) -> Option<Match> {
        Some(Match { a: a.axis.clone(), b: b.axis.clone(), lo_a: a.inner, lo_b: b.inner, count: (size_a / a.inner).min(size_b / b.inner) })
    }

    /// The count up to which this goes if `next` goes on from there along the one axis that both have. `None` if they have no axis or both in common.
    fn below(&self, next: &Match) -> Option<usize> {
        let (lo, from) = match (self.a == next.a, self.b == next.b) {
            (true, false) => (self.lo_a, next.lo_a),
            (false, true) => (self.lo_b, next.lo_b),
            _ => return None,
        };
        (from > lo && from.is_multiple_of(lo)).then(|| from / lo)
    }

    /// Whether this says all that the other does.
    fn covers(&self, m: &Match) -> bool {
        let same_axes = self.a == m.a && self.b == m.b;
        let same_shift = self.lo_a * m.lo_b == self.lo_b * m.lo_a;
        same_axes && same_shift && self.lo_a <= m.lo_a && self.lo_a * self.count == m.lo_a * m.count
    }
}

fn fresh(id: Id, shape: &[usize], shown: impl Fn(usize) -> String) -> Vec<Axis> {
    shape.iter().enumerate().map(|(k, n)| Axis { name: format!("{id}.{k}"), shown: shown(k), size: *n, piece: *n }).collect()
}

/// `u.0, u.0` of two inputs with one name are `u.0, u.0'`.
fn told_apart(mut axes: Vec<Axis>) -> Vec<Axis> {
    for k in 1..axes.len() {
        while axes[..k].iter().any(|x| x.shown == axes[k].shown) {
            axes[k].shown.push('\'');
        }
    }
    axes
}

fn names(p: &Piece) -> BTreeSet<String> {
    p.dims.iter().flatten().chain(p.fixed.keys()).chain(p.sums.iter().flat_map(|s| s.keys())).filter(|d| !d.is_copy()).map(|d| d.axis.clone()).collect()
}

/// A dimension of the result, and which digits of the two operands go together in it.
fn matched(mut x: Dim, mut y: Dim) -> Option<(Dim, Vec<(Digit, Digit)>)> {
    if x.is_empty() || y.is_empty() {
        return Some((if x.is_empty() { y } else { x }, vec![]));
    }
    let (mut out, mut pairs) = (vec![], vec![]);
    while let (Some(a), Some(b)) = (x.last(), y.last()) {
        let n = a.count.min(b.count);
        let ((outer_x, inner_x), (outer_y, inner_y)) = (cut(&x, n)?, cut(&y, n)?);
        let ([a], [b]) = (&inner_x[..], &inner_y[..]) else { return None };
        if !a.is_copy() && !b.is_copy() {
            pairs.push((a.clone(), b.clone()));
        }
        out.insert(0, if a.is_copy() { b.clone() } else { a.clone() });
        (x, y) = (outer_x, outer_y);
    }
    (x.is_empty() && y.is_empty()).then_some((out, pairs))
}

/// The digit in the parts below `lo`, up to `lo · n`, and above. `None` if it cannot be cut there.
fn parts(d: &Digit, lo: usize, n: usize) -> Option<[Digit; 3]> {
    let end = d.inner * d.count;
    let cuts = [d.inner, lo.clamp(d.inner, end), (lo * n).clamp(d.inner, end), end];
    let part = |k: usize| cuts[k + 1].is_multiple_of(cuts[k]).then(|| Digit::new(&d.axis, cuts[k], cuts[k + 1] / cuts[k]));
    Some([part(0)?, part(1)?, part(2)?])
}

/// What is fixed among the cells `lo · k` of an axis, `k` below `n`, and what else is.
fn within(fixed: &Fixed, axis: &str, lo: usize, n: usize) -> Option<(Fixed, Fixed)> {
    let (mut own, mut others) = (Fixed::new(), Fixed::new());
    for (d, k) in fixed {
        if d.axis != axis {
            others.insert(d.clone(), *k);
            continue;
        }
        let mut k = *k;
        for (j, p) in parts(d, lo, n)?.into_iter().enumerate().filter(|(_, p)| p.count > 1) {
            let number = k % p.count;
            k /= p.count;
            if j == 1 { &mut own } else { &mut others }.insert(p, number);
        }
    }
    Some((own, others))
}

fn cells_within(p: &Piece, axis: &str, lo: usize, n: usize) -> Option<usize> {
    p.dims.iter().flatten().filter(|d| d.axis == axis).map(|d| Some(parts(d, lo, n)?[1].count)).product()
}

/// Which of the fixed digits belong to the axes that are summed. `None` if a digit could belong to either side.
fn terms(kept: &[Dim], gone: &[Digit], fixed: Fixed) -> Option<(Fixed, Fixed)> {
    let touches = |d: &Digit, x: &Digit| x.axis == d.axis && (x.inner * x.count == d.inner || d.inner * d.count == x.inner);
    let (mut terms, mut rest) = (Fixed::new(), Fixed::new());
    for (d, n) in fixed {
        let (stays, goes) = (kept.iter().flatten().any(|x| touches(&d, x)), gone.iter().any(|x| touches(&d, x)));
        match (stays, goes) {
            (true, true) => return None,
            (false, true) => terms.insert(d, n),
            (false, false) if gone.iter().any(|x| x.axis == d.axis) => return None,
            _ => rest.insert(d, n),
        };
    }
    Some((terms, rest))
}

fn with_terms(mut sums: Vec<Fixed>, terms: &Fixed) -> Option<Vec<Fixed>> {
    if terms.is_empty() {
        return Some(sums);
    }
    if sums.is_empty() {
        sums.push(Fixed::new());
    }
    if sums.iter().flat_map(|s| s.keys()).any(|d| terms.keys().any(|t| t.axis == d.axis)) {
        return None;
    }
    sums.iter_mut().for_each(|s| s.extend(terms.clone()));
    Some(sums)
}

/// All cells that are summed, no matter which of them a rank has.
fn canonical(gone: &[Digit], terms: &Fixed) -> Vec<Digit> {
    merged_fixed(gone.iter().chain(terms.keys()).map(|d| (d.clone(), 0))).into_keys().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn d(inner: usize, count: usize) -> Digit {
        Digit::new("t", inner, count)
    }

    /// Of the axis t, one digit is fixed, by the cells of a rank.
    #[test_case(&[], &[d(1, 4)], d(4, 2) => Some(true); "all that the rank has is summed")]
    #[test_case(&[d(2, 2)], &[d(1, 2)], d(4, 2) => Some(false); "next to what stays")]
    #[test_case(&[d(4, 2)], &[d(1, 2)], d(2, 2) => None; "between what stays and what is summed")]
    #[test_case(&[], &[d(1, 2)], d(4, 2) => None; "away from what is summed")]
    fn whether_it_is_a_term(kept: &[Digit], gone: &[Digit], fixed: Digit) -> Option<bool> {
        terms(&[kept.to_vec()], gone, [(fixed, 1)].into()).map(|(terms, _)| !terms.is_empty())
    }

    /// Of 8 cells, the digit of 2 · k for k below 4 is cut at `lo` and at `lo · n`.
    #[test_case(2, 4 => Some([1, 4, 1]); "all of it")]
    #[test_case(4, 2 => Some([2, 2, 1]); "its upper half")]
    #[test_case(1, 4 => Some([1, 2, 2]); "its lower half")]
    #[test_case(3, 2 => None; "not at a cell of it")]
    fn cut_in_parts(lo: usize, n: usize) -> Option<[usize; 3]> {
        parts(&d(2, 4), lo, n).map(|p| p.map(|d| d.count))
    }

    fn m(a: &str, b: &str, lo_a: usize, lo_b: usize, count: usize) -> Match {
        Match { a: a.into(), b: b.into(), lo_a, lo_b, count }
    }

    /// Whether a match covers that the 4 heads of q, each of 2 cells, go with those of k.
    #[test_case(m("q", "k", 1, 1, 8) => true; "all cells of both")]
    #[test_case(m("q", "k", 1, 2, 8) => false; "each with the one after the next")]
    #[test_case(m("q", "k", 1, 1, 4) => false; "only the first two heads")]
    #[test_case(m("q", "k", 4, 4, 2) => false; "only halves")]
    #[test_case(m("q", "v", 1, 1, 8) => false; "another axis")]
    fn what_covers_the_heads(all: Match) -> bool {
        all.covers(&m("q", "k", 2, 2, 4))
    }

    /// What is below the heads of v goes with the axis of o.
    #[test_case(m("q", "o", 2, 2, 4) => Some(2); "up to the heads of another axis")]
    #[test_case(m("q", "o", 1, 1, 8) => None; "both begin at the first cell")]
    #[test_case(m("q", "x", 2, 2, 4) => None; "nothing in common")]
    #[test_case(m("v", "o", 2, 2, 4) => None; "the same two axes")]
    #[test_case(m("v", "x", 4, 1, 2) => Some(4); "the first axis in common")]
    fn how_far_it_goes(next: Match) -> Option<usize> {
        m("v", "o", 1, 1, 8).below(&next)
    }

    #[test]
    fn axes_with_one_name() {
        let axes = ["u.0", "x", "u.0", "u.0'"].map(|n| Axis { name: String::new(), shown: n.into(), size: 1, piece: 1 });
        assert_eq!(told_apart(axes.into()).into_iter().map(|a| a.shown).collect::<Vec<_>>(), ["u.0", "x", "u.0'", "u.0''"]);
    }
}
