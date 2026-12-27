//! Expressions of a system that have the same cells: an axis is renamed, taken apart, joined or cut, or one entry of it is taken.

use moonlet_same::{Expr, Id};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::Program;

/// More ways than these to name the axes of one tensor are not looked at.
const VIEWS: usize = 256;

/// An expression with the same cells as another one.
pub(super) struct View {
    of: Id,
    /// Each digit of the other expression, with the digit of this one that it is.
    table: Vec<(Digit, Digit)>,
    entry: Entry,
}

/// Entry 3 of `tok` is a piece of a value with the axis `tok`, and all of another value, `select … axis=tok index=3`. So are the cells 9 to 12 of 12,
/// `cut … from=9`, and a value that is joined with others, if its cells are an equal part of the axis.
enum Entry {
    None,
    /// Only the piece with this number of the digit is in this view, which does not have the axis.
    Only(Digit, usize),
    /// In this view it is the piece with this number.
    Is(Digit, usize),
}

impl Program {
    pub(super) fn all_views(&self) -> HashMap<Id, Vec<View>> {
        let mut views: HashMap<Id, Vec<View>> = HashMap::new();
        for (id, e) in self.whole.all().iter().enumerate() {
            if let ("join", Some((to, from))) = (e.op.as_str(), e.attrs.split_last()) {
                let mut first = 0;
                for (part, axis) in e.reads.iter().zip(from) {
                    first += self.part([id, *part], [to, axis], first, &mut views);
                }
            }
            let [of] = e.reads[..] else { continue };
            if let Some((digit, k)) = self.entry(e, of) {
                views.entry(id).or_default().push(View { of, table: vec![], entry: Entry::Is(digit.clone(), k) });
                views.entry(of).or_default().push(View { of: id, table: vec![], entry: Entry::Only(digit, k) });
            }
            if let ("cut", [axis, to, first]) = (e.op.as_str(), &e.attrs[..]) {
                let first = first.strip_prefix("from=").and_then(|k| k.parse().ok()).expect("a cut says where it begins");
                let name = to.split_once(':').expect("a cut has a size").0;
                self.part([of, id], [axis, name], first, &mut views);
            }
            let Some(table) = self.table(e, of) else { continue };
            views.entry(id).or_default().push(View { of, table: table.iter().map(|(a, b)| (b.clone(), a.clone())).collect(), entry: Entry::None });
            views.entry(of).or_default().push(View { of: id, table, entry: Entry::None });
        }
        views
    }

    /// Notes that the value `part` is the cells of `whole` from `first` on, along an axis that has a name in each. Returns how many. Cells that are no
    /// equal part of the axis have no digit, and are not noted.
    fn part(&self, [whole, part]: [Id; 2], [axis, name]: [&str; 2], first: usize, views: &mut HashMap<Id, Vec<View>>) -> usize {
        let size = |id: Id, axis: &str| self.axes(id).iter().find(|(a, _)| *a == axis).expect("the axis is there").1;
        let (all, n) = (size(whole, axis), size(part, name));
        if all.is_multiple_of(n) && first.is_multiple_of(n) {
            let (which, long, short) = (Digit::new(axis, n, all / n), Digit::new(axis, 1, n), Digit::new(name, 1, n));
            views.entry(whole).or_default().push(View { of: part, table: vec![(long.clone(), short.clone())], entry: Entry::Only(which.clone(), first / n) });
            views.entry(part).or_default().push(View { of: whole, table: vec![(short, long)], entry: Entry::Is(which, first / n) });
        }
        n
    }

    /// Which half of a rotated axis a cell is in, for each name of the axis. `None` if one axis is rotated in two ways.
    pub(super) fn all_halves(&self) -> Option<BTreeMap<String, Digit>> {
        let mut halves = BTreeMap::new();
        for e in self.whole.all().iter().filter(|e| e.op == "rotate_half") {
            let axes = self.axes(e.reads[0]);
            let axis = axes.iter().find(|(a, _)| e.attrs.iter().any(|x| x.strip_prefix("axis=") == Some(*a)));
            let digit = axis.map(|(a, n)| Digit::new(a, n / 2, 2))?;
            if halves.insert(digit.axis.clone(), digit.clone()).is_some_and(|d| d != digit) {
                return None;
            }
        }
        // the same digit under the other names of the axis
        loop {
            let tables = self.views.values().flatten().map(|v| &v.table);
            let new: Vec<Digit> = tables.flat_map(|t| halves.values().filter_map(|d| t.iter().find_map(|(from, to)| {
                let inner = d.inner.checked_div(from.inner)?;
                (from.axis == d.axis && d.inner.is_multiple_of(from.inner) && inner < from.count).then(|| Digit::new(&to.axis, to.inner * inner, 2))
            }))).filter(|d| halves.get(&d.axis) != Some(d)).collect();
            if new.is_empty() {
                return Some(halves);
            }
            if new.iter().any(|d| halves.contains_key(&d.axis) || new.iter().any(|e| e.axis == d.axis && e != d)) {
                return None;
            }
            halves.extend(new.into_iter().map(|d| (d.axis.clone(), d)));
        }
    }

    /// `select x axis=tok index=3` is cell 3 of `tok`. `None` for any other operation.
    fn entry(&self, e: &Expr, of: Id) -> Option<(Digit, usize)> {
        let ("select", [axis, index]) = (e.op.as_str(), &e.attrs[..]) else { return None };
        let axis = axis.strip_prefix("axis=")?;
        let size = self.axes(of).iter().find(|(a, _)| *a == axis)?.1;
        Some((Digit::new(axis, 1, size), index.strip_prefix("index=")?.parse().ok()?))
    }

    /// Digits of what `e` reads, each with the one that it is in `e`. For `flatten x t,h→g` with 4 cells of `h`, `t` is `g / 4` and `h` is `g % 4`.
    /// `None` if it does something with the cells.
    fn table(&self, e: &Expr, of: Id) -> Option<Vec<(Digit, Digit)>> {
        let axes = self.axes(of);
        let size = |a: &str| axes.iter().find(|(x, _)| *x == a).map(|x| x.1);
        let (one, parts): (&String, Vec<(&str, usize)>) = match (e.op.as_str(), &e.attrs[..]) {
            ("rename", [from, to]) => return Some(vec![(Digit::new(from, 1, size(from)?), Digit::new(to, 1, size(from)?))]),
            ("unflatten", [from, to @ ..]) => (from, to.iter().map(|t| t.split_once(':').and_then(|(a, n)| Some((a, n.parse().ok()?)))).collect::<Option<_>>()?),
            ("flatten", [from @ .., to]) => (to, from.iter().map(|a| Some((a.as_str(), size(a)?))).collect::<Option<_>>()?),
            _ => return None,
        };
        let mut inner = 1;
        let mut table = vec![];
        for (a, n) in parts.into_iter().rev() {
            let (joined, apart) = (Digit::new(one, inner, n), Digit::new(a, 1, n));
            table.push(if e.op == "flatten" { (apart, joined) } else { (joined, apart) });
            inner *= n;
        }
        Some(table)
    }

    /// The same tensor as a piece of everything that it is a piece of. Only the names of the axes differ.
    pub(crate) fn alike(&self, pieces: Vec<Piece>) -> Vec<Piece> {
        let mut seen: HashSet<Piece> = pieces.iter().cloned().collect();
        let (mut all, mut next) = (vec![], VecDeque::from(pieces));
        while let Some(p) = next.pop_front() {
            for view in self.views.get(&p.of).into_iter().flatten() {
                let piece = match &view.entry {
                    Entry::None => Some(p.clone()),
                    Entry::Only(digit, k) => p.without(digit, *k),
                    Entry::Is(digit, k) => Some(p.with(digit, *k)),
                };
                if let Some(other) = piece.and_then(|p| p.renamed(view.of, &view.table))
                    && seen.len() < VIEWS
                    && seen.insert(other.clone())
                {
                    next.push_back(other);
                }
            }
            all.push(p);
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// What `y` is, computed from `x : {t:2, h:4}`.
    fn of_line<T>(line: &str, f: impl Fn(&Program, &Expr, Id) -> T) -> T {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:2, h:4}} f32 ^\n  chip:e1: {line} f32 ^  after(chip:ld1)\n  return y\n");
        let program = Program::of(&moonlet::System::parse("s", &text).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let e = &program.whole.all()[program.returns[0].0];
        f(&program, e, e.reads[0])
    }

    #[test_case("flatten x[t, h] t,h→g → y : {g:8}" => Some(vec![("h/1%4".into(), "g/1%4".into()), ("t/1%2".into(), "g/4%2".into())]); "two axes in one")]
    #[test_case("unflatten x[t, h] h→a:2,b:2 → y : {t:2, a:2, b:2}" => Some(vec![("h/1%2".into(), "b/1%2".into()), ("h/2%2".into(), "a/1%2".into())]); "one axis in two")]
    #[test_case("rename x[t, h] h→k → y : {t:2, k:4}" => Some(vec![("h/1%4".into(), "k/1%4".into())]); "another name")]
    #[test_case("silu x[t, h] → y : {t:2, h:4}" => None; "other cells")]
    fn digits(line: &str) -> Option<Vec<(String, String)>> {
        let text = |d: &Digit| format!("{}/{}%{}", d.axis, d.inner, d.count);
        of_line(line, |p, e, of| p.table(e, of)).map(|all| all.iter().map(|(a, b)| (text(a), text(b))).collect())
    }

    #[test_case("select x[t, h] axis=h index=3 → y : {t:2}" => Some((Digit::new("h", 1, 4), 3)); "one entry")]
    #[test_case("silu x[t, h] → y : {t:2, h:4}" => None; "all cells")]
    fn entries(line: &str) -> Option<(Digit, usize)> {
        of_line(line, |p, e, of| p.entry(e, of))
    }

    /// The system takes entry 0 of `one` and then entry 1 of `k`, which are kept in the order of their names. The run can take them in any order.
    #[test_case(&[(1, 0), (1, 1)] => "matches"; "as the system")]
    #[test_case(&[(2, 1), (1, 0)] => "matches"; "the other one first")]
    #[test_case(&[(1, 0), (1, 2)] => "different"; "another entry")]
    fn an_entry_of_an_entry(taken: &[(usize, usize)]) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load w ← ext → w : {ch:6, one:2, k:4} f32 ^\n  chip:e1: select w[ch, one, k] axis=one index=0 → f : {ch:6, k:4} f32 ^  after(chip:ld1)\n  chip:e2: select f[ch, k] axis=k index=1 → y : {ch:6} f32 ^  after(chip:e1)\n  return y\n";
        let mut shape = vec![6, 2, 4];
        let mut log = "moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput w %0:float32[6,2,4]&0 at [0,0,0]\n".to_string();
        for (n, (dim, index)) in taken.iter().enumerate() {
            shape.remove(*dim);
            let made = shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
            log += &format!("aten::select(self=%{n}, dim={dim}, index={index}) -> %{}:float32[{made}]&0 @ f.py:1\n", n + 1);
        }
        log += &format!("result %{} @ f.py:2\nfinished\n", taken.len());
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
