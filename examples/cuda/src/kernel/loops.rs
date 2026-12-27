//! From the axes of an instruction to the loops of a kernel.
//!
//! A kernel says which axes each of its loops goes over. That of `matmul` has a loop `m` for the axes that `x0` and the result have, `n` for
//! those of `x1` and the result, `k` for those of both operands, and `g` for the rest. For
//! `matmul a[tok, heads, d], b[past, heads, d] contract=d` they are tok, past, d and heads. Neighbouring axes are one loop if their cells
//! follow each other in every operand: `contract=heads,d` can be one loop of 1024 cells.
//!
//! Nothing here knows an instruction by its name.

use super::At;
use moonlet::Name;
use moonlet_runtime::{Buffer, View};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Axes {
    /// The instruction names them in an attribute.
    Named(Vec<Name>),
    /// The axes that exactly these have: operands by number, and after them the results.
    In(Vec<usize>),
    /// Axes that belong to no other loop. The results have them all.
    Rest,
}

#[derive(Debug)]
pub struct Shape {
    /// Whether the cells of the first result along the loop have to follow each other.
    pub loops: BTreeMap<At, (Axes, bool)>,
}

/// The steps in the operands, and after them in the results. A step is 0 if one does not have the axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop {
    pub size: usize,
    pub steps: Vec<usize>,
}

/// A loop that is not in `of` has one cell.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Loops {
    pub of: BTreeMap<At, Loop>,
    /// The kernel has to start once for every cell of these.
    pub more: Vec<Loop>,
}

impl Loops {
    pub fn size(&self, at: At) -> usize {
        self.of.get(&at).map_or(1, |l| l.size)
    }

    pub fn step(&self, at: At, k: usize) -> usize {
        self.of.get(&at).map_or(0, |l| l.steps[k])
    }

    /// One loop cut into pieces of at most `cells` cells, each with the number of its first cell there.
    pub fn pieces(&self, at: At, cells: usize) -> Vec<(usize, Loops)> {
        let Some(l) = self.of.get(&at) else { return vec![] };
        let piece = |first: usize| {
            let mut of = self.of.clone();
            of.insert(at, Loop { size: cells.min(l.size - first), ..l.clone() });
            (first, Loops { of, more: self.more.clone() })
        };
        (0..l.size).step_by(cells).map(piece).collect()
    }
}

#[derive(Debug, PartialEq, Eq, Error)]
pub enum NoLoops {
    /// Copies of the operands can help.
    #[error("the axes of the loop `{0:?}` are in different orders, or have gaps")]
    Apart(At),
    #[error("the result does not have the axis `{0}`, and no loop of the kernel is for it")]
    Nowhere(Name),
}

impl Shape {
    /// The loop that the axis belongs to. `None` if it is one of the rest.
    fn at(&self, axis: &Name, x: &[View], y: &[View]) -> Option<At> {
        let named = self.loops.iter().find(|(_, (a, _))| matches!(a, Axes::Named(names) if names.contains(axis)));
        let have: Vec<usize> = x.iter().chain(y).enumerate().filter(|(_, v)| v.axes.iter().any(|a| a.name == *axis)).map(|(k, _)| k).collect();
        named.or_else(|| self.loops.iter().find(|(_, (a, _))| matches!(a, Axes::In(these) if *these == have))).map(|(at, _)| *at)
    }

    /// For each loop its axes, as few loops as their cells allow. `None` has the axes of the rest.
    fn parts(&self, x: &[View], y: &[View]) -> Result<BTreeMap<Option<At>, Vec<Loop>>, NoLoops> {
        let mut parts: BTreeMap<Option<At>, Vec<Loop>> = BTreeMap::new();
        let mut seen: Vec<&Name> = vec![];
        for a in y.iter().chain(x).flat_map(|v| &v.axes) {
            if seen.contains(&&a.name) {
                continue;
            }
            seen.push(&a.name);
            let at = self.at(&a.name, x, y);
            if at.is_none() && !y.iter().all(|y| y.axes.iter().any(|b| b.name == a.name)) {
                return Err(NoLoops::Nowhere(a.name.clone()));
            }
            let step = |v: &View| v.axes.iter().find(|b| b.name == a.name).map_or(0, |b| b.step);
            let new = Loop { size: a.size, steps: x.iter().chain(y).map(step).collect() };
            let all = parts.entry(at).or_default();
            match all.last_mut().filter(|outer| new.size != 0 && outer.steps.iter().zip(&new.steps).all(|(o, i)| *o == i * new.size)) {
                _ if new.size == 1 => {}
                Some(outer) => *outer = Loop { size: outer.size * new.size, steps: new.steps },
                None => all.push(new),
            }
        }
        Ok(parts)
    }

    /// The loops over all cells of the results `y`, and over what is behind them in the operands.
    ///
    /// ```text
    /// matmul x0{a:2, k:3, b:4}, x1{k:3, c:5} → y{a:2, b:4, c:5}      steps in x0, x1, y
    /// k   k, which both operands have                                3 cells   4, 5, 0
    /// n   c                                                          5 cells   0, 1, 1
    /// m   b: a is no loop with it, because k is between them in x0   4 cells   1, 0, 5
    /// +   a: the kernel starts once for each of its cells            2 cells  12, 0, 20
    /// ```
    pub fn loops(&self, x: &[View], y: &[View]) -> Result<Loops, NoLoops> {
        let mut parts = self.parts(x, y)?;
        let mut rest = parts.remove(&None).unwrap_or_default();
        let mut loops = Loops::default();
        for (at, (axes, line)) in &self.loops {
            let mut own = parts.remove(&Some(*at)).unwrap_or_default();
            if let Some(empty) = own.iter().find(|l| l.size == 0) {
                loops.of.insert(*at, empty.clone());
                continue;
            }
            // a kernel cannot start twice for one sum, or for one line
            let whole = matches!(axes, Axes::Named(_)) || own.iter().any(|l| l.steps[x.len()..].contains(&0));
            if whole && own.len() > 1 {
                return Err(NoLoops::Apart(*at));
            }
            loops.of.extend(take(&mut own, *line).map(|l| (*at, l)));
            loops.more.extend(own);
        }
        // lines first, because only the last axes can be one
        for lines in [true, false] {
            for (at, _) in self.loops.iter().filter(|(_, (axes, line))| *axes == Axes::Rest && *line == lines) {
                loops.of.extend(take(&mut rest, lines).map(|l| (*at, l)));
            }
        }
        loops.more.extend(rest);
        Ok(loops)
    }

    /// The view of a copy of operand `k`, or of a result if there are not so many operands. The axes of every loop follow each other, and those of
    /// `inner` are the last. The lines along them start at multiples of `multiple` cells. Also returns how many cells it takes.
    /// `{a:2, b:3, c:4}` with lines along b at multiples of 16 has the steps 64, 1, 16 and takes 128 cells.
    pub fn near(&self, x: &[View], y: &[View], k: usize, inner: Option<At>, multiple: usize) -> (View, usize) {
        let v = x.get(k).unwrap_or_else(|| &y[k - x.len()]);
        let is_inner = |name: &Name| inner.is_some() && self.at(name, x, y) == inner;
        // axes that the result does not have are in the order of the first operand that has them, in all operands
        let within = |name: &Name| y.iter().chain(x).flat_map(|v| &v.axes).position(|a| a.name == *name);
        let mut axes = v.axes.clone();
        axes.sort_by_key(|a| (is_inner(&a.name), self.at(&a.name, x, y), within(&a.name)));
        let mut step = 1;
        for i in (0..axes.len()).rev() {
            if !is_inner(&axes[i].name) && axes.get(i + 1).is_some_and(|next| is_inner(&next.name)) {
                step = usize::next_multiple_of(step, multiple);
            }
            axes[i].step = step;
            step *= axes[i].size;
        }
        // in the order of the view that it is a copy of
        let axes = v.axes.iter().map(|a| axes.iter().find(|b| b.name == a.name).unwrap_or(a).clone()).collect();
        (View { buffer: Buffer(u32::MAX), start: 0, axes }, step.next_multiple_of(multiple))
    }
}

/// Takes out the last loop, or the largest one, so that the kernel starts as rarely as possible.
fn take(all: &mut Vec<Loop>, last: bool) -> Option<Loop> {
    let largest = (0..all.len()).max_by_key(|k| all[*k].size)?;
    Some(all.remove(if last { all.len() - 1 } else { largest }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn name(n: &str) -> Name {
        Name::new(n).unwrap()
    }

    /// A value with all cells next to each other, as in `heads:16 d:64`.
    fn view(axes: &str) -> View {
        View::whole(Buffer(0), axes.split(' ').map(|a| a.split_once(':').unwrap()).map(|(n, s)| (name(n), s.parse().unwrap())))
    }

    fn show(l: &Loops) -> String {
        let one = |l: &Loop| format!("{}{:?}", l.size, l.steps);
        let of = l.of.iter().map(|(at, l)| format!("{at:?}{}", one(l)));
        of.chain(l.more.iter().map(|l| format!("+{}", one(l)))).collect::<Vec<_>>().join(" ")
    }

    /// A shape with these loops, `m: in x0 y` and so on, or `n: named`. The first letters are loops whose cells are lines of the result.
    fn shape(line: &str, loops: &[(char, Axes)]) -> Shape {
        Shape { loops: loops.iter().map(|(at, axes)| (At(*at), (axes.clone(), line.contains(*at)))).collect() }
    }

    fn product() -> Shape {
        shape("n", &[('m', Axes::In(vec![0, 2])), ('n', Axes::In(vec![1, 2])), ('k', Axes::In(vec![0, 1])), ('g', Axes::Rest)])
    }

    #[test_case("tok:5 hidden:8", "hidden:8 heads:2 d:6", "tok:5 heads:2 d:6" => "k8[1, 12, 0] m5[8, 0, 12] n12[0, 1, 1]"; "heads and d are one loop")]
    #[test_case("tok:5 heads:2 d:6", "heads:2 d:6 hidden:8", "tok:5 hidden:8" => "k12[1, 8, 0] m5[12, 0, 8] n8[0, 1, 1]"; "two summed axes are one loop")]
    #[test_case("tok:5 heads:2 d:6", "past:7 heads:2 d:6", "tok:5 heads:2 past:7" => "g2[6, 6, 7] k6[1, 1, 0] m5[12, 0, 14] n7[0, 12, 1]"; "an axis of all three")]
    #[test_case("a:2 k:3 b:4", "k:3 c:5", "a:2 b:4 c:5" => "k3[4, 5, 0] m4[1, 0, 5] n5[0, 1, 1] +2[12, 0, 20]"; "rows that are apart")]
    #[test_case("a:2 k:1", "k:1 c:5", "a:2 c:5" => "m2[1, 0, 5] n5[0, 1, 1]"; "one cell is no loop")]
    #[test_case("a:2 k:0", "k:0 c:5", "a:2 c:5" => "k0[1, 5, 0] m2[0, 0, 5] n5[0, 1, 1]"; "nothing to sum")]
    #[test_case("a:2 j:3 k:4", "k:4 j:3 c:5", "a:2 c:5" => "the axes of the loop `k` are in different orders, or have gaps"; "summed in another order")]
    fn a_product(a: &str, b: &str, y: &str) -> String {
        product().loops(&[view(a), view(b)], &[view(y)]).map_or_else(|e| e.to_string(), |l| show(&l))
    }

    #[test_case("tok:5 h:2 d:6", "tok:5 h:2 d:6" => "n60[1, 1, 1]"; "all one loop")]
    #[test_case("tok:5 h:2 d:6", "tok:5 d:6" => "g5[12, 6, 12] m2[6, 0, 6] n6[1, 1, 1]"; "an axis that one operand lacks")]
    #[test_case("a:2 b:3 c:4 d:5", "d:5 c:4 b:3 a:2" => "g4[5, 6, 5] m3[20, 2, 20] n5[1, 24, 1] +2[60, 1, 60]"; "more axes than loops")]
    fn cell_by_cell(a: &str, b: &str) -> String {
        let s = shape("n", &[('n', Axes::Rest), ('m', Axes::Rest), ('g', Axes::Rest)]);
        show(&s.loops(&[view(a), view(b)], &[view(a)]).unwrap())
    }

    #[test]
    fn a_line_in_the_middle() {
        let x = view("a:2 b:3 c:4");
        let l = shape("n", &[('n', Axes::Named(vec![name("b")])), ('m', Axes::Rest), ('g', Axes::Rest)]);
        assert_eq!(show(&l.loops(std::slice::from_ref(&x), std::slice::from_ref(&x)).unwrap()), "g4[1, 1] m2[12, 12] n3[4, 4]");
        // a copy with the lines at multiples of 16
        let (near, cells) = l.near(std::slice::from_ref(&x), std::slice::from_ref(&x), 0, Some(At('n')), 16);
        assert_eq!((near.axes.iter().map(|a| a.step).collect::<Vec<_>>(), cells), (vec![64, 1, 16], 128));
    }

    /// Copies of both operands make the sum one loop.
    #[test]
    fn copies_have_one_order() {
        let y = [view("a:2 c:5")];
        let x = [view("a:2 j:3 k:4"), view("k:4 j:3 c:5")];
        let s = product();
        let near = [s.near(&x, &y, 0, Some(At('k')), 1).0, s.near(&x, &y, 1, Some(At('n')), 1).0];
        assert_eq!(show(&s.loops(&near, &y).unwrap()), "k12[1, 5, 0] m2[12, 0, 5] n5[0, 1, 1]");
    }

    /// `q[tok, heads, d], k[past, heads, d], v[past, heads, d] d=d past=past`: three operands, and a loop of two of them.
    #[test]
    fn an_instruction_that_nobody_here_knows() {
        let x = [view("tok:5 heads:2 d:4"), view("past:3 heads:2 d:4"), view("past:3 heads:2 d:4")];
        let mut s = shape("d", &[('d', Axes::Named(vec![name("d")])), ('k', Axes::In(vec![1, 2])), ('m', Axes::In(vec![0, 3])), ('g', Axes::Rest)]);
        assert_eq!(show(&s.loops(&x, &x[..1]).unwrap()), "d4[1, 1, 1, 1] g2[4, 4, 4, 4] k3[0, 8, 8, 0] m5[8, 0, 0, 8]");
        s.loops.remove(&At('k'));
        assert_eq!(s.loops(&x, &x[..1]).unwrap_err(), NoLoops::Nowhere(name("past")));
    }

    /// `topk`: an axis that only the results have, and the second of them has its axes in another order.
    #[test]
    fn two_results() {
        let (x, y) = ([view("a:5 b:9")], [view("a:5 k:2"), view("k:2 a:5")]);
        let mut s = shape("", &[('n', Axes::Named(vec![name("b")])), ('k', Axes::In(vec![1, 2])), ('m', Axes::Rest)]);
        assert_eq!(show(&s.loops(&x, &y).unwrap()), "k2[0, 1, 5] m5[9, 2, 1] n9[1, 0, 0]");
        assert_eq!(s.near(&x, &y, 2, Some(At('k')), 4).0.axes.iter().map(|a| a.step).collect::<Vec<_>>(), [1, 4]);
        s.loops.remove(&At('k'));
        assert_eq!(show(&s.loops(&x, &y).unwrap()), "m5[9, 2, 1] n9[1, 0, 0] +2[0, 1, 5]");
        assert_eq!(s.loops(&x, &[y[0].clone(), view("k:2")]).unwrap_err(), NoLoops::Nowhere(name("a")));
    }

    #[test]
    fn a_loop_in_pieces() {
        let x = [view("a:7 b:3")];
        let l = shape("n", &[('n', Axes::Named(vec![name("b")])), ('m', Axes::Rest)]).loops(&x, &x).unwrap();
        let all: Vec<_> = l.pieces(At('m'), 3).iter().map(|(first, l)| format!("{first}: {}", show(l))).collect();
        assert_eq!(all, ["0: m3[3, 3] n3[1, 1]", "3: m3[3, 3] n3[1, 1]", "6: m1[3, 3] n3[1, 1]"]);
    }

    /// The end of the last line is room as well, because a kernel can read zeros behind it.
    #[test]
    fn a_single_line_has_room_behind_it() {
        let (x, y) = ([view("k:7"), view("k:7 c:5")], [view("c:5")]);
        assert_eq!(product().near(&x, &y, 0, Some(At('k')), 16).1, 16);
    }
}
