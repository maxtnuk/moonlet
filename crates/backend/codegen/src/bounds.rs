//! Axes with an upper bound, `tok:..4096`: the numbers that depend on their sizes, as formulas in the source.
//!
//! What such a program means is said by the programs with a number in the place of the bound ([`moonlet::sizes`]). So the source is made from
//! several of these programs at once, its *versions*: everything that is a number in the source is worked out for each of them, by
//! the code that the interpreter uses, as a [`Num`]. If all versions agree, the source has that number. Otherwise it has a formula, and the
//! formula gives the right number in every version, or there is no source.
//!
//! # Why these versions are enough
//! Every number is a product: a constant, and for each axis some of n (its size) and ⌈n/k⌉ (its cells in one of k pieces). Let two different
//! products of ⌈n/k⌉ be equal for n = 1, so that their constants are equal, and take the smallest k that they do not have equally often.
//! For n = k + 1, ⌈n/k⌉ is 2 and the factors with a larger k are 1, so there the products differ. The versions have n = 1 and
//! n = k + 1 for every k, so only one product fits, unless k is as large as the bound: then the factor is always 1. Where a device's
//! cells end before the padding is no product, and is written from the place where they start.

use crate::Error;
use moonlet::sizes::{Given, Renamed};
use moonlet::{Instr, Name, Size, Sizes, Type};
use moonlet_runtime::loads;
use moonlet_split::DeviceProgram;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// A number of the source: what it is in every version of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Num(pub Vec<usize>);

impl Num {
    /// The number, if it is the same in every version.
    pub fn fixed(&self) -> Option<usize> {
        self.0.iter().all(|n| *n == self.0[0]).then_some(self.0[0])
    }

    pub fn times(&self, n: usize) -> Num {
        Num(self.0.iter().map(|m| m * n).collect())
    }

    /// The number of the last version, which has the largest sizes.
    pub fn largest(&self) -> usize {
        self.0[self.0.len() - 1]
    }

    pub fn less(&self, other: &Num) -> Num {
        self.zip(other, |a, b| a - b)
    }

    fn zip(&self, other: &Num, f: impl Fn(usize, usize) -> usize) -> Num {
        Num(self.0.iter().zip(&other.0).map(|(a, b)| f(*a, *b)).collect())
    }
}

/// The first and the last number of every version, as two numbers of the source. The end is not a part of it.
pub(crate) type Span = [Num; 2];

pub(crate) fn span(all: impl Iterator<Item = Range<usize>> + Clone) -> Span {
    [Num(all.clone().map(|r| r.start).collect()), Num(all.map(|r| r.end).collect())]
}

/// Lists of the same length, one per version, as one list of numbers.
pub(crate) fn nums(versions: &[Vec<usize>]) -> Vec<Num> {
    (0..versions[0].len()).map(|k| Num(versions.iter().map(|v| v[k]).collect())).collect()
}

/// The same for the cells of a value.
pub(crate) fn spans(versions: &[Vec<Range<usize>>]) -> Vec<Span> {
    (0..versions[0].len()).map(|k| span(versions.iter().map(|v| v[k].clone()))).collect()
}

/// Axes that always have the same size, because `rename` makes one from the other.
struct Class {
    axes: BTreeSet<Name>,
    max: usize,
    /// The numbers of pieces that they are padded for.
    parts: BTreeSet<usize>,
    /// The name in the source.
    name: String,
}

/// All sizes that a system finds when it starts.
#[derive(Default)]
pub(crate) struct Bounded {
    classes: Vec<Class>,
    /// The size of every class in every version. The first has 1 everywhere, and the last the bounds.
    at: Vec<Vec<usize>>,
    sizes: Vec<Sizes>,
    /// What [`moonlet_device::Bounds`](https://docs.rs/moonlet-device) needs: inputs and their types, and renamed axes.
    inputs: BTreeMap<String, Type>,
    renamed: Vec<Renamed>,
}

/// How a formula writes a class: n for `None`, and ⌈n/k⌉ for k.
type Variable = (usize, Option<usize>);

impl Bounded {
    /// Looks at all programs of a system.
    pub fn of<'a>(programs: impl Iterator<Item = &'a DeviceProgram> + Clone) -> Result<Bounded, Error> {
        let instrs: Vec<&Instr> = programs.clone().flat_map(|p| p.instrs()).collect();
        let renamed = Renamed::all(&instrs);
        let mut classes: Vec<Class> = vec![];
        for a in instrs.iter().flat_map(|i| i.outs()).flat_map(|v| &v.ty.axes) {
            let Some(max) = a.size.bound() else { continue };
            let one = Class { axes: [a.name.clone()].into(), max, parts: if let Size::PaddedUpTo { parts, .. } = a.size { [parts].into() } else { [].into() }, name: String::new() };
            join(&mut classes, one);
        }
        for r in &renamed {
            join(&mut classes, Class { axes: [r.from.clone(), r.to.clone()].into(), max: r.max, parts: [].into(), name: String::new() });
        }
        if classes.is_empty() {
            return Ok(Bounded::default());
        }
        let mut used = BTreeSet::new();
        for c in &mut classes {
            let name = crate::emit::plain(c.axes.first().expect("a class has an axis"));
            // only names with other letters than those of ASCII can be the same
            c.name = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}x"))).find(|n| !used.contains(n)).expect("endless");
            used.insert(c.name.clone());
        }
        let bounded = |ty: &Type| ty.axes.iter().any(|a| a.size.bound().is_some());
        let inputs: BTreeMap<String, Type> = programs.flat_map(loads).filter(|(_, _, ty)| bounded(ty)).map(|(_, v, ty)| (v, ty.clone())).collect();
        let at = versions(&classes);
        let size = |sizes: &[usize], name: &Name| classes.iter().position(|c| c.axes.contains(name)).map(|c| sizes[c]);
        let of = |sizes: &Vec<usize>| {
            let given: Vec<_> = inputs.iter().map(|(v, ty)| Given { name: v.clone(), ty, shape: ty.axes.iter().map(|a| size(sizes, &a.name).unwrap_or(1)).collect() }).collect();
            Sizes::find(&given, &instrs)
        };
        let sizes = at.iter().map(of).collect::<Result<_, _>>()?;
        Ok(Bounded { classes, at, sizes, inputs, renamed })
    }

    /// Whether there are no such axes.
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The program for every version; only the program itself if all sizes are known.
    pub fn versions(&self, p: &DeviceProgram) -> Result<Vec<DeviceProgram>, Error> {
        if self.is_empty() {
            return Ok(vec![p.clone()]);
        }
        Ok(self.sizes.iter().map(|s| p.with_sizes(s)).collect::<Result<_, _>>()?)
    }

    fn name(&self, (class, parts): Variable) -> String {
        let name = &self.classes[class].name;
        parts.map_or(format!("size_{name}"), |k| format!("part_{name}_{k}"))
    }

    /// The table with what an executable reads the sizes from.
    pub fn table(&self) -> String {
        let inputs: String = self.inputs.iter().map(|(v, ty)| format!("        ({v:?}, {:?}),\n", format!("{ty}"))).collect();
        let renamed: Vec<_> = self.renamed.iter().map(|r| format!("({:?}, {:?}, {})", r.from.as_str(), r.to.as_str(), r.max)).collect();
        format!("static SIZES: Bounds = Bounds {{\n    inputs: &[\n{inputs}    ],\n    renamed: &[{}],\n}};\n", renamed.join(", "))
    }
}

/// Adds a class, together with those that have an axis of it.
fn join(classes: &mut Vec<Class>, mut one: Class) {
    let (same, others): (Vec<_>, Vec<_>) = std::mem::take(classes).into_iter().partition(|c| !c.axes.is_disjoint(&one.axes));
    for c in same {
        one.axes.extend(c.axes);
        one.parts.extend(c.parts);
        one.max = one.max.min(c.max);
    }
    *classes = others;
    classes.push(one);
}

/// The sizes that are tried: those that the proof above needs, and more where mistakes are likely.
fn versions(classes: &[Class]) -> Vec<Vec<usize>> {
    let most: Vec<usize> = classes.iter().map(|c| c.max).collect();
    let mut all = vec![vec![1; classes.len()]];
    for (k, c) in classes.iter().enumerate() {
        let mut sizes: BTreeSet<usize> = [1, 2, 3, 5, 7, c.max - 1].into();
        c.parts.iter().for_each(|p| sizes.extend([p - 1, *p, p + 1, 2 * p + 1, c.max / p * p]));
        sizes.retain(|n| (1..c.max).contains(n));
        all.extend(sizes.into_iter().map(|n| {
            let mut one = most.clone();
            one[k] = n;
            one
        }));
    }
    all.push(most);
    all
}

/// Sizes that a piece of source uses.
pub(crate) type Used = BTreeSet<Variable>;

/// Writes numbers for one program, and remembers which sizes the source uses.
pub(crate) struct Formulas<'a> {
    of: &'a Bounded,
    used: RefCell<Used>,
}

impl<'a> Formulas<'a> {
    pub fn new(of: &'a Bounded) -> Formulas<'a> {
        Formulas { of, used: RefCell::default() }
    }

    /// Begins to note sizes for another piece of source.
    pub fn swap(&self, next: Used) -> Used {
        self.used.replace(next)
    }

    /// The sizes in a piece of source. Some were noted for a formula that was not written in the end.
    pub fn within(&self, mut sizes: Used, text: &str) -> Used {
        let words: BTreeSet<&str> = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').collect();
        sizes.retain(|v| words.contains(&self.of.name(*v)[..]));
        sizes
    }

    /// Notes that these are used, and gives their names.
    pub fn mention(&self, sizes: Used) -> Vec<String> {
        let names = sizes.iter().map(|v| self.of.name(*v)).collect();
        self.used.borrow_mut().extend(sizes);
        names
    }

    fn cells(&self, class: usize, parts: usize) -> Num {
        Num(self.of.at.iter().map(|n| n[class].div_ceil(parts)).collect())
    }

    fn write(&self, class: usize, parts: usize) -> String {
        let v = (class, Some(parts).filter(|k| *k > 1));
        self.used.borrow_mut().insert(v);
        self.of.name(v)
    }

    /// `3 * part_tok_4 * size_lat`, or the number if it is the same in every version.
    pub fn num(&self, n: &Num) -> Result<String, Error> {
        if let Some(n) = n.fixed() {
            return Ok(n.to_string());
        }
        let wrong = || Error::NoFormula { numbers: n.0.clone() };
        // the first version has the size 1 everywhere, so this is the constant
        let first = n.0[0];
        let (mut made, mut factors) = (Num(vec![first; n.0.len()]), vec![]);
        for (c, class) in self.of.classes.iter().enumerate() {
            let at = |size: usize| self.of.at.iter().position(|v| v[c] == size && v.iter().zip(&self.of.classes).enumerate().all(|(k, (n, o))| k == c || *n == o.max));
            let mut mine: Vec<Num> = vec![];
            for parts in std::iter::once(1).chain(class.parts.iter().copied().filter(|k| *k > 1 && *k < class.max)) {
                // the bound itself can be 1, and then nothing depends on it
                let (Some(one), Some(two)) = (at(1), at(parts + 1)) else { continue };
                let known: usize = mine.iter().map(|m| m.0[two]).product();
                let mut rest = n.0[two].checked_div(n.0[one] * known).ok_or_else(wrong)?;
                while rest > 1 {
                    let factor = self.cells(c, parts);
                    made = made.zip(&factor, |a, b| a * b);
                    factors.push(self.write(c, parts));
                    mine.push(factor);
                    rest /= 2;
                }
            }
        }
        if made != *n {
            return Err(wrong());
        }
        Ok((first > 1).then(|| first.to_string()).into_iter().chain(factors).collect::<Vec<_>>().join(" * "))
    }

    /// `[3, part_tok_4]`
    pub fn list(&self, all: &[Num]) -> Result<String, Error> {
        Ok(format!("[{}]", all.iter().map(|n| self.num(n)).collect::<Result<Vec<_>, _>>()?.join(", ")))
    }

    /// `[0..3, part_tok_4..2 * part_tok_4]`
    pub fn block(&self, all: &[Span]) -> Result<String, Error> {
        let one = |[from, to]: &Span| Ok(format!("{}..{}", self.num(from)?, self.num(to)?));
        Ok(format!("[{}]", all.iter().map(one).collect::<Result<Vec<_>, Error>>()?.join(", ")))
    }

    /// The size of an axis with an upper bound, and its name in the source.
    fn size(&self, axis: &Name) -> Option<(Num, String)> {
        let c = self.of.classes.iter().position(|c| c.axes.contains(axis))?;
        Some((self.cells(c, 1), self.write(c, 1)))
    }

    /// How many of the cells of an axis that a device has are not padding.
    pub fn count(&self, axis: &Name, cells: &Span, count: &Num) -> Result<String, Error> {
        let Some((size, name)) = self.size(axis) else { return self.num(count) };
        if cells[0].fixed() == Some(0) && *count == size {
            return Ok(name);
        }
        let here = cells[1].less(&cells[0]);
        if size.zip(&cells[0], |n, from| n.saturating_sub(from)).zip(&here, usize::min) != *count {
            return Err(Error::NoFormula { numbers: count.0.clone() });
        }
        let after = if cells[0].fixed() == Some(0) { name } else { format!("{name}.saturating_sub({})", self.num(&cells[0])?) };
        Ok(format!("{after}.min({})", self.num(&here)?))
    }

    /// The place `at` of an axis that is padded, or its end if it comes before that: `least`.
    pub fn least(&self, axis: &Name, at: &Num, least: &Num) -> Result<String, Error> {
        if at == least {
            return self.num(at);
        }
        let Some((size, name)) = self.size(axis) else { return self.num(least) };
        if *least == size {
            return Ok(name);
        }
        if size.zip(at, usize::min) != *least {
            return Err(Error::NoFormula { numbers: least.0.clone() });
        }
        Ok(format!("{name}.min({})", self.num(at)?))
    }

    /// Defines sizes, at the start of a function that has the device `d`.
    pub fn definitions(&self, mut used: Used) -> String {
        let axis = |c: usize| self.of.classes[c].axes.first().expect("a class has an axis");
        let whole: Vec<Variable> = used.iter().map(|(c, _)| (*c, None)).collect();
        used.extend(whole);
        let one = |v: Variable| match v {
            (c, None) => format!("    // at most {}\n    let {} = d.size({:?});\n", self.of.classes[c].max, self.of.name(v), axis(c).as_str()),
            (c, Some(k)) => format!("    // the cells in one of {k} pieces, padding included\n    let {} = {}.div_ceil({k});\n", self.of.name(v), self.of.name((c, None))),
        };
        let all: String = used.into_iter().map(one).collect();
        if all.is_empty() { all } else { format!("{all}\n") }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(name: &str) -> Name {
        Name::new(name).unwrap()
    }

    /// `tok` with at most 100 entries, which is also called `t`, and `lat` with at most 9.
    fn two() -> Bounded {
        let class = |axes: &[&str], max, parts: &[usize]| Class { axes: axes.iter().map(|a| axis(a)).collect(), max, parts: parts.iter().copied().collect(), name: axes[0].to_string() };
        let classes = vec![class(&["t", "tok"], 100, &[4, 6, 8]), class(&["lat"], 9, &[2, 16])];
        Bounded { at: versions(&classes), classes, ..Bounded::default() }
    }

    fn num(b: &Bounded, f: impl Fn(usize, usize) -> usize) -> Num {
        Num(b.at.iter().map(|n| f(n[0], n[1])).collect())
    }

    #[test]
    fn numbers_become_products() {
        let b = two();
        let f = Formulas::new(&b);
        let text = |g: fn(usize, usize) -> usize| f.num(&num(&b, g)).unwrap();
        assert_eq!(text(|_, _| 12), "12");
        assert_eq!(text(|n, _| n), "size_t");
        assert_eq!(text(|n, _| 3 * n.div_ceil(6)), "3 * part_t_6");
        assert_eq!(text(|n, m| 2 * n * n.div_ceil(4) * n.div_ceil(8) * m.div_ceil(2)), "2 * size_t * part_t_4 * part_t_8 * part_lat_2");
        assert_eq!(text(|n, _| n.div_ceil(8) * n.div_ceil(8)), "part_t_8 * part_t_8");
        // more pieces than entries: each has at most one
        assert_eq!(text(|_, m| 5 * m.div_ceil(16)), "5");
    }

    /// `part_t_4` is not in `part_t_40`.
    #[test]
    fn sizes_in_a_piece_of_source() {
        let b = two();
        let f = Formulas::new(&b);
        [1, 4, 8].iter().for_each(|k| drop(f.write(0, *k)));
        let used = f.swap(Used::new());
        assert_eq!(f.within(used.clone(), "y[size_t + part_t_40]"), [(0, None)].into());
        assert_eq!(f.mention(f.within(used, "f(part_t_8)")), ["part_t_8"]);
        // the whole size is needed to define a part of it
        let defined = f.definitions(f.swap(Used::new()));
        assert!(defined.contains("let size_t = d.size(\"t\");") && defined.contains("let part_t_8 = size_t.div_ceil(8);") && !defined.contains("part_t_4"), "{defined}");
    }

    #[test]
    fn what_is_no_product_has_no_formula() {
        let b = two();
        let wrong: [fn(usize, usize) -> usize; 5] = [|n, _| n + 1, |n, _| n / 4, |n, _| n.div_ceil(5), |n, m| n + m, |n, _| n.min(99)];
        for f in wrong {
            assert!(Formulas::new(&b).num(&num(&b, f)).is_err());
        }
    }

    #[test]
    fn cells_that_are_not_padding() {
        let b = two();
        let f = Formulas::new(&b);
        let count = |from: fn(usize) -> usize, to: fn(usize) -> usize| {
            let count = num(&b, |n, _| n.clamp(from(n), to(n)) - from(n));
            f.count(&axis("tok"), &[num(&b, |n, _| from(n)), num(&b, |n, _| to(n))], &count).unwrap()
        };
        assert_eq!(count(|_| 0, |n| n), "size_t");
        assert_eq!(count(|_| 0, |n| n.next_multiple_of(8)), "size_t");
        assert_eq!(count(|_| 0, |n| n.div_ceil(4)), "size_t.min(part_t_4)");
        assert_eq!(count(|n| 3 * n.div_ceil(4), |n| 4 * n.div_ceil(4)), "size_t.saturating_sub(3 * part_t_4).min(part_t_4)");
        let wrong = f.count(&axis("tok"), &[num(&b, |_, _| 0), num(&b, |n, _| n.div_ceil(4))], &num(&b, |n, _| n.div_ceil(4) - n / 100));
        assert!(wrong.is_err());
    }

    /// The proof at the top of this file, tried out: products that are equal in all versions are equal for every size.
    #[test]
    fn the_versions_tell_products_apart() {
        for max in 1..40 {
            let class = Class { axes: [axis("t")].into(), max, parts: [2, 3, 4, 6, 9, 30].into(), name: "t".to_string() };
            let at: Vec<usize> = versions(&[class]).into_iter().map(|v| v[0]).collect();
            let all: Vec<[usize; 3]> = [1, 2, 3, 4, 6, 9, 30].into_iter().flat_map(|a| [1, 3, 4, 9, 30].map(|b| [a, b])).flat_map(|[a, b]| [1, 2].map(|c| [a, b, c])).collect();
            let value = |[a, b, c]: &[usize; 3], n: usize| n.div_ceil(*a) * n.div_ceil(*b) * c;
            for (p, q) in all.iter().flat_map(|p| all.iter().map(move |q| (p, q))) {
                if at.iter().all(|n| value(p, *n) == value(q, *n)) {
                    assert!((1..=max).all(|n| value(p, n) == value(q, n)), "at most {max}: {p:?} and {q:?}");
                }
            }
        }
    }
}
