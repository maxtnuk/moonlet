//! Numbers as formulas with the sizes.

use super::{Bounded, Num, Span, Variable};
use crate::Error;
use moonlet::Name;
use std::cell::RefCell;
use std::collections::BTreeSet;

/// The sizes that a piece of source uses.
pub(crate) type Used = BTreeSet<Variable>;

/// Writes the numbers of one program. Remembers which sizes the source uses.
pub(crate) struct Formulas<'a> {
    of: &'a Bounded,
    used: RefCell<Used>,
}

impl<'a> Formulas<'a> {
    pub fn new(of: &'a Bounded) -> Formulas<'a> {
        Formulas { of, used: RefCell::default() }
    }

    /// Begins to note sizes for another piece of source, and returns those of this one.
    pub fn swap(&self, next: Used) -> Used {
        self.used.replace(next)
    }

    /// Those of `sizes` that `text` has: some were noted for a formula that was not written in the end.
    pub fn within(&self, mut sizes: Used, text: &str) -> Used {
        let words: BTreeSet<&str> = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').collect();
        sizes.retain(|v| words.contains(&self.of.name(*v)[..]));
        sizes
    }

    /// Notes the sizes that a function needs which is called here, and returns their names.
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
        let one = |s: &Span| Ok(format!("{}..{}", self.num(&s.from)?, self.num(&s.to)?));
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
        if cells.from.fixed() == Some(0) && *count == size {
            return Ok(name);
        }
        let here = cells.len();
        if size.zip(&cells.from, |n, from| n.saturating_sub(from)).zip(&here, usize::min) != *count {
            return Err(Error::NoFormula { numbers: count.0.clone() });
        }
        let after = if cells.from.fixed() == Some(0) { name } else { format!("{name}.saturating_sub({})", self.num(&cells.from)?) };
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

    /// The definitions of these sizes, for the start of a function that has the device `d`.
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
    use super::super::bounded::Class;
    use super::*;

    fn axis(name: &str) -> Name {
        Name::new(name).unwrap()
    }

    /// `tok` with at most 100 entries, which is also called `t`, and `lat` with at most 9.
    fn two() -> Bounded {
        let class = |axes: &[&str], max, parts: &[usize]| Class { axes: axes.iter().map(|a| axis(a)).collect(), max, parts: parts.iter().copied().collect(), name: axes[0].to_string() };
        let classes = vec![class(&["t", "tok"], 100, &[4, 6, 8]), class(&["lat"], 9, &[2, 16])];
        Bounded { at: Class::versions(&classes), classes, ..Bounded::default() }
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
            f.count(&axis("tok"), &Span { from: num(&b, |n, _| from(n)), to: num(&b, |n, _| to(n)) }, &count).unwrap()
        };
        assert_eq!(count(|_| 0, |n| n), "size_t");
        assert_eq!(count(|_| 0, |n| n.next_multiple_of(8)), "size_t");
        assert_eq!(count(|_| 0, |n| n.div_ceil(4)), "size_t.min(part_t_4)");
        assert_eq!(count(|n| 3 * n.div_ceil(4), |n| 4 * n.div_ceil(4)), "size_t.saturating_sub(3 * part_t_4).min(part_t_4)");
        let wrong = f.count(&axis("tok"), &Span { from: num(&b, |_, _| 0), to: num(&b, |n, _| n.div_ceil(4)) }, &num(&b, |n, _| n.div_ceil(4) - n / 100));
        assert!(wrong.is_err());
    }

}
