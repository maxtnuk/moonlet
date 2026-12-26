//! The axes with an upper bound of a system, and the sizes that are tried.

use super::Variable;
use crate::Error;
use moonlet::sizes::{Given, Renamed};
use moonlet::{Instr, Name, Size, Sizes, Type};
use moonlet_split::DeviceProgram;
use std::collections::{BTreeMap, BTreeSet};

/// Axes that always have the same size, because `rename` makes one from the other.
pub(super) struct Class {
    pub axes: BTreeSet<Name>,
    pub max: usize,
    /// The numbers of pieces that the axes are padded for.
    pub parts: BTreeSet<usize>,
    /// What the names of the sizes in the source end with: `size_tok`.
    pub name: String,
}

impl Class {
    /// The classes of all axes that have an upper bound.
    fn all(instrs: &[&Instr], renamed: &[Renamed]) -> Vec<Class> {
        let mut classes: Vec<Class> = vec![];
        for a in instrs.iter().flat_map(|i| i.outs()).flat_map(|v| &v.ty.axes) {
            let Some(max) = a.size.bound() else { continue };
            let one = Class { axes: [a.name.clone()].into(), max, parts: if let Size::PaddedUpTo { parts, .. } = a.size { [parts].into() } else { [].into() }, name: String::new() };
            one.join(&mut classes);
        }
        for r in renamed {
            Class { axes: [r.from.clone(), r.to.clone()].into(), max: r.max, parts: [].into(), name: String::new() }.join(&mut classes);
        }
        let mut used = BTreeSet::new();
        for c in &mut classes {
            let name = crate::emit::plain(c.axes.first().expect("a class has an axis"));
            // only names with other letters than those of ASCII can be the same
            c.name = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}x"))).find(|n| !used.contains(n)).expect("endless");
            used.insert(c.name.clone());
        }
        classes
    }

    /// Adds this class, and makes it one with those that share an axis with it.
    fn join(mut self, classes: &mut Vec<Class>) {
        let (same, others): (Vec<_>, Vec<_>) = std::mem::take(classes).into_iter().partition(|c| !c.axes.is_disjoint(&self.axes));
        for c in same {
            self.axes.extend(c.axes);
            self.parts.extend(c.parts);
            self.max = self.max.min(c.max);
        }
        *classes = others;
        classes.push(self);
    }

    /// The sizes to try: those that the proof in `numbers` needs, and more where mistakes are likely.
    pub fn versions(classes: &[Class]) -> Vec<Vec<usize>> {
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
}

/// The axes with an upper bound of a system, and what it needs to find their sizes when it starts.
#[derive(Default)]
pub(crate) struct Bounded {
    pub(super) classes: Vec<Class>,
    /// The size of every class in every version. The first has 1 everywhere, and the last the bounds.
    pub(super) at: Vec<Vec<usize>>,
    pub(super) sizes: Vec<Sizes>,
    /// What [`moonlet_device::Bounds`](https://docs.rs/moonlet-device) needs: inputs and their types, and renamed axes.
    pub(super) inputs: BTreeMap<String, Type>,
    pub(super) renamed: Vec<Renamed>,
}

impl Bounded {
    /// Of all programs of a system.
    pub fn of<'a>(programs: impl Iterator<Item = &'a DeviceProgram> + Clone) -> Result<Bounded, Error> {
        let instrs: Vec<&Instr> = programs.clone().flat_map(|p| p.instrs()).collect();
        let renamed = Renamed::all(&instrs);
        let classes = Class::all(&instrs, &renamed);
        if classes.is_empty() {
            return Ok(Bounded::default());
        }
        let bounded = |ty: &Type| ty.axes.iter().any(|a| a.size.bound().is_some());
        let inputs: BTreeMap<String, Type> = programs.flat_map(DeviceProgram::loads).filter(|r| bounded(&r.ty)).map(|r| (r.input, r.ty)).collect();
        let at = Class::versions(&classes);
        let size = |sizes: &[usize], name: &Name| classes.iter().position(|c| c.axes.contains(name)).map(|c| sizes[c]);
        let of = |sizes: &Vec<usize>| {
            let given: Vec<_> = inputs.iter().map(|(v, ty)| Given { name: v.clone(), ty, shape: ty.axes.iter().map(|a| size(sizes, &a.name).unwrap_or(1)).collect() }).collect();
            Sizes::find(&given, &instrs)
        };
        let sizes = at.iter().map(of).collect::<Result<_, _>>()?;
        Ok(Bounded { classes, at, sizes, inputs, renamed })
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The program with the sizes of each version, or only the program itself if all sizes are known.
    pub fn versions(&self, p: &DeviceProgram) -> Result<Vec<DeviceProgram>, Error> {
        if self.is_empty() {
            return Ok(vec![p.clone()]);
        }
        Ok(self.sizes.iter().map(|s| p.with_sizes(s)).collect::<Result<_, _>>()?)
    }

    pub(super) fn name(&self, (class, parts): Variable) -> String {
        let name = &self.classes[class].name;
        parts.map_or(format!("size_{name}"), |k| format!("part_{name}_{k}"))
    }

    /// What an executable reads the sizes from.
    pub fn table(&self) -> String {
        let inputs: String = self.inputs.iter().map(|(v, ty)| format!("        ({v:?}, {:?}),\n", format!("{ty}"))).collect();
        let renamed: Vec<_> = self.renamed.iter().map(|r| format!("({:?}, {:?}, {})", r.from.as_str(), r.to.as_str(), r.max)).collect();
        format!("static SIZES: Bounds = Bounds {{\n    inputs: &[\n{inputs}    ],\n    renamed: &[{}],\n}};\n", renamed.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The proof in `numbers`, tried out: products that are equal in all versions are equal for every size.
    #[test]
    fn the_versions_tell_products_apart() {
        for max in 1..40 {
            let class = Class { axes: [Name::new("t").unwrap()].into(), max, parts: [2, 3, 4, 6, 9, 30].into(), name: "t".to_string() };
            let at: Vec<usize> = Class::versions(&[class]).into_iter().map(|v| v[0]).collect();
            let all: Vec<[usize; 3]> = [1, 2, 3, 4, 6, 9, 30].into_iter().flat_map(|a| [1, 3, 4, 9, 30].map(|b| [a, b])).flat_map(|[a, b]| [1, 2].map(|c| [a, b, c])).collect();
            let value = |[a, b, c]: &[usize; 3], n: usize| n.div_ceil(*a) * n.div_ceil(*b) * c;
            for (p, q) in all.iter().flat_map(|p| all.iter().map(move |q| (p, q))) {
                if at.iter().all(|n| value(p, *n) == value(q, *n)) {
                    assert!((1..=max).all(|n| value(p, n) == value(q, n)), "at most {max}: {p:?} and {q:?}");
                }
            }
        }
    }

    fn class(axes: &[&str], max: usize, parts: &[usize]) -> Class {
        Class { axes: axes.iter().map(|a| Name::new(a).unwrap()).collect(), max, parts: parts.iter().copied().collect(), name: String::new() }
    }

    /// `{a b} {c d}` and then `{b c}`: all are one, with the smallest bound, because the size of `a` is that of `d`.
    #[test]
    fn axes_with_one_size() {
        let mut all = vec![];
        [class(&["a", "b"], 9, &[2]), class(&["c", "d"], 7, &[4]), class(&["e"], 5, &[]), class(&["b", "c"], 8, &[])].into_iter().for_each(|c| c.join(&mut all));
        let found: Vec<_> = all.iter().map(|c| (c.axes.iter().map(|a| a.as_str()).collect::<String>(), c.max, c.parts.iter().copied().collect::<Vec<_>>())).collect();
        assert_eq!(found, [("e".into(), 5, vec![]), ("abcd".into(), 7, vec![2, 4])]);
    }

    /// While one size is tried the other one is its bound. Of 4 pieces: 3, 4, 5, 9 and 16 are around where ⌈n/4⌉ changes.
    #[test]
    fn sizes_that_are_tried() {
        let all = Class::versions(&[class(&["a"], 19, &[4]), class(&["b"], 3, &[])]);
        let of_a = [1, 2, 3, 4, 5, 7, 9, 16, 18].map(|n| vec![n, 3]);
        assert_eq!(all, [vec![vec![1, 1]], of_a.to_vec(), vec![vec![19, 1], vec![19, 2]], vec![vec![19, 3]]].concat());
    }
}
