//! Expands topology text into elements and links.
//!
//! The address of an element is its numbers from outer to inner, without the single outermost element: `chip[1,3]` = chip 3 of node 1.
//! Each group has one switch element `sw.<level>[…]`, linked to what is below it (devices, or the switches of the level below).

use crate::text::code::codes;
use super::{EdgeLine, ElementIndex, EndIndex, Endpoint, IndexStart, LevelLine, Link, OverrideLine, Shape, Topology};
use crate::counted;
use crate::error::TopologyError;
use crate::types::{BinaryName, Name};
use crate::verify::Switch;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    /// Outermost first, after `insert`s are applied.
    pub levels: Vec<GraphLevel>,
    /// (element, kind). Devices come first and have the kind `device`.
    pub elements: Vec<(ElementId, Name)>,
    /// Links removed by `replace` are not included.
    pub edges: Vec<GraphEdge>,
    /// Levels whose links were removed. Their switch elements remain.
    pub replaced: Vec<Name>,
}

/// One `name` groups `count` of `sub`. `insert`s are applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphLevel {
    pub name: Name,
    pub sub: Name,
    /// Groups changed by an override (`level node[1] = …`) can differ from this.
    pub count: usize,
    pub link: Link,
    /// Attached directly to the switch of the next outer level, with no switch of its own (an `insert` written without a link).
    pub inherited: bool,
    /// How the members are joined. Only a [`Shape::Switch`] has a switch element.
    pub shape: Shape,
}

impl GraphLevel {
    /// Whether every group of this level has a switch of its own.
    fn switched(&self) -> bool {
        !self.inherited && self.shape == Shape::Switch
    }
}

/// `chip[1,3]`: a name and its numbers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ElementId {
    pub base: BinaryName,
    pub index: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphEdge {
    pub a: ElementId,
    pub b: ElementId,
    pub link: Link,
    /// The level that made this link. `None` if an `edge` line made it.
    pub level: Option<Name>,
}

impl fmt::Display for ElementId {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.base)?;
        if self.index.is_empty() {
            return Ok(());
        }
        f.write_str("[")?;
        crate::print::list(f, &self.index, ",")?;
        f.write_str("]")
    }
}

impl Graph {
    /// Kinds of the remaining links, in order of first appearance.
    pub fn link_kinds(&self) -> Vec<Name> {
        first_seen(self.edges.iter().map(|e| &e.link.kind))
    }

    /// Without their numbers, in order of first appearance.
    pub fn element_bases(&self) -> Vec<BinaryName> {
        first_seen(self.elements.iter().map(|(e, _)| &e.base))
    }

    /// Element names and link kinds, sorted by name.
    pub fn binaries(&self) -> Vec<BinaryName> {
        let all: BTreeSet<_> = self.element_bases().into_iter().chain(self.link_kinds().iter().map(Name::binary)).collect();
        all.into_iter().collect()
    }

    /// The switches that join a whole group: elements linked, by the link kind of a level, to its devices (or to the switches of the level below). Inner levels first.
    pub(super) fn switches(&self, device: &Name) -> Vec<Switch> {
        let device = device.binary();
        let mut out: Vec<Switch> = vec![];
        for l in self.levels.iter().rev() {
            for e in self.edges.iter().filter(|e| e.link.kind == l.link.kind) {
                let (a, b) = (&e.a.base, &e.b.base);
                let below = |x: &BinaryName| *x == device || out.iter().any(|s| s.element == *x);
                let switch = if a == b {
                    continue;
                } else if below(a) && *b != device {
                    b
                } else if below(b) && *a != device {
                    a
                } else {
                    continue;
                };
                if !below(switch) {
                    out.push(Switch { element: switch.clone(), level: l.sub.clone() });
                }
            }
        }
        out
    }
}

fn first_seen<'a, T: Clone + Ord + 'a>(items: impl Iterator<Item = &'a T>) -> Vec<T> {
    let mut seen = BTreeSet::new();
    items.filter(|x| seen.insert(*x)).cloned().collect()
}

type Numbers<'a> = BTreeMap<&'a BinaryName, Vec<BTreeSet<usize>>>;

/// What each variable of an edge line stands for: a variable without a range has the numbers that the elements have there.
fn numbers<'a>(l: &'a EdgeLine, range: &BTreeMap<&str, Vec<usize>>, own: &Numbers) -> Result<BTreeMap<&'a Name, Vec<usize>>, TopologyError> {
    let mut vars: BTreeMap<&Name, Vec<usize>> = BTreeMap::new();
    for end in [&l.a, &l.b] {
        for (at, i) in end.index.iter().enumerate() {
            let IndexStart::Var(v) = &i.start else { continue };
            if vars.contains_key(v) {
                continue;
            }
            let here = || own.get(&end.base)?.get(at).map(|s| s.iter().copied().collect());
            let r = range.get(v.as_str()).cloned().or_else(here).ok_or_else(|| TopologyError::line(format!("variable `{v}` has no range"), l))?;
            vars.insert(v, r);
        }
    }
    Ok(vars)
}

/// Why an end names no element, whatever its variables stand for.
fn no_such(e: &Endpoint, have: &BTreeSet<ElementId>) -> Option<String> {
    let same: Vec<&ElementId> = have.iter().filter(|x| x.base == e.base).collect();
    let Some(last) = same.last() else {
        let bases: BTreeSet<&BinaryName> = have.iter().map(|x| &x.base).collect();
        return Some(format!("there is no `{}`, only {}", e.base, codes(bases)));
    };
    let (wants, has) = (last.index.len(), e.index.len());
    if same.iter().all(|x| x.index.len() != has) {
        return Some(format!("`{}` needs {}, the outermost first, and `{e}` has {has}: the last one is `{last}`", e.base, counted(wants, "number")));
    }
    let fits = |x: &&&ElementId| x.index.len() == has && x.index.iter().zip(&e.index).all(|(n, i)| matches!(i.start, IndexStart::Var(_)) || i.value(&BTreeMap::new()) == *n);
    if same.iter().any(|x| fits(&x)) { None } else { Some(format!("there is no `{e}`: the last one is `{last}`")) }
}

impl Topology {
    /// `Err` if the lines do not fit together (they name a level or element that does not exist).
    pub fn graph(&self) -> Result<Graph, TopologyError> {
        let levels = self.with_inserts()?;
        let tree = Tree::new(&levels, &self.overrides)?;
        let mut g = Graph { levels: levels.clone(), elements: vec![], edges: vec![], replaced: vec![] };
        self.groups(&tree, &mut g);
        self.lines(&tree, &mut g)?;
        g.edges.retain(|e| !e.level.as_ref().is_some_and(|l| g.replaced.contains(l)));
        if let Some(k) = g.link_kinds().iter().map(Name::binary).find(|k| g.elements.iter().any(|(e, _)| e.base == *k)) {
            return Err(TopologyError::LinkIsElement { kind: k.to_string() });
        }
        self.memories_fit(&g)?;
        Ok(g)
    }

    /// The levels, the outermost first, with those of the `insert` lines in their places.
    fn with_inserts(&self) -> Result<Vec<GraphLevel>, TopologyError> {
        let mut levels: Vec<_> = self
            .levels
            .iter()
            .rev()
            .map(|l| GraphLevel { name: l.name.clone(), sub: l.sub.clone(), count: l.count, link: l.link.clone(), inherited: false, shape: l.shape })
            .collect();
        for (i, l) in levels.iter().enumerate() {
            let inner = levels.get(i + 1).map_or(&self.device, |x| &x.name);
            if l.sub != *inner || l.name == self.device || levels[..i].iter().any(|x| x.name == l.name) {
                return Err(TopologyError::NotChain { level: l.name.clone() });
            }
        }
        if levels.is_empty() {
            return Err(TopologyError::NoLevels);
        }
        for x in &self.inserts {
            if x.name == self.device || levels.iter().any(|l| l.name == x.name) {
                return Err(TopologyError::line("level name already used", x));
            }
            let at = levels.iter().position(|l| l.name == x.within).ok_or_else(|| TopologyError::NoLevel { level: x.within.clone(), line: x.to_string() })?;
            let up = &mut levels[at];
            if up.shape != Shape::Switch {
                return Err(TopologyError::line(format!("`{}` is joined without a switch (`{}`), and a level cannot be inserted into it yet", x.within, up.shape.word().unwrap_or_default()), x));
            }
            if up.sub != x.sub {
                return Err(TopologyError::line(format!("directly below `{}` is `{}`", x.within, up.sub), x));
            }
            if x.count == 0 || up.count % x.count != 0 {
                return Err(TopologyError::line(format!("does not divide the count of `{}`, {}", x.within, up.count), x));
            }
            up.count /= x.count;
            up.sub = x.name.clone();
            let link = x.link.clone().unwrap_or_else(|| up.link.clone());
            let new = GraphLevel { name: x.name.clone(), sub: x.sub.clone(), count: x.count, link, inherited: x.link.is_none(), shape: Shape::Switch };
            levels.insert(at + 1, new);
        }
        self.overrides_fit(&levels)?;
        Ok(levels)
    }

    fn overrides_fit(&self, levels: &[GraphLevel]) -> Result<(), TopologyError> {
        for (i, o) in self.overrides.iter().enumerate() {
            let l = levels.iter().find(|l| l.name == o.name).ok_or_else(|| TopologyError::NoLevel { level: o.name.clone(), line: o.to_string() })?;
            // if an inserted level and an overridden group overlap, it is not defined which count wins
            if self.inserts.iter().any(|x| x.within == o.name || x.name == o.name) {
                return Err(TopologyError::line("an inserted level cannot be overridden", o));
            }
            if l.shape != Shape::Switch {
                return Err(TopologyError::line(format!("`{}` is joined without a switch, and a group of it cannot be different yet", o.name), o));
            }
            if l.sub != o.sub {
                return Err(TopologyError::line(format!("directly below `{}` is `{}`", o.name, l.sub), o));
            }
            if self.overrides[..i].iter().any(|p| (&p.name, p.index) == (&o.name, o.index)) {
                return Err(TopologyError::line("the same group is overridden twice", o));
            }
        }
        Ok(())
    }

    /// Adds the devices, one switch for every group that has one, and the links of the levels.
    fn groups(&self, tree: &Tree, g: &mut Graph) {
        let device_kind = Name::new("device").unwrap();
        let depth = tree.levels.len();
        g.elements = tree.addrs[depth].iter().map(|a| (tree.id(&self.device, depth, a), device_kind.clone())).collect();
        for (i, l) in tree.levels.iter().enumerate().filter(|(_, l)| !l.inherited) {
            if l.shape != Shape::Switch {
                self.joined(tree, i, g);
                continue;
            }
            for a in &tree.addrs[i] {
                let link = tree.link(i, a);
                let switch = tree.id(&self.device, i, a);
                g.elements.push((switch.clone(), link.kind.clone()));
                // skip levels without a switch of their own and link to what is below
                let (below, j) = tree.below(i, vec![a.clone()]);
                for b in below {
                    g.edges.push(GraphEdge { a: tree.id(&self.device, j, &b), b: switch.clone(), link: link.clone(), level: Some(l.name.clone()) });
                }
            }
        }
    }

    /// For a level without a switch: between members, device by device.
    fn joined(&self, tree: &Tree, i: usize, g: &mut Graph) {
        let l = &tree.levels[i];
        let depth = tree.levels.len();
        for a in &tree.addrs[i] {
            let members = tree.members(i, a);
            // the devices of a member, in the order of their numbers
            let devices: Vec<Vec<Vec<usize>>> = members.iter().map(|m| tree.devices(i + 1, m)).collect();
            for (x, y) in l.shape.pairs(members.len()) {
                for (p, q) in devices[x].iter().zip(&devices[y]) {
                    g.edges.push(GraphEdge { a: tree.id(&self.device, depth, p), b: tree.id(&self.device, depth, q), link: l.link.clone(), level: Some(l.name.clone()) });
                }
            }
        }
    }

    /// The numbers that `n` and `c` stand for.
    fn variables(&self, tree: &Tree, g: &Graph) -> BTreeMap<&'static str, Vec<usize>> {
        // n = number of the group just above the device, c = device number within it
        let devices: Vec<Vec<usize>> = g.elements.iter().map(|(e, _)| e.index.clone()).take(tree.addrs[tree.levels.len()].len()).collect();
        let mut range = BTreeMap::new();
        for (v, back) in [("c", 1), ("n", 2)] {
            if let Some(max) = devices.iter().filter_map(|a| Some(a[a.len().checked_sub(back)?])).max() {
                range.insert(v, (0..=max).collect());
            }
        }
        range
    }

    /// Adds the elements of the `element` lines. Gives the numbers at each position, per element name.
    fn add_elements(&self, range: &BTreeMap<&str, Vec<usize>>, g: &mut Graph) -> Result<Numbers<'_>, TopologyError> {
        // lines with the same name are merged
        let mut own = Numbers::new();
        for l in &self.elements {
            let mut each: Vec<Vec<usize>> = vec![];
            for i in &l.index {
                each.push(match i {
                    ElementIndex::One(n) => vec![*n],
                    ElementIndex::Range(a, b) if a <= b => (*a..=*b).collect(),
                    ElementIndex::Range(..) => return Err(TopologyError::line("the range ends before it starts", l)),
                    ElementIndex::Var(v) => range.get(v.as_str()).cloned().ok_or_else(|| TopologyError::line(format!("variable `{v}` has no range"), l))?,
                });
            }
            for index in product(&each) {
                g.elements.push((ElementId { base: l.base.clone(), index }, l.kind.clone()));
            }
            let sets = own.entry(&l.base).or_insert_with(|| vec![BTreeSet::new(); each.len()]);
            if sets.len() != each.len() {
                return Err(TopologyError::line("the same element has different numbers of indices", l));
            }
            sets.iter_mut().zip(each).for_each(|(s, e)| s.extend(e));
        }
        Ok(own)
    }

    fn lines(&self, tree: &Tree, g: &mut Graph) -> Result<(), TopologyError> {
        let range = self.variables(tree, g);
        let own = self.add_elements(&range, g)?;
        let mut have = BTreeSet::new();
        if let Some((e, _)) = g.elements.iter().find(|(e, _)| !have.insert(e.clone())) {
            return Err(TopologyError::ElementTwice { element: e.clone() });
        }
        let mut new = vec![];
        for l in &self.edges {
            if let Some(why) = [&l.a, &l.b].into_iter().find_map(|e| no_such(e, &have)) {
                return Err(TopologyError::line(why, l));
            }
            let vars = numbers(l, &range, &own)?;
            let ranges: Vec<_> = vars.values().cloned().collect();
            let before = new.len();
            for pick in product(&ranges) {
                let env: BTreeMap<_, _> = vars.keys().copied().zip(pick).collect();
                let at = |e: &Endpoint| ElementId { base: e.base.clone(), index: e.index.iter().map(|i| i.value(&env)).collect() };
                let (a, b) = (at(&l.a), at(&l.b));
                // when groups have different sizes, some pairs name elements that do not exist
                if have.contains(&a) && have.contains(&b) {
                    new.push(GraphEdge { a, b, link: l.link.clone(), level: None });
                }
            }
            if new.len() == before {
                return Err(TopologyError::line("connects no elements", l));
            }
            // `chip[c] — chip[2]` is a star around chip 2, and only one of its links leads back
            if new[before..].iter().all(|e| e.a == e.b) {
                return Err(TopologyError::line(format!("it only joins `{}` with itself", new[before].a), l));
            }
            if let Some(r) = &l.replace {
                if !tree.levels.iter().any(|x| x.name == *r) {
                    return Err(TopologyError::NoLevel { level: r.clone(), line: l.to_string() });
                }
                if !g.replaced.contains(r) {
                    g.replaced.push(r.clone());
                }
            }
        }
        g.edges.extend(new);
        self.not_even(tree, g)
    }

    /// Links between devices that take the place of the links of a level and have the same kind: the IR could not tell them from
    /// links that join the level evenly, so a ring would be read as a switch.
    fn not_even(&self, tree: &Tree, g: &Graph) -> Result<(), TopologyError> {
        let device = self.device.binary();
        for e in self.edges.iter().filter(|e| e.a.base == device && e.b.base == device) {
            let Some(l) = tree.levels.iter().find(|l| l.link.kind == e.link.kind && g.replaced.contains(&l.name)) else { continue };
            let line = LevelLine { name: l.name.clone(), sub: l.sub.clone(), count: l.count, link: l.link.clone(), shape: Shape::Ring };
            return Err(TopologyError::Uneven { edge: e.to_string(), line: line.into() });
        }
        Ok(())
    }
}

impl EndIndex {
    fn value(&self, env: &BTreeMap<&Name, usize>) -> usize {
        let start = match &self.start {
            IndexStart::Num(n) => *n,
            IndexStart::Var(v) => env[v],
        };
        self.divide.iter().fold(start, |n, d| n / d)
    }
}

/// One item per position; the first position changes slowest.
fn product(each: &[Vec<usize>]) -> Vec<Vec<usize>> {
    each.iter().fold(vec![vec![]], |all, r| {
        all.iter()
            .flat_map(|a| {
                r.iter().map(move |x| {
                    let mut b = a.clone();
                    b.push(*x);
                    b
                })
            })
            .collect()
    })
}

/// Depth 0 is the single outermost element (address `[]`), the last depth is the devices.
struct Tree<'a> {
    levels: &'a [GraphLevel],
    overrides: &'a [OverrideLine],
    /// At each depth: numbers from outer to inner.
    addrs: Vec<Vec<Vec<usize>>>,
}

impl<'a> Tree<'a> {
    fn new(levels: &'a [GraphLevel], overrides: &'a [OverrideLine]) -> Result<Tree<'a>, TopologyError> {
        let mut t = Tree { levels, overrides, addrs: vec![vec![vec![]]] };
        for i in 0..levels.len() {
            let next = t.addrs[i].iter().flat_map(|a| t.members(i, a)).collect();
            t.addrs.push(next);
        }
        for o in overrides {
            let i = levels.iter().position(|l| l.name == o.name);
            if !i.is_some_and(|i| t.addrs[i].iter().any(|a| a.last() == Some(&o.index))) {
                return Err(TopologyError::line(format!("no `{}[{}]`", o.name, o.index), o));
            }
        }
        Ok(t)
    }

    fn over(&self, i: usize, a: &[usize]) -> Option<&'a OverrideLine> {
        self.overrides.iter().find(|o| o.name == self.levels[i].name && a.last() == Some(&o.index))
    }

    fn link(&self, i: usize, a: &[usize]) -> &'a Link {
        self.over(i, a).map_or(&self.levels[i].link, |o| &o.link)
    }

    /// The groups below `from` at depth `i` that have a switch, or the devices; and their depth.
    fn below(&self, i: usize, from: Vec<Vec<usize>>) -> (Vec<Vec<usize>>, usize) {
        let (mut below, mut j) = (from, i);
        loop {
            below = below.iter().flat_map(|b| self.members(j, b)).collect();
            j += 1;
            if !self.levels.get(j).is_some_and(|l| !l.switched()) {
                return (below, j);
            }
        }
    }

    fn devices(&self, i: usize, a: &[usize]) -> Vec<Vec<usize>> {
        let mut all = vec![a.to_vec()];
        for j in i..self.levels.len() {
            all = all.iter().flat_map(|b| self.members(j, b)).collect();
        }
        all
    }

    fn members(&self, i: usize, a: &[usize]) -> Vec<Vec<usize>> {
        let n = self.over(i, a).map_or(self.levels[i].count, |o| o.count);
        (0..n).map(|k| a.iter().copied().chain([k]).collect()).collect()
    }

    /// The element at depth `i`. The number of a level without its own switch is folded into the number below it, giving the same number as before the insert.
    fn id(&self, device: &Name, i: usize, a: &[usize]) -> ElementId {
        let (mut index, mut carry) = (vec![], 0);
        for (k, x) in a.iter().enumerate() {
            let v = carry * self.levels[k].count + x;
            if self.levels.get(k + 1).is_some_and(|l| l.inherited) {
                carry = v;
            } else {
                index.push(v);
                carry = 0;
            }
        }
        let base = self.levels.get(i).map_or(device.binary(), |l| BinaryName::new(&format!("sw.{}", l.name)).expect("a name with sw. in front"));
        ElementId { base, index }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const LEVELS: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";

    /// Every switch and the level that it joins, if these lines follow the levels.
    #[test_case("" => "sw.node: chip, sw.pod: node"; "each level has its own")]
    #[test_case("element nv[0..1] switch\nedge chip[n, c] — nv[n]  nvswitch bw=900  replace node\n" => "nv: chip"; "an element in its place, after which nothing leads from a chip to sw.node and sw.pod")]
    #[test_case("element nv[0..1] switch\nedge nv[n] — chip[n, c]  nvswitch bw=900  replace node\n" => "nv: chip"; "written with the switch first")]
    #[test_case("element a[0] box\nelement b[0] box\nedge a[0] — b[0]  nvswitch bw=900\n" => "sw.node: chip, sw.pod: node"; "a link between two that no device reaches")]
    #[test_case("element nv[0..1] switch\nedge chip[n, c] — nv[n]  pcie bw=64\n" => "sw.node: chip, sw.pod: node"; "a link of another kind")]
    fn switches(lines: &str) -> String {
        let t = Topology::parse("t", &format!("{LEVELS}{lines}")).unwrap();
        t.graph().unwrap().switches(&t.device).iter().map(|s| format!("{}: {}", s.element, s.level)).collect::<Vec<_>>().join(", ")
    }
    /// Reading a topology also makes its graph.
    fn topology(lines: &str) -> Result<Topology, String> {
        Topology::parse("t", &format!("{LEVELS}{lines}")).map_err(|e| e.reason.to_string())
    }

    /// The reason that the lines do not fit together, or nothing.
    fn refused(lines: &str) -> String {
        topology(lines).err().unwrap_or_default()
    }

    /// A file cannot say this, because its levels are put in order when it is read.
    #[test_case(|t| t.levels[1].sub = Name::new("rack").unwrap(); "a level on top of one that is not there")]
    #[test_case(|t| t.levels[0].name = t.device.clone(); "a level with the name of the device")]
    #[test_case(|t| t.levels[1].name = t.levels[0].name.clone(); "two levels with one name")]
    fn levels_must_be_a_chain(change: fn(&mut Topology)) {
        let mut t = topology("").unwrap();
        change(&mut t);
        assert!(matches!(t.graph(), Err(TopologyError::NotChain { .. })));
    }

    #[test_case("insert half = chip × 1 in node\nlevel node[0] = half × 2  ib\n" => with |e: String| assert!(e.contains("an inserted level cannot be overridden"), "{e}"); "the level it is in")]
    #[test_case("insert half = chip × 1 in node\nlevel half[0] = chip × 2  ib\n" => with |e: String| assert!(e.contains("an inserted level cannot be overridden"), "{e}"); "the inserted level")]
    #[test_case("insert half = node × 1 in pod\nlevel node[0] = chip × 3  ib\n" => ""; "another level")]
    #[test_case("level node[0] = chip × 3  ib\nlevel node[1] = chip × 3  ib\n" => ""; "two groups")]
    #[test_case("level node[0] = chip × 3  ib\nlevel node[0] = chip × 1  ib\n" => with |e: String| assert!(e.contains("the same group is overridden twice"), "{e}"); "one group twice")]
    fn overridden(lines: &str) -> String {
        refused(lines)
    }

    #[test_case("insert node = chip × 1 in node\n"; "of a level")]
    #[test_case("insert chip = chip × 1 in node\n"; "of the device")]
    fn an_inserted_level_cannot_have_the_name(line: &str) {
        assert!(refused(line).contains("level name already used"), "{}", refused(line));
    }

    #[test]
    fn only_the_overridden_group_is_different() {
        let g = topology("level node[1] = chip × 3  ib bw=7\n").unwrap().graph().unwrap();
        let of = |node: usize| {
            let links = g.edges.iter().filter(|e| e.b.to_string() == format!("sw.node[{node}]"));
            links.map(|e| e.link.to_string()).collect::<Vec<_>>()
        };
        assert_eq!(of(0), ["nvswitch bw=900"; 2]);
        assert_eq!(of(1), ["ib bw=7"; 3]);
    }

    #[test]
    fn a_range_does_not_end_before_it_starts() {
        assert!(refused("element nv[1..0] switch\n").contains("the range ends before it starts"));
        assert_eq!(refused("element nv[1..1] switch\n"), "");
    }

    /// Only links that take the place of others can be mistaken for them.
    #[test_case("edge chip[0, 0] — chip[0, 1]  nvswitch  replace node\n" => true; "the same kind")]
    #[test_case("edge chip[0, 0] — chip[0, 1]  pcie  replace node\n" => false; "another kind")]
    #[test_case("edge chip[0, 0] — chip[0, 1]  nvswitch\n" => false; "besides those of the level")]
    fn links_between_devices_are_uneven(line: &str) -> bool {
        refused(line).contains("  ring")
    }
}
