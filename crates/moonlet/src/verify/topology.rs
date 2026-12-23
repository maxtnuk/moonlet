//! Rules that need the topology (SPEC 3.5).

use super::{join, Checker, Line, Rule};
use crate::ops::{Attr, Kind};
use crate::system::Placed;
use crate::topology::Topology;
use crate::types::{Axis, BinaryName, Digit, Instr, Name, Placement, ReduceGroup, Size};
use crate::dtype::Elem;
use std::collections::{HashMap, HashSet};

impl<'a> Checker<'a> {
    pub(super) fn topology(&mut self, i: usize) {
        let ins = &self.all[i].instr;
        if !self.known_names(i) {
            return; // counts cannot be computed if a name is unknown
        }
        for o in ins.outs() {
            o.ty.axes.iter().for_each(|a| self.even(i, a));
            self.groups(i, &o.ty.elem, &o.ty.axes);
        }
        for x in ins.op.written_axes() {
            // places that cut an axis that is whole where it was made (split axes are checked there)
            let Some(t) = self.made(&x.value) else { continue };
            let read: Vec<Axis> = x.axes.iter().zip(&t.axes).filter(|(r, a)| r.name == a.name && a.split.is_empty() && !r.split.is_empty()).map(|(r, a)| Axis { split: r.split.clone(), ..a.clone() }).collect();
            self.groups(i, &t.elem, &read);
            for (r, a) in x.axes.iter().zip(&t.axes) {
                if r.name == a.name && a.split.is_empty() {
                    self.even(i, &Axis { split: r.split.clone(), ..a.clone() });
                }
            }
        }
        for c in ins.outs().flat_map(|o| &o.ty.owner) {
            self.in_range(i, &c.digit, c.index, "the owner number");
        }
        self.place(i);
        match ins.op.kind() {
            Kind::Send { hops, .. } => {
                for h in hops {
                    self.in_range(i, &h.digit, h.from, "from");
                    self.in_range(i, &h.digit, h.to, "to");
                }
            }
            Kind::Collective(c) => self.ask(i, |line, t| c.check_topology(line, t)),
            Kind::Load { .. } | Kind::Compute(_) | Kind::Move { .. } | Kind::Loop { .. } => {}
        }
    }

    /// L1. `true` if all are in the topology.
    fn known_names(&mut self, i: usize) -> bool {
        let ins = &self.all[i].instr;
        let mut used: Vec<Digit> = vec![];
        for t in ins.outs().map(|o| &o.ty) {
            used.extend(t.axes.iter().flat_map(|a| &a.split).chain(t.owner.iter().map(|c| &c.digit)).cloned());
            if let Placement::Marks(m) = &t.placement {
                used.extend(m.iter().map(|m| m.digit.clone()));
            }
        }
        used.extend(ins.op.written_axes().iter().flat_map(|x| &x.axes).flat_map(|a| &a.split).cloned());
        for a in ins.op.attrs() {
            match a {
                Attr::Coords(at) => used.extend(at.iter().map(|c| c.digit.clone())),
                Attr::Hops(hops) => used.extend(hops.iter().map(|h| h.digit.clone())),
                Attr::Group(ReduceGroup::Level(level) | ReduceGroup::Stage { level, .. }) => used.push(Digit { level: level.clone(), part: None }),
                _ => {}
            }
        }
        used.sort();
        used.dedup();
        let l = self.levels;
        used.retain(|d| l.count(d).is_none());
        if !used.is_empty() {
            let have = join(l.levels.iter().map(|l| &l.name));
            let detail = match self.part.head {
                None => format!("must be a level of the topology, which has {have}"),
                Some(h) if have.is_empty() => format!("must be a number that {} gives as a range, and there is none", h.on),
                Some(h) => format!("must be a number that {} gives as a range, which is {have}", h.on),
            };
            self.bad(i, Rule::L1, format!("{} {detail}", join(&used)));
        }
        used.is_empty()
    }

    /// L2 · L3.
    fn even(&mut self, i: usize, a: &Axis) {
        if a.split.is_empty() {
            return;
        }
        let pad = self.all[i].instr.op.computes("pad").is_some();
        let (n, least) = match a.size {
            Size::Unknown => return,
            Size::Exact(n) => (n, None),
            Size::Padded { actual, to, .. } => (to, pad.then_some(actual)),
            // at the start the actual size can be any number up to the bound, so only padding makes the pieces equal
            Size::UpTo(_) => {
                self.bad(i, Rule::L2, format!("the size of {a} is known only when the program starts, so it must be padded to a multiple of its parts"));
                return;
            }
            Size::PaddedUpTo { parts, .. } => {
                match self.levels.product(&a.split) {
                    Some(c) if c > 0 && parts % c == 0 => {
                        if pad && parts != c {
                            self.bad(i, Rule::L3, format!("the padding of {a} must be to a multiple of {c}, the number of its parts"));
                        }
                    }
                    c => {
                        let c = c.map_or("too many".to_string(), |c| c.to_string());
                        self.bad(i, Rule::L2, format!("{}: a multiple of {parts} must divide by {}, which has {c} parts", a.name, join(&a.split)));
                    }
                }
                return;
            }
        };
        match self.levels.product(&a.split) {
            Some(c) if c > 0 && n % c == 0 => {
                if let Some(want) = least.map(|k| k.div_ceil(c).saturating_mul(c)).filter(|w| *w != n) {
                    self.bad(i, Rule::L3, format!("the padded size of {a} must be {want}, the smallest multiple of {c} that fits"));
                }
            }
            c => {
                let c = c.map_or("too many".to_string(), |c| c.to_string());
                self.bad(i, Rule::L2, format!("{}: {n} must divide by {}, which has {c} parts", a.name, join(&a.split)));
            }
        }
    }

    /// DT3: every device has whole groups of the cells that share a scale. If the axis does not divide, L2 says so.
    fn groups(&mut self, i: usize, e: &Elem, axes: &[Axis]) {
        let block = e.dtype.block();
        let Some(a) = axes.iter().find(|a| Some(&a.name) == e.along.as_ref()).filter(|_| block > 1) else { return };
        if a.size.bound().is_some() {
            let detail = format!("{block} cells of {} along {} share a scale, so every device must hold a multiple of {block}, but the size of {a} is known only when the program starts", e.dtype.name(), a.name);
            self.bad(i, Rule::DT3, detail);
        }
        let (Size::Exact(n) | Size::Padded { to: n, .. }) = a.size else { return };
        let Some(piece) = self.levels.product(&a.split).filter(|c| *c > 0 && n % c == 0).map(|c| n / c) else { return };
        if piece % block != 0 {
            let detail = format!("{block} cells of {} along {} share a scale, so every device must hold a multiple of {block}, but {a} gives it {piece}; use fewer parts, or pad the axis before the value is converted", e.dtype.name(), a.name);
            self.bad(i, Rule::DT3, detail);
        }
    }

    /// L4.
    fn in_range(&mut self, i: usize, d: &Digit, k: usize, what: &str) {
        if let Some(n) = self.levels.count(d).filter(|n| k >= *n) {
            self.bad(i, Rule::L4, format!("{what} must be below the count of {d}, {n}, found {k}"));
        }
    }

    /// L5: the binary that executes the instruction. In a named program, GR4 and MV5.
    fn place(&mut self, i: usize) {
        let l = self.levels;
        let Placed { binary: bin, instr: Instr { op, .. } } = self.all[i];
        if self.added && matches!(op.kind(), Kind::Collective(_) | Kind::Send { .. }) {
            self.bad(i, Rule::MV5, format!("communication between devices of an added kind is not supported yet, because it is not checked which links join them: {} in {}", op.mnemonic(), l.leaf));
            return;
        }
        let mut rule = Rule::L5;
        let want: Vec<&BinaryName> = match op.kind() {
            Kind::Load { .. } | Kind::Compute(_) | Kind::Loop { .. } => {
                if self.part.head.is_some() {
                    rule = Rule::GR4;
                }
                vec![&l.leaf]
            }
            Kind::Collective(c) => c.binaries(op, l),
            // The first digit that changes. If none does, SD3 says so
            Kind::Send { hops, .. } => match hops.iter().find(|h| h.from != h.to) {
                Some(h) => l.level(&h.digit.level).map(|l| &l.link).into_iter().collect(),
                None => return,
            },
            Kind::Move { .. } => return, // MV4
        };
        if !want.contains(&bin) {
            let want = if want.is_empty() { "has no binary in the topology to execute it, but".to_string() } else { format!("must be in {}, but", join(want)) };
            self.bad(i, rule, format!("{} {want} is in {bin}", op.mnemonic()));
        }
    }
}

/// The links between the elements of a topology, by kind: whether a group can do its work without other devices.
pub(super) struct Joins {
    /// The first elements are the devices, by their numbers.
    devices: usize,
    /// Per element: (neighbour, kind of the link).
    near: Vec<Vec<(usize, BinaryName)>>,
}

impl Joins {
    /// `None` if the topology does not expand.
    pub(super) fn of(t: &Topology) -> Option<Joins> {
        let g = t.graph().ok()?;
        let at: HashMap<_, _> = g.elements.iter().enumerate().map(|(i, (e, _))| (e, i)).collect();
        let mut near = vec![vec![]; g.elements.len()];
        for e in &g.edges {
            let (a, b, kind) = (at[&e.a], at[&e.b], BinaryName::new(e.link.kind.as_str())?);
            near[a].push((b, kind.clone()));
            near[b].push((a, kind));
        }
        Some(Joins { devices: g.elements.iter().filter(|(e, _)| e.base.as_str() == t.device.as_str()).count(), near })
    }

    /// Whether links of `kind` join these devices, through other elements but through no other device.
    fn among(&self, set: &[usize], kind: &BinaryName) -> bool {
        let Some(&first) = set.first() else { return true };
        let (mut seen, mut queue) = (HashSet::from([first]), vec![first]);
        while let Some(x) = queue.pop() {
            for (y, k) in &self.near[x] {
                if k == kind && (*y >= self.devices || set.contains(y)) && seen.insert(*y) {
                    queue.push(*y);
                }
            }
        }
        set.iter().all(|d| seen.contains(d))
    }
}

impl Line<'_> {
    /// L10: the first group of a stage over `level` whose devices links of the binary of this line do not join among themselves, with
    /// the device numbers of one place where it is so. `None` if there is none, or if it cannot be said.
    pub fn stage_through(&self, level: &Name, sets: &[Vec<usize>]) -> Option<(usize, Vec<usize>)> {
        let joins = self.checker.joins.as_ref()?;
        let l = self.levels();
        let at = l.levels.iter().position(|x| x.name == *level)?;
        let step: usize = l.levels[at + 1..].iter().map(|x| x.count).product();
        let n = l.levels[at].count;
        if l.levels.iter().map(|x| x.count).product::<usize>() != joins.devices || sets.iter().flatten().any(|k| *k >= n) {
            return None; // groups of different sizes, or L7
        }
        let binary = &self.checker.all[self.at].binary;
        let firsts = (0..joins.devices).filter(|d| (d / step).is_multiple_of(n));
        firsts.flat_map(|f| sets.iter().enumerate().map(move |(k, s)| (k, s.iter().map(|m| f + m * step).collect::<Vec<_>>())))
            .find(|(_, devices)| !joins.among(devices, binary))
    }
}
