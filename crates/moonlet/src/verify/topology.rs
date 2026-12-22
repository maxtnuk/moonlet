//! Rules that need the topology (SPEC 3.5).

use super::*;
use crate::dtype::Elem;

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
            Kind::Load { .. } | Kind::Compute(_) | Kind::Move { .. } => {}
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
            Kind::Load { .. } | Kind::Compute(_) => {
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
