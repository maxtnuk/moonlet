//! Rules that need the topology (SPEC 3.5).

use super::{join, Checker, Line, Rule};
use crate::ops::{Attr, Kind};
use crate::program::pieces;
use crate::system::Placed;
use crate::topology::Topology;
use crate::types::{Axis, BinaryName, Digit, Instr, MarkKind, Name, OperandAxis, Placement, ReduceGroup, Size};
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
            // places that cut an axis further than where it was made (what is read as it is was checked there)
            let Some(t) = self.made(&x.value) else { continue };
            let cut = |(r, a): &(&OperandAxis, &Axis)| r.name == a.name && (a.split.is_empty() && !r.split.is_empty() || self.cut_by_rounds(a, r));
            let read: Vec<Axis> = x.axes.iter().zip(&t.axes).filter(cut).map(|(r, a)| Axis { split: r.split.clone(), ..a.clone() }).collect();
            self.groups(i, &t.elem, &read);
            read.iter().for_each(|a| self.even(i, a));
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
            Kind::Load { .. } | Kind::Compute | Kind::Move { .. } | Kind::Loop { .. } => {}
        }
    }

    /// L1. `true` if all are in the topology.
    fn known_names(&mut self, i: usize) -> bool {
        let ins = &self.all[i].instr;
        // the rounds of a loop can stand here
        let pieces: Vec<Digit> = pieces::of_line(ins).filter(|d| self.round(&d.level).is_none() || self.count(d).is_none()).cloned().collect();
        // and only devices here
        let mut used: Vec<Digit> = vec![];
        for t in ins.outs().map(|o| &o.ty) {
            used.extend(t.owner.iter().map(|c| c.digit.clone()));
            if let Placement::Marks(m) = &t.placement {
                used.extend(m.iter().filter(|m| m.kind == MarkKind::Replicated).map(|m| m.digit.clone()));
            }
        }
        for a in ins.op.attrs() {
            match a {
                Attr::Coords(at) => used.extend(at.iter().map(|c| c.digit.clone())),
                Attr::Hops(hops) => used.extend(hops.iter().map(|h| h.digit.clone())),
                Attr::Group(ReduceGroup::Level(level) | ReduceGroup::Stage { level, .. }) => used.push(Digit { level: level.clone(), part: None }),
                _ => {}
            }
        }
        if let Some(d) = used.iter().find(|d| self.round(&d.level).is_some()) {
            let n = &d.level;
            self.bad(i, Rule::LP2, format!("{n} is a loop, whose rounds are not devices: it can only split an axis (/{n}) or a sum (+{n}), so it cannot stand in ^, @, group or at"));
            return false;
        }
        used.extend(pieces);
        used.sort();
        used.dedup();
        let l = self.levels;
        let loops = |d: &Digit| l.level(&d.level).is_none() && self.part.program.every().iter().any(|p| matches!(p.instr.op.kind(), Kind::Loop { rounds, .. } if rounds.name == d.level));
        if let Some(d) = used.iter().find(|d| loops(d)) {
            let n = &d.level;
            let why = if self.round(n).is_some() { "a loop has only one digit" } else { "this is not inside of it" };
            self.bad(i, Rule::LP2, format!("{}{d} names a loop, but {why}", if ins.outs().any(|o| super::State::of(&o.ty).partial.contains(d)) { "+" } else { "/" }));
            return false;
        }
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
                match self.product(&a.split) {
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
        match self.product(&a.split) {
            Some(c) if c > 0 && n % c == 0 => {
                if a.split.iter().any(|d| self.round(&d.level).is_some()) {
                    if let Some((name, room)) = least.and_then(|k| self.idle(a, k, n)) {
                        self.bad(i, Rule::L3, format!("{name} has more rounds than {a} needs: one fewer would still have room for {room} cells; use fewer rounds, or pad less"));
                    }
                } else if let Some(want) = least.map(|k| k.div_ceil(c).saturating_mul(c)).filter(|w| *w != n) {
                    self.bad(i, Rule::L3, format!("the padded size of {a} must be {want}, the smallest multiple of {c} that fits"));
                }
            }
            c => {
                let c = c.map_or("too many".to_string(), |c| c.to_string());
                self.bad(i, Rule::L2, format!("{}: {n} must divide by {}, which has {c} parts", a.name, join(&a.split)));
            }
        }
    }

    /// The first loop in the split of `a` that has more rounds than the `actual` cells need, and the cells that there is room for
    /// without its last one. The devices share the cells of a round, so only the loops count.
    fn idle(&self, a: &Axis, actual: usize, padded: usize) -> Option<(&'a Name, usize)> {
        let mut cells = padded;
        a.split.iter().filter_map(|d| self.round(&d.level)).find_map(|r| {
            let round = cells / r.count.max(1);
            let room = cells - round;
            cells = round;
            (room >= actual).then_some((&r.name, room))
        })
    }

    /// DT3: every device has whole groups of the cells that share a scale. If the axis does not divide, L2 says so.
    fn groups(&mut self, i: usize, e: &Elem, axes: &[Axis]) {
        let block = e.dtype.block();
        let Some(a) = axes.iter().find(|a| Some(&a.name) == e.along.as_ref()).filter(|_| block > 1) else { return };
        if a.size.bound().is_some() {
            let detail = format!("{block} cells of {} along {} share a scale, so every device must hold a multiple of {block}, but the size of {a} is known only when the program starts", e.dtype.name(), a.name);
            self.bad(i, Rule::DT3, detail);
        }
        let Some(n) = a.size.cells() else { return };
        let Some(piece) = self.product(&a.split).filter(|c| *c > 0 && n % c == 0).map(|c| n / c) else { return };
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
            Kind::Load { .. } | Kind::Compute | Kind::Loop { .. } => {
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

#[cfg(test)]
mod tests {
    use crate::types::BinaryName;
    use crate::dtype::Precision;
    use crate::ops::Instructions;
    use crate::verify::{verify_file, verify_system};
    use crate::{DType, System, SystemFile, Topology};
    use test_case::test_case;

    const TOP: &str = "level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 4  ib bw=50  ring";

    /// What the verifier says about this program, notes too: the rule and the reason, without the place.
    fn said(top: &str, lines: &str) -> Vec<String> {
        let last = lines.trim_end().lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  {top}\n\nprogram\n{lines}\n  return {result}\n");
        let r = verify_system(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        r.violations.iter().chain(&r.notes).map(|f| format!("{} {}", f.rule, f.detail)).collect()
    }

    /// The rules that are broken, once for each time.
    fn rules(lines: &str) -> String {
        said(TOP, lines).iter().map(|f| f.split_once(' ').unwrap().0).collect::<Vec<_>>().join(" ")
    }

    const X: &str = "  chip:ld1: load x ← ext → x : ";

    #[test]
    fn an_axis_that_is_cut_where_it_is_read_must_divide() {
        let sum = "{} f64 +chip  after(chip:ld1)";
        assert_eq!(rules(&format!("{X}{{tok:4}} f64 ^\n  chip:e1: sumsq x[tok/chip] over=tok → s : {sum}")), "RT4 LD3");
        assert_eq!(rules(&format!("{X}{{tok:3}} f64 ^\n  chip:e1: sumsq x[tok/chip] over=tok → s : {sum}")), "L2 RT4 LD3");
    }

    #[test_case("  chip:ld1: load x ← ext at=rack:0 → x : {tok:4} f64 ^"; "the place of a load")]
    #[test_case("  chip:ld1: load x ← ext → x : {tok:4} f64 ^\n  ib:sd1: send x group=rack from=0 to=1 → y : {tok:4} f64 ^  after(chip:ld1)"; "a hop")]
    fn a_level_that_only_an_attribute_names(lines: &str) {
        let said = said(TOP, lines);
        assert!(said.iter().any(|s| s == "L1 rack must be a level of the topology, which has node · chip"), "{said:?}");
    }

    #[test_case("chip[0]" => "L1 node must be a number that chip[0] gives as a range, and there is none"; "one device")]
    #[test_case("chip[0..1]" => "L1 node must be a number that chip[0..1] gives as a range, which is chip"; "several devices")]
    fn a_level_that_a_named_program_does_not_have(on: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram p on {on}\n  chip:ld1: load x ← ext → x : {{tok:4/node}} f64\n  return x\n");
        let r = verify_file(&SystemFile::parse("t", &text).unwrap()).unwrap();
        r.violations.iter().map(|f| format!("{} {}", f.rule, f.detail)).collect::<Vec<_>>().join(", ")
    }

    /// 4 cells share a scale.
    struct Four;

    impl DType for Four {
        fn name(&self) -> &str {
            "four"
        }
        fn bytes(&self, cells: u64) -> u64 {
            cells
        }
        fn block(&self) -> usize {
            4
        }
        fn adds(&self) -> bool {
            false
        }
        fn precision(&self) -> Precision {
            Precision::Digits(2)
        }
    }

    /// The rules about how an axis is split over chips ⟨3⟩ and ⟨0⟩ and about the cells that share a scale.
    #[test_case("{tok:24/chip⟨3⟩} four(tok)" => ""; "whole groups")]
    #[test_case("{tok:18/chip⟨3⟩} four(tok)" => "DT3"; "parts of groups")]
    #[test_case("{tok:8/chip⟨3⟩} four(tok)" => "L2"; "pieces that differ, about which only L2 speaks")]
    #[test_case("{tok:8/chip⟨0⟩} four(tok)" => "L2"; "no pieces")]
    #[test_case("{tok:..8} four(tok)" => "DT3"; "a size that is known later")]
    #[test_case("{tok:..8} f64(tok)" => "DT2"; "every cell by itself")]
    fn cells_that_share_a_scale(ty: &str) -> String {
        let mut known = Instructions::standard();
        known.dtypes_mut().add(Four).unwrap();
        let text = format!("topology\n  {TOP}\n\nprogram\n  split chip = chip⟨3⟩ × chip⟨0⟩\n{X}{ty}\n  return x\n");
        let r = verify_system(&System::parse_with("t", &text, &known).unwrap()).unwrap();
        // the split itself does not fit, which is not the question here
        r.violations.iter().map(|f| f.rule.to_string()).filter(|r| ["L2", "DT2", "DT3"].contains(&r.as_str())).collect::<Vec<_>>().join(" ")
    }

    /// Nothing is divided by the count.
    #[test_case("{tok:4/chip⟨0⟩} f64"; "of a size")]
    #[test_case("{tok:4▹6/chip⟨0⟩} f64"; "of a padded size")]
    #[test_case("{tok:..4▹×2/chip⟨0⟩} f64"; "of a size that is known later")]
    fn a_digit_of_which_there_are_none(ty: &str) {
        let said = said(TOP, &format!("  split chip = chip⟨0⟩ × chip⟨2⟩\n{X}{ty}"));
        assert!(said.iter().any(|s| s.starts_with("L2 ")), "{said:?}");
    }

    #[test]
    fn the_first_number_that_changes_says_which_link_sends() {
        let send = |link: &str| rules(&format!("{X}{{tok:4}} f64 @node:1 @chip:0\n  {link}:sd1: send x group=node·chip from=1·0 to=1·1 → y : {{tok:4}} f64 @node:1 @chip:1  after(chip:ld1)"));
        assert_eq!([send("nvswitch"), send("ib")], ["N5 N5", "L5 N5 N5"]);
    }

    /// The devices of a group over an outer level are as far from each other as the inner levels are large.
    #[test_case("[{0 1}{2 3}]" => ""; "neighbours")]
    #[test_case("[{0 2}{1 3}]" => "ib links do not join the group {0 2} of node among themselves (on the devices 0 · 4): what it sends goes through other devices"; "not neighbours")]
    #[test_case("[{0 1}{2 9}]" => ""; "a number that is too large, about which L7 speaks")]
    fn a_stage_over_an_outer_level(sets: &str) -> String {
        let lines = format!("{X}{{tok:4/node}} f64\n  chip:e1: sumsq x[tok/node] over=tok → s.p : {{}} f64 +node  after(chip:ld1)\n  ib:ar1: all_reduce s.p group=node{sets} op=sum order=[0 1] → s : {{}} f64 +node  after(chip:e1)");
        said(TOP, &lines).iter().find_map(|s| s.strip_prefix("L10 ")).unwrap_or_default().to_string()
    }

    const PAIRS: &str = "level chip device\nlevel node = chip × 4  pcie\nelement nv[0..1] nvswitch\nedge chip[c] — nv[c/2]  nvlink\n";
    const RING: &str = "level chip device\nlevel node = chip × 4  pcie  ring\n";

    #[test_case(PAIRS, "nvlink", &[0, 1] => true; "through a switch")]
    #[test_case(PAIRS, "nvlink", &[0, 2] => false; "links of another kind do not count")]
    #[test_case(PAIRS, "pcie", &[0, 2] => true; "links of that kind")]
    #[test_case(RING, "pcie", &[0, 1, 2] => true; "device by device")]
    #[test_case(RING, "pcie", &[0, 2] => false; "through another device")]
    #[test_case(RING, "pcie", &[3] => true; "one device")]
    #[test_case(RING, "pcie", &[] => true; "no device")]
    fn joined(topology: &str, kind: &str, devices: &[usize]) -> bool {
        super::Joins::of(&Topology::parse("t", topology).unwrap()).unwrap().among(devices, &BinaryName::new(kind).unwrap())
    }
}
