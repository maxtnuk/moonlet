//! See SPEC 3.5.

use crate::text::code::codes;
use super::{join, Checker, Level, Levels, Line, Rule};
use crate::sections::Devices;
use crate::ops::{Attr, Collective, Kind, Participants};
use crate::system::Placed;
use crate::topology::route::Net;
use crate::topology::Topology;
use crate::types::{Axis, BinaryName, Digit, Instr, Name, OperandAxis, ReduceGroup, Size};
use crate::dtype::Elem;
use crate::text::counted::counted;
use crate::text::near::near;

/// The digits in the places where only devices can stand.
fn devices_named(ins: &Instr) -> Vec<Digit> {
    let mut used: Vec<Digit> = vec![];
    for t in ins.outs().map(|o| &o.ty) {
        used.extend(t.owner.iter().map(|c| c.digit.clone()));
        used.extend(t.placement.copied().cloned());
    }
    for a in ins.op.attrs() {
        match a {
            Attr::Coords(at) => used.extend(at.iter().map(|c| c.digit.clone())),
            Attr::Hops(hops) => used.extend(hops.iter().map(|h| h.digit.clone())),
            Attr::Group(g) => used.extend(g.digits()),
            _ => {}
        }
    }
    used
}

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
            Kind::Collective(c) => {
                self.group_named(i, c);
                self.ask(i, |line, t| c.check_topology(line, t));
            }
            Kind::Load { .. } | Kind::Compute | Kind::Move { .. } | Kind::Loop { .. } => {}
        }
    }

    /// L12.
    fn group_named(&mut self, i: usize, c: &dyn Collective) {
        let Instr { op, out, .. } = &self.all[i].instr;
        let (Some(found @ ReduceGroup::Level { level, .. }), Some(l)) = (op.group(), op.level().and_then(|l| self.levels.level(l))) else { return };
        let Some(inputs) = op.inputs().into_iter().map(|x| self.made(x)).collect::<Option<Vec<_>>>() else { return };
        let (Participants::Digits(mut digits) | Participants::Pieces(mut digits)) = c.participants(op, &inputs, &out.ty) else { return };
        digits.retain(|d| d.level == *level);
        let want = ReduceGroup::over(level, &digits, l.parts.len());
        if digits.is_empty() || want == *found {
            return; // without any, another rule is broken
        }
        let read = op.inputs().first().map_or(String::new(), |x| format!(", because `{x}` is `{}`", inputs[0]));
        self.bad_with(i, Rule::L12, format!("the devices that work together differ in `{want}`{read}, but the line says `group={found}`"), format!("write `group={want}`"));
    }

    /// L1. `true` if all are in the topology.
    fn known_names(&mut self, i: usize) -> bool {
        let ins = &self.all[i].instr;
        // the rounds of a loop can stand here
        let pieces: Vec<Digit> = ins.digits().filter(|d| self.round(&d.level).is_none() || self.count(d).is_none()).cloned().collect();
        let mut used = devices_named(ins);
        if let Some(d) = used.iter().find(|d| self.round(&d.level).is_some()) {
            let n = &d.level;
            self.bad(i, Rule::LP2, format!("`{n}` is a loop, whose rounds are not devices: it can only split an axis (`/{n}`) or a sum (`+{n}`), so it cannot stand in `^`, `@`, `group` or `at`"));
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
            self.bad(i, Rule::LP2, format!("`{}{d}` names a loop, but {why}", if ins.outs().any(|o| super::State::of(&o.ty).partial.contains(d)) { "+" } else { "/" }));
            return false;
        }
        used.retain(|d| l.count(d).is_none());
        if !used.is_empty() {
            let have = codes(l.levels.iter().map(|l| &l.name));
            let detail = match self.part.head {
                None => format!("must be a level of the topology, which has {have}"),
                Some(h) if have.is_empty() => format!("must be a number that `{}` gives as a range, and there is none", h.on),
                Some(h) => format!("must be a number that `{}` gives as a range, which is {have}", h.on),
            };
            let like = |d: &Digit| near(d.level.as_str(), l.levels.iter().map(|l| l.name.as_str())).map(|n| format!("did you mean `{n}`?"));
            let detail = format!("{} {detail}", codes(&used));
            match &used[..] {
                [d] if like(d).is_some() => self.bad_with(i, Rule::L1, detail, like(d).unwrap_or_default()),
                _ => self.bad(i, Rule::L1, detail),
            }
        }
        used.is_empty()
    }

    /// L2 · L3.
    fn even(&mut self, i: usize, a: &Axis) {
        // how much padding is right is only asked where it is made: elsewhere it can come from an `all_gather` over an inner level,
        // `v:7▹12/(node·chip)` → `v:7▹12/node`
        let op = &self.all[i].instr.op;
        let load = matches!(op.kind(), Kind::Load { .. });
        let pad = load || op.computes("pad").is_some() && op.axis("axis").is_ok_and(|x| *x == a.name);
        if a.split.is_empty() {
            // `pad` can make padding without a split, because a later line can still split the axis
            if load && a.size.is_padded() {
                let right = Axis { size: a.size.without_padding(), ..a.clone() };
                self.bad_with(i, Rule::L3, format!("`{a}` is not split, so it needs no padding"), format!("write `{right}`"));
            }
            return;
        }
        let (n, least) = match a.size {
            Size::Unknown => return,
            Size::Exact(n) => (n, None),
            Size::Padded { actual, to, .. } => (to, pad.then_some(actual)),
            // at the start the actual size can be any number up to the bound, so only padding makes the pieces equal
            Size::UpTo(_) => {
                self.bad(i, Rule::L2, format!("the size of `{a}` is known only when the program starts, so it must be padded to a multiple of its parts"));
                return;
            }
            Size::PaddedUpTo { parts, .. } => {
                self.even_at_the_start(i, a, parts, pad);
                return;
            }
        };
        match self.product(&a.split) {
            Some(c) if c > 0 && n % c == 0 => {
                if a.split.iter().any(|d| self.round(&d.level).is_some()) {
                    if let Some((name, room)) = least.and_then(|k| self.idle(a, k, n)) {
                        self.bad_with(i, Rule::L3, format!("`{name}` has more rounds than `{a}` needs: one fewer would still have room for {}", counted(room, "cell")), "use fewer rounds, or pad less".to_string());
                    }
                } else if let Some(want) = least.map(|k| k.div_ceil(c).saturating_mul(c)).filter(|w| *w != n) {
                    let detail = format!("the padded size of `{a}` must be {want}, the smallest multiple of {c} that fits");
                    match least {
                        Some(from) if from < want => {
                            let right = Axis { size: Size::Padded { actual: from, to: want }, ..a.clone() };
                            let help = if load { format!("write `{right}`") } else { format!("write `{from}→{want}`, and `{right}` in the result") };
                            self.bad_with(i, Rule::L3, detail, help);
                        }
                        _ => self.bad(i, Rule::L3, detail),
                    }
                }
            }
            c => {
                let c = c.map_or("too many".to_string(), |c| c.to_string());
                self.bad(i, Rule::L2, format!("`{}`: {n} must divide by `{}`, which has {c} parts", a.name, join(&a.split)));
            }
        }
    }

    /// L2 · L3 for an axis with an upper bound, which is padded to a multiple of `parts`.
    fn even_at_the_start(&mut self, i: usize, a: &Axis, parts: usize, pad: bool) {
        match self.product(&a.split) {
            Some(c) if c > 0 && parts.is_multiple_of(c) => {
                if pad && parts != c {
                    self.bad(i, Rule::L3, format!("the padding of `{a}` must be to a multiple of {c}, the number of its parts"));
                }
            }
            c => {
                let c = c.map_or("too many".to_string(), |c| c.to_string());
                self.bad(i, Rule::L2, format!("`{}`: a multiple of {parts} must divide by `{}`, which has {c} parts", a.name, join(&a.split)));
            }
        }
    }

    /// The first loop in the split of `a` that has more rounds than the `actual` cells need, and the cells that there is room for
    /// without its last one. The devices share the cells of a round, so only the loops count: 3 rounds of 64 for `tok:100▹192/i` are one
    /// too many, because 2 have room for 128 cells.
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
        let block = e.dtype.block_size();
        let Some(a) = axes.iter().find(|a| Some(&a.name) == e.along.as_ref()).filter(|_| block > 1) else { return };
        if a.size.bound().is_some() {
            let detail = format!("{block} cells of `{}` along `{}` share a scale, so every device must hold a multiple of {block}, but the size of `{a}` is known only when the program starts", e.dtype.name(), a.name);
            self.bad(i, Rule::DT3, detail);
        }
        let Some(n) = a.size.cells() else { return };
        let Some(piece) = self.product(&a.split).filter(|c| *c > 0 && n % c == 0).map(|c| n / c) else { return };
        if piece % block != 0 {
            let detail = format!("{block} cells of `{}` along `{}` share a scale, so every device must hold a multiple of {block}, but `{a}` gives it {piece}", e.dtype.name(), a.name);
            self.bad_with(i, Rule::DT3, detail, "use fewer parts, or pad the axis before the value is converted".to_string());
        }
    }

    /// L4.
    fn in_range(&mut self, i: usize, d: &Digit, k: usize, what: &str) {
        if let Some(n) = self.levels.count(d).filter(|n| k >= *n) {
            self.bad(i, Rule::L4, format!("{what} must be below the count of `{d}`, {n}, found {k}"));
        }
    }

    /// L5. In a named program, GR4 and MV5.
    fn place(&mut self, i: usize) {
        let l = self.levels;
        let Placed { binary: bin, instr: Instr { op, .. } } = self.all[i];
        if self.added && matches!(op.kind(), Kind::Collective(_) | Kind::Send { .. }) {
            self.bad(i, Rule::MV5, format!("communication between devices of an added kind is not supported yet, because it is not checked which links join them: `{}` in `{}`", op.mnemonic(), l.leaf));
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
            Kind::Collective(c) => c.allowed_binaries(op, l),
            // The first digit that changes. If none does, SD3 says so
            Kind::Send { hops, .. } => match hops.iter().find(|h| h.from != h.to) {
                Some(h) => l.level(&h.digit.level).map(|l| &l.link).into_iter().collect(),
                None => return,
            },
            Kind::Move { .. } => return, // MV4
        };
        if want.contains(&bin) {
            return;
        }
        // any other link that does the same as that of the level, but not a switch in its place, which adds
        let link = |l: &Level| want.contains(&&l.link) && l.stages.contains(bin);
        let apart = l.levels.iter().any(link).then(|| self.apart(i)).flatten();
        if apart == Some(None) {
            return;
        }
        let mut why = if want.is_empty() { "has no binary in the topology to execute it, but".to_string() } else { format!("must be in {}, but", codes(&want)) };
        why += &format!(" is in `{bin}`");
        if let Some(Some((_, devices))) = apart {
            why += &format!(", whose links do not join the devices {} among themselves", join(devices));
        }
        let detail = format!("`{}` {why}", op.mnemonic());
        let wrong = self.at(i);
        // that name can be taken (F3)
        match &want[..] {
            [right] if !self.by_id.contains_key(&(*right, &wrong.id)) => {
                let waits = self.all.iter().any(|p| p.instr.after.iter().any(|r| r.section.is_none() && r.binary == *bin && r.id == wrong.id));
                let also = if waits { ", also in each `after` that names it" } else { "" };
                self.bad_with(i, rule, detail, format!("write `{right}:{}` in place of `{bin}:{}`{also}", wrong.id, wrong.id));
            }
            _ => self.bad(i, rule, detail),
        }
    }

    /// L5 · L10: the first group of devices of a line that the links of its binary do not join among themselves, with its number.
    /// `None` if it cannot be said, because another rule is broken or groups differ in size.
    fn apart(&self, i: usize) -> Option<Option<(usize, Vec<usize>)>> {
        let (wires, Placed { binary, instr: Instr { op, out, .. } }) = (self.wires.as_ref()?, self.all[i]);
        let inputs = op.inputs().into_iter().map(|v| self.made(v)).collect::<Option<Vec<_>>>()?;
        let groups = self.levels.peers(op, &inputs, &out.ty).ok()?;
        Some(groups.into_iter().map(|g| g.devices).enumerate().find(|(_, devices)| !wires.join(devices, binary)))
    }
}

/// The links between the elements of a topology, for the devices of one program.
pub(super) struct Wires {
    net: Net,
    /// How many devices the topology has. They are its first elements.
    devices: usize,
    /// The element of each device of the program.
    elements: Vec<usize>,
}

impl Wires {
    /// `named`: the devices of a program with a name.
    pub(super) fn of(t: &Topology, levels: &Levels, named: Option<&Devices>) -> Option<Wires> {
        let g = t.graph().ok()?;
        let devices = g.elements.iter().filter(|(e, _)| e.base.as_str() == t.device.as_str()).count();
        let elements: Vec<usize> = match named {
            None => (0..devices).collect(),
            Some(n) => n.elements.iter().map(|e| g.elements.iter().position(|(x, _)| x == e)).collect::<Option<_>>()?,
        };
        (levels.levels.iter().map(|l| l.count).product::<usize>() == elements.len()).then(|| Wires { net: Net::new(&g), devices, elements })
    }

    /// Whether the links `link` join these devices without going through another device.
    fn join(&self, devices: &[usize], link: &BinaryName) -> bool {
        self.net.among(&devices.iter().map(|d| self.elements[*d]).collect::<Vec<_>>(), self.devices, link)
    }
}

impl Line<'_> {
    /// L10: the number of the first group of this line whose devices the links of its binary do not join among themselves, and the numbers of
    /// these devices. `None` if there is none, or if it cannot be said.
    pub fn apart(&self) -> Option<(usize, Vec<usize>)> {
        self.checker.apart(self.at).flatten()
    }
}

#[cfg(test)]
mod tests {
    use crate::types::BinaryName;
    use crate::dtype::Precision;
    use crate::ops::Instructions;
    use crate::{DType, System, SystemFile, Topology};
    use test_case::test_case;

    /// Chips with the same `chip.b` add. `said` is what the line calls that.
    #[test_case("chip.a" => Vec::<String>::new(); "the digit that is partial")]
    #[test_case("chip" => vec!["L12 nvswitch:ar1 (line 9): the devices that work together differ in `chip.a`, because `s.p` is `{} f64 +chip.a ^chip.b`, but the line says `group=chip`\n    help: write `group=chip.a`"]; "the whole level")]
    #[test_case("chip.b" => vec!["L12 nvswitch:ar1 (line 9): the devices that work together differ in `chip.a`, because `s.p` is `{} f64 +chip.a ^chip.b`, but the line says `group=chip.b`\n    help: write `group=chip.a`"]; "the other digit")]
    fn a_group_names_what_is_partial(said: &str) -> Vec<String> {
        let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch\n\nprogram\n  split chip = chip.a:2 × chip.b:2\n  chip:ld1: load x ← ext → x : {{t:8/chip.a}} f64 ^chip.b\n  chip:e1: sumsq x[t/chip.a] over=t → s.p : {{}} f64 +chip.a ^chip.b  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group={said} op=sum order=[0 1] → s : {{}} f64 ^  after(chip:e1)\n  return s\n");
        let found = crate::System::parse("t", &text).unwrap().verify().unwrap().violations;
        found.iter().map(|f| f.to_string().split_whitespace().collect::<Vec<_>>().join(" ").replace(" help:", "\n    help:")).collect()
    }

    const TOP: &str = "level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 4  ib bw=50  ring";

    /// What the verifier says about this program, notes too: the rule and the reason, without the place.
    fn said(top: &str, lines: &str) -> Vec<String> {
        let last = lines.trim_end().lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  {top}\n\nprogram\n{lines}\n  return {result}\n");
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        r.violations.iter().chain(&r.notes).map(|f| format!("{} {}", f.rule, f.detail)).collect()
    }

    /// The rules that are broken, once for each time.
    fn rules(lines: &str) -> String {
        said(TOP, lines).iter().map(|f| f.split_once(' ').unwrap().0).collect::<Vec<_>>().join(" ")
    }

    const X: &str = "  chip:ld1: load x ← ext → x : ";

    #[test]
    fn an_axis_that_is_cut_where_it_is_read_must_divide() {
        let sum = "{} f64 ^node +chip  after(chip:ld1)";
        assert_eq!(rules(&format!("{X}{{tok:4}} f64 ^\n  chip:e1: sumsq x[tok/chip] over=tok → s : {sum}")), "RT4 LD3");
        assert_eq!(rules(&format!("{X}{{tok:3}} f64 ^\n  chip:e1: sumsq x[tok/chip] over=tok → s : {sum}")), "L2 RT4 LD3");
    }

    #[test_case("  chip:ld1: load x ← ext at=rack:0 → x : {tok:4} f64 ^"; "the place of a load")]
    #[test_case("  chip:ld1: load x ← ext → x : {tok:4} f64 ^\n  ib:sd1: send x group=rack from=0 to=1 → y : {tok:4} f64 ^  after(chip:ld1)"; "a hop")]
    fn a_level_that_only_an_attribute_names(lines: &str) {
        let said = said(TOP, lines);
        assert!(said.iter().any(|s| s == "L1 `rack` must be a level of the topology, which has `node`, `chip`"), "{said:?}");
    }

    #[test_case("chip[0]" => "L1 `node` must be a number that `chip[0]` gives as a range, and there is none"; "one device")]
    #[test_case("chip[0..1]" => "L1 `node` must be a number that `chip[0..1]` gives as a range, which is `chip`"; "several devices")]
    fn a_level_that_a_named_program_does_not_have(on: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram p on {on}\n  chip:ld1: load x ← ext → x : {{tok:4/node}} f64\n  return x\n");
        let r = SystemFile::parse("t", &text).unwrap().verify().unwrap();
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
        fn block_size(&self) -> usize {
            4
        }
        fn supports_addition(&self) -> bool {
            false
        }
        fn precision(&self) -> Precision {
            Precision::Digits(2)
        }
    }

    /// The rules about how an axis is split over 3 · 0 chips and about the cells that share a scale.
    #[test_case("{tok:24/chip.a} four(tok) ^node ^chip.b" => ""; "whole groups")]
    #[test_case("{tok:18/chip.a} four(tok) ^node ^chip.b" => "DT3"; "parts of groups")]
    #[test_case("{tok:8/chip.a} four(tok) ^node ^chip.b" => "L2"; "pieces that differ, about which only L2 speaks")]
    #[test_case("{tok:8/chip.b} four(tok) ^node ^chip.a" => "L2"; "no pieces")]
    #[test_case("{tok:..8} four(tok) ^" => "DT3"; "a size that is known later")]
    #[test_case("{tok:..8} f64(tok) ^" => "DT2"; "every cell by itself")]
    fn cells_that_share_a_scale(ty: &str) -> String {
        let mut known = Instructions::standard();
        known.dtypes_mut().add(Four).unwrap();
        let text = format!("topology\n  {TOP}\n\nprogram\n  split chip = chip.a:3 × chip.b:0\n{X}{ty}\n  return x\n");
        let r = System::parse_with("t", &text, &known).unwrap().verify().unwrap();
        // the split itself does not fit, which is not the question here
        r.violations.iter().map(|f| f.rule.to_string()).filter(|r| ["L2", "DT2", "DT3"].contains(&r.as_str())).collect::<Vec<_>>().join(" ")
    }

    /// Nothing is divided by the count.
    #[test_case("{tok:4/chip.a} f64 ^node ^chip.b"; "of a size")]
    #[test_case("{tok:4▹6/chip.a} f64 ^node ^chip.b"; "of a padded size")]
    #[test_case("{tok:..4▹×2/chip.a} f64 ^node ^chip.b"; "of a size that is known later")]
    fn a_digit_of_which_there_are_none(ty: &str) {
        let said = said(TOP, &format!("  split chip = chip.a:0 × chip.b:2\n{X}{ty}"));
        assert!(said.iter().any(|s| s.starts_with("L2 ")), "{said:?}");
    }

    #[test]
    fn the_first_number_that_changes_says_which_link_sends() {
        let send = |link: &str| rules(&format!("{X}{{tok:4}} f64 @node:1 @chip:0\n  {link}:sd1: send x group=node·chip from=1·0 to=1·1 → y : {{tok:4}} f64 @node:1 @chip:1  after(chip:ld1)"));
        assert_eq!([send("nvswitch"), send("ib")], ["", "L5"]);
    }

    /// The devices of a group over an outer level are as far from each other as the inner levels are large.
    #[test_case("[{0 1}{2 3}]" => ""; "neighbours")]
    #[test_case("[{0 2}{1 3}]" => "`ib` links do not join the group `{0 2}` of `node` among themselves (on the devices 0 · 4): what it sends goes through other devices"; "not neighbours")]
    #[test_case("[{0 1}{2 9}]" => ""; "a number that is too large, about which L7 speaks")]
    fn a_stage_over_an_outer_level(sets: &str) -> String {
        let lines = format!("{X}{{tok:4/node}} f64\n  chip:e1: sumsq x[tok/node] over=tok → s.p : {{}} f64 +node ^chip  after(chip:ld1)\n  ib:ar1: all_reduce s.p group=node{sets} op=sum order=[0 1] → s : {{}} f64 +node ^chip  after(chip:e1)");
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
        let t = Topology::parse("t", topology).unwrap();
        super::Wires::of(&t, &t.levels().unwrap(), None).unwrap().join(devices, &BinaryName::new(kind).unwrap())
    }

    /// Two nodes of 4 chips. In both, `nvlink` goes round, but in node 1 a link is missing between chips 3 and 0. Chips 0 and 1 of each node have
    /// a switch, and chip 3 of node 0 has a link to chip 0 of node 1.
    const FAST: &str = "level chip device
  level node = chip × 4  pcie bw=64
  level pod = node × 2  ib bw=50
  element nv[0..1] nvswitch
  edge chip[n, 0] — nv[n]  cable bw=300
  edge chip[n, 1] — nv[n]  cable bw=300
  edge chip[n, 0] — chip[n, 1]  nvlink bw=900
  edge chip[n, 1] — chip[n, 2]  nvlink bw=900
  edge chip[n, 2] — chip[n, 3]  nvlink bw=900
  edge chip[0, 3] — chip[0, 0]  nvlink bw=900
  edge chip[0, 3] — chip[1, 0]  fiber bw=100";

    fn fast(lines: &str) -> String {
        said(FAST, lines).into_iter().filter(|f| f.starts_with("L5") || f.starts_with("L10")).collect::<Vec<_>>().join("; ")
    }

    const NOT_JOINED: &str = "whose links do not join the devices";

    /// L5 of a `send`: only the two devices count, and a link goes both ways.
    #[test_case("pcie", "node:0", 0, 1 => ""; "the link of the level")]
    #[test_case("nvlink", "node:0", 0, 1 => ""; "a link between the two")]
    #[test_case("nvlink", "node:0", 1, 0 => ""; "the other way")]
    #[test_case("cable", "node:1", 0, 1 => ""; "through a switch")]
    #[test_case("nvlink", "node:0", 3, 0 => ""; "round the end")]
    #[test_case("nvlink", "node:1", 3, 0 => format!("L5 `send` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 7 · 4 among themselves"); "not in this node")]
    #[test_case("nvlink", "node:0", 0, 2 => format!("L5 `send` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 0 · 2 among themselves"); "only through another device")]
    #[test_case("cable", "node:0", 1, 2 => format!("L5 `send` must be in `pcie`, but is in `cable`, {NOT_JOINED} 1 · 2 among themselves"); "one of them has no such link")]
    #[test_case("ib", "node:0", 0, 1 => format!("L5 `send` must be in `pcie`, but is in `ib`, {NOT_JOINED} 0 · 1 among themselves"); "the link of another level")]
    #[test_case("chip", "node:0", 0, 1 => "L5 `send` must be in `pcie`, but is in `chip`"; "no link")]
    #[test_case("nv", "node:0", 0, 1 => "L5 `send` must be in `pcie`, but is in `nv`"; "an element that joins them")]
    fn a_send_over_another_link(link: &str, node: &str, from: usize, to: usize) -> String {
        fast(&format!("{X}{{tok:4}} f64 @{node} @chip:{from}\n  {link}:sd1: send x group=chip from={from} to={to} → y : {{tok:4}} f64 @{node} @chip:{to}  after(chip:ld1)"))
    }

    #[test_case(" @node:0 @chip:3" => ""; "the two that have a link")]
    #[test_case(" @node:0 @chip:0" => format!("L5 `send` must be in `ib`, but is in `fiber`, {NOT_JOINED} 0 · 5 among themselves"); "two that do not")]
    fn a_send_over_two_levels(owner: &str) -> String {
        let (from, to) = if owner.ends_with('3') { (3, 0) } else { (0, 1) };
        fast(&format!("{X}{{tok:4}} f64{owner}\n  fiber:sd1: send x group=node·chip from=0·{from} to=1·{to} → y : {{tok:4}} f64 @node:1 @chip:{to}  after(chip:ld1)"))
    }

    /// L5 of a line of groups: each of them has to be joined, but only those that have the value.
    #[test_case("nvlink", "chip", "" => ""; "in both nodes")]
    #[test_case("cable", "chip", "" => format!("L5 `all_gather` must be in `pcie`, but is in `cable`, {NOT_JOINED} 0 · 1 · 2 · 3 among themselves"); "only two chips of each")]
    #[test_case("fiber", "node", "" => format!("L5 `all_gather` must be in `ib`, but is in `fiber`, {NOT_JOINED} 0 · 4 among themselves"); "no two of these")]
    fn a_gather_over_another_link(link: &str, level: &str, owner: &str) -> String {
        gather(FAST, link, level, "", owner)
    }

    fn gather(top: &str, link: &str, level: &str, digit: &str, owner: &str) -> String {
        let (devices, split) = match (level, digit) {
            ("node", _) => ("[0 1]", ""),
            (_, "") => ("[0 1 2 3]", ""),
            _ => ("[0 1]", "  split chip = chip.a:4 × chip.b:2\n"),
        };
        let lines = format!("{split}{X}{{tok:8/{level}{digit}}} f64{owner}\n  {link}:ag1: all_gather x group={level} axis=tok order={devices} → y : {{tok:8}} f64 ^{owner}  after(chip:ld1)");
        said(top, &lines).into_iter().filter(|f| f.starts_with("L5") || f.starts_with("L10")).collect::<Vec<_>>().join("; ")
    }

    /// Node 1 has no nvlink between chips 2 and 3.
    #[test_case(" @node:0" => ""; "only the node with all links")]
    #[test_case(" @node:1" => format!("L5 `all_gather` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 4 · 5 · 6 · 7 among themselves"); "only the other one")]
    #[test_case("" => format!("L5 `all_gather` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 4 · 5 · 6 · 7 among themselves"); "both")]
    fn links_that_differ_between_groups(owner: &str) -> String {
        gather(&FAST.replace("chip[n, 2] — chip[n, 3]", "chip[0, 2] — chip[0, 3]"), "nvlink", "chip", "", owner)
    }

    /// Chips 0 1 | 2 3 | … have a link, so only pieces over the last digit can be gathered.
    #[test_case(".b" => ""; "neighbours")]
    #[test_case(".a" => format!("L6 the length of `order` must be the number of devices in the group, 4, found 2; L5 `all_gather` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 0 · 2 · 4 · 6 among themselves"); "not neighbours")]
    fn a_digit_of_a_level(digit: &str) -> String {
        let pairs: String = (0..4).map(|k| format!("\n  edge chip[{}] — chip[{}]  nvlink bw=900", 2 * k, 2 * k + 1)).collect();
        let lines = format!("  split chip = chip.a:4 × chip.b:2\n{X}{{tok:8/chip{digit}}} f64\n  nvlink:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {{tok:8}} f64 ^chip{digit}  after(chip:ld1)");
        let mut all = said(&format!("level chip device\n  level node = chip × 8  pcie bw=64{pairs}"), &lines);
        all.retain(|f| f.starts_with("L5") || f.starts_with("L6"));
        all.sort_by_key(|f| f.starts_with("L5"));
        all.join("; ")
    }

    /// Any line of a level can be there. A switch in place of a link is another instruction.
    #[test_case("nvlink:ar1: all_reduce s.p group=chip op=sum order=[0 1 2 3]" => ""; "a sum in one step")]
    #[test_case("cable:ar1: all_reduce s.p group=chip op=sum order=[0 1 2 3]" => format!("L5 `all_reduce` must be in `pcie`, but is in `cable`, {NOT_JOINED} 0 · 1 · 2 · 3 among themselves"); "not joined")]
    #[test_case("nvlink:ar1: switch_reduce s.p group=chip op=sum order=[0 1 2 3]" => "L5 `switch_reduce` must be in `sw.node`, but is in `nvlink`"; "a switch")]
    fn a_sum_over_another_link(line: &str) -> String {
        fast(&format!("{X}{{tok:4/chip}} f64 ^node\n  chip:e1: sumsq x[tok/chip] over=tok → s.p : {{}} f64 ^node +chip  after(chip:ld1)\n  {line} → s : {{}} f64 ^  after(chip:e1)"))
    }

    /// Groups that differ in size have no numbers for all devices, so only the link of the level is known to be right.
    #[test]
    fn groups_of_different_sizes() {
        let top = "level chip device\n  level node = chip × 2  pcie bw=64\n  level pod = node × 2  ib bw=50\n  level node[1] = chip × 3  pcie bw=64\n  edge chip[n, 0] — chip[n, 1]  nvlink bw=900";
        let of = |link: &str| said(top, &format!("{X}{{tok:4}} f64 @node:0 @chip:0\n  {link}:sd1: send x group=chip from=0 to=1 → y : {{tok:4}} f64 @node:0 @chip:1  after(chip:ld1)")).into_iter().filter(|f| f.starts_with("L5")).collect::<Vec<_>>();
        assert_eq!((of("pcie"), of("nvlink")), (vec![], vec!["L5 `send` must be in `pcie`, but is in `nvlink`".to_string()]));
    }

    /// Chips 2 and 3 of a node are 0 and 1 in the program.
    #[test_case("2 — 3" => ""; "the devices of the program")]
    #[test_case("0 — 1" => format!("L5 `send` must be in `pcie`, but is in `nvlink`, {NOT_JOINED} 0 · 1 among themselves"); "those with these numbers in the topology")]
    fn a_program_on_some_devices(joined: &str) -> String {
        let (a, b) = joined.split_once(" — ").unwrap();
        let text = format!("topology\n  level chip device\n  level node = chip × 4  pcie bw=64\n  edge chip[{a}] — chip[{b}]  nvlink bw=900\n\nprogram p on chip[2..3]\n{X}{{tok:4}} f64 @chip:0\n  nvlink:sd1: send x group=chip from=0 to=1 → y : {{tok:4}} f64 @chip:1  after(chip:ld1)\n  return y\n");
        let r = SystemFile::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        r.violations.iter().map(|f| format!("{} {}", f.rule, f.detail)).collect::<Vec<_>>().join("; ")
    }
}
