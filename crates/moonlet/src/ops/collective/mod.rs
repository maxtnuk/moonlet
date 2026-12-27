mod all_to_all;
mod stages;

use crate::ops::{AttrKind, Collective, Def, Instruction, Kind, Op, Participants, Syntax};
use crate::ops::for_tools::{ForTools, MOVED};
use crate::rule::Rule;
use crate::types::{Axis, BinaryName, Digit, Instr, Name, Type};
use crate::verify::{Expected, join, InferredResult, Levels, Line, one_level, same_set, State};
use stages::Stages;
use std::collections::{BTreeMap, HashSet};

struct AllReduce(Syntax);
struct SwitchReduce(Syntax);
struct AllGather(Syntax);
struct Scatter(Syntax);
struct Broadcast(Syntax);

pub(super) fn all() -> Vec<Def> {
    use AttrKind::{Axis, Level, LevelOrStage, Number, Order, ReduceOp, ReduceOrder};
    let on = |name| Syntax::names(name, 1).attr("group", Level);
    vec![
        AllReduce(Syntax::names("all_reduce", 1).attr("group", LevelOrStage).attr("op", ReduceOp).attr("order", ReduceOrder)).into(),
        SwitchReduce(on("switch_reduce").attr("op", ReduceOp).attr("order", ReduceOrder)).into(),
        AllGather(on("all_gather").attr("axis", Axis).attr_under(Some(Rule::AG4), "order", Order)).into(),
        all_to_all::definition().into(),
        Scatter(on("scatter").attr("root", Number).attr("axis", Axis).attr("order", Order)).into(),
        Broadcast(on("broadcast").attr("root", Number)).into(),
    ]
}

impl Type {
    fn split_along(&self, axis: &Name, level: &Name) -> Vec<Digit> {
        self.axes.iter().filter(|a| a.name == *axis).flat_map(|a| &a.split).filter(|d| d.level == *level).cloned().collect()
    }
}

impl Op {
    /// `group=` and `axis=` of an `all_gather` or a `scatter`.
    fn level_and_axis(&self) -> Option<(&Name, &Name)> {
        Some((self.level()?, self.axis("axis").ok()?))
    }
}

impl Levels {
    /// The number within the group, for every piece of an axis split over `digits`. The devices of a group are counted by their numbers, so by the
    /// digits in the order of the split line.
    ///
    /// With `split chip = chip.a:2 × chip.b:3`, chip 4 is 1 in `chip.a` and 1 in `chip.b`. So of an axis split `/(chip.b·chip.a)`, it has
    /// piece 1 · 2 + 1 = 3, and the holders of the pieces are `[0, 3, 1, 4, 2, 5]`.
    pub(crate) fn holders(&self, level: &Name, digits: &[Digit]) -> Option<Vec<usize>> {
        let parts = &self.level(level)?.parts;
        // place in the split line and count
        let digits = digits.iter().map(|d| d.part.and_then(|p| Some((p.place(), *parts.get(p.place())?)))).collect::<Option<Vec<_>>>()?;
        // how far the number of the device goes up with one step of a digit
        let step = |place: usize| digits.iter().filter(|(p, _)| *p > place).map(|(_, n)| n).product::<usize>();
        let mut all = vec![0];
        for (place, n) in &digits {
            all = all.iter().flat_map(|d| (0..*n).map(move |i| d + i * step(*place))).collect();
        }
        Some(all)
    }
}

impl Instruction for AllReduce {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, op: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let mid = State::of(made[0]);
        let last = t.reduced(mid.clone(), op.level()?)?;
        Some(if op.stage().is_some() { Expected::Stage { mid, last } } else { Expected::Exact(last) })
    }

    fn result_rule(&self) -> Rule {
        Rule::AR2
    }
}

impl Collective for AllReduce {
    fn participants<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Participants<'a> {
        let partial = op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l));
        match op.stage() {
            Some((level, sets)) => Participants::Stage { level, sets, partial },
            None => Participants::Digits(partial),
        }
    }

    fn allowed_binaries<'a>(&self, op: &Op, levels: &'a Levels) -> Vec<&'a BinaryName> {
        let Some(l) = op.level().and_then(|l| levels.level(l)) else { return vec![] };
        if op.stage().is_some() { l.stages.iter().collect() } else { vec![&l.link] }
    }

    /// AR4 · AR5.
    fn check_program(&self, line: &Line, t: &mut InferredResult) {
        let (ins, Some((level, sets))) = (line.instr(), line.instr().op.stage()) else { return };
        let mut listed = HashSet::new();
        if let Some(d) = sets.iter().flatten().find(|d| !listed.insert(**d)) {
            t.bad(Rule::AR5, format!("a stage must list each device once, so that it is clear with whom it adds, but device {d} is there twice"));
            return;
        }
        let Some(x) = line.input(0) else { return };
        if same_set(&State::of(x).partial, &State::of(&ins.out.ty).partial) {
            let next = |r: &&Instr| r.op.stage().is_some_and(|(l, _)| l == level);
            let what = format!("the next stage, `all_reduce group={level}[…]`, must read `{}`, which is still `+{level}`", ins.out.name);
            if !line.readers(&ins.out.name).any(|r| next(&r)) {
                t.bad(Rule::AR4, what);
            } else if let Some(r) = line.readers(&ins.out.name).find(|r| !next(r)) {
                t.bad(Rule::AR4, format!("{what}, and nothing else may, but `{}` does: some shares are added already", r.id));
            } else if line.yielded(&ins.out.name) {
                t.bad(Rule::AR4, format!("{what}, and nothing else may, but the body yields it: some shares are added already"));
            }
            return;
        }
        if line.replicated(x, level).is_some_and(|d| !d.is_empty()) {
            return; // L9
        }
        let chain = Stages::of(line);
        let have = chain.shares(chain.devices().map(|d| (d, d)));
        let mut wrong: Vec<_> = have.iter().filter(|(_, h)| h.len() != have.len() || h.values().any(|n| *n != 1)).map(|(d, _)| *d).collect();
        wrong.sort_unstable();
        if let Some(d) = wrong.first() {
            let h = have[d].iter().map(|(d, n)| format!("device {d} × {n}"));
            t.bad(Rule::AR5, format!("after all stages, each of the {} devices listed must contribute exactly once, but device {d} has {}", have.len(), join(h)));
            return;
        }
        let listed: BTreeMap<usize, usize> = have.keys().map(|d| (*d, *d)).collect();
        chain.same_sums(x, &listed, "devices", Rule::AR5, t);
    }

    /// L7 · L8 · L9.
    fn check_topology(&self, line: &Line, t: &mut InferredResult) {
        let op = &line.instr().op;
        op.level().into_iter().for_each(|l| line.inner_first(l, t));
        line.order_fits(t);
        let Some((level, sets)) = op.stage() else { return };
        let last = State::of(&line.instr().out.ty).partial.iter().all(|d| d.level != *level);
        let n = line.levels().level(level).map_or(0, |l| l.count);
        if let Some(d) = sets.iter().flatten().find(|d| **d >= n) {
            t.bad(Rule::L7, format!("numbers in stage groups must be below the count of `{level}`, {n}, found {d}"));
        }
        if let Some((k, devices)) = line.apart() {
            // every place of the level has all sets
            let set = &sets[k % sets.len()];
            let numbers = set.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
            let on = if devices == *set { String::new() } else { format!(" (on the devices {})", join(devices)) };
            t.open(Rule::L10, format!("`{}` links do not join the group `{{{numbers}}}` of `{level}` among themselves{on}: what it sends goes through other devices", line.binary()));
        }
        if last {
            let seen: HashSet<usize> = Stages::of(line).devices().collect();
            let missing: Vec<_> = (0..n).filter(|d| !seen.contains(d)).collect();
            if missing.is_empty() {
                line.parts_once(level, n, t);
            } else {
                t.bad(Rule::L7, format!("stage groups must contain all devices of `{level}`, {n} in number; missing {}", join(missing)));
            }
        }
    }
}

impl Instruction for SwitchReduce {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, op: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        t.reduced(State::of(made[0]), op.level()?).map(Expected::Exact)
    }

    fn result_rule(&self) -> Rule {
        Rule::AR2
    }
}

impl Collective for SwitchReduce {
    fn participants<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Digits(op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l)))
    }

    fn allowed_binaries<'a>(&self, op: &Op, levels: &'a Levels) -> Vec<&'a BinaryName> {
        levels.switches.iter().filter(|s| Some(&s.level) == op.level()).map(|s| &s.element).collect()
    }

    /// L8.
    fn check_topology(&self, line: &Line, t: &mut InferredResult) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
        line.order_fits(t);
    }
}

impl Instruction for AllGather {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, op: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let ((level, axis), order) = (op.level_and_axis()?, op.order()?);
        let mut s = State::of(made[0]);
        let hit: Vec<Digit> = s.axis(axis).map_or(vec![], |a| a.split.iter().filter(|d| d.level == *level).cloned().collect());
        if hit.is_empty() {
            unsplit(t, Rule::AG1, ("axis", axis), level, &s);
            return None;
        }
        for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
            if !a.split.ends_with(&hit) {
                last_first(t, Rule::AG3, "the least significant digits are gathered first", a, &hit);
            }
            a.split.retain(|d| !hit.contains(d));
        }
        GATHERED.listed(order, hit.len(), t);
        Some(Expected::Exact(s))
    }

    fn result_rule(&self) -> Rule {
        Rule::AG2
    }

    fn for_tools(&self) -> ForTools {
        MOVED
    }
}

impl Collective for AllGather {
    fn participants<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Pieces(op.level_and_axis().map_or(vec![], |(level, axis)| inputs[0].split_along(axis, level)))
    }

    fn check_program(&self, line: &Line, t: &mut InferredResult) {
        if let (Some((level, axis)), Some(x)) = (line.instr().op.level_and_axis(), line.input(0)) {
            GATHERED.placed(line, level, &x.split_along(axis, level), t);
        }
    }

    /// L6.
    fn check_topology(&self, line: &Line, t: &mut InferredResult) {
        if let (Some((level, axis)), Some(x)) = (line.instr().op.level_and_axis(), line.input(0)) {
            GATHERED.long_enough(line, &x.split_along(axis, level), t);
        }
    }
}

fn last_first(t: &mut InferredResult, rule: Rule, why: &str, a: &Axis, digits: &[Digit]) {
    let detail = format!("{why}, but in `{a}`, `{}` is not at the end", join(digits));
    match a.split.last() {
        Some(d) if digits.iter().all(|x| x.level != d.level) => t.bad_with(rule, detail, format!("gather over `{}` first", d.level)),
        _ => t.bad(rule, detail),
    }
}

/// The pieces of `axis`, which `key=` names, are not on the devices of `level`.
fn unsplit(t: &mut InferredResult, rule: Rule, (key, axis): (&str, &Name), level: &Name, s: &State) {
    let detail = format!("`{axis}` must be split over `{level}`: `{s}`");
    let over = |a: &&Axis| a.split.iter().any(|d| d.level == *level);
    let Some(a) = s.axis(axis) else { return t.no_axis(rule, detail, (key, axis), s.axes.iter().filter(over).map(|a| &a.name)) };
    match (one_level(&a.split), &s.axes.iter().filter(over).collect::<Vec<_>>()[..]) {
        (Some(other), []) => t.bad_with(rule, detail, format!("did you mean `group={other}`?")),
        (None, [other]) if a.split.is_empty() => t.bad_with(rule, detail, format!("did you mean `{key}={}`?", other.name)),
        _ => t.bad(rule, detail),
    }
}

const GATHERED: PieceRules = PieceRules { each: Rule::AG4, place: Rule::AG5 };

/// What an `order=` of pieces has to say, and the rules that say it.
struct PieceRules {
    each: Rule,
    place: Rule,
}

impl PieceRules {
    /// What can be checked without the topology: every piece is there once, and those of a single digit are in number order.
    fn listed(&self, order: &[usize], digits: usize, t: &mut InferredResult) {
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(i, k)| i != *k) {
            t.bad(self.each, format!("`order` must contain each of 0 … {} once, found `{order:?}`", order.len().saturating_sub(1)));
        } else if digits == 1 && sorted != *order {
            t.bad(self.place, format!("the `order` of a single digit must be in number order, found `{order:?}`"));
        }
    }

    /// Of several digits, every piece must get the place that the type gives it.
    fn placed(&self, line: &Line, level: &Name, digits: &[Digit], t: &mut InferredResult) {
        let Some(order) = line.instr().op.order() else { return };
        let mut found = order.to_vec();
        found.sort_unstable();
        if digits.len() < 2 || !found.into_iter().eq(0..order.len()) {
            return; // `listed` says it
        }
        // without `holders` a digit is not in the split line (L1), and a wrong length is L6
        if let Some(want) = line.levels().holders(level, digits).filter(|w| w.len() == order.len() && w != order) {
            t.bad(self.place, format!("the pieces are numbered by `{}` in this order, so piece k is on the devices `{want:?}` of the group, found `{order:?}`", join(digits)));
        }
    }

    fn long_enough(&self, line: &Line, digits: &[Digit], t: &mut InferredResult) {
        // without digits, another rule is broken
        let Some(order) = line.instr().op.order().filter(|_| !digits.is_empty()) else { return };
        if let Some(n) = line.levels().product(digits).filter(|n| *n != order.len()) {
            t.bad(Rule::L6, format!("the length of `order` must be the number of devices in the group, {n}, found {}", order.len()));
        }
    }
}

// SPEC has no rules for the state, the order or the root of scatter and broadcast

impl Instruction for Scatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, _: &Op, _: &[&Type], _: &mut InferredResult) -> Option<Expected> {
        Some(Expected::Outside("scatter"))
    }

    fn result_rule(&self) -> Rule {
        Rule::Outside
    }

    fn for_tools(&self) -> ForTools {
        MOVED
    }
}

impl Collective for Scatter {
    fn participants<'a>(&self, op: &'a Op, _: &[&Type], out: &Type) -> Participants<'a> {
        Participants::Pieces(op.level_and_axis().map_or(vec![], |(level, axis)| out.split_along(axis, level)))
    }

    fn root(&self, op: &Op) -> Option<usize> {
        op.number("root").ok().map(|r| r as usize)
    }
}

impl Instruction for Broadcast {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn expected_result(&self, _: &Op, _: &[&Type], _: &mut InferredResult) -> Option<Expected> {
        Some(Expected::Outside("broadcast"))
    }

    fn result_rule(&self) -> Rule {
        Rule::Outside
    }

    fn for_tools(&self) -> ForTools {
        MOVED
    }
}

impl Collective for Broadcast {
    fn participants<'a>(&self, op: &'a Op, _: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Digits(op.level().map(Digit::whole).into_iter().collect())
    }

    fn root(&self, op: &Op) -> Option<usize> {
        op.number("root").ok().map(|r| r as usize)
    }
}

#[cfg(test)]
mod tests {
    use crate::ops::{Kind, Op};
    use crate::verify::{SystemFinding, SystemReport};
    use crate::{Name, ReduceOrder, System, Type};
    use test_case::test_case;

    #[test_case("(chip.a·chip.b)" => vec![0, 1, 2, 3, 4, 5]; "as in the split line")]
    #[test_case("(chip.b·chip.a)" => vec![0, 3, 1, 4, 2, 5]; "the other way round")]
    #[test_case("chip.a" => vec![0, 1]; "the outer digit alone")]
    fn who_has_each_piece(split: &str) -> Vec<usize> {
        let text = "topology\n  level chip device\n  level node = chip × 6  nvswitch\n\nprogram\n  split chip = chip.a:2 × chip.b:3\n  chip:ld1: load x ← ext → x : {a:6} f32 ^\n  return x\n";
        let ty: Type = format!("{{a:6/{split}}} f32").parse().unwrap();
        System::parse("t", text).unwrap().levels().unwrap().holders(&Name::new("chip").unwrap(), &ty.axes[0].split).unwrap()
    }

    /// The rules that these lines break, each with its reason.
    pub(super) fn broken(top: &str, lines: &str) -> Vec<String> {
        report(top, lines).violations.iter().map(|f| format!("{} {}", f.rule, f.detail)).collect()
    }

    /// Those that they break, and then those that leave something open.
    fn rules(top: &str, lines: &str) -> String {
        let (r, all) = (report(top, lines), |f: &[SystemFinding]| f.iter().map(|f| f.rule.to_string()).collect::<Vec<_>>().join(" "));
        format!("{} / {}", all(&r.violations), all(&r.notes))
    }

    /// `[0 1 … n-1]` for the largest of these groups.
    fn up(sets: &str) -> ReduceOrder {
        ReduceOrder::up(sets.split('}').map(|s| s.split_whitespace().count()).max().unwrap())
    }

    pub(super) fn report(top: &str, lines: &str) -> SystemReport {
        let last = lines.trim_end().lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n  {top}\n\nprogram\n{lines}\n  return {result}\n");
        System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap()
    }

    /// A sum over some digits of the chips, reduced in one stage.
    fn stage(split: &str, chips: usize, value: &str, sum: &str, sets: &str, out: &str) -> Vec<String> {
        let lines = format!(
            "  split chip = {split}\n  chip:ld1: load x ← ext → x : {value}\n  chip:e1: sumsq x[{}] over=t → s.p : {{}} f64 {sum}  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip[{sets}] op=sum order={} → s : {{}} f64 {out}  after(chip:e1)",
            value[1..value.find('}').unwrap()].replace(":12", "").replace(":18", ""),
            up(sets),
        );
        broken(&format!("level node = chip × {chips}  nvswitch"), &lines)
    }

    /// The part that a device holds is counted over two digits: 6 parts, and not 3 twice.
    #[test]
    fn a_stage_counts_parts_over_several_digits() {
        assert_eq!(stage("chip.a:2 × chip.b:3 × chip.c:1", 6, "{t:12/(chip.a·chip.b)} f64 ^chip.c", "+chip.a +chip.b ^chip.c", "{0 1 2 3 4 5}", "^"), [""; 0]);
    }

    /// Both digits have two values, so nothing but the letter says which chips add.
    #[test_case("chip.a", "chip.b", "{0 2}{1 3}" => ""; "the outer digit")]
    #[test_case("chip.b", "chip.a", "{0 1}{2 3}" => ""; "the inner digit")]
    #[test_case("chip.a", "chip.b", "{0 1}{2 3}" => "L9"; "the groups of the inner digit for the outer one")]
    #[test_case("chip.b", "chip.a", "{0 2}{1 3}" => "L9"; "the groups of the outer digit for the inner one")]
    fn two_digits_of_the_same_count(over: &str, other: &str, sets: &str) -> String {
        let found = stage("chip.a:2 × chip.b:2", 4, &format!("{{t:12/{over}}} f64 ^{other}"), &format!("+{over} ^{other}"), sets, "^");
        found.iter().map(|f| f.split(' ').next().unwrap()).collect::<Vec<_>>().join(" ")
    }

    #[test_case("(chip.a·chip.b)", "[0 1 2 3]" => ""; "as in the split line")]
    #[test_case("(chip.b·chip.a)", "[0 2 1 3]" => ""; "the other way round")]
    #[test_case("(chip.b·chip.a)", "[0 1 2 3]" => "AG5"; "the letters exchanged")]
    fn gathering_two_digits_of_the_same_count(split: &str, order: &str) -> String {
        let lines = format!("  split chip = chip.a:2 × chip.b:2\n  chip:ld1: load x ← ext → x : {{t:12/{split}}} f64\n  nvswitch:ag1: all_gather x group=chip axis=t order={order} → y : {{t:12}} f64 ^  after(chip:ld1)");
        broken("level node = chip × 4  nvswitch", &lines).iter().map(|f| f.split(' ').next().unwrap()).collect::<Vec<_>>().join(" ")
    }

    /// Only the even chips hold the value.
    #[test_case("{0 2 4 6}{1}{3}{5}{7}" => Vec::<String>::new(); "those that hold it, among themselves")]
    #[test_case("{0 1 2 4}{3}{5}{6}{7}" => vec!["L9 `chip` is partial only over `chip.a`, so devices that differ in `chip.b` hold the same one of its 4 parts. After all stages every device must have each part exactly once, but device 0 has part 0 × 1 · part 1 × 1 · part 2 × 1 · 1 × nothing, from devices without the value".to_string()]; "one that does not hold it in the place of one that does")]
    fn a_stage_of_a_value_with_an_owner(sets: &str) -> Vec<String> {
        stage("chip.a:4 × chip.b:2", 8, "{t:12/chip.a} f64 @chip.b:0", "+chip.a @chip.b:0", sets, "^chip.a @chip.b:0")
    }

    /// 6 chips, of which 0 and 5, 1 and 2, and 3 and 4 add first. Then two groups add the three sums.
    #[test_case("f64", "{0 5}{1 2}{3 4}", "{0 1 3}{5 2 4}" => Vec::<String>::new(); "the same order")]
    #[test_case("f64", "{0 5}{2 1}{3 4}", "{0 1 3}{5 2 4}" => Vec::<String>::new(); "a first pair turned around")]
    #[test_case("f64", "{0 5}{1 2}{3 4}", "{0 1 3}{2 5 4}" => Vec::<String>::new(); "the first two of a group turned around")]
    #[test_case("i32", "{0 5}{1 2}{3 4}", "{0 1 3}{2 4 5}" => Vec::<String>::new(); "whole numbers, in another order")]
    #[test_case("f32", "{0 5}{1 2}{3 4}", "{0 1 3}{2 4 5}" => vec!["AR5 all devices must add in the same order, or their copies differ in the last digits, but device 2 adds in another order than device 0: `((1 + 2) + (3 + 4)) + (0 + 5)` on device 2, and `((0 + 5) + (1 + 2)) + (3 + 4)` on device 0 (the numbers are devices); write `{5 2 4}` instead of `{2 4 5}`".to_string()]; "another order")]
    fn all_devices_add_in_the_same_order(ty: &str, one: &str, two: &str) -> Vec<String> {
        broken("level node = chip × 6  nvswitch", &format!(
            "  chip:ld1: load x ← ext → x : {{t:12/chip}} {ty}\n  chip:ld2: load w ← ext → w : {{t:12/chip}} {ty}\n  chip:m1: matmul x[t/chip], w[t/chip] contract=t → s.p : {{}} {ty} +chip  after(chip:ld1, chip:ld2)\n  \
             nvswitch:ar1: all_reduce s.p group=chip[{one}] op=sum order=[0 1] → s.p1 : {{}} {ty} +chip  after(chip:m1)\n  nvswitch:ar2: all_reduce s.p1 group=chip[{two}] op=sum order=[0 1 2] → s : {{}} {ty} ^  after(nvswitch:ar1)"
        ))
    }

    /// The even and the odd chips hold the same 3 parts.
    #[test_case("{0 2 4}{1 3 5}" => Vec::<String>::new(); "the same order")]
    #[test_case("{0 2 4}{3 1 5}" => Vec::<String>::new(); "the first two turned around")]
    #[test_case("{0 2 4}{1 5 3}" => vec!["L9 all devices must add in the same order, or their copies differ in the last digits, but device 1 adds in another order than device 0: `(0 + 2) + 1` on device 1, and `(0 + 1) + 2` on device 0 (the numbers are parts); write `{1 3 5}` instead of `{1 5 3}`".to_string()]; "another order")]
    fn copies_of_the_parts_are_added_in_the_same_order(sets: &str) -> Vec<String> {
        stage("chip.a:3 × chip.b:2", 6, "{t:12/chip.a} f64 ^chip.b", "+chip.a ^chip.b", sets, "^")
    }

    /// The even chips add in the first stage and the odd ones in the second. A device that is alone in a stage rounds nothing.
    #[test]
    fn a_device_that_is_alone_keeps_its_value() {
        let lines = "  split chip = chip.a:3 × chip.b:2\n  chip:ld1: load x ← ext → x : {t:12/chip.a} f64 ^chip.b\n  chip:e1: sumsq x[t/chip.a] over=t → s.p : {} f64 +chip.a ^chip.b  after(chip:ld1)\n  \
                     nvswitch:ar1: all_reduce s.p group=chip[{0 2 4}{1}{3}{5}] op=sum order=[0 1 2] → s.p1 : {} f64 +chip.a ^chip.b  after(chip:e1)\n  nvswitch:ar2: all_reduce s.p1 group=chip[{0}{2}{4}{1 3 5}] op=sum order=[0 1 2] → s : {} f64 ^  after(nvswitch:ar1)";
        assert_eq!(broken("level node = chip × 6  nvswitch", lines), [""; 0]);
    }

    /// A device that does not hold the value has no copy of the sum.
    #[test]
    fn only_devices_that_hold_the_value_are_compared() {
        let sets = |odd: &str| stage("chip.a:3 × chip.b:2", 6, "{t:12/chip.a} f64 @chip.b:0", "+chip.a @chip.b:0", &format!("{{0 2 4}}{odd}"), "^chip.a @chip.b:0");
        assert_eq!((sets("{1 3 5}"), sets("{1}{3}{5}")), (vec![], vec![]));
    }

    /// 6 chips add in one line, or in two stages.
    #[test_case("", "[0 1 2 3 4 5]" => ""; "from left to right")]
    #[test_case("", "[[0 1 2] [3 4 5]]" => ""; "in two halves")]
    #[test_case("", "any" => ""; "not promised, but there is one group")]
    #[test_case("", "[0 1 2 3 4]" => "AR6 `order` must have each of the 6 devices of a group once, 0 … 5, found `[0 1 2 3 4]`"; "a device too few")]
    #[test_case("", "[0 1 2 3 4 6]" => "AR6 `order` must have each of the 6 devices of a group once, 0 … 5, found `[0 1 2 3 4 6]`"; "a device that is not there")]
    #[test_case("", "[0 1 2 3 [4 4]]" => "AR6 `order` must have each of the 6 devices of a group once, 0 … 5, found `[[0 1 2 3] [4 4]]`"; "a device twice")]
    #[test_case("[{0 1 2 3 4 5}]", "[5 4 3 2 1 0]" => ""; "one stage")]
    #[test_case("[{0 2 1 3 4 5}]", "[0 1 2 3 4 5]" => "AR6 the first group of a stage must have its devices in number order, `{0 1 2 3 4 5}` and not `{0 2 1 3 4 5}`; `order=` says in which order they are added"; "the order in the group and not in the list")]
    fn an_order_has_every_device_once(sets: &str, order: &str) -> String {
        let lines = format!("  chip:ld1: load x ← ext → x : {{t:12/chip}} f64\n  chip:e1: sumsq x[t/chip] over=t → s.p : {{}} f64 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip{sets} op=sum order={order} → s : {{}} f64 ^  after(chip:e1)");
        broken("level node = chip × 6  nvswitch", &lines).join(", ")
    }

    /// Two groups of a stage make copies of one sum of three.
    #[test_case("[{0 5}{1 2}{3 4}]", "[{0 1 3}{5 2 4}]", "[0 1 2]", "f64" => " / "; "the same order")]
    #[test_case("[{0 5}{1 2}{3 4}]", "[{0 1 3}{5 2 4}]", "[1 2 0]", "f64" => " / "; "the same other order")]
    #[test_case("[{0 5}{1 2}{3 4}]", "[{0 1 3}{2 4 5}]", "[1 2 0]", "f64" => "AR5 / "; "groups that are listed differently")]
    #[test_case("[{0 5}{1 2}{3 4}]", "[{0 1 3}{5 2 4}]", "any", "f64" => " / AR6"; "it cannot be known")]
    #[test_case("[{0 5}{1 2}{3 4}]", "[{0 1 3}{5 2 4}]", "any", "i32" => " / "; "whole numbers")]
    #[test_case("[{0 1 2}{3 4 5}]", "[{0 3}{1 4}{2 5}]", "any", "f64" => " / "; "pairs add in only one way")]
    fn stages_with_an_order(one: &str, two: &str, order: &str, ty: &str) -> String {
        rules("level node = chip × 6  nvswitch", &format!(
            "  chip:ld1: load x ← ext → x : {{t:12/chip}} {ty}\n  chip:ld2: load w ← ext → w : {{t:12/chip}} {ty}\n  chip:m1: matmul x[t/chip], w[t/chip] contract=t → s.p : {{}} {ty} +chip  after(chip:ld1, chip:ld2)\n  \
             nvswitch:ar1: all_reduce s.p group=chip{one} op=sum order={} → s.p1 : {{}} {ty} +chip  after(chip:m1)\n  nvswitch:ar2: all_reduce s.p1 group=chip{two} op=sum order={order} → s : {{}} {ty} ^  after(nvswitch:ar1)", up(one)
        ))
    }

    /// The even and the odd chips make copies of one sum. That is said once.
    #[test]
    fn copies_in_one_level_are_noted_once() {
        let lines = "  split chip = chip.a:3 × chip.b:2\n  chip:ld1: load x ← ext → x : {t:12/chip.a} f64 ^chip.b\n  chip:e1: sumsq x[t/chip.a] over=t → s.p : {} f64 +chip.a ^chip.b  after(chip:ld1)\n  \
                     nvswitch:ar1: all_reduce s.p group=chip[{0 2 4}{1 3 5}] op=sum order=any → s : {} f64 ^  after(chip:e1)";
        assert_eq!(rules("level node = chip × 6  nvswitch", lines), " / AR6");
    }

    /// The three nodes add for every chip by itself. The chips of a node have the same part.
    #[test_case("all_reduce", 3, "[0 1 2]" => " / "; "one order for all")]
    #[test_case("all_reduce", 3, "any" => " / AR6"; "every chip may have its own order")]
    #[test_case("switch_reduce", 3, "any" => " / AR6"; "in a switch")]
    #[test_case("switch_reduce", 3, "[0 1]" => "AR6 / "; "a node too few, in a switch")]
    #[test_case("all_reduce", 2, "any" => " / "; "two nodes add in only one way")]
    fn copies_that_add_by_themselves(op: &str, nodes: usize, order: &str) -> String {
        let binary = if op == "all_reduce" { "ib" } else { "sw.pod" };
        rules(&format!("level node = chip × 2  nvswitch\n  level pod = node × {nodes}  ib"), &format!(
            "  chip:ld1: load x ← ext → x : {{t:12/node}} f64 ^chip\n  chip:e1: sumsq x[t/node] over=t → s.p : {{}} f64 +node ^chip  after(chip:ld1)\n  {binary}:ar1: {op} s.p group=node op=sum order={order} → s : {{}} f64 ^  after(chip:e1)"
        ))
    }

    /// AR1 says it, and nobody knows how many devices would add.
    #[test]
    fn the_order_of_what_is_no_sum() {
        let lines = "  chip:ld1: load x ← ext → x : {t:12} f64 ^\n  nvswitch:ar1: all_reduce x group=chip op=sum order=[0 1] → y : {t:12} f64 ^  after(chip:ld1)";
        assert_eq!(rules("level node = chip × 2  nvswitch", lines), "AR1 / ");
    }

    #[test]
    fn groups_of_different_sizes_have_no_common_order() {
        let found = stage("chip.a:6 × chip.b:1", 6, "{t:12/chip.a} f64 ^chip.b", "+chip.a ^chip.b", "{0 1 2 3}{4 5}", "^");
        assert!(found.iter().any(|f| f == "AR6 `order` must have each of the 2 devices of a group once, 0 … 1, found `[0 1 2 3]`; groups of different sizes need lines of their own, or `order=any`"), "{found:?}");
    }

    /// The sum is not written out if it is long.
    #[test]
    fn a_long_sum_is_not_shown() {
        let sets = "{0 2 4 6 8 10 12 14 16}{1 5 3 7 9 11 13 15 17}";
        let found = stage("chip.a:9 × chip.b:2", 18, "{t:18/chip.a} f64 ^chip.b", "+chip.a ^chip.b", sets, "^");
        assert!(matches!(&found[..], [one] if one.ends_with("than device 0; write `{1 3 5 7 9 11 13 15 17}` instead of `{1 5 3 7 9 11 13 15 17}`")), "{found:?}");
    }

    #[test]
    fn parts_are_not_counted_with_digits_that_do_not_fit() {
        let found = stage("chip.a:3 × chip.b:2", 8, "{t:12/chip.a} f64 ^chip.b", "+chip.a ^chip.b", "{0 1 2 3 4 5 6 7}", "^");
        assert!(matches!(&found[..], [one] if one.starts_with("SP1 ")), "{found:?}");
    }

    #[test]
    fn a_switch_too_reduces_the_inner_level_first() {
        let lines = "  chip:ld1: load x ← ext → x : {t:12/(node·chip)} f64\n  chip:e1: sumsq x[t/(node·chip)] over=t → s.p : {} f64 +node +chip  after(chip:ld1)\n  sw.pod:nr1: switch_reduce s.p group=node op=sum order=[0 1] → s : {} f64 ^node +chip  after(chip:e1)";
        let found = broken("level node = chip × 2  nvswitch\n  level pod = node × 2  ib", lines);
        assert_eq!(found[0], "L8 `+chip` is an inner level and must be reduced before `node`");
        assert!(matches!(&found[1..], [one] if one.starts_with("RT4 ")), "{found:?}");
    }

    #[test_case("chip.b", "[1 0]" => "AG5"; "one digit")]
    #[test_case("chip.a·chip.b", "[0 0 1 2 3 4]" => "AG4"; "a device twice")]
    fn a_wrong_order_is_said_once(split: &str, order: &str) -> String {
        let (rest, out) = if split == "chip.b" { (" ^chip.a", "^") } else { ("", "^") };
        let lines = format!("  split chip = chip.a:3 × chip.b:2\n  chip:ld1: load x ← ext → x : {{t:12/{}}} f64{rest}\n  nvswitch:ag1: all_gather x group={} axis=t order={order} → y : {{t:12}} f64 {out}  after(chip:ld1)", if split.contains('·') { format!("({split})") } else { split.to_string() }, if split.contains('·') { "chip" } else { split });
        broken("level node = chip × 6  nvswitch", &lines).iter().map(|f| f.split_once(' ').unwrap().0).collect::<Vec<_>>().join(" ")
    }

    #[test_case("scatter x group=chip root=2 axis=t order=[0 1 2]" => Some(2); "scatter")]
    #[test_case("broadcast x group=chip root=2" => Some(2); "broadcast")]
    #[test_case("all_reduce x group=chip op=sum order=[0 1 2 3 4 5]" => None; "all have the value")]
    fn root(op: &str) -> Option<usize> {
        let op: Op = op.parse().unwrap();
        let Kind::Collective(c) = op.kind() else { panic!("{op:?}") };
        c.root(&op)
    }
}
