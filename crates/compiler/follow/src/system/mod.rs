//! What the system says that every device does, in the form in which a run is compared with it.

pub(crate) mod chains;
pub(crate) mod filled;
pub(crate) mod lines;
pub(crate) mod points;
pub(crate) mod read;
pub(crate) mod tables;
pub(crate) mod views;
pub(crate) mod windows;

use moonlet::{InstrRef, Type, ValueName};
use moonlet_same::{Expr, Id, Whole};
use moonlet_split::Machine;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::Error;
use crate::cells::number::kinds;
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed, merged_fixed};
use crate::system::chains::Chains;
use crate::system::lines::Line;
use crate::system::points::Point;
use crate::system::tables::{Table, Tables};
use crate::system::views::View;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Moves {
    Reduce,
    Gather,
    /// `all_to_all`.
    Swap,
    /// From one device to another.
    Send,
}

impl Moves {
    /// Whether a run can do one of them for the other: after both, each device has cells of the others, and goes on with those of one piece.
    pub(crate) fn alike(self, other: Moves) -> bool {
        self == other || matches!((self, other), (Moves::Gather, Moves::Swap) | (Moves::Swap, Moves::Gather))
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Moves::Reduce => "all_reduce",
            Moves::Gather => "all_gather",
            Moves::Swap => "all_to_all",
            Moves::Send => "send",
        }
    }
}

pub(crate) struct Exchange {
    pub(crate) line: InstrRef,
    pub(crate) moves: Moves,
    pub(crate) of: Id,
    pub(crate) reads: ValueName,
    pub(crate) makes: ValueName,
    /// The only line that reads what this one makes, if that is an exchange too and the value is not returned: its number.
    pub(crate) next: Option<usize>,
    /// By device: who takes part, and the piece that it gives. Nobody, if the device has nothing to do with it; for a `send`, the sender and then
    /// the receiver.
    pub(crate) groups: Vec<Vec<usize>>,
    pub(crate) pieces: Vec<Fixed>,
    /// By device: the piece that it has afterwards.
    pub(crate) after: Vec<Fixed>,
    /// The line says in which order it adds, and another one could give other digits.
    pub(crate) ordered: bool,
    /// What each device gives.
    pub(crate) cells: usize,
    pub(crate) bytes: usize,
    /// The pieces have cells that a run can leave out.
    pub(crate) padded: bool,
}

/// The one entry of an input that a line loads.
pub(crate) struct EntryOf {
    pub(crate) source: String,
    /// The type of the whole input.
    pub(crate) ty: Type,
    /// The axes that the value does not have, by their numbers, and the entry.
    pub(crate) entry: Vec<(usize, usize)>,
}

impl EntryOf {
    /// The type of the whole input if the entry has this type, which is that of the `load` or of a `pad` after it.
    pub(crate) fn whole_of(&self, entry: &Type) -> Type {
        let mut own = entry.axes.iter();
        let axes = self.ty.axes.iter().enumerate();
        let axes = axes.map(|(k, a)| if self.entry.iter().any(|e| e.0 == k) { a } else { own.next().expect("the others are those of the value") });
        Type { axes: axes.cloned().collect(), ..entry.clone() }
    }
}

pub(crate) struct Program {
    pub(crate) whole: Whole,
    pub(crate) devices: usize,
    pub(crate) machine: Machine,
    /// What a run can name as an input: the whole input by the name that the line loads, and the entry that a line loads by the name of its value.
    pub(crate) loads: BTreeMap<String, Vec<(Id, Type)>>,
    /// The types that values have after a `pad`.
    pub(crate) padded: HashMap<Id, Vec<Type>>,
    /// The names in `loads` that are entries.
    pub(crate) entries: BTreeMap<String, EntryOf>,
    /// The inputs that a run has to name itself, because some line loads all of it, or an entry whose value has the name of another input.
    pub(crate) whole_inputs: BTreeSet<String>,
    /// In the order that all devices follow.
    pub(crate) exchanges: Vec<Exchange>,
    /// In the order of the text.
    pub(crate) returns: Vec<(Id, ValueName, Type)>,
    /// The lines that a function can stand for.
    pub(crate) lines: Vec<Line>,
    /// Where each of them is, by its results.
    line_of: HashMap<Vec<Id>, usize>,
    /// Whether everything that it computes is known by the name that PyTorch has for it, or by a function that stands for it, and no line has an
    /// infinite number.
    pub(crate) understood: bool,
    /// Whether a line has `by=inf` or `by=-inf`. Such a bound does nothing, and x − ∞ is the same for every x, so two values of the system can be
    /// equal, and a program can write them in ways that are not looked for.
    pub(crate) infinite: bool,
    /// The instructions for which functions of the run stand, every time that the system has them.
    pub(crate) functions: BTreeSet<String>,
    /// Whether it loads a value without axes, which can be a number that a program writes in its text.
    pub(crate) has_numbers: bool,
    /// The inputs that are `bool` in the run: only 0 and 1 are tried for them.
    pub(crate) truths: BTreeSet<Id>,
    /// The whole numbers that the run had, by the value that loads them, with the name of the input. Empty if nobody gave them.
    pub(crate) had: BTreeMap<Id, (String, Table)>,
    pub(crate) chains: Chains,
    pub(crate) tables: Tables,
    /// The values that are made of windows.
    pub(crate) windows: Vec<(Id, windows::Slid)>,
    pub(crate) points: Vec<Option<Point>>,
    /// For each value, whether it has no point because of a sum, a root or the like. Then a tensor can still be this value.
    pub(crate) blind: Vec<bool>,
    /// Which of them are made with a `cut` or a `join`. Such a value can be written in many ways: joined first and computed later, or the other way
    /// round. So that a tensor is another expression does not say that it has other cells.
    pub(crate) parted: Vec<bool>,
    /// The axes that have the two halves of a `rotate_half`, by the digit that says which half: `hd`, and `r` if `hd` is `j, r`.
    pub(crate) halves: BTreeMap<String, Digit>,
    /// For each device, which pieces of the axes it has.
    pub(crate) own: Vec<Fixed>,
    /// How it divides axes that are padded, with their number of cells without the padding.
    pub(crate) uneven: BTreeSet<(Digit, usize)>,
    pub(crate) names: HashMap<Id, Vec<(ValueName, Type)>>,
    /// The lines that each line waits for directly. With those before them too it would take the square of the number of lines.
    after: HashMap<InstrRef, Vec<InstrRef>>,
    /// What an expression is with its axes renamed, taken apart or joined, and back.
    views: HashMap<Id, Vec<View>>,
}

impl Program {
    pub(crate) fn holds(&self, ty: &Type, device: usize) -> bool {
        self.machine.holds(&ty.owner, device).expect("all owners were looked at")
    }

    pub(crate) fn loaded(&self, name: &str, device: usize) -> Vec<&(Id, Type)> {
        self.loads.get(name).into_iter().flatten().filter(|(_, ty)| self.holds(ty, device)).collect()
    }

    /// Of a loaded value: itself, or the whole input that it is an entry of.
    pub(crate) fn input_of(&self, mut loaded: Id) -> Id {
        while let [of] = self.whole.all()[loaded].reads[..] {
            loaded = of;
        }
        loaded
    }

    /// The values that the system computes in this way, if `e` has the type of a run: also those with integers of another length.
    pub(crate) fn lines(&self, e: Expr) -> Vec<Id> {
        kinds(&e.op, &e.elem).into_iter().filter_map(|elem| self.whole.find(Expr { elem: elem.into(), ..e.clone() })).collect()
    }

    pub(crate) fn named(&self, id: Id) -> &[(ValueName, Type)] {
        &self.names[&id]
    }

    /// The names of all inputs that a device loads. A run can name the whole input of an entry or the entry: this has the one that is `given`, and the
    /// entry if none is.
    pub(crate) fn names_of(&self, device: usize, given: impl Fn(&str) -> bool) -> impl Iterator<Item = &String> {
        let held = self.loads.iter().filter(move |(_, l)| l.iter().any(|(_, ty)| self.holds(ty, device))).map(|l| l.0);
        held.filter(move |n| given(n) || match self.entries.get(*n) {
            Some(e) => !given(&e.source),
            None => self.whole_inputs.contains(*n),
        })
    }

    /// Whether some line loads only an entry of this input.
    pub(crate) fn has_entries(&self, input: &str) -> bool {
        self.entries.values().any(|e| e.source == input)
    }

    /// The results that a device has, in the order of the text.
    pub(crate) fn returned(&self, device: usize) -> Vec<&(Id, ValueName, Type)> {
        self.returns.iter().filter(|(.., ty)| self.holds(ty, device)).collect()
    }

    /// The first cell that a device has along each axis.
    pub(crate) fn start(&self, ty: &Type, device: usize) -> Result<Vec<usize>, Error> {
        let sizes = self.machine.local_shape(ty)?;
        ty.axes.iter().zip(sizes).map(|(a, n)| Ok(self.machine.piece(&a.split, device)? * n)).collect()
    }

    /// Which piece of a value of this type a device has.
    pub(crate) fn fixed(&self, ty: &Type, device: usize) -> Result<Fixed, Error> {
        let sizes = self.machine.local_shape(ty)?;
        let each = ty.axes.iter().zip(sizes).map(|(a, n)| {
            Ok((Digit::new(a.name.as_str(), n, self.machine.pieces(&a.split)?), self.machine.piece(&a.split, device)?))
        });
        Ok(merged_fixed(each.collect::<Result<Vec<_>, Error>>()?))
    }

    /// The piece of a device, with the axes in the order of the type.
    pub(crate) fn piece(&self, id: Id, ty: &Type, device: usize) -> Result<Piece, Error> {
        let sizes = self.machine.local_shape(ty)?;
        let dims = ty.axes.iter().zip(sizes).map(|(a, n)| if n == 1 { vec![] } else { vec![Digit::new(a.name.as_str(), 1, n)] }).collect();
        Ok(Piece { of: id, dims, fixed: self.fixed(ty, device)?, sums: vec![] })
    }

    /// How many cells of its piece a device has along each axis without the padding, which is at the end.
    pub(crate) fn kept(&self, ty: &Type, device: usize) -> Result<Vec<usize>, Error> {
        let (starts, sizes) = (self.start(ty, device)?, self.machine.local_shape(ty)?);
        Ok(ty.axes.iter().zip(starts.iter().zip(&sizes)).map(|(a, (start, n))| a.size.actual().map_or(*n, |all| all.saturating_sub(*start).min(*n))).collect())
    }

    /// The axes of an expression with their sizes, without padding. Their order says nothing.
    pub(crate) fn axes(&self, id: Id) -> Vec<(&str, usize)> {
        let axes = self.names[&id][0].1.axes.iter();
        axes.map(|a| (a.name.as_str(), a.size.actual().expect("all sizes were looked at"))).collect()
    }

    /// For a sentence: `` `y` `` or `` a part of the sum `y` ``.
    pub(crate) fn name(&self, p: &Piece) -> String {
        let all = &self.names[&p.of];
        let (name, _) = all.iter().find(|(_, t)| t.is_partial() != p.sums.is_empty()).unwrap_or(&all[0]);
        if p.sums.is_empty() || all.iter().any(|(_, t)| t.is_partial()) { format!("`{name}`") } else { format!("a part of the sum `{name}`") }
    }

    /// The lines that this one waits for, also by way of others.
    pub(crate) fn before(&self, line: &InstrRef) -> HashSet<&InstrRef> {
        let (mut all, mut next) = (HashSet::new(), self.after.get(line).into_iter().flatten().collect::<Vec<_>>());
        while let Some(l) = next.pop() {
            if all.insert(l) {
                next.extend(self.after.get(l).into_iter().flatten());
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    fn program(lines: &str) -> Result<Program, Error> {
        let text = format!(r#"topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
{lines}"#);
        Program::of(&System::parse("f", &text).unwrap(), &moonlet::ops::known())
    }

    /// Four devices divide 5 cells, padded to 8.
    #[test]
    fn cells_without_the_padding() {
        let p = program("  chip:ld1: load x ← ext → x : {t:5, h:3} f32 ^\n  chip:pd1: pad x axis=t 5→8 → y : {t:5▹8/chip, h:3} f32  after(chip:ld1)\n  return y\n").unwrap();
        let of = |device| p.kept(&p.returns[0].2, device).unwrap();
        assert_eq!([0, 1, 2, 3].map(of), [[2, 3], [2, 3], [1, 3], [0, 3]]);
        assert_eq!(p.axes(p.returns[0].0), [("t", 5), ("h", 3)]);
    }

    #[test]
    fn values_that_only_some_devices_have() {
        let p = program(r#"  chip:ld1: load x ← ext → x : {t:4} f32 @chip:0
  nvswitch:sd1: send x group=chip from=0 to=2 → y : {t:4} f32 @chip:2  after(chip:ld1)
  chip:ld2: load w ← ext → w : {t:4} f32 @chip:2
  chip:e1: mul y[t], w[t] → z : {t:4} f32 @chip:2  after(nvswitch:sd1, chip:ld2)
  return x, z
"#).unwrap();
        assert_eq!([0, 1, 2].map(|d| p.names_of(d, |_| false).cloned().collect::<Vec<_>>()), [vec!["x".to_string()], vec![], vec!["w".into()]]);
        assert_eq!([0, 1, 2].map(|d| p.returned(d).iter().map(|r| r.1.to_string()).collect::<Vec<_>>()), [vec!["x".to_string()], vec![], vec!["z".into()]]);
        // the two others have nothing to do
        assert_eq!(p.exchanges[0].groups, [vec![0, 2], vec![], vec![0, 2], vec![]]);
    }

    /// The third line computes the value of the second one again.
    #[test]
    fn a_line_that_is_there_twice() {
        let p = program(r#"  chip:ld1: load x ← ext → x : {t:4} f32 ^
  chip:e1: scale x[t] by=2.0 → a : {t:4} f32 ^  after(chip:ld1)
  chip:e2: scale x[t] by=3.0 → b : {t:4} f32 ^  after(chip:ld1)
  chip:e3: scale x[t] by=3.0 → c : {t:4} f32 ^  after(chip:ld1)
  return a, b, c
"#).unwrap();
        assert_eq!(p.lines.iter().map(|l| l.on[0]).collect::<Vec<_>>(), [1, 2]);
    }

    /// Chip 0 has entry 0 of `w`, chip 1 has entry 1, and `v` is read whole too.
    #[test_case("" => ["v v@0 w@0", "v w@1"]; "nothing is given")]
    #[test_case("w v" => ["v w", "v w"]; "whole inputs")]
    #[test_case("w@0 w@1 v v@0" => ["v v@0 w@0", "v w@1"]; "entries")]
    #[test_case("w@0" => ["v v@0 w@0", "v w@1"]; "one entry")]
    fn what_a_run_has_to_name(given: &str) -> [String; 2] {
        let lines = r#"  chip:ld1: load w[layer:2=0, h] ← ext → w@0 : {h:4} f32 @chip:0
  chip:ld2: load w[layer:2=1, h] ← ext → w@1 : {h:4} f32 @chip:1
  chip:ld3: load v ← ext → v : {layer:2, h:4} f32 ^
  chip:ld4: load v[layer:2=0, h] ← ext → v@0 : {h:4} f32 @chip:0
  return w@0, w@1, v, v@0
"#;
        let p = program(lines).unwrap();
        [0, 1].map(|d| p.names_of(d, |n| given.split(' ').any(|g| g == n)).cloned().collect::<Vec<_>>().join(" "))
    }

    /// The value of the second line has the name of the input that the first one reads, so a run cannot name that entry.
    #[test]
    fn an_entry_with_the_name_of_an_input() {
        let p = program(r#"  chip:ld1: load v[layer:2=0, h] ← ext → a : {h:4} f32 ^
  chip:ld2: load w[layer:2=1, h] ← ext → v : {h:4} f32 ^
  chip:ld3: load w[layer:2=0, h] ← ext → b : {h:4} f32 ^
  return a, v, b
"#).unwrap();
        assert_eq!(p.names_of(0, |_| false).cloned().collect::<Vec<_>>(), ["a", "b", "w"]);
        assert_eq!(p.loaded("v", 0).iter().map(|l| l.1.to_string()).collect::<Vec<_>>(), ["{layer:2, h:4} f32 ^"]);
        assert_eq!(p.loads["w"].len(), 1, "two lines read the same input");
    }

    /// Lines `e1` to `e<n>`, each of which waits for the one before.
    fn chain(n: usize) -> Program {
        let line = |k: usize| format!("  chip:e{k}: scale x{}[t] by=2 → x{k} : {{t:4}} f32 ^  after(chip:{})\n", k - 1, if k == 1 { "ld".to_string() } else { format!("e{}", k - 1) });
        program(&format!("  chip:ld: load x0 ← ext → x0 : {{t:4}} f32 ^\n{}  return x{n}\n", (1..=n).map(line).collect::<String>())).unwrap()
    }

    #[test]
    fn lines_by_way_of_others() {
        let p = chain(3);
        let line = |id: &str| p.after.keys().find(|l| l.to_string() == id).unwrap();
        let before = |id: &str| p.before(line(id)).into_iter().map(|l| l.to_string()).collect::<BTreeSet<_>>();
        assert_eq!(before("chip:e3"), ["chip:e1", "chip:e2", "chip:ld"].map(String::from).into());
        assert_eq!((before("chip:e1"), before("chip:ld")), (["chip:ld".to_string()].into(), BTreeSet::new()));
    }

    /// Two devices have the line of `y` by itself, and one has that of `z`. The names do not count.
    #[test]
    fn one_value_on_several_lines() {
        let p = program(r#"  chip:ld: load x ← ext → x : {t:4} f32 ^
  chip:e1: silu x[t] → y : {t:4} f32 @chip:0  after(chip:ld)
  chip:e2: silu x[t] → w : {t:4} f32 @chip:1  after(chip:ld)
  chip:e3: silu y[t] → z : {t:4} f32 @chip:0  after(chip:e1)
  return z
"#).unwrap();
        assert_eq!(p.lines.iter().map(|l| l.on.clone()).collect::<Vec<_>>(), [[1, 1, 0, 0], [1, 0, 0, 0]]);
    }

    /// Twice as many lines take twice the memory. A loop of 3300 rounds once took more than 4 GB.
    #[test]
    fn what_is_kept_grows_with_the_lines() {
        let kept = |n| chain(n).after.values().map(Vec::len).sum::<usize>();
        assert_eq!([10, 20, 40].map(kept), [10, 20, 40]);
    }

    #[test]
    fn a_size_that_is_known_later() {
        let e = program("  chip:ld1: load x ← ext → x : {t:..8} f32 ^\n  return x\n").err().unwrap();
        assert_eq!(e.to_string(), "chip:ld1: {t:..8} f32 ^ has an axis whose size is not known, which is not supported here yet");
    }
}
