//! Which cells of an axis a value has, if a `cut` took them out of a longer one.
//!
//! ```text
//! chip:e4: cut x[tok, hidden] tok→tok_i:1024 from=2048 → x.i2     cells 2048 to 3071 of tok
//! chip:m1: matmul x.i2[tok_i, hidden], up[hidden, ffn] … → h.i2   the same: the axis tok_i is that of x.i2
//! chip:e9: join h.i0[tok_i, ffn], h.i1[tok_i, ffn], … tok_i,…→tok all of tok again, so nothing is said
//! ```

use moonlet::{Attr, Instr, Name, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Cells `from` to `from + size` of an axis that has `whole`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// The axis that was cut first.
    pub of: Name,
    pub from: usize,
    pub whole: usize,
}

/// The windows of all values, by the name of the axis that the value has.
pub struct Windows<'a> {
    values: HashMap<&'a ValueName, BTreeMap<Name, Window>>,
    /// The axis that most lines compute in pieces, and where its pieces begin.
    pub along: Option<(Name, Vec<usize>)>,
}

impl<'a> Windows<'a> {
    /// `lines` are in their order.
    pub fn new(lines: impl Iterator<Item = &'a Instr>) -> Windows<'a> {
        let mut all = Windows { values: HashMap::new(), along: None };
        let (mut begins, mut lines_of): (BTreeMap<Name, BTreeSet<usize>>, BTreeMap<Name, usize>) = Default::default();
        let mut types: HashMap<&ValueName, &Type> = HashMap::new();
        for i in lines {
            let mut had = all.read(i);
            for (_, a) in i.op.named_attrs() {
                match a {
                    Attr::Cut { from, to, .. } => {
                        let cut = i.op.operands().first().and_then(|o| types.get(&o.value)?.axes.iter().find(|a| a.name == *from));
                        let Some(whole) = cut.and_then(|a| a.size.most()) else { continue };
                        let before = had.remove(from).unwrap_or(Window { of: from.clone(), from: 0, whole });
                        let first = i.op.number("from").unwrap_or(0) as usize;
                        let window = Window { from: before.from + first, ..before };
                        begins.entry(window.of.clone()).or_default().insert(window.from);
                        had.insert(to.clone(), window);
                    }
                    Attr::Renaming { from, to, .. } => {
                        if let Some(w) = had.remove(from) {
                            had.insert(to.clone(), w);
                        }
                    }
                    Attr::Join { from, .. } => from.iter().for_each(|f| {
                        had.remove(f);
                    }),
                    _ => {}
                }
            }
            for w in had.values() {
                *lines_of.entry(w.of.clone()).or_default() += 1;
            }
            for o in i.outs() {
                let own = o.ty.axes.iter().filter_map(|a| Some((a.name.clone(), had.get(&a.name)?.clone()))).collect();
                all.values.insert(&o.name, own);
                types.insert(&o.name, &o.ty);
            }
        }
        // one cut takes out what is needed; several make pieces
        let several = begins.into_iter().filter(|(_, b)| b.len() > 1);
        all.along = several.max_by_key(|(name, _)| lines_of.get(name).copied()).map(|(name, b)| (name, b.into_iter().collect()));
        all
    }

    /// What is known of the axes that a line reads. Of one that two values have differently, nothing.
    fn read(&self, i: &Instr) -> BTreeMap<Name, Window> {
        let mut all: BTreeMap<Name, Option<Window>> = BTreeMap::new();
        for (axis, w) in i.reads().into_iter().filter_map(|v| self.values.get(v)).flatten() {
            all.entry(axis.clone()).and_modify(|x| *x = x.take().filter(|x| x == w)).or_insert_with(|| Some(w.clone()));
        }
        all.into_iter().filter_map(|(axis, w)| Some((axis, w?))).collect()
    }

    pub fn of(&self, v: &ValueName, axis: &Name) -> Option<&Window> {
        self.values.get(v)?.get(axis)
    }

    /// The number of the piece of [`Windows::along`] that a line is about: that of its result, or else of all that it reads.
    pub fn piece(&self, i: &Instr) -> Option<usize> {
        let (along, begins) = self.along.as_ref()?;
        let one = |all: BTreeSet<usize>| if all.len() == 1 { all.first().copied() } else { None };
        let from = |w: &Window| (w.of == *along).then_some(w.from);
        let made = i.outs().filter_map(|o| self.values.get(&o.name)).flat_map(|w| w.values()).filter_map(from).collect();
        let read = || i.reads().into_iter().filter_map(|v| self.values.get(v)).flat_map(|w| w.values()).filter_map(from).collect();
        begins.binary_search(&one(made).or_else(|| one(read()))?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    const PLAN: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=400

program
  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^
  chip:e1: cut x[tok, h] tok→tok_i:4 from=0 → a : {tok_i:4, h:4} f32 ^  after(chip:ld1)
  chip:e2: cut x[tok, h] tok→tok_i:4 from=4 → b : {tok_i:4, h:4} f32 ^  after(chip:ld1)
  chip:e3: silu b[tok_i, h] → c : {tok_i:4, h:4} f32 ^  after(chip:e2)
  chip:e4: cut c[tok_i, h] tok_i→t:2 from=2 → d : {t:2, h:4} f32 ^  after(chip:e3)
  chip:e5: join a[tok_i, h], c[tok_i, h] tok_i,tok_i→tok → y : {tok:8, h:4} f32 ^  after(chip:e1, chip:e3)
  return y
";

    #[test_case("x", "tok" => None; "nothing was cut")]
    #[test_case("a", "tok_i" => Some((0, 8)); "the first piece")]
    #[test_case("c", "tok_i" => Some((4, 8)); "a line passes it on")]
    #[test_case("d", "t" => Some((6, 8)); "a piece of a piece")]
    #[test_case("c", "h" => None; "another axis")]
    #[test_case("y", "tok" => None; "joined again")]
    fn window(value: &str, axis: &str) -> Option<(usize, usize)> {
        let system = System::parse("cut", PLAN).unwrap();
        let all = Windows::new(system.program.instrs.iter().map(|p| &p.instr));
        let v = system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name.to_string() == value).unwrap();
        let axis = v.ty.axes.iter().map(|a| &a.name).find(|n| n.as_str() == axis).unwrap();
        all.of(&v.name, axis).map(|w| (w.from, w.whole))
    }

    /// The numbers count the places where a piece begins: 0, 4 and 6.
    #[test]
    fn pieces() {
        let system = System::parse("cut", PLAN).unwrap();
        let all = Windows::new(system.program.instrs.iter().map(|p| &p.instr));
        let numbers: Vec<_> = system.program.instrs.iter().map(|p| all.piece(&p.instr)).collect();
        assert_eq!(numbers, [None, Some(0), Some(1), Some(1), Some(2), None]);
    }
}
