//! Names that nothing in the program has yet.

use moonlet::ops::Kind;
use moonlet::{Attr, BinaryName, InstrId, Layer, Name, System, ValueName};
use std::collections::{HashMap, HashSet};

pub(super) struct Names {
    values: HashSet<ValueName>,
    /// Those with `None` in the place of the layer: of all values, and of those that every round of a loop over layers makes. A loop makes
    /// `x@0`, `x@1`, … when it is written out, so `x@l` is not free if there is any `x@…`.
    layers: HashSet<ValueName>,
    rounds: HashSet<ValueName>,
    ids: HashSet<(BinaryName, InstrId)>,
    /// Those names, without binary and layer.
    series: HashSet<Name>,
    /// Axes, levels, memories and loops: a new name of one of these is none of the others either, so that nobody confuses them.
    words: HashSet<Name>,
    /// Axes of pieces, by the axis that they are pieces of, what they are for, and their size.
    axes: HashMap<(Name, &'static str, usize), Name>,
    /// How many instructions of a series there are.
    counts: HashMap<&'static str, usize>,
}

/// The first of `base`, `base_2`, `base_3`, … that is free.
fn first_free(base: &str, taken: impl Fn(&Name) -> bool) -> Name {
    let name = |k: usize| Name::new(&if k == 1 { base.to_string() } else { format!("{base}_{k}") }).expect("letters, digits and _");
    (1..).map(name).find(|n| !taken(n)).expect("there are more numbers than names")
}

impl Names {
    pub(super) fn of(s: &System) -> Names {
        let mut all = Names { values: HashSet::new(), layers: HashSet::new(), rounds: HashSet::new(), ids: HashSet::new(), series: HashSet::new(), words: HashSet::new(), axes: HashMap::new(), counts: HashMap::new() };
        all.words.extend(s.topology.levels.iter().map(|l| l.name.clone()));
        all.words.insert(s.topology.device.clone());
        all.words.extend(s.topology.memories.iter().map(|m| m.name.clone()));
        for p in s.program.every() {
            all.ids.insert((p.binary.clone(), p.instr.id.clone()));
            all.series.insert(p.instr.id.name.clone());
            p.instr.outs().for_each(|o| all.add(&o.name));
            all.words.extend(p.instr.outs().flat_map(|o| &o.ty.axes).map(|a| a.name.clone()));
            if let Kind::Loop { rounds, carry } = p.instr.op.kind() {
                all.words.insert(rounds.name.clone());
                carry.iter().for_each(|c| all.add(&c.name));
            }
            if let Some(Attr::File(file)) = p.instr.op.attrs().first() {
                all.words.extend(file.iter().map(|a| match a {
                    moonlet::FileAxis::All(name) | moonlet::FileAxis::One { name, .. } => name.clone(),
                }));
            }
        }
        all
    }

    fn add(&mut self, v: &ValueName) {
        let any = ValueName { layer: None, ..v.clone() };
        if matches!(v.layer, Some(Layer::Loop(_))) {
            self.rounds.insert(any.clone());
        }
        self.layers.insert(any);
        self.values.insert(v.clone());
    }

    fn has(&self, v: &ValueName) -> bool {
        let any = ValueName { layer: None, ..v.clone() };
        let same = if matches!(v.layer, Some(Layer::Loop(_))) { &self.layers } else { &self.rounds };
        self.values.contains(v) || v.layer.is_some() && same.contains(&any)
    }

    /// The name of a loop. Loops that are not inside of one another can share it.
    pub(super) fn round(&self) -> Name {
        let all = ["i", "j", "k"].map(|n| Name::new(n).expect("a letter"));
        all.into_iter().find(|n| !self.words.contains(n)).unwrap_or_else(|| first_free("piece", |n| self.words.contains(n)))
    }

    /// `x.i0` for `x` and `i0`. In a loop over layers, whose `layer` it is, every round makes a value of its own, also of one from outside.
    pub(super) fn value(&mut self, of: &ValueName, suffix: &str, layer: Option<&Layer>) -> ValueName {
        let layer = layer.or(of.layer.as_ref()).cloned();
        let with = |s: &Name| ValueName { base: of.base.clone(), layer: layer.clone(), suffix: of.suffix.iter().chain([s]).cloned().collect() };
        let new = with(&first_free(suffix, |s| self.has(&with(s))));
        self.add(&new);
        new
    }

    /// `m1_i0`, for the piece `i0` of what `m1` does.
    pub(super) fn copy(&mut self, binary: &BinaryName, of: &InstrId, piece: &str) -> InstrId {
        let with = |n: &Name| (binary.clone(), InstrId { name: n.clone(), layer: of.layer.clone() });
        let id = with(&first_free(&format!("{}_{piece}", of.name), |n| self.ids.contains(&with(n))));
        self.ids.insert(id.clone());
        self.series.insert(id.1.name.clone());
        id.1
    }

    /// The next instruction of a series, such as `e5`, whatever layers have one of that name.
    pub(super) fn next(&mut self, binary: &BinaryName, series: &'static str, layer: Option<Layer>) -> InstrId {
        loop {
            let n = self.counts.entry(series).or_default();
            *n += 1;
            let name = Name::new(&format!("{series}{n}")).expect("letters and digits");
            if self.series.insert(name.clone()) {
                let id = InstrId { name, layer };
                self.ids.insert((binary.clone(), id.clone()));
                return id;
            }
        }
    }

    /// `tok_i`, an axis with the `size` cells of a piece of `tok`. An axis of another size gets another name (N2).
    pub(super) fn axis(&mut self, of: &Name, role: &'static str, size: usize) -> Name {
        if let Some(n) = self.axes.get(&(of.clone(), role, size)) {
            return n.clone();
        }
        let new = first_free(&format!("{of}_{role}"), |n| self.words.contains(n));
        self.words.insert(new.clone());
        self.axes.insert((of.clone(), role, size), new.clone());
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_names() {
        let text = "topology\n  level i device\n  level node = i × 2  nvswitch bw=900\n\nprogram\n  i:ld1: load x ← ext → x : {t:4, t_i:2} f32 ^\n  i:lp1: loop l:2 carry y@l=x → y@1 : {t:4, t_i:2} f32 ^  after(i:ld1)\n    i:e1@l: silu y@l[t, t_i] → z@l : {t:4, t_i:2} f32 ^\n    yield z@l\n  return y@1\n";
        let mut names = Names::of(&System::parse("x", text).unwrap());
        let (v, leaf, layer) = (|s: &str| s.parse::<ValueName>().unwrap(), BinaryName::new("i").unwrap(), Layer::Loop(Name::new("l").unwrap()));
        // the device has the name i
        assert_eq!(names.round().as_str(), "j");
        assert_eq!([1, 2].map(|_| names.value(&v("x"), "i0", None).to_string()), ["x.i0", "x.i0_2"]);
        // written out, the loop makes y@1.pad too
        assert_eq!(names.value(&v("y@l"), "pad", Some(&layer)).to_string(), "y@l.pad");
        assert_eq!(names.value(&v("y@1"), "pad", None).to_string(), "y@1.pad_2");
        // and a value from outside is cut in every round
        assert_eq!(names.value(&v("x"), "c", Some(&layer)).to_string(), "x@l.c");
        let t = Name::new("t").unwrap();
        assert_eq!([2, 1, 2].map(|n| names.axis(&t, "i", n).to_string()), ["t_i_2", "t_i_3", "t_i_2"]);
        assert_eq!([1, 2].map(|_| names.next(&leaf, "e", None).to_string()), ["e2", "e3"]);
    }
}
