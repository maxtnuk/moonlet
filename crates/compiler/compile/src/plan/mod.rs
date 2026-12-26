mod bind;
pub(crate) mod blame;
mod groups;
pub(crate) mod links;
pub(crate) mod results;
pub(crate) mod shape;
pub(crate) mod table;

use crate::error::IrError;
use crate::placement::LevelRef;
use crate::plan::results::NEW;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, DigitId, FunctionId, LevelId, Table, ValueId};
use moonlet::{dtype::Elem, Axis, Digit, Name, Part, Placement as Tail, ReduceGroup, Size, Split, Type, ValueName};
use moonlet_logical::Pos;
use std::collections::BTreeMap;
use std::fmt::{self, Display, Formatter};

/// A placement that fits its program and its topology. Only [`crate::Placement::bind`] makes one, and nothing changes it afterwards.
///
/// The functions here give names and types of the IR. Inside, the parts are in tables and point to each other by number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Outermost first.
    pub(crate) levels: Table<LevelId, LevelInfo>,
    /// Outermost first: the parts of a device number.
    pub(crate) digits: Table<DigitId, DigitInfo>,
    pub(crate) axes: Table<AxisId, AxisInfo>,
    /// The function that is placed comes first, and then those that it repeats.
    pub(crate) functions: Table<FunctionId, FunctionInfo>,
    pub(crate) layers: Option<Layers>,
    /// See [`FunctionInfo::changes`].
    pub(crate) changes: Vec<Change>,
    /// Axes of results that stay divided, so they are not gathered at the end.
    pub(crate) kept: Vec<Kept>,
}

/// `chip: k.kv` for a value that is returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Kept {
    /// As the placement calls it.
    pub(crate) of: String,
    /// Its name in the flat program.
    pub(crate) value: String,
    pub(crate) axis: AxisId,
    /// Outermost first.
    pub(crate) levels: Vec<LevelId>,
    pub(crate) pos: Pos,
}

/// `k → whole`, `k → chip: whole` or `a → chip: h`, of one of the values that the line names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Change {
    /// As the placement calls it: `attention.k`.
    pub(crate) of: String,
    pub(crate) pos: Pos,
    /// Where the line begins.
    pub(crate) line: Pos,
    /// The names of the values in the IR: one for each call.
    pub(crate) names: Vec<String>,
    /// `None`: all levels.
    pub(crate) levels: Option<Vec<LevelId>>,
    /// The axis that is divided over them instead, and the digits that tell its pieces apart.
    pub(crate) to: Option<(AxisId, Vec<DigitId>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LevelInfo {
    pub(crate) name: Name,
    pub(crate) count: usize,
}

/// A level, or only a part of it if the placement divides the level among several axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DigitInfo {
    pub(crate) level: LevelId,
    pub(crate) part: Option<Part>,
    pub(crate) count: usize,
    /// How many devices of this level are from one value of the digit to the next.
    pub(crate) step: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AxisInfo {
    pub(crate) name: Name,
    pub(crate) size: Option<usize>,
    /// `size` is only the most that it can be. The size is known when the program starts.
    pub(crate) bounded: bool,
    /// How it is divided in all values that have no division of their own. Never for the axis of the layers.
    pub(crate) division: Option<Division>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Division {
    /// The one that counts most comes first.
    pub(crate) digits: Vec<DigitId>,
    pub(crate) pieces: usize,
    /// Where the placement names the axis.
    pub(crate) pos: Pos,
    /// Where the line begins.
    pub(crate) line: Pos,
    /// Only if the pieces would not be equal without it. If the axis is bounded: the number that the padded size is a multiple of.
    pub(crate) padded: Option<usize>,
}

/// How layers are divided. They are never padded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layers {
    pub(crate) axis: AxisId,
    /// The one that counts most comes first.
    pub(crate) digits: Vec<DigitId>,
    pub(crate) blocks: Vec<usize>,
    pub(crate) line: Pos,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FunctionInfo {
    pub(crate) name: String,
    /// The inputs, and after them the computed values.
    pub(crate) values: Table<ValueId, ValueInfo>,
    /// Value of the flat program → the number in [`Plan::changes`] of the line that changes it.
    pub(crate) changes: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ValueInfo {
    pub(crate) name: String,
    /// Its name in the logical file: `p.up`.
    pub(crate) path: String,
    /// (axis of the layers, number of the layer), only if layers were written out one by one.
    pub(crate) entries: Vec<(AxisId, usize)>,
    /// The function gets it directly, and not in a group of weights.
    pub(crate) direct: bool,
    /// `(p_w, 1)` for `p_w@1`: a weight in a group has a file for each layer. Not if a repeat reads this value too, along another axis: then these
    /// layers are the number, `p_w_l1@0`.
    pub(crate) own_file: Option<(String, usize)>,
    /// The other input that this is an entry of, with all axes of that.
    pub(crate) whole: Option<(String, Vec<AxisId>)>,
    pub(crate) axes: Vec<AxisId>,
    pub(crate) elem: Elem,
    /// The axes that are divided differently from those of other values.
    pub(crate) own: Vec<(AxisId, Division)>,
}

impl ValueInfo {
    /// Without the number of a layer.
    fn base(&self) -> &str {
        self.own_file.as_ref().map_or(&self.name, |(name, _)| name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blocks {
    pub axis: Name,
    /// The digit that counts most comes first.
    pub over: Vec<Digit>,
    /// The number of layers of every group, the first layers first.
    pub sizes: Vec<usize>,
    /// The line that divides them.
    pub line: Pos,
}

impl AxisInfo {
    /// `padded` is as in [`Division`].
    pub(crate) fn size_with(&self, padded: Option<usize>) -> Size {
        match (self.size, padded) {
            (None, _) => Size::Unknown,
            (Some(max), None) if self.bounded => Size::UpTo(max),
            (Some(max), Some(parts)) if self.bounded => Size::PaddedUpTo { max, parts },
            (Some(n), None) => Size::Exact(n),
            (Some(actual), Some(to)) => Size::Padded { actual, to },
        }
    }
}

impl Plan {
    pub(crate) fn pieces<'d>(&self, digits: impl IntoIterator<Item = &'d DigitId>) -> usize {
        digits.into_iter().map(|d| self.digits[*d].count).product()
    }

    /// With padding. An axis that has only an upper bound is counted with that.
    pub(crate) fn bytes(&self, s: &Shape) -> u64 {
        let cells = |x: &Extent| {
            let a = &self.axes[x.axis];
            // without a size nothing is compiled, and until then such an axis is the largest
            let Some(size) = a.size else { return u64::MAX };
            let padded = x.padded.map_or(size, |p| if a.bounded { size.next_multiple_of(p) } else { p });
            (padded / self.pieces(&x.digits)) as u64
        };
        s.elem.dtype.bytes(s.axes.iter().fold(1, |n, x| n.saturating_mul(cells(x))))
    }

    /// The one that is placed comes first.
    pub fn functions(&self) -> Vec<&str> {
        self.functions.iter().map(|f| f.name.as_str()).collect()
    }

    /// Outermost first, with their counts.
    pub fn levels(&self) -> Vec<(&Name, usize)> {
        self.levels.iter().map(|l| (&l.name, l.count)).collect()
    }

    /// Only the levels that are used in parts.
    pub fn splits(&self) -> Vec<Split> {
        let parts = |l: LevelId| -> Vec<usize> { self.digits.iter().filter(|d| d.level == l && d.part.is_some()).map(|d| d.count).collect() };
        self.levels.ids().map(|l| Split { level: self.levels[l].name.clone(), parts: parts(l) }).filter(|s| !s.parts.is_empty()).collect()
    }

    /// With their padding. Inputs can differ from it, see [`Plan::inputs`]; layers are in [`Plan::blocks`].
    pub fn axes(&self) -> Vec<Axis> {
        self.axes.iter().filter_map(|a| Some(self.axis(a, Some(a.division.as_ref()?)))).collect()
    }

    pub fn blocks(&self) -> Option<Blocks> {
        let l = self.layers.as_ref()?;
        Some(Blocks { axis: self.axes[l.axis].name.clone(), over: self.names(&l.digits), sizes: l.blocks.clone(), line: l.line })
    }

    /// One number for each digit of [`Blocks::over`]. `None` if layers are not divided or there is no such layer.
    pub fn group_of_layer(&self, layer: usize) -> Option<Vec<usize>> {
        Some(self.numbers(self.group(layer)?).into_iter().map(|(_, k)| k).collect())
    }

    /// What every device needs of the inputs. An input with an entry for each layer has that axis whole, and which devices need an input is not said. A
    /// weight in a group is there once for each layer that was written out, with the same name.
    pub fn inputs(&self, function: &str) -> Option<Vec<(&str, Type)>> {
        let f = self.functions.iter().find(|f| f.name == function)?;
        Some(f.values.iter().map(|v| (v.base(), self.type_of(v))).collect())
    }

    /// What a device has of each input, by the names that a placement has for them, such as `p.up`; [`Plan::inputs`] has those of the IR. If layers were
    /// written out one by one, or are divided, it is what a device has of one layer.
    ///
    /// ```text
    /// node: layer        p.up : {layer:4, hidden:6, ffn:16}  →  hidden:6, ffn:16/chip
    /// chip: ffn
    /// ```
    pub fn pieces_of_inputs(&self) -> Vec<(&str, Vec<Axis>)> {
        let mut all: Vec<(&str, Vec<Axis>)> = vec![];
        for v in self.functions[FunctionId::FIRST].values.iter() {
            if all.iter().any(|(path, _)| *path == v.path) {
                continue;
            }
            let own = v.axes.iter().filter(|a| self.layers.as_ref().is_none_or(|l| l.axis != **a));
            all.push((&v.path, own.map(|a| self.axis(&self.axes[*a], self.division(v, *a))).collect()));
        }
        all
    }

    pub(crate) fn division<'a>(&'a self, v: &'a ValueInfo, axis: AxisId) -> Option<&'a Division> {
        v.own.iter().find(|(a, _)| *a == axis).map(|(_, d)| d).or(self.axes[axis].division.as_ref())
    }

    /// The digits that divide an axis of an input, and where the line begins that says so. `None` if no line does. For a value that is no input it is
    /// what the axis has everywhere.
    ///
    /// ```text
    /// node: ffn        W.ffn, y.ffn: over node, by the first line
    /// chip: V.ffn      V.ffn: over chip, by the second one
    /// ```
    pub fn divided_by(&self, input: &str, axis: &Name) -> Option<(Vec<Digit>, Pos)> {
        let a = self.axes.ids().find(|a| self.axes[*a].name == *axis)?;
        let own = self.functions[FunctionId::FIRST].values.iter().find(|v| v.base() == input);
        let d = own.map_or(self.axes[a].division.as_ref(), |v| self.division(v, a)).filter(|d| !d.digits.is_empty())?;
        Some((self.names(&d.digits), d.line))
    }

    /// Without layer and suffix: `y` for `y.p@2`, but `kc.new` for `kc.new.p`, the result next to an input `kc`.
    pub fn base(name: &ValueName) -> String {
        match name.suffix.first() {
            Some(s) if s.as_str() == NEW => format!("{}.{NEW}", name.base),
            _ => name.base.to_string(),
        }
    }

    /// Where the line begins that changed the value, such as `a → chip: h`. `value` is named as by [`Plan::base`].
    pub fn changed_by(&self, value: &str, axis: &Name, over: &[Digit]) -> Option<Pos> {
        let by = |c: &&Change| c.names.iter().any(|n| n == value) && c.to.as_ref().is_some_and(|(a, d)| self.axes[*a].name == *axis && self.names(d).iter().all(|d| over.contains(d)));
        self.changes.iter().find(by).map(|c| c.line)
    }

    fn type_of(&self, v: &ValueInfo) -> Type {
        let of: Vec<_> = v.axes.iter().map(|a| (&self.axes[*a], self.division(v, *a))).collect();
        self.on(Type { axes: of.into_iter().map(|(a, d)| self.axis(a, d)).collect(), elem: v.elem.clone(), placement: Tail::Full(vec![]), owner: vec![], memory: None }, vec![])
    }

    fn axis(&self, a: &AxisInfo, d: Option<&Division>) -> Axis {
        Axis { name: a.name.clone(), size: a.size_with(d.and_then(|d| d.padded)), split: d.map_or(vec![], |d| self.names(&d.digits)) }
    }

    /// How many devices the digit tells apart.
    pub(crate) fn count(&self, d: &Digit) -> Option<usize> {
        self.digits.ids().find(|i| self.names(&[*i])[0] == *d).map(|i| self.digits[i].count)
    }

    pub(crate) fn names(&self, all: &[DigitId]) -> Vec<Digit> {
        let one = |d: &DigitInfo| Digit { level: self.levels[d.level].name.clone(), part: d.part };
        all.iter().map(|d| one(&self.digits[*d])).collect()
    }

    /// How a line names the devices of a level that differ in those of the `digits` that are of this level.
    pub(crate) fn reduce_group(&self, level: LevelId, digits: &[DigitId]) -> ReduceGroup {
        let here: Vec<DigitId> = digits.iter().copied().filter(|d| self.digits[*d].level == level).collect();
        let count = self.digits.iter().filter(|d| d.level == level && d.part.is_some()).count();
        ReduceGroup::over(&self.levels[level].name, &self.names(&here), count)
    }

    /// A mistake here is a mistake of this crate.
    pub(crate) fn check(&self) -> Result<(), IrError> {
        let good = |ok: bool, what: &str| if ok { Ok(()) } else { Err(IrError::Unfit(what.to_string())) };
        for d in self.digits.iter() {
            good(self.levels.has(d.level), "the level of a digit")?;
        }
        let digits = |all: &[DigitId], pieces: usize| {
            good(all.iter().all(|d| self.digits.has(*d)), "a digit")?;
            good(self.pieces(all) == pieces, "the number of pieces")
        };
        let division = |a: AxisId, d: &Division| {
            good(self.axes.has(a), "the axis of a division")?;
            digits(&d.digits, d.pieces)?;
            if self.axes[a].bounded {
                return good(d.padded == Some(d.pieces).filter(|p| *p > 1), "the padding of an axis with an upper bound");
            }
            let Some(n) = self.axes[a].size else { return Err(IrError::Unfit("an axis of unknown size is divided".to_string())) };
            good(d.padded.is_none_or(|to| to > n) && d.padded.unwrap_or(n).is_multiple_of(d.pieces), "the size of the pieces")
        };
        for a in self.axes.ids() {
            self.axes[a].division.iter().try_for_each(|d| division(a, d))?;
        }
        for v in self.functions.iter().flat_map(|f| f.values.iter()) {
            good(v.axes.iter().chain(v.entries.iter().map(|(a, _)| a)).all(|a| self.axes.has(*a)), "the axis of a value")?;
            v.own.iter().try_for_each(|(a, d)| division(*a, d))?;
            good(v.own.iter().all(|(a, _)| v.axes.contains(a)), "a division of an axis that the value does not have")?;
        }
        for c in &self.changes {
            good(c.levels.iter().flatten().all(|l| self.levels.has(*l)), "the level of a change")?;
            good(c.to.iter().all(|(a, d)| self.axes.has(*a) && d.iter().all(|d| self.digits.has(*d))), "the axis of a change")?;
        }
        good(self.kept.iter().all(|k| self.axes.has(k.axis) && k.levels.iter().all(|l| self.levels.has(*l))), "what stays divided")?;
        good(self.functions.iter().flat_map(|f| f.changes.values()).all(|k| *k < self.changes.len()), "the change of a value")?;
        for l in self.layers.iter() {
            good(self.axes.has(l.axis), "the axis of the layers")?;
            digits(&l.digits, l.blocks.len())?;
            good(self.axes[l.axis].size == Some(l.blocks.iter().sum()), "the number of layers")?;
        }
        Ok(())
    }
}

impl Plan {
    /// `a → chip: h`
    pub(crate) fn change(&self, c: &Change) -> String {
        let to = c.to.as_ref().map_or("whole", |(a, _)| self.axes[*a].name.as_str());
        self.over(&c.of, c.levels.as_deref(), to)
    }

    pub(crate) fn level_refs(&self, all: &[LevelId]) -> Vec<LevelRef> {
        all.iter().map(|l| LevelRef { name: self.levels[*l].name.clone(), pos: Pos::NONE }).collect()
    }

    /// `k → chip: whole`, or `k → whole` without levels.
    pub(crate) fn over(&self, value: &str, levels: Option<&[LevelId]>, to: &str) -> String {
        let levels = levels.map(|all| all.iter().map(|l| self.levels[*l].name.as_str()).collect::<Vec<_>>().join(",") + ": ");
        format!("{value} → {}{to}", levels.unwrap_or_default())
    }

    pub(crate) fn head(&self, f: &mut Formatter) -> fmt::Result {
        let levels: Vec<_> = self.levels.iter().map(|l| format!("{} {}", l.name, l.count)).collect();
        writeln!(f, "levels: {}", levels.join(", "))?;
        self.splits().iter().try_for_each(|s| writeln!(f, "{s}"))?;
        self.axes().iter().try_for_each(|a| writeln!(f, "divided: {a}"))?;
        if let Some(b) = self.blocks() {
            let (over, sizes): (Vec<_>, Vec<_>) = (b.over.iter().map(|d| d.to_string()).collect(), b.sizes.iter().map(|n| n.to_string()).collect());
            writeln!(f, "layers: {} over {}, {} each", b.axis, over.join("·"), sizes.join("·"))?;
        }
        self.changes.iter().try_for_each(|c| writeln!(f, "changed: {}", self.change(c)))?;
        Ok(())
    }
}

impl Display for Plan {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.head(f)?;
        for name in self.functions() {
            writeln!(f, "\n{name}")?;
            self.inputs(name).iter().flatten().try_for_each(|(n, ty)| writeln!(f, "  {n} : {ty}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::table::Id;
    use test_case::test_case;

    fn plan(place: &str) -> Plan {
        let model = "dim t:8, h:4, layer:4\ng(x, w):\n  return x * w\nf(x : {t, h}, w : {layer, h}):\n  return repeat g over layer (x, w)\n";
        let topology = moonlet::Topology::parse("t", "level chip device\nlevel node = chip × 8  sw bw=9\nlevel all = node × 2  ib bw=1\n").unwrap();
        crate::passes::testing::plan(&crate::Context::new(place.parse().unwrap(), topology), model)
    }

    #[test_case("w", "h" => "node by node: w.h"; "a line for this input")]
    #[test_case("x", "h" => "chip.b by chip: (t:4 · h:2)"; "an input without one has that of the axis")]
    #[test_case("computed", "h" => "chip.b by chip: (t:4 · h:2)"; "a value that is not an input too")]
    #[test_case("x", "t" => "chip.a by chip: (t:4 · h:2)"; "another axis of the line")]
    #[test_case("x", "layer" => ""; "the layers")]
    #[test_case("x", "q" => ""; "no such axis")]
    fn the_line_that_divides(input: &str, axis: &str) -> String {
        let text = "place f on G:\n  chip: (t:4 · h:2)\n  node: w.h\n";
        let found = plan(text).divided_by(input, &Name::new(axis).unwrap());
        found.map_or(String::new(), |(ds, at)| format!("{} by {}", ds.iter().map(Digit::to_string).collect::<Vec<_>>().join(" "), at.line(text).unwrap().1))
    }

    /// A weight of a group is called `p_w@1` also in layers that are written out, and what a placement says of it is found by that name.
    #[test]
    fn weights_of_layers_that_are_written_out() {
        let model = "dim h:8, layer:4\nparams P:\n  w : {h}\ng(x, w):\n  return x * w\nf(x : {h}, p : P over layer, v : {layer, h}):\n  y = repeat g over layer[1..2] (x ; p.w)\n  return repeat g over layer[1..2] (y ; v)\n";
        let topology = moonlet::Topology::parse("t", "level chip device\nlevel node = chip × 8  sw bw=9\n").unwrap();
        let text = "place f on G:\n  chip: p.w.h\n";
        let p = crate::passes::testing::plan(&crate::Context::new(text.parse().unwrap(), topology), model);
        let all: Vec<String> = p.inputs("f").unwrap().into_iter().map(|(n, ty)| format!("{n} {ty}")).collect();
        assert_eq!(all, ["x {h:8} f32 ^", "p_w {h:8/chip} f32", "p_w {h:8/chip} f32", "v_l1 {h:8} f32 ^", "v_l2 {h:8} f32 ^"]);
        let line = |input: &str| p.divided_by(input, &Name::new("h").unwrap()).map(|(_, at)| at.line(text).unwrap().1);
        assert_eq!((line("p_w"), line("v_l1")), (Some("chip: p.w.h".to_string()), None));
    }

    /// The layers of a group are one input, and blocks of layers are not an axis of what a device has.
    #[test_case("chip: h" => "x {t:8, h:8/chip}|p.w {h:8/chip}|v {layer:4, h:8/chip}"; "layers that are written out")]
    #[test_case("chip: p.w.h" => "x {t:8, h:8}|p.w {h:8/chip}|v {layer:4, h:8}"; "one input")]
    #[test_case("chip: layer" => "x {t:8, h:8}|p.w {h:8}|v {h:8}"; "the layers are divided")]
    fn what_a_device_has_of_the_inputs(line: &str) -> String {
        let model = "dim t:8, h:8, layer:4\nparams P:\n  w : {h}\ng(x, w):\n  return x * w\nf(x : {t, h}, p : P over layer, v : {layer, h}):\n  y = repeat g over layer[0..1] (x ; p.w)\n  return repeat g over layer (y ; v)\n";
        let topology = moonlet::Topology::parse("t", "level chip device\nlevel node = chip × 4  sw bw=9\n").unwrap();
        let p = crate::passes::testing::plan(&crate::Context::new(format!("place f on G:\n  {line}\n").parse().unwrap(), topology), model);
        let axes = |all: Vec<Axis>| all.iter().map(Axis::to_string).collect::<Vec<_>>().join(", ");
        p.pieces_of_inputs().into_iter().map(|(n, all)| format!("{n} {{{}}}", axes(all))).collect::<Vec<_>>().join("|")
    }

    #[test_case("kc.p" => "kc"; "a partial sum of the input")]
    #[test_case("kc@2.whole1" => "kc"; "of a layer")]
    #[test_case("kc.new" => "kc.new"; "the result next to it")]
    #[test_case("kc.new.p" => "kc.new"; "a form of the result")]
    #[test_case("kc.p.new" => "kc"; "only the first says that it is another value")]
    fn names_without_what_was_done(name: &str) -> String {
        Plan::base(&name.parse().unwrap())
    }

    /// Every kind of number that points nowhere is found.
    #[test]
    fn broken_plans() {
        let good = plan("place f on G:\n  chip: (h:2 · t:4)\n  node: layer\n");
        assert_eq!(good.check(), Ok(()));
        let far = AxisId::new(99);
        let breaks: [fn(&mut Plan, AxisId); 9] = [
            |p, _| p.digits[DigitId::new(0)].level = LevelId::new(99),
            |p, _| p.axes.ids().rev().for_each(|a| p.axes[a].division.iter_mut().for_each(|d| d.digits[0] = DigitId::new(99))),
            |p, _| p.axes.ids().rev().for_each(|a| p.axes[a].division.iter_mut().for_each(|d| d.pieces += 1)),
            |p, _| p.axes.ids().rev().for_each(|a| p.axes[a].division.iter_mut().for_each(|d| d.padded = Some(1))),
            |p, a| p.functions[FunctionId::new(1)].values[ValueId::new(0)].axes[0] = a,
            |p, a| p.functions[FunctionId::new(0)].values[ValueId::new(0)].entries = vec![(a, 0)],
            |p, a| p.functions[FunctionId::new(0)].values[ValueId::new(0)].own = vec![(a, Division { digits: vec![], pieces: 1, pos: Pos::NONE, line: Pos::NONE, padded: None })],
            |p, a| p.layers.as_mut().unwrap().axis = a,
            |p, _| p.layers.as_mut().unwrap().blocks[0] += 1,
        ];
        for (n, change) in breaks.iter().enumerate() {
            let mut p = good.clone();
            change(&mut p, far);
            assert!(p.check().is_err(), "change {n}");
        }
    }
}
