//! Whether a result is that of the system.

use moonlet::shapes::{Row, draw};
use moonlet::{counted, Type};
use moonlet_same::Id;
use crate::Error;
use crate::compute::at;
use crate::cells::number::Compared;
use crate::compute::{Proof, Shown};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::replay::Open;
use crate::run::{Rank, Run, State};
use crate::run::found::Kind;
use crate::system::chains::Reader;

impl Piece {
    /// Whether these are the same cells of two values with the same axes.
    fn same_cells(&self, want: &Piece) -> bool {
        Piece { of: want.of, ..self.clone() }.same_but_for_single_cells(want)
    }
}

impl Rank {
    /// The line that made the first tensor which still has the cells of this result.
    fn made(&self, id: Id, want: &Piece) -> Option<String> {
        let has = |t: &usize| matches!(self.states.get(t), Some(State::Is(all)) if all.iter().any(|p| p.of == id && p.same_cells(want)));
        let (_, place) = self.makers.iter().filter(|(t, place)| !place.is_empty() && has(t)).min_by_key(|(t, _)| **t)?;
        Some(place.clone())
    }
}

impl<'a> Run<'a> {
    pub(super) fn result(&mut self, r: usize, t: &Tensor, place: &str) -> Result<(), Error> {
        let (all, k) = (self.program.returned(r), self.ranks[r].results);
        self.ranks[r].results += 1;
        // a program can say its only result several times
        let Some((id, name, ty)) = all.get(if all.len() == 1 { 0 } else { k }) else {
            self.say(false, r, place, format!("this is result number {}, but the plan returns {}", k + 1, all.len()));
            return Ok(());
        };
        let known = self.ranks[r].read(t, place, self.program, Reader::Result(*id));
        self.ranks[r].uses_part(t, place);
        self.needs_an_order(r, t, "the result", place);
        let (want, kept) = (self.program.piece(*id, ty, r)?, self.program.kept(ty, r)?);
        let padded = ty.is_padded();
        // where the axis is not divided, the value can be there without the padding
        let bare = Piece { dims: ty.axes.iter().zip(&kept).map(|(a, n)| Digit::all(a.name.as_str(), *n)).collect(), ..want.clone() };
        let cells = |shape: &[usize]| shape.iter().product::<usize>();
        let node = self.node_of(r, t);
        let sizes = |ty: &Type| Ok([cells(&self.program.kept(ty, r)?), cells(&self.program.machine.local_shape(ty)?)]);
        let sizes = all.iter().map(|(_, _, ty)| sizes(ty)).collect::<Result<Vec<_>, Error>>()?;
        let open = |run: &mut Self| match node {
            Some(node) => run.open.push(Open { rank: r, place: place.into(), name: name.to_string(), node, want: want.clone(), kept: kept.clone() }),
            None => run.unclear = true,
        };
        if padded && self.has_rows(r, t, known.as_deref().unwrap_or_default(), &want, ty, &kept) {
            return Ok(());
        }
        match known {
            // the names of several results can be in another order
            Err(_) if !sizes.as_flattened().contains(&cells(&t.shape)) => {
                self.say(true, r, place, format!("the result has {}, and `{name}` has {} in the plan", counted(cells(&t.shape), "cell"), cells(&kept)));
            }
            Err(e) if e.told => open(self),
            Err(e) => {
                open(self);
                self.say_cause(e.proof, r, e.made_into(&name.to_string(), place), &e);
            }
            Ok(all) if all.iter().any(|p| p.same_but_for_single_cells(&bare)) => {}
            Ok(_) if padded => {
                open(self);
                self.say_of_value(false, r, place, format!("the result `{name}` is padded in the plan, `{ty}`, so only its cells are compared"));
            }
            Ok(all) if all.iter().any(|p| p.joins_axes_of(&want)) => {
                let shapes = draw(&[Row::array("run", &t.shape), Row::of_type("plan", ty)]);
                self.notes.insert(format!("the result has another shape than `{name}` in the plan, with its cells in the same order\n{}", shapes.trim_end()));
            }
            // `flatten` and `view` keep the order, and a system has names for axes and not a shape
            Ok(all) if all.iter().any(|p| p.same_in_a_row(&want)) => self.say(false, r, place, format!("the result is `{name}` in another shape")),
            Ok(all) => {
                let text = match all.iter().find(|p| p.of == *id) {
                    Some(p) if !p.sums.is_empty() => format!("the result is {}, before the ranks added up their parts", self.program.name(p)),
                    Some(p) if p.dims.iter().flatten().any(Digit::is_copy) => format!("the result is `{name}` with some of its cells repeated"),
                    Some(p) if p.fixed != want.fixed => format!("the result is another piece of `{name}` than in the plan"),
                    Some(_) => format!("the result is `{name}` with its cells in another order"),
                    None => format!("the result is {}, and `{name}` in the plan", self.program.name(&all[0])),
                };
                // the same numbers in a type that has all of them, which the system only makes larger at the end
                let e = &self.program.whole.all()[*id];
                let wide = |from: &str, to: &str| matches!((from, to), ("bf16" | "f16", "f32" | "f64") | ("f32", "f64"));
                if e.op == "convert" && all.iter().any(|p| p.of == e.reads[0] && p.sums.is_empty() && wide(&self.program.whole.all()[p.of].elem, &e.elem) && p.same_cells(&want)) {
                    self.say(false, r, place, format!("{text}, which has the same cells in `{}`", e.elem));
                    return Ok(());
                }
                // (x · 2) ⊙ w and (x ⊙ w) · 2 are two values of the system, and the same
                let chains = &self.program.chains;
                let same = all.iter().any(|p| p.of != *id && chains.alike(p.of, *id) && {
                    let (own, want) = (chains.from(p.of), chains.from(*id));
                    own.0 != want.0 || own.1.compared(&e.elem, &want.1) != Compared::Different
                });
                // the program can only have named its results in another order
                let returned = all.iter().any(|p| p.of != *id && self.program.returns.iter().any(|(other, ..)| p.of == *other));
                // two formulas can have the same cells, above all if one of them has an infinite number
                let equal = all.iter().any(|p| p.of != *id && self.program.look_equal(p.of, *id) != Some(false));
                let equal = equal || self.program.infinite && all.iter().all(|p| p.of != *id);
                // the program can have the number of a row in its text: `cache[3]` for `cache[slot]`, or what was just written there
                let row = all.iter().any(|p| self.program.is_row_of(*id, p.of));
                if returned {
                    self.unclear = true;
                } else if same || equal || row {
                    open(self);
                }
                // `new = old.index_copy(…); return old`
                let instead = if returned || same || equal { None } else { self.ranks[r].made(*id, &want) };
                let kind = match all.iter().find(|p| p.of == *id) {
                    Some(p) if !p.sums.is_empty() => Kind::Part,
                    _ if instead.is_some() => Kind::Cause { why: text.as_str().into(), early: false, shown: Shown::Here, turned: None, unknown: None },
                    _ => Kind::Other,
                };
                let sure = Proof::from(!same && !returned && !equal);
                let sure = if row { sure.min(Proof::Missing) } else { sure };
                // the line that says what the result is, such as that of a script that writes the log, is none that computes it
                let (line, text) = match self.ranks[r].makers.get(&t.id).cloned().filter(|made| !made.is_empty() && made != place) {
                    Some(made) => (made, text.replacen("the result is", &format!("the result{} is", at(place)), 1)),
                    None => (place.to_string(), text),
                };
                self.say_kind(kind, sure, r, &line, text.clone());
                if let Some(made) = instead {
                    self.repair(&text.into(), &format!("return the tensor that {made} makes, which is `{name}` of the plan"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use crate::{follow, Answer};
    use test_case::test_case;

    const CACHE: &str = "\
topology
  level chip device
  level node = chip × 2  link

program
  chip:ld1: load old ← ext → old : {ctx:4, h:2} f32 ^
  chip:ld2: load k ← ext → k : {tok:1, h:2} f32 ^
  chip:ld3: load slot ← ext → slot : {tok:1} i32 ^
  chip:e1: update old[ctx, h], slot[tok], k[tok, h] axis=ctx → new : {ctx:4, h:2} f32 ^  after(chip:ld1, chip:ld3, chip:ld2)
  chip:e2: silu new[ctx, h] → act : {ctx:4, h:2} f32 ^  after(chip:e1)
  return RETURNS
";
    const NEW: &str = "aten::index_copy(self=%0, dim=0, index=%2, source=%1) -> %3:float32[4,2]&3 @ f.py:1\n";
    const ZERO: &str = "aten::zero_(self=%3) -> %3:float32[4,2]&3 @ f.py:3\n";

    /// The tensor to return is only named if it still has the cells that the plan has.
    #[test_case("new", &[NEW], &[3] => ("matches".into(), None); "the new one")]
    #[test_case("new", &[NEW], &[0] => ("the result is `old`, and `new` in the plan".into(), Some("return the tensor that f.py:1 makes, which is `new` of the plan".into())); "the old one")]
    #[test_case("new", &[NEW, "aten::silu(self=%3) -> %4:float32[4,2]&4 @ f.py:2\n"], &[4] => ("the result at f.py:9 is `act`, and `new` in the plan".into(), Some("return the tensor that f.py:1 makes, which is `new` of the plan".into())); "a step more")]
    #[test_case("new", &[NEW, ZERO], &[0] => ("a cell".into(), None); "written over later")]
    #[test_case("new", &[NEW, "aten::clone(self=%3, memory_format=none) -> %4:float32[4,2]&4 @ f.py:2\n"], &[0] => ("the result is `old`, and `new` in the plan".into(), Some("return the tensor that f.py:1 makes, which is `new` of the plan".into())); "and a copy of the new one")]
    #[test_case("new", &[NEW, "aten::slice(self=%3, dim=0, start=0, end=2, step=1) -> %4:float32[2,2]&3 @ f.py:2\naten::clone(self=%4, memory_format=none) -> %5:float32[2,2]&5 @ f.py:2\n", ZERO], &[0] => ("a cell".into(), None); "only some rows are left")]
    #[test_case("new", &[NEW, "aten::silu(self=%3) -> %4:float32[4,2]&4 @ f.py:2\n", ZERO], &[0] => ("a cell".into(), None); "only another value is left")]
    #[test_case("new", &[], &[0] => ("a cell".into(), None); "never made")]
    #[test_case("new, act", &[NEW, "aten::silu(self=%3) -> %4:float32[4,2]&4 @ f.py:2\n"], &[4, 3] => ("the result at f.py:9 is `act`, and `new` in the plan".into(), None); "two results in another order")]
    fn the_tensor_to_return(returns: &str, lines: &[&str], results: &[usize]) -> (String, Option<String>) {
        let results: String = results.iter().map(|t| format!("result %{t} @ f.py:9\n")).collect();
        let log = |r: usize| (r.to_string(), format!(r#"moonlet recording 1
rank {r} of 2
input old %0:float32[4,2]&0 at [0,0]
input k %1:float32[1,2]&1 at [0,0]
input slot %2:int64[1]&2 at [0]
{}{results}finished
"#, lines.concat()));
        match follow(&moonlet::System::parse("f", &CACHE.replace("RETURNS", returns)).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) => ("matches".into(), None),
            Answer::Different(all) | Answer::Unclear(all) | Answer::LooksEqual(all) => (if all[0].text.starts_with("cell ") { "a cell".into() } else { all[0].text.clone() }, all[0].help.clone()),
            Answer::MatchesIf(..) => panic!("it depends on nothing"),
        }
    }

    /// Two ranks that have `x : {tok:N, h:2}` whole, and return it padded.
    fn padded(ty: &str, run: [&str; 2]) -> String {
        let n = if ty.contains("tok:3") { 3 } else { 1 };
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{tok:{n}, h:2}} f32 ^
  chip:pd1: pad x axis=tok {n}→{} → y : {ty}  after(chip:ld1)
  return y
"#, n + 1);
        let log = |(k, run): (usize, &str)| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[{n},2]&0 at [0,0]
{run}result %1 @ f.py:2
finished
"#));
        told(&system, &run.into_iter().enumerate().map(log).collect::<Vec<_>>()).split(" @").next().unwrap().to_string()
    }

    const SAME: &str = "aten::alias(self=%0) -> %1:float32[3,2]&0 @ f.py:1\n";
    const ZEROS: &str = "aten::constant_pad_nd(self=%0, pad=[0, 0, 0, 1], value=0.0) -> %1:float32[4,2]&1 @ f.py:1\n";

    #[test_case(SAME => "matches"; "without the padding")]
    #[test_case(ZEROS => "matches"; "with zeros")]
    #[test_case(&ZEROS.replace("value=0.0", "value=1.0") => "different: rank 0 1, f.py:1: some cells of `x`\n  note: the result `y` at f.py:2 comes from this"; "with something else")]
    #[test_case(&ZEROS.replace("0, 0, 0, 1", "0, 0, 1, 0") => "different: rank 0 1, f.py:2: the result is not `y`: `x` with `0.0` around it"; "in front")]
    #[test_case(&ZEROS.replace("0, 1]", "0, 2]").replace("[4,2]", "[5,2]") => "different: rank 0 1, f.py:2: the result has 10 cells, and `y` has 6 in the plan"; "too much")]
    #[test_case(&ZEROS.replace("0, 1]", "0, -1]").replace("[4,2]", "[2,2]") => "different: rank 0 1, f.py:2: the result has 4 cells, and `y` has 6 in the plan"; "too little")]
    fn a_result_that_is_padded(run: &str) -> String {
        let said = padded("{tok:3▹4, h:2} f32 ^", [run, run]);
        if said.contains("cell") { said.split("; ").next().unwrap().to_string() } else { said.split(':').next().unwrap().to_string() }
    }

    /// The second rank has nothing but padding.
    #[test_case("aten::slice(self=%0, dim=0, start=1, end=2, step=1) -> %1:float32[0,2]&0 @ f.py:1\n" => "looks equal"; "no cells")]
    #[test_case("aten::zeros(size=[1, 2], dtype=none) -> %1:float32[1,2]&1 @ f.py:1\n" => "looks equal"; "zeros")]
    #[test_case("aten::slice(self=%0, dim=0, start=0, end=1, step=1) -> %1:float32[1,2]&0 @ f.py:1\n" => "different"; "cells of the other one")]
    fn a_rank_without_cells(second: &str) -> String {
        padded("{tok:1▹2/chip, h:2} f32", [&SAME.replace("[3,2]", "[1,2]"), second]).split(':').next().unwrap().to_string()
    }

    /// The last lines of the system only put the axes of `y` in the order of the result: {h, tok} from {tok, h}, each of 2 cells for a device.
    #[test_case("aten::transpose(self=%1, dim0=0, dim1=1) -> %2:float32[2,2]&1 @ f.py:2\n", "2" => "matches"; "in the order of the system")]
    #[test_case("", "1" => "different: rank 0 1, f.py:1: the result at f.py:3 is `f` with its cells in another order"; "as they were computed")]
    #[test_case("aten::transpose(self=%0, dim0=0, dim1=1) -> %2:float32[2,2]&0 @ f.py:2\n", "2" => "different: rank 0 1, f.py:2: the result at f.py:3 is `x`, and `f` in the plan"; "another value")]
    fn a_result_in_another_order(turn: &str, last: &str) -> String {
        let lines = [
            "chip:ld1: load x ← ext → x : {tok:4/chip, h:2} f32",
            "chip:e1: silu x[tok/chip, h] → y : {tok:4/chip, h:2} f32  after(chip:ld1)",
            "chip:e2: position axis=n1 → p : {n1:1} i32 ^",
            "chip:e3: offset p[n1] by=1 → i : {n1:1} i32 ^  after(chip:e2)",
            "chip:e4: convert i[n1] → one : {n1:1} f32 ^  after(chip:e3)",
            "chip:e5: mul one[n1], y[tok/chip, h] → table : {n1:1, tok:4/chip, h:2} f32  after(chip:e4, chip:e1)",
            "chip:e6: position axis=h → q : {h:2} i32 ^",
            "chip:e7: scale q[h] by=0 → none : {h:2} i32 ^  after(chip:e6)",
            "chip:e8: lookup table[n1, tok/chip, h], none[h] axis=n1 → f : {h:2, tok:4/chip} f32  after(chip:e5, chip:e7)",
        ];
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  {}
  return f
"#, lines.join("\n  "));
        let log = |k: usize| (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[2,2]&0 at [{},0]
aten::silu(self=%0) -> %1:float32[2,2]&1 @ f.py:1
{turn}result %{last} @ f.py:3
finished
"#, 2 * k));
        told(&system, &[log(0), log(1)])
    }

    /// The system makes the result larger at the end, or smaller.
    #[test_case("bf16", "bfloat16", "f32" => "unclear"; "a type that has all numbers of the other one")]
    #[test_case("f32", "float32", "bf16" => "different"; "a type that rounds them")]
    fn a_result_of_another_type(from: &str, dtype: &str, to: &str) -> &'static str {
        let system = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{tok:4}} {from} ^
  chip:e1: convert x[tok] → y : {{tok:4}} {to} ^  after(chip:ld1)
  return y
"#);
        let log = format!(r#"moonlet recording 1
rank 0 of 1
input x %0:{dtype}[4]&0
result %0 @ f.py:1
finished
"#);
        match follow(&moonlet::System::parse("f", &system).unwrap(), &[("0".into(), log)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }
}
