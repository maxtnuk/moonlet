//! Two results, cell by cell: what rounding explains, and what a comparison proves.

use crate::trial::Given;
use moonlet::Type;
use moonlet::dtype::Precision;
use moonlet::ops::Kind;
use moonlet_device::Tensor;
use moonlet_utils::json::{number, text};

/// How far a cell may be off, as a part of the largest absolute value of the reference, if nothing else is asked for and all
/// results are `f64`. For other element types see [`Rounding::of`].
///
/// Rounding in another order changes a sum of n products by about √n·ε of its size, at most n·ε, with ε = 1.1e-16. A mistake
/// changes random inputs' results by about their own size. This is far from both.
const TOLERANCE: f64 = 1e-10;

/// What rounding explains.
#[derive(Debug, Clone, Copy)]
pub struct Rounding {
    /// How far a cell may be off, as a part of the largest one.
    pub tolerance: f64,
    /// The rounding of one number, as a part of its size: 2⁻⁵³ for `f64`.
    unit: f64,
    /// Whether somebody asked for this tolerance.
    asked: bool,
}

/// The most that one cell is expected to be off, in roundings of a typical cell.
const ROUNDINGS: f64 = 8.0;

impl Rounding {
    /// The element type with the fewest digits decides, of all that is computed in the two systems. If nothing else is asked for,
    /// the tolerance leaves the same part of its digits as [`TOLERANCE`] does of the 53 of `f64`: 3e-5 for `f32`, 0.8 % for `f16`, 3 %
    /// for `bf16`. Whole numbers have to be equal. An instruction that rounds nothing ([`exact`](moonlet::ops::ForTools::exact))
    /// does not count, whatever type it moves.
    pub fn of(sides: [&Given; 2], asked: Option<f64>) -> Rounding {
        let lines = sides.iter().flat_map(|g| &g.parts.devices).flat_map(|d| d.program.instrs());
        let computed = lines.filter(|i| matches!(i.op.kind(), Kind::Compute) && !i.op.def().for_tools().exact);
        let digits = computed.flat_map(|i| i.outs()).filter_map(|o| match o.ty.elem.dtype.precision() {
            Precision::Digits(n) => Some(n.min(DOUBLE)),
            Precision::Integer => None,
        });
        let digits = digits.min().unwrap_or(DOUBLE);
        let whole = sides.iter().any(|g| g.parts.returns.iter().all(|v| v.ty.elem.dtype.precision() == Precision::Integer));
        let tolerance = if whole { 0.0 } else { TOLERANCE.powf(digits as f64 / DOUBLE as f64) };
        Rounding { tolerance: asked.unwrap_or(tolerance), unit: 0.5f64.powi(digits as i32), asked: asked.is_some() }
    }

    /// The same for one of several results: whole numbers have to be equal, whatever type the others have.
    pub fn within(self, ty: &Type) -> Rounding {
        let whole = !self.asked && ty.elem.dtype.precision() == Precision::Integer;
        Rounding { tolerance: if whole { 0.0 } else { self.tolerance }, ..self }
    }

    /// Compares two values of the same shape, cell by cell.
    pub fn compare(self, reference: &Tensor, changed: &Tensor) -> Comparison {
        let Rounding { tolerance, unit, .. } = self;
        let (a, b) = (reference.data(), changed.data());
        let largest = a.iter().filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
        let allowed = tolerance * largest;
        let cell = |k: usize| Cell { at: place(reference.shape(), k), reference: a[k], changed: b[k] };
        // no number, or the same infinity, on both sides: nobody can say whether they are equal
        let blind = |k: &usize| !a[*k].is_finite() && (a[*k] == b[*k] || a[*k].is_nan() && b[*k].is_nan());
        let mut worst: Option<(usize, f64)> = None;
        for k in (0..a.len()).filter(|k| !blind(k)) {
            let d = difference(a[k], b[k]);
            if worst.is_none_or(|w| d > w.1) {
                worst = Some((k, d));
            }
        }
        let off = |k: &usize| difference(a[*k], b[*k]);
        // a small cell can be the sum of large ones, and is then off by the rounding of those
        let noise = ROUNDINGS * unit * median(a);
        let hidden = (0..a.len()).filter(|k| !blind(k) && off(k) <= allowed && off(k) > (tolerance * a[*k].abs().max(b[*k].abs())).max(noise)).count();
        let first = (0..a.len()).find(blind);
        let why = if worst.is_some_and(|w| w.1 > allowed) {
            None
        } else if let Some(k) = first {
            Some(format!("both results have {} at the same place, {:?}, so what was computed there is lost", a[k], cell(k).at))
        } else if a.is_empty() {
            Some("the result has no cells".to_string())
        } else if largest == 0.0 {
            Some("every cell of the result is 0, which many wrong programs give too".to_string())
        } else if a.len() > 1 && a.iter().all(|x| *x == a[0]) {
            Some(format!("every cell of the result is {}, so cells in the wrong place would not show", a[0]))
        } else if hidden * HIDDEN > a.len() {
            Some(format!("{hidden} of {} cells are only within the tolerance because the largest cell is so much larger ({largest:?})", a.len()))
        } else {
            None
        };
        let verdict = match &why {
            Some(_) => Verdict::NothingProven,
            None if worst.is_some_and(|w| w.1 > allowed) => Verdict::Different,
            None => Verdict::LooksEqual,
        };
        Comparison { verdict, why, worst: worst.map(|w| cell(w.0)), allowed, same_bits: reference.same_bits(changed), hidden }
    }
}

/// The digits of `f64`.
const DOUBLE: u32 = 53;

/// If more than one cell in this many is only equal because others are much larger, the comparison proves nothing.
const HIDDEN: usize = 100;

/// The answer, from the weakest to the strongest: with several seeds or results, the largest counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    LooksEqual,
    NothingProven,
    Different,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::LooksEqual => "looks equal",
            Verdict::NothingProven => "nothing proven",
            Verdict::Different => "different",
        }
    }
}

/// One cell of both results.
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    at: Vec<usize>,
    pub reference: f64,
    pub changed: f64,
}

impl Cell {
    /// Infinite if only one of the two is a finite number.
    pub fn difference(&self) -> f64 {
        difference(self.reference, self.changed)
    }

    /// `y[tok 3, ffn 5]`.
    pub fn name(&self, value: impl std::fmt::Display, ty: &Type) -> String {
        let axes: Vec<_> = ty.axes.iter().zip(&self.at).map(|(a, k)| format!("{} {k}", a.name)).collect();
        format!("{value}[{}]", axes.join(", "))
    }

    pub fn json(&self, ty: &Type) -> String {
        let axes: Vec<_> = ty.axes.iter().zip(&self.at).map(|(a, k)| format!("{}: {k}", text(a.name.as_str()))).collect();
        format!("\"cell\": {{{}}}, \"reference\": {}, \"changed\": {}", axes.join(", "), number(self.reference), number(self.changed))
    }
}

fn difference(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d.is_nan() { f64::INFINITY } else { d }
}

/// Two results next to each other.
#[derive(Debug)]
pub struct Comparison {
    pub verdict: Verdict,
    /// Why the comparison proves nothing.
    pub why: Option<String>,
    /// The cell that is furthest off. `None` if there are no cells to compare.
    pub worst: Option<Cell>,
    pub allowed: f64,
    pub same_bits: bool,
    /// Cells that differ by more than the tolerance of their own size and than the rounding of a typical cell, but not by more
    /// than the tolerance of the largest one.
    pub hidden: usize,
}

/// The absolute value that half of the finite cells do not reach; the lower one of two.
fn median(cells: &[f64]) -> f64 {
    let mut sizes: Vec<f64> = cells.iter().filter(|x| x.is_finite()).map(|x| x.abs()).collect();
    if sizes.is_empty() {
        return 0.0;
    }
    let middle = (sizes.len() - 1) / 2;
    *sizes.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// The coordinates of cell number `k`.
fn place(shape: &[usize], mut k: usize) -> Vec<usize> {
    let mut at: Vec<_> = shape.iter().rev().map(|n| (k % n, k /= n).0).collect();
    at.reverse();
    at
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::Work;
    use test_case::test_case;

    const F64: Rounding = Rounding { tolerance: TOLERANCE, unit: f64::EPSILON / 2.0, asked: false };

    fn verdict(a: &[f64], b: &[f64]) -> (Verdict, Option<String>) {
        let c = F64.compare(&Tensor::new(vec![a.len()], a.to_vec()), &Tensor::new(vec![b.len()], b.to_vec()));
        (c.verdict, c.why)
    }

    /// `x` has the type `bf16` here. The rest is computed in `f64`.
    #[test_case("copy x[t, h] → y : {t:4, h:4} bf16 ^ in scratch" => TOLERANCE; "copy")]
    #[test_case("select x[t, h] axis=t index=1 → y : {h:4} bf16 ^" => TOLERANCE; "select")]
    #[test_case("cut x[t, h] t→a:2 from=1 → y : {a:2, h:4} bf16 ^" => TOLERANCE; "cut")]
    #[test_case("unflatten x[t, h] t→a:2,b:2 → y : {a:2, b:2, h:4} bf16 ^" => TOLERANCE; "unflatten")]
    #[test_case("lookup x[t, h], i[q] axis=t → y : {q:3, h:4} bf16 ^" => TOLERANCE; "lookup")]
    #[test_case("silu x[t, h] → y : {t:4, h:4} bf16 ^" => TOLERANCE.powf(8.0 / 53.0); "a function is computed")]
    #[test_case("convert w[t] → y : {t:4} bf16 ^" => TOLERANCE.powf(8.0 / 53.0); "a conversion rounds")]
    fn only_what_is_computed_needs_room(line: &str) -> f64 {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory dram of chip  dram size=1GiB
  memory scratch of chip  scratchpad size=1MiB  from dram

program
  chip:ld1: load x ← ext → x : {{t:4, h:4}} bf16 ^
  chip:ld2: load i ← ext → i : {{q:3}} i32 ^
  chip:ld3: load w ← ext → w : {{t:4}} f64 ^
  chip:e1: {line}  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e2: add w[t], w[t] → z : {{t:4}} f64 ^  after(chip:ld3)
  return z
");
        let name = std::thread::current().name().unwrap().replace("::", "-");
        let work = Work::new(&name).unwrap();
        let g = Given::split(&name, &text, &work.path("parts")).unwrap_or_else(|e| panic!("{e}\n{text}"));
        Rounding::of([&g, &g], None).tolerance
    }

    /// Of two results, one of whole numbers, each has its own tolerance.
    #[test_case("{t:4} i32", false => 0.0; "whole numbers")]
    #[test_case("{t:4} f64", false => TOLERANCE; "others")]
    #[test_case("{t:4} i32", true => TOLERANCE; "whole numbers, and somebody asked for a tolerance")]
    fn each_result_by_itself(ty: &str, asked: bool) -> f64 {
        Rounding { asked, ..F64 }.within(&ty.parse().unwrap()).tolerance
    }

    #[test]
    fn rounding_is_the_same_and_more_is_not() {
        assert_eq!(verdict(&[1.0, -2.0], &[1.0 + 1e-15, -2.0]), (Verdict::LooksEqual, None));
        assert_eq!(verdict(&[1.0, -2.0], &[1.0 + 1e-9, -2.0]), (Verdict::Different, None));
        let c = F64.compare(&Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]), &Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.5, 4.1]));
        assert_eq!(c.worst, Some(Cell { at: vec![1, 0], reference: 3.0, changed: 3.5 }));
        assert_eq!(c.allowed, 4e-10);
    }

    #[test]
    fn what_looks_the_same_but_proves_nothing_does_not_pass() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        for (a, b, why) in [
            (&[0.0, 0.0][..], &[0.0, -0.0][..], "every cell of the result is 0"),
            (&[3.0, 3.0], &[3.0, 3.0], "every cell of the result is 3"),
            (&[1.0, nan], &[1.0, nan], "both results have NaN at the same place, [1]"),
            (&[inf, 1.0], &[inf, 1.0], "both results have inf at the same place, [0]"),
            (&[], &[], "no cells"),
            // the second cell is completely wrong, but tiny next to the first
            (&[1e12, 1.0], &[1e12, 2.0], "1 of 2 cells are only within the tolerance because"),
        ] {
            let (v, found) = verdict(a, b);
            assert!(v == Verdict::NothingProven && found.as_ref().is_some_and(|w| w.contains(why)), "{a:?}: {v:?} {found:?}");
        }
        assert_eq!(verdict(&[2.0], &[2.0]).0, Verdict::LooksEqual);
    }

    #[test]
    fn a_number_that_is_not_finite_on_one_side_is_a_difference() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        for (a, b) in [([1.0, 2.0], [1.0, nan]), ([1.0, nan], [1.0, 2.0]), ([1.0, inf], [1.0, -inf]), ([1.0, inf], [1.0, 2.0]), ([nan, 1.0], [nan, 2.0]), ([0.0, 0.0], [0.0, 1e-300])] {
            assert_eq!(verdict(&a, &b).0, Verdict::Different, "{a:?} {b:?}");
        }
    }

    #[test]
    fn a_few_hidden_cells_are_counted() {
        let (mut a, mut b) = (vec![1.0; 1000], vec![1.0; 1000]);
        (a[0], b[0], a[1]) = (1e-12, -3e-12, 2.0);
        b[1] = 2.0;
        let hidden = |a: &[f64], b: &[f64]| {
            let c = F64.compare(&Tensor::new(vec![1000], a.to_vec()), &Tensor::new(vec![1000], b.to_vec()));
            (c.verdict, c.hidden)
        };
        assert_eq!(hidden(&a, &b), (Verdict::LooksEqual, 1));
        // so little is only the rounding of the cells around
        (a[0], b[0]) = (1e-17, -3e-17);
        assert_eq!(hidden(&a, &b), (Verdict::LooksEqual, 0));
    }
}
