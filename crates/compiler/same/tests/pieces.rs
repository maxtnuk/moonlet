//! A plan that computes a part of an axis at a time and joins the results, next to the model that computes all of it at once. The plans are
//! compiled from models that are written in pieces.

use moonlet::ops::Instructions;
use moonlet::dtype::{self, DType, Precision};
use moonlet_compile::{Context, Ir, Pipeline, Placement};
use moonlet_logical::Flat;
use moonlet_same::{same, Answer, Unclear};
use test_case::test_case;

const INPUTS: &str = "x : {t:4, h:4}, v : {t, h}, w : {h, o:4}, c : {h}, i : {t} i32, r : {n:8, h}";

fn flat(lines: &str) -> Flat {
    let text = format!("f({INPUTS}):\n  {}\n", lines.replace("; ", "\n  "));
    moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{text}")).0
}

/// Compares the plan of `pieces`, divided as `place` says, with the model `whole`.
fn answer(whole: &str, pieces: &str, place: &str) -> Result<Answer, Unclear> {
    let place = Placement::parse(&format!("place f on G:\n{place}")).unwrap();
    let topology = moonlet::Topology::parse("G", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let Ir::System(s) = Pipeline::standard().run(&Context { instructions: moonlet::ops::known(), ..Context::new(place, topology) }, flat(pieces), None).unwrap().ir else { unreachable!() };
    same(&flat(whole), "f", &s, &Instructions::standard(), &[])
}

/// `BODY` for each half of `t`, which is `a` and `b` there, and the results `y0` and `y1` joined.
fn halves(body: &str) -> String {
    let cut = |of: &str| format!("{of}0, {of}1 = cut({of}, t -> a:2, b:2); ");
    let half = |k: &str, t: &str| body.replace("X", &format!("x{k}")).replace("V", &format!("v{k}")).replace("I", &format!("i{k}")).replace("Y", &format!("y{k}")).replace("T", t);
    format!("{}{}{}{}; {}; return join(y0, y1, a, b -> t)", cut("x"), cut("v"), cut("i"), half("0", "a"), half("1", "b"))
}

#[test_case("Y = silu(X)", "return silu(x)"; "each cell by itself")]
#[test_case("Y = X *[h] w", "return x *[h] w"; "a product over another axis")]
#[test_case("Y = silu(X *[h] w) *[o] w", "return silu(x *[h] w) *[o] w"; "several lines")]
#[test_case("Y = X * V + c", "return x * v + c"; "two values that are cut, and one without the axis")]
#[test_case("Y = softmax(X, over=h)", "return softmax(x, over=h)"; "a softmax over another axis")]
#[test_case("Y = rmsnorm(X, over=h, eps=1)", "return rmsnorm(x, over=h, eps=1)"; "a norm over another axis")]
#[test_case("Y = r[n=I]", "return r[n=i]"; "the rows of a table")]
#[test_case("Y = rename(X, T -> z); Y = silu(Y); Y = rename(Y, z -> T)", "return silu(x)"; "with another name in between")]
#[test_case("Y = rename(rename(X, h -> o) + X *[h] w, o -> h)", "return rename(rename(x, h -> o) + x *[h] w, o -> h)"; "another axis with another name")]
fn every_entry_by_itself(body: &str, whole: &str) {
    // and the model that has the pieces itself
    assert!(matches!(answer(&halves(body), &halves(body), "  chip: h\n"), Ok(Answer::Same(_))));
    for place in ["", "  chip: h\n"] {
        let found = answer(whole, &halves(body), place);
        assert!(matches!(found, Ok(Answer::Same(_))), "{place}{found:?}");
    }
}

/// What reads other entries of the axis, or counts them. Every half has the right type.
#[test_case("Y = softmax(X, over=T)", "return softmax(x, over=t)"; "a softmax over the axis")]
#[test_case("Y = rmsnorm(X, over=T, eps=1)", "return rmsnorm(x, over=t, eps=1)"; "a norm over the axis")]
#[test_case("Y = X * amax(X, over=T)", "return x * amax(x, over=t)"; "the largest entry")]
#[test_case("Y = X * (X *[T] V)", "return x * (x *[t] v)"; "a sum over the axis")]
#[test_case("Y = X * convert(position(T), to=f32)", "return x * convert(position(t), to=f32)"; "the number of the entry")]
#[test_case("S = rename(V, T -> s); Y = softmax(X *[h] S, over=s) *[s] S", "s = rename(v, t -> s); return softmax(x *[h] s, over=s) *[s] s"; "attention to the entries of the half")]
fn other_entries(body: &str, whole: &str) {
    let body = body.replace("S", "sT");
    let found = answer(whole, &halves(&body), "");
    assert!(matches!(found, Err(Unclear::Unproven(_))), "{found:?}");
}

/// Attention in which the queries are cut, and the keys and values are not.
#[test]
fn attention_of_a_part_of_the_queries() {
    let whole = "s = rename(v, t -> s); return softmax(x *[h] s, over=s) *[s] s";
    let pieces = "s = rename(v, t -> s); x0, x1 = cut(x, t -> a:1, b:3); y0 = softmax(x0 *[h] s, over=s) *[s] s; y1 = softmax(x1 *[h] s, over=s) *[s] s; return join(y0, y1, a, b -> t)";
    assert!(matches!(answer(whole, pieces, ""), Ok(Answer::Same(_))));
}

#[test_case("x0, x1 = cut(x, t -> a:2, b:2); return join(silu(x0), silu(x1), a, b -> t)" => true; "all pieces in their order")]
#[test_case("x0, x1 = cut(x, t -> a:2, b:2); return join(silu(x1), silu(x0), b, a -> t)" => false; "in another order")]
#[test_case("x0, x1 = cut(x, t -> a:2, b:2); return join(silu(x0), silu(x0) * 1, a, a -> t)" => false; "the first one twice")]
#[test_case("x0, x1 = cut(x, t -> a:2, b:2); return join(silu(x0), exp(x1), a, b -> t)" => false; "something else in the second")]
#[test_case("x0, x1 = cut(x, t -> a:2, b:2); v0, v1 = cut(v, t -> a:2, b:2); return join(silu(x0), silu(v1), a, b -> t)" => false; "the second of another value")]
#[test_case("x0, x1, x2 = cut(x, t -> a:1, b:2, d:1); y = join(silu(x0), silu(x1), a, b -> z); return join(y, silu(x2), z, d -> t)" => true; "joined one after the other")]
#[test_case("x0, x1, x2 = cut(x, t -> a:1, b:2, d:1); y = join(silu(x0), silu(x1), a, b -> z); return join(silu(x2), y, d, z -> t)" => false; "the last one in front")]
#[test_case("x0, x1 = cut(x, t -> a:2, b:2); y = join(silu(x0), silu(x1), a, b -> z); return rename(y, z -> t)" => true; "another name for all of it")]
#[test_case("y0, y1 = cut(silu(x), t -> a:2, b:2); return join(y0 * 1, y1 * 1, a, b -> t) * 1" => false; "a line more in the pieces")]
fn joined(pieces: &str) -> bool {
    match answer("return silu(x)", pieces, "") {
        Ok(Answer::Same(_)) => true,
        Ok(Answer::Different(_)) | Err(Unclear::Unproven(_)) => false,
        found => panic!("{found:?}"),
    }
}

/// The axis of the result has a name of its own.
#[test]
fn joined_to_a_new_axis() {
    let pieces = "x0, x1 = cut(x, t -> a:2, b:2); return join(silu(x0), silu(x1), a, b -> z)";
    assert!(matches!(answer("return rename(silu(x), t -> z)", pieces, ""), Ok(Answer::Same(_))));
}

/// `x0 + v1` has the right type, and the entries of the operands do not belong together.
#[test_case("x0 + v0", "x1 + v1" => true; "the same entries")]
#[test_case("x0 + v1", "x1 + v0" => false; "others")]
fn two_operands(first: &str, second: &str) -> bool {
    let pieces = format!("x0, x1 = cut(x, t -> a:2, b:2); v0, v1 = cut(v, t -> a:2, b:2); x0 = rename(x0, a -> z); v0 = rename(v0, a -> z); x1 = rename(x1, b -> z); v1 = rename(v1, b -> z); return join({first}, {second}, z, z -> t)");
    matches!(answer("return x + v", &pieces, ""), Ok(Answer::Same(_)))
}

/// The line that is named is the first that makes no piece of a value of the model. `y` is a name in both.
#[test_case("return exp(silu(x))", &halves("Y = exp(cos(X))"), ": cos x0"; "in a piece")]
#[test_case("y = silu(x); return exp(y)", "x0, x1 = cut(x, t -> a:2, b:2); y = silu(x0); return exp(join(silu(x1), y, b, a -> t))", ": join "; "the pieces in another order")]
fn the_first_other_line(whole: &str, pieces: &str, line: &str) {
    let Err(Unclear::Unproven(d)) = answer(whole, pieces, "") else { panic!("it is another one") };
    assert!(d.problem.message.contains(line), "{}", d.problem.message);
}

/// If the axis `h` of a value has the name that the cut one had, `t`, the whole value would have two of them.
#[test]
fn a_name_that_is_taken() {
    let pieces = "x0, x1 = cut(x, t -> a:2, b:2); u = rename(c, h -> t); y0 = outer(amax(x0, over=h), u); y1 = outer(amax(x1, over=h), u); return rename(join(rename(y0, t -> h), rename(y1, t -> h), a, b -> t), h -> h2)";
    let found = answer("u = rename(c, h -> t2); return outer(amax(x, over=h), rename(u, t2 -> h2))", pieces, "");
    assert!(matches!(found, Err(Unclear::Unproven(_))), "{found:?}");
}

/// Numbers that are stored as parts of the largest cell of the value. A piece has another largest cell than the whole.
struct Shared;

impl DType for Shared {
    fn name(&self) -> &str {
        "shared8"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells + 4
    }

    fn adds(&self) -> bool {
        false
    }

    fn whole_scale(&self) -> bool {
        true
    }

    fn precision(&self) -> Precision {
        Precision::Digits(7)
    }
}

#[test]
fn cells_that_share_a_scale() {
    dtype::register(Shared).unwrap();
    let whole = "return convert(convert(x, to=shared8), to=f32)";
    assert!(matches!(answer(whole, whole, ""), Ok(Answer::Same(_))));
    let found = answer(whole, &halves("Y = convert(convert(X, to=shared8), to=f32)"), "");
    assert!(matches!(found, Err(Unclear::Unproven(_))), "{found:?}");
}

/// The second part of a norm divides by the number of entries of its axis, and a piece says that it has fewer. So the halves give other
/// numbers than the whole, although every line but that is right.
#[test]
fn a_norm_that_is_applied_to_halves() {
    let plan = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4, h:4} f32 ^
  chip:c1: cut x[t, h] h→a:2 from=0 → x0 : {t:4, a:2} f32 ^  after(chip:ld1)
  chip:c2: cut x[t, h] h→b:2 from=2 → x1 : {t:4, b:2} f32 ^  after(chip:ld1)
  chip:s1: sumsq x[t, h] over=h → s : {t:4} f32 ^  after(chip:ld1)
  chip:a1: rmsnorm_apply x0[t, a], s[t] over=a eps=1 → y0 : {t:4, a:2} f32 ^  after(chip:c1, chip:s1)
  chip:a2: rmsnorm_apply x1[t, b], s[t] over=b eps=1 → y1 : {t:4, b:2} f32 ^  after(chip:c2, chip:s1)
  chip:j1: join y0[t, a], y1[t, b] a,b→h → y : {t:4, h:4} f32 ^  after(chip:a1, chip:a2)
  return y
";
    let plan = moonlet::System::parse("s", plan).unwrap();
    assert!(plan.verify().unwrap().violations.is_empty());
    let found = same(&flat("return rmsnorm(x, over=h, eps=1)"), "f", &plan, &Instructions::standard(), &[]);
    assert!(matches!(found, Err(Unclear::Unproven(_))), "{found:?}");
}
