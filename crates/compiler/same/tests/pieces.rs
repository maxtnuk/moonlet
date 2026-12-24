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
#[test_case("Y = X * (X *[T] V)", "return x * (x *[t] v)"; "a sum over the entries of the half")]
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

/// `Y` for each half of `t`, added up. The whole sum is rounded in another order, as it is if devices add it.
#[test_case("Y = X *[T] V", "return x *[t] v" => true; "a product")]
#[test_case("Y = silu(X * V) *[T] V", "return silu(x * v) *[t] v" => true; "of what is computed in halves")]
#[test_case("Y = sum(X, over=T)", "return sum(x, over=t)" => true; "a sum")]
#[test_case("Y = X *[T, h] V", "return x *[t, h] v" => true; "over another axis too")]
#[test_case("Y = amax(X, over=T)", "return amax(x, over=t)" => false; "the largest entry")]
#[test_case("Y = silu(X *[T] V)", "return silu(x *[t] v)" => false; "something after the sum of a half")]
#[test_case("Y = (X *[T] V) * 2", "return (x *[t] v) * 2" => false; "twice the sum of a half")]
#[test_case("Y = softmax(X, over=T) *[T] V", "return softmax(x, over=t) *[t] v" => false; "a softmax over the half")]
#[test_case("Y = X *[h] w", "return x *[h] w" => false; "a value that is no sum over the axis")]
fn halves_that_are_added(body: &str, whole: &str) -> bool {
    let pieces = halves(body).replace("join(y0, y1, a, b -> t)", "y0 + y1");
    let pieces = if body.contains("*[h] w") { pieces.replace("a:2, b:2", "a:2, a_:2").replace("x1 *", "rename(x1, a_ -> a) *") } else { pieces };
    matches!(answer(whole, &pieces, "  chip: h\n"), Ok(Answer::Same(_)))
}

const THIRDS: &str = "x0, x1, x2 = cut(x, t -> a:1, b:2, d:1); v0, v1, v2 = cut(v, t -> a:1, b:2, d:1); y0 = x0 *[a] v0; y1 = x1 *[b] v1; y2 = x2 *[d] v2; ";

#[test_case("return y0 + y1 + y2" => true; "one after the other")]
#[test_case("return y0 + (y1 + y2)" => true; "the last ones first")]
#[test_case("return y2 + y0 + y1" => true; "in another order")]
#[test_case("return y0 + y1" => false; "one is missing")]
#[test_case("return y0 + y1 + y2 + y2" => false; "one twice")]
#[test_case("return y0 + y0 + y1 + y2" => false; "the first one twice")]
#[test_case("return y0 + y2 + y2" => false; "one in the place of another")]
#[test_case("return y0 + y1 - y2" => false; "one is taken away")]
#[test_case("y2 = rename(x0, a -> d) *[d] v2; return y0 + y1 + y2" => false; "entries that do not belong together")]
#[test_case("y1 = x1 *[b] x1; return y0 + y1 + y2" => false; "the share of another sum")]
fn shares(sum: &str) -> bool {
    matches!(answer("return x *[t] v", &format!("{THIRDS}{sum}"), ""), Ok(Answer::Same(_)))
}

/// A norm needs the sum over all of the axis. Its second part divides by the number of entries, and a piece says that it has fewer.
#[test_case("rmsnorm_apply x[t, h], s[t] over=h eps=1 → y : {t:4, h:4} f32 ^  after(chip:ld1, chip:s3)" => true; "of the whole axis")]
#[test_case("rmsnorm_apply x[t, h], s0[t] over=h eps=1 → y : {t:4, h:4} f32 ^  after(chip:ld1, chip:s1)" => false; "with the sum of a half")]
#[test_case("rmsnorm_apply x0[t, a], s[t] over=a eps=1 → y0 : {t:4, a:2} f32 ^  after(chip:c1, chip:s3)
  chip:a2: rmsnorm_apply x1[t, b], s[t] over=b eps=1 → y1 : {t:4, b:2} f32 ^  after(chip:c2, chip:s3)
  chip:j1: join y0[t, a], y1[t, b] a,b→h → y : {t:4, h:4} f32 ^  after(chip:a1, chip:a2)" => false; "of each half")]
fn a_norm_in_two_parts(last: &str) -> bool {
    let plan = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:4, h:4}} f32 ^
  chip:c1: cut x[t, h] h→a:2 from=0 → x0 : {{t:4, a:2}} f32 ^  after(chip:ld1)
  chip:c2: cut x[t, h] h→b:2 from=2 → x1 : {{t:4, b:2}} f32 ^  after(chip:ld1)
  chip:s1: sumsq x0[t, a] over=a → s0 : {{t:4}} f32 ^  after(chip:c1)
  chip:s2: sumsq x1[t, b] over=b → s1 : {{t:4}} f32 ^  after(chip:c2)
  chip:s3: add s0[t], s1[t] → s : {{t:4}} f32 ^  after(chip:s1, chip:s2)
  chip:a1: {last}
  return y
");
    let plan = moonlet::System::parse("s", &plan).unwrap();
    assert!(plan.verify().unwrap().violations.is_empty());
    matches!(same(&flat("return rmsnorm(x, over=h, eps=1)"), "f", &plan, &Instructions::standard(), &[]), Ok(Answer::Same(_)))
}

/// An `update` counts the rows of its table, and those of a piece have other numbers.
#[test]
fn numbers_of_rows() {
    let cut = "v0, v1 = cut(v, t -> l:2, l2:2); ";
    let pieces = format!("{cut}x0, x1 = cut(x, t -> a:2, b:2); return join(x0[a=position(l) <- v0], x1[b=position(l) <- v0], a, b -> t)");
    assert!(!matches!(answer(&format!("{cut}return x[t=position(l) <- v0]"), &pieces, ""), Ok(Answer::Same(_))));
}

/// The line that is named is the first that makes no piece of a value of the model. `y` is a name in both.
#[test_case("return exp(silu(x))", &halves("Y = exp(cos(X))"), ": cos x0"; "in a piece")]
#[test_case("y = silu(x); return exp(y)", "x0, x1 = cut(x, t -> a:2, b:2); y = silu(x0); return exp(join(silu(x1), y, b, a -> t))", ": join "; "the pieces in another order")]
fn the_first_other_line(whole: &str, pieces: &str, line: &str) {
    let Err(Unclear::Unproven(d)) = answer(whole, pieces, "") else { panic!("it is another one") };
    assert!(d.problem.message.contains(line), "{}", d.problem.message);
}

/// The halves are along `a` and `b`, so another axis can be `t`. The product of the whole `x` and `u` would be cell by cell.
#[test]
fn a_name_that_is_taken() {
    let pieces = "x0, x1 = cut(amax(x, over=h), t -> a:2, b:2); u = rename(c, h -> t); return join(outer(x0, u), outer(x1, u), a, b -> z)";
    let found = answer("return rename(amax(x, over=h) * rename(c, h -> t), t -> z)", pieces, "");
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

    fn supports_addition(&self) -> bool {
        false
    }

    fn has_single_scale(&self) -> bool {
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

/// `BODY` for entries 0 and 2 of `t`, and for 1 and 3: each of two chips, which have 0 and 1, and 2 and 3, does a part of its own entries.
fn of_every_chip(body: &str) -> String {
    let cut = |of: &str| format!("{of}q = unflatten({of}, t -> c:2, q:2); {of}r, {of}s = cut({of}q, q -> r:1, s:1); {of}0 = flatten({of}r, c, r -> a); {of}1 = flatten({of}s, c, s -> b); ");
    let part = |k: &str, t: &str| body.replace("X", &format!("x{k}")).replace("V", &format!("v{k}")).replace("Y", &format!("y{k}")).replace("T", t);
    format!("{}{}{}; {}; ", cut("x"), cut("v"), part("0", "a"), part("1", "b"))
}

const TOGETHER: &str = "z = join(unflatten(y0, a -> c:2, r:1), unflatten(y1, b -> c:2, s:1), r, s -> q); return flatten(z, c, q -> t)";

#[test_case("Y = silu(X)", "return silu(x)" => true; "each cell by itself")]
#[test_case("Y = silu(X *[h] w) *[o] w + V", "return silu(x *[h] w) *[o] w + v" => true; "several lines")]
#[test_case("Y = softmax(X, over=T)", "return softmax(x, over=t)" => false; "a softmax over the axis")]
#[test_case("Y = X * convert(position(T), to=f32)", "return x * convert(position(t), to=f32)" => false; "the number of the entry")]
#[test_case("Y = X * V", "return x * x" => false; "another value")]
fn chips_that_divide_the_axis_too(body: &str, whole: &str) -> bool {
    let found = ["", "  chip: t\n"].map(|place| matches!(answer(whole, &(of_every_chip(body) + TOGETHER), place), Ok(Answer::Same(_))));
    assert_eq!(found[0], found[1]);
    found[0]
}

/// Every one of these has the right type, but the entries are in another order.
#[test_case("z = join(unflatten(y1, b -> c:2, s:1), unflatten(y0, a -> c:2, r:1), s, r -> q); return flatten(z, c, q -> t)"; "the parts exchanged")]
#[test_case("z = join(unflatten(y0, a -> c:2, r:1), unflatten(y1, b -> c:2, s:1), r, s -> q); return flatten(z, q, c -> t)"; "the axes exchanged")]
#[test_case("z = join(unflatten(y0, a -> r:1, c:2), unflatten(y1, b -> s:1, c:2), r, s -> q); return flatten(z, q, c -> t)"; "one part after the other")]
#[test_case("return join(y0, y1, a, b -> t)"; "joined without taking apart")]
#[test_case("z = join(unflatten(y0, a -> c:2, r:1), unflatten(y0, a -> c:2, r:1), r, r -> q); return flatten(z, c, q -> t)"; "one part twice")]
fn entries_in_another_order(end: &str) {
    let found = answer("return silu(x)", &(of_every_chip("Y = silu(X)") + end), "");
    assert!(!matches!(found, Ok(Answer::Same(_))), "{found:?}");
}

#[test_case("Y = X *[T] V", "return x *[t] v" => true; "a product")]
#[test_case("Y = softmax(X, over=T) *[T] V", "return softmax(x, over=t) *[t] v" => false; "of what mixes the entries")]
fn sums_of_every_chip(body: &str, whole: &str) -> bool {
    matches!(answer(whole, &(of_every_chip(body) + "return y0 + y1"), "  chip: t\n"), Ok(Answer::Same(_)))
}

/// A model that takes the axis apart itself, and a plan that cuts one of the axes that it gets.
#[test]
fn an_axis_of_the_model_that_was_a_part_of_another() {
    let pieces = "u = unflatten(x, h -> g:2, k:2); u0, u1 = cut(u, g -> a:1, b:1); return join(silu(u0), silu(u1), a, b -> g)";
    let found = answer("return silu(unflatten(x, h -> g:2, k:2))", pieces, "");
    assert!(matches!(found, Ok(Answer::Same(_))), "{found:?}");
}

/// The numbers of a half of the entries, in a table that was computed in halves too, and is complete.
#[test_case("z0, z1", "a, b" => true; "all of the table")]
#[test_case("z1, z0", "b, a" => false; "its halves exchanged")]
fn some_numbers_in_a_table_of_pieces(halves: &str, axes: &str) -> bool {
    let table = format!("x0, x1 = cut(x, t -> a:2, b:2); z0 = silu(x0); z1 = silu(x1); z = join({halves}, {axes} -> z)");
    let pieces = format!("{table}; i0, i1 = cut(i, t -> a:2, b:2); return join(z[z=i0], z[z=i1], a, b -> t)");
    matches!(answer("z = rename(silu(x), t -> z); return z[z=i]", &pieces, ""), Ok(Answer::Same(_)))
}

/// The model gives the axis another name, and the plan does that with the parts, which have other names again.
#[test_case("silu(k)" => true; "a value")]
#[test_case("k * rename(v, t -> s)" => true; "two that are renamed")]
#[test_case("x *[h] k" => true; "with a value that has the first name too")]
#[test_case("k * rename(cos(x), t -> s)" => true; "with another value of the same input")]
#[test_case("exp(k)" => false; "another instruction in the model")]
fn parts_with_another_name(model: &str) -> bool {
    let body = if model == "exp(k)" { "silu(k)" } else { model };
    let part = |n: &str, t: &str| body.replace("rename(v, t -> s)", &format!("rename(v{n}, {t} -> {t}s)")).replace("rename(cos(x), t -> s)", &format!("rename(cos(x{n}), {t} -> {t}s)")).replace('k', &format!("k{n}"));
    let (cut, part0, part1) = ("x0, x1 = cut(x, t -> a:2, b:2); v0, v1 = cut(v, t -> a:2, b:2)", part("0", "a"), part("1", "b"));
    let pieces = format!("{cut}; k0 = rename(x0, a -> as); k1 = rename(x1, b -> bs); y0 = {part0}; y1 = {part1}; return join(y0, y1, as, bs -> s)");
    matches!(answer(&format!("k = rename(x, t -> s); return {model}"), &pieces, ""), Ok(Answer::Same(_)))
}

/// Parts of the same entries of two axes of one value belong together only if both are called the same in the model.
#[test]
fn parts_of_two_axes() {
    let pieces = "x0, x1 = cut(x, t -> a:2, b:2); y0, y1 = cut(x, h -> a:2, b:2); z0 = rename(x0, h -> k) + rename(y0, t -> k); z1 = rename(x1, h -> k) + rename(y1, t -> k); return join(z0, z1, a, b -> s)";
    let same = |model: &str| matches!(answer(model, pieces, ""), Ok(Answer::Same(_)));
    let (a, b) = ("rename(rename(x, t -> s), h -> k)", "rename(rename(x, h -> s), t -> k)");
    assert!(same(&format!("return {a} + {b}")));
    assert!(!same(&format!("return {a} + {a}")) && !same(&format!("return {b} + {b}")));
}
