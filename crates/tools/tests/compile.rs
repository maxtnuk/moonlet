//! Compiled products, run with one process per device, have the values of the undivided ones.

mod common;

use common::*;
use moonlet_runtime::{npy, Compute, Format, Tensor};
use std::path::Path;
use std::process::Command;
use test_case::test_case;

const MODEL: &str = "f(x : {t:7, h:5}, w : {h, o:6}, v : {o, k:4}):
  u = x *[h] w
  return u *[o] v
";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const PAIRS: &str = "level chip device\nlevel node = chip × 4  pcie bw=64\nedge chip[0] — chip[1]  nvlink bw=900\nedge chip[2] — chip[3]  nvlink bw=900\n";
const ALONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";

/// Attention with a cache: the one of the examples of the model language, for single tokens and for five.
const DECODE: &str = include_str!("../../frontend/logical/examples/decode.logical.moonlet");

/// Five tokens one by one, each reading the caches that the program before returned, are five tokens at once.
#[test_case(ALONE, "  chip: kv\n"; "one device")]
#[test_case(NODES, "  node,chip: kv\n"; "heads over four")]
#[test_case(NODES, "  node: kv\n  chip: g\n"; "heads and groups")]
#[test_case(NODES, "  node,chip: kv\n  node,chip: kc.new.kv, vc.new.kv\n"; "caches that stay divided")]
#[test_case(NODES, "  node: kv\n  chip: g\n  node: vc.new.kv\n"; "one of them stays divided")]
fn a_cache_that_is_returned(topology: &str, lines: &str) {
    const TOKENS: usize = 5;
    let (kv, g, hd, ctx) = (8, 4, 4, 16);
    let dir = folder(&this_test());
    let mut random = Random(7);
    let mut some = |shape: &[usize]| Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| random.number()).collect());
    let (q, k, v) = (some(&[TOKENS, kv, g, hd]), some(&[TOKENS, kv, hd]), some(&[TOKENS, kv, hd]));
    let run = |tok: usize, first: usize, kc: &Tensor, vc: &Tensor| -> [Tensor; 3] {
        let at = dir.join(format!("{tok}-{first}"));
        let inputs = at.join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(at.join("m.logical.moonlet"), DECODE.replace("tok:2", &format!("tok:{tok}")).replace("hd},", "hd} f64,").replace("hd},\n", "hd} f64,\n")).unwrap();
        std::fs::write(at.join("g.topo.moonlet"), topology).unwrap();
        std::fs::write(at.join("p.place.moonlet"), format!("place attn on G:\n{lines}")).unwrap();
        let text = compile(&at.join("p.place.moonlet"));
        assert!(text.ends_with("  return y, kc.new, vc.new\n"), "{text}");
        let gathers = |name: &str| text.lines().any(|l| l.contains(": all_gather ") && l.contains(&format!("→ {name}.new : ")));
        for name in ["kc", "vc"] {
            assert_eq!(gathers(name), topology != ALONE && !lines.contains(&format!("{name}.new")), "{text}");
        }
        let part = |x: &Tensor| {
            let row = x.data().len() / TOKENS;
            Tensor::new([&[tok], &x.shape()[1..]].concat(), x.data()[first * row..(first + tok) * row].to_vec())
        };
        for (name, x) in [("q", &part(&q)), ("k", &part(&k)), ("v", &part(&v)), ("kc", kc), ("vc", vc)] {
            npy::write(&inputs.join(format!("{name}.npy")), x, &Format::f64()).unwrap();
        }
        npy::write(&inputs.join("slot.npy"), &Tensor::new(vec![tok], (first..first + tok).map(|t| t as f64).collect()), &Format::standard("i32")).unwrap();
        let out = at.join("out");
        let o = Command::new(MOONLET).args(["run", s(&split(&at, &text)), "--inputs", s(&inputs), "--results", s(&out)]).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let read = |name: &str, shape: &[usize]| npy::read(&out.join(format!("{name}.npy")), shape, &Format::f64()).unwrap();
        [read("y", &[tok, kv, g, hd]), read("kc.new", &[ctx, kv, hd]), read("vc.new", &[ctx, kv, hd])]
    };
    let empty = Tensor::new(vec![ctx, kv, hd], vec![0.0; ctx * kv * hd]);
    let [whole, all_k, all_v] = run(TOKENS, 0, &empty, &empty);
    let (mut kc, mut vc, mut y) = (empty.clone(), empty, vec![]);
    for t in 0..TOKENS {
        let one;
        [one, kc, vc] = run(1, t, &kc, &vc);
        y.extend_from_slice(one.data());
    }
    assert!(kc.same_bits(&all_k) && vc.same_bits(&all_v));
    let far = y.iter().zip(whole.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(far < 1e-14, "{far}");
    // the same without any code of the compiler
    for (n, found) in whole.data().iter().enumerate() {
        let (d, b, h, t) = (n % hd, n / hd % g, n / hd / g % kv, n / hd / g / kv);
        let key = |s: usize| (0..hd).map(|d| q.data()[(((t * kv) + h) * g + b) * hd + d] * k.data()[(s * kv + h) * hd + d]).sum::<f64>().exp();
        let want = (0..=t).map(|s| key(s) * v.data()[(s * kv + h) * hd + d]).sum::<f64>() / (0..=t).map(key).sum::<f64>();
        assert!((found - want).abs() < 1e-13, "{found} {want}");
    }
}

fn compile(place: &Path) -> String {
    compile_with(&[], place)
}

fn compile_with(options: &[&str], place: &Path) -> String {
    let (code, system, err) = compiles(place, options);
    // it is compared with the model too, which must be able to tell
    assert!(code == 0 && !err.contains("not compared"), "{err}");
    system
}

#[track_caller]
fn same(dir: &Path, whole: &str, divided: &str) {
    let (a, b) = (dir.join("a.system.moonlet"), dir.join("b.system.moonlet"));
    std::fs::write(&a, whole).unwrap();
    std::fs::write(&b, divided).unwrap();
    let o = tool(&["same", s(&a), s(&b), "--random", "1,2"]).output().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert!(o.status.success() && out.lines().last().unwrap().starts_with("{\"result\": \"looks equal\""), "{out}{divided}");
}

/// Compiles for the devices of a topology and for one device. `has` is what the program must have, so that the case tests it.
#[track_caller]
fn check(name: &str, topology: &str, lines: &str, has: &[&str]) {
    check_model(name, MODEL, topology, lines, has);
}

#[track_caller]
fn check_model(name: &str, model: &str, topology: &str, lines: &str, has: &[&str]) {
    let dir = folder(&format!("compile-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    let on = |file: &str, topology: &str, lines: &str| {
        std::fs::write(dir.join(format!("{file}.topo.moonlet")), topology).unwrap();
        let place = dir.join(format!("{file}.place.moonlet"));
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        compile(&place)
    };
    let divided = on("many", topology, lines);
    has.iter().for_each(|h| assert!(divided.contains(h), "no {h}: {divided}"));
    same(&dir, &on("one", ALONE, ""), &divided);
}

#[test]
fn an_axis_per_level() {
    check("levels", NODES, "  node: o\n  chip: k\n", &["group=node op=sum", "group=chip axis=k"]);
}

#[test]
fn an_axis_over_two_levels() {
    check("digits", NODES, "  node,chip: h\n", &["h:5▹8/(node·chip)", "+node ^chip"]);
    check("back", NODES, "  node,chip: k\n  k → (chip·node)\n", &["k:4/(chip·node)"]);
}

#[test]
fn padding_of_the_result() {
    check("trim", NODES, "  node,chip: t\n", &["trim", "t:7▹8/(node·chip)"]);
}

#[test]
fn stages_of_a_sum() {
    check("stages", PAIRS, "  chip: h\n", &["nvlink:ar1: all_reduce u.p group=chip[{0 1}{2 3}]", "pcie:ar2: all_reduce u.p1 group=chip[{0 2}{1 3}]"]);
}

const RING: &str = "level core device\nlevel board = core × 4  wire bw=100  ring\n";
const GRID: &str = "level core device\nlevel row = core × 4  wire bw=100  ring\nlevel grid = row × 4  wire bw=100  line\n";

/// Levels joined without a switch, alone and with others: a 4×4 grid is a ring in every row and a line through every column.
#[test_case("ring", RING, "  core: h\n", &["wire:ar1: all_reduce u.p group=core op=sum order=[0 1 2 3]"]; "ring")]
#[test_case("ring-2", "level core device\nlevel pair = core × 2  wire  ring\n", "  core: k\n", &["wire:ag1: all_gather"]; "ring of 2")]
#[test_case("line-1", "level core device\nlevel one = core × 1  wire  line\n", "  core: h\n", &["matmul x[t, h], w[h, o] contract=h → u : {t:7, o:6} f32 ^"]; "line of 1")]
#[test_case("full", "level core device\nlevel board = core × 3  wire bw=100  full\n", "  core: h\n", &["h:5▹6/core", "wire:ar1"]; "full")]
#[test_case("grid", GRID, "  core: h\n  row: o\n", &["wire:ar1: all_reduce u.p group=core", "o:6▹8/row"]; "grid")]
#[test_case("grid-both", GRID, "  row,core: t\n", &["group=core axis=t", "group=row axis=t"]; "both directions of a grid")]
#[test_case("mixed", "level core device\nlevel quad = core × 2  wire bw=100  full\nlevel box = quad × 2  bus bw=10\n", "  quad: o\n  core: k\n", &["bus:ar1: all_reduce", "wire:ag1"]; "with a switch above")]
fn links_without_a_switch(name: &str, topology: &str, lines: &str, has: &[&str]) {
    check(name, topology, lines, has);
}

/// The compiler divides `rmsnorm` into a sum of squares, reductions, and the rest.
/// `slot` has numbers of the second axis of `c`, and `c` is read as a whole too. Both axes have 3 cells, so a table that is read in another
/// order would only give other numbers.
#[test_case("one", ALONE, ""; "one device")]
#[test_case("table", NODES, "  chip: ctx\n"; "the table in parts")]
#[test_case("rows", NODES, "  node,chip: b\n"; "the other axis in parts")]
fn a_table_along_its_second_axis(name: &str, topology: &str, lines: &str) {
    let dir = folder(&format!("compile-second-{name}"));
    let file = |name: &str| dir.join(name);
    std::fs::write(file("f.logical.moonlet"), "f(c : {b:3, ctx:3} f64, slot : {tok:2} i32, w : {tok, k:3} f64):\n  return c[ctx=slot] *[tok] w + rename(c, ctx -> k)\n").unwrap();
    std::fs::write(file("t.topo.moonlet"), topology).unwrap();
    std::fs::write(file("f.place.moonlet"), format!("place f on G:\n{lines}")).unwrap();
    std::fs::write(file("f.system.moonlet"), compile(&file("f.place.moonlet"))).unwrap();
    std::fs::create_dir(file("in")).unwrap();
    let write = |name: &str, shape: &[usize], cells: &[f64], format: Format| npy::write(&file("in").join(name), &Tensor::new(shape.to_vec(), cells.to_vec()), &format).unwrap();
    write("c.npy", &[3, 3], &[0., 1., 2., 3., 4., 5., 6., 7., 8.], Format::f64());
    write("slot.npy", &[2], &[2., 0.], Format::standard("i32"));
    write("w.npy", &[2, 3], &[1., 0., 10., 0., 1., 0.], Format::f64());
    for args in [["split", "f.system.moonlet", "-o", "parts"].as_slice(), &["run", "parts", "--inputs", "in", "--results", "out"]] {
        let o = Command::new(MOONLET).current_dir(&dir).args(args).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    }
    let made = npy::read(&file("out").join("f.npy"), &[3, 3], &Format::f64()).unwrap();
    // of row b: c[b, 2], c[b, 0], 10 c[b, 2], and c[b, k] added to it
    assert_eq!(made.data(), [2., 1., 22., 8., 7., 55., 14., 13., 88.]);
}

#[test]
fn a_norm_over_a_split_axis() {
    let model = "f(x : {t:7, h:6}, w : {h}):\n  n = rmsnorm(x, over=h)\n  y = n * w\n  return y\n";
    let has = ["h:6▹8/(node·chip)", "sumsq", "+node ^chip", "rmsnorm_apply", "trim"];
    check_model("norm", model, NODES, "  node,chip: h\n", &has);
    check_model("norm-levels", model, NODES, "  node: t\n  chip: h\n", &["t:7▹8/node", "h:6/chip", "group=chip op=sum"]);
}

/// Padded cells are 0 after every instruction, also where its formula gives something else for 0, so they can be summed.
#[test_case("silu", "silu(x)"; "silu")]
#[test_case("softmax", "softmax(x, over=t)"; "softmax over another axis")]
#[test_case("rmsnorm", "rmsnorm(x, over=t)"; "rmsnorm over another axis")]
#[test_case("rmsnorm-parts", "rmsnorm(softmax(x, over=t), over=h)"; "rmsnorm over the padded axis")]
#[test_case("rotate", "rotate_half(softmax(x, over=t), axis=t)"; "rotate_half")]
#[test_case("add", "x + b"; "sum with an axis that x alone has")]
fn sums_over_padding(name: &str, made: &str) {
    let model = format!("f(x : {{t:4, h:5}}, b : {{t}}):\n  a = {made}\n  c = a * a\n  return c *[h] rename(a, t -> u)\n");
    let model = if made.ends_with("+ b") { model } else { model.replace(", b : {t}", "") };
    check_model(&format!("sums-{name}"), &model, NODES, "  node,chip: h\n", &["h:5▹8/(node·chip)", "contract=h", "+node ^chip"]);
}

/// Padded cells are 0 also after an instruction that only the file and the backend know: `cosh` of 0 is 1.
#[test]
fn a_sum_over_padding_after_an_instruction_of_the_file() {
    let dir = folder("compile-sums-cosh");
    std::fs::write(dir.join("f.logical.moonlet"), "op cosh x{*} → {*}\n\nf(x : {t:4, h:5}):\n  a = cosh(x)\n  return rmsnorm(a, over=h) *[h] rename(a, t -> u)\n").unwrap();
    let mut backend = moonlet_cpu::kernels();
    let cosh = |c: &Compute, x: &[&Tensor]| c.fill_padding(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().iter().map(|x| x.cosh()).collect())]);
    backend.add_fn("cosh x{*} → {*}".parse::<moonlet::OpDef>().unwrap(), cosh).unwrap();
    let mut folder = None;
    let [divided, whole] = [(NODES, "  node,chip: h\n"), (ALONE, "")].map(|(topology, lines)| {
        std::fs::write(dir.join("g.topo.moonlet"), topology).unwrap();
        let place = dir.join("g.place.moonlet");
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        let (code, text, err) = compiles(&place, &[]);
        assert_eq!(code, 0, "{err}");
        let given = folder.get_or_insert_with(|| inputs(&dir, &text, 1).0);
        let programs = programs(&text);
        result(&programs, run_threads(&programs, &backend, given, |_, net| net))
    });
    assert_eq!(divided.shape(), whole.shape());
    for (y, want) in divided.data().iter().zip(whole.data()) {
        assert!((y - want).abs() <= 1e-5 * want.abs(), "{y} is not {want}");
    }
}

#[test]
fn cells_and_lines() {
    let model = "f(x : {t:7, h:5}, w : {h, k:6}, b : {k}):
  a = silu(x *[h] w)
  c = softmax(a + b, over=k)
  d = rotate_half(c * a, axis=k)
  return d + b
";
    check_model("cells-t", model, NODES, "  node,chip: t\n", &["t:7▹8/(node·chip)", "softmax", "rotate_half", "silu", "add"]);
    check_model("cells-h", model, NODES, "  node: t\n  chip: h\n", &["t:7▹8/node", "h:5▹6/chip"]);
}

const ATTENTION: &str = "attention(x, wq, wk, wv):
  q = x *[h] wq
  k = x *[h] wk
  v = x *[h] wv
  a = softmax(q *[d] rename(k, t -> src), over=src)
  return a *[src] rename(v, t -> src)

";

const HEADS: &str = "f(x : {t:8, h:4}, wq : {h, d:4}, wk : {h, d}, wv : {h, o:4}):\n  return attention(x, wq, wk, wv)\n";
const PADDED_HEADS: &str = "f(x : {t:6, h:4}, wq : {h, d:3}, wk : {h, d}, wv : {h, o:4}):\n  return attention(x, wq, wk, wv)\n";
const HEADS_IN_LAYERS: &str = "layer(x, wq, wk, wv, wo):
  return x + attention(x, wq, wk, wv) *[o] wo

f(x : {t:8, h:4}, wq : {n:3, h, d:4}, wk : {n, h, d}, wv : {n, h, o:4}, wo : {n, o, h}):
  return repeat layer over n (x ; wq, wk, wv, wo)
";

/// The compiler gathers a value whose pieces an instruction cannot read.
#[test_case(HEADS, "  chip: t\n", &["all_gather attention_a_src group=chip axis=src", "matmul attention_q[t/chip, d], attention_a_src.whole1[src, d]"]; "attention")]
#[test_case(PADDED_HEADS, "  node,chip: t\n", &["group=chip axis=src", "group=node axis=src", "trim"]; "attention over both levels with padding")]
#[test_case(HEADS, "  node: t\n  chip: h\n", &["group=node axis=src"]; "attention with an axis for each level")]
#[test_case(HEADS_IN_LAYERS, "  chip: t\n", &["ag2@1: all_gather", "axis=src"]; "attention in layers")]
#[test_case(HEADS_IN_LAYERS, "  node: n\n  chip: t\n", &["ag2@1: all_gather", "axis=src", ": send "]; "attention in layers on several nodes")]
#[test_case("f(x : {t:8, h:4}, w : {h, o:4}):\n  a = softmax(x, over=h)\n  b = softmax(a, over=t)\n  return b *[h] w\n", "  chip: t\n", &["all_gather a "]; "one axis and then the other")]
#[test_case("f(x : {t:8, m:4}, e : {m, h:8}, w : {h, o:4}):\n  p = softmax(x *[m] e, over=h)\n  return p *[h] w\n", "  node,chip: h\n", &["all_gather p_dot ", "matmul p[t, h/(node·chip)]"]; "only a piece is read afterwards")]
#[test_case("f(x : {t:7, h:6}, w : {t}):\n  a = silu(x)\n  b = a * w\n  return softmax(a, over=t) + rotate_half(b, axis=h) + b\n", "  node: x.t\n  chip: w.t\n", &["all_gather w ", "all_gather a "]; "the same axis over other levels")]
#[test_case("f(x : {t:8, h:6}, w : {h, o:8}):\n  return x *[h] w\n", "  chip: x.t, w.o\n", &["all_gather w "]; "both operands are divided")]
fn gathering_in_the_middle(model: &str, lines: &str, has: &[&str]) {
    let model = if model.contains("attention") { format!("{ATTENTION}{model}") } else { model.to_string() };
    check_model(&this_test(), &model, NODES, lines, has);
}

const SWAP: &str = "f(x : {t:8, h:6}, w : {h, o:4}):\n  a = softmax(x, over=h)\n  b = softmax(a, over=t)\n  return b *[h] w\n";
const LAYERS_THAT_SWAP: &str = "layer(x, w):\n  a = softmax(x, over=h) * w\n  b = softmax(a, over=t)\n  return x + b\n\nf(x : {t:8, h:6}, w : {n:3, h}):\n  y = repeat layer over n (x ; w)\n  return silu(y)\n";

/// Values that the placement divides again, or gathers.
#[test_case(SWAP, "  chip: t\n  a → chip: h\n", &["all_to_all a group=chip from=t to=h ", "softmax a.again1[t, h/chip]"]; "another axis")]
#[test_case(SWAP, "  node,chip: t\n  a → node,chip: h\n", &["a.whole1 axis=h 6→8", "softmax a.pad1[t, h/(node·chip)]"]; "with new padding")]
#[test_case(SWAP, "  node,chip: t\n  a → chip: h\n", &["a.whole1 : {t:8/node, h:6}", "softmax a.whole2[t, h/chip]"]; "over one of two levels")]
#[test_case(SWAP, "  node: h\n  chip: t\n  a, b → whole\n  x → node,chip: t\n", &["all_gather a.g"]; "several lines")]
#[test_case(SWAP, "  node,chip: t\n  a → chip: whole\n", &["all_gather a group=chip ", "a.whole1 : {t:8/node, h:6}"]; "whole over one of two levels")]
#[test_case("f(x : {t:8, h:6}):\n  a = silu(x)\n  return softmax(a, over=t)\n", "  node: h\n  chip: t\n  a → chip: whole\n", &["softmax a.whole1[t, h/node]"]; "whole over the chips, and the nodes divide another axis")]
#[test_case(&SWAP.replace("t:8", "t:5"), "  node,chip: t\n  a → chip: whole\n", &["all_gather a group=chip ", "a.whole1 : {t:5▹8/node, h:6}"]; "whole over one level, with padding")]
#[test_case(&SWAP.replace("t:8, h:6", "t:5, h:5"), "  node,chip: t\n  a → chip: h\n", &["pad a.whole1 axis=h 5→6 → a.pad1 : {t:5▹8/node, h:5▹6/chip}"]; "over one of two levels, and both axes have padding")]
#[test_case("f(x : {t:5, h:6}, y : {t, u:3}):\n  a = silu(x)\n  return a *[t] y\n", "  node,chip: x.t\n  a → chip: whole\n", &["all_gather a group=chip ", "all_gather a.whole1 group=node "]; "the padding that stays does not fit another value")]
#[test_case("f(h : {t:4, head:5, hd:2}, w : {hidden:10, o:2}):\n  return flatten(h, head, hd -> hidden) *[hidden] w\n", "  node: t\n  chip: head\n", &["hidden.whole1 : {t:4/node, hidden:10}"]; "more padding than the other value can get")]
#[test_case("f(h : {t:4, head:5, hd:2}, w : {hidden:10}):\n  return flatten(h, head, hd -> hidden) + w\n", "  chip: h.head, w.hidden\n", &["add hidden.whole1[t, hidden/chip], w[hidden/chip]"]; "the larger value has too much padding")]
#[test_case(SWAP, "  w → chip: o\n  chip: t\n", &["w[h, o/chip]", "f.s : {t:8, o:4/chip}"]; "an input that is whole")]
#[test_case(HEADS, "  chip: t\n  attention.k, attention.v → whole\n", &["all_gather attention_k ", "all_gather attention_v "]; "attention")]
#[test_case(HEADS_IN_LAYERS, "  node: n\n  chip: t\n  attention.k → whole\n", &["ag1@1: all_gather attention_k@1 ", ": send "]; "attention in layers on several nodes")]
#[test_case(LAYERS_THAT_SWAP, "  chip: t\n  layer.a → chip: h\n  layer.b → chip: t\n  y → chip: h\n", &["all_to_all a@1 ", "all_to_all b@1 "]; "in layers")]
#[test_case("f(x : {t:8, h:4}):\n  y = softmax(x, over=h)\n  return y\n", "  node,chip: t\n  y → chip: h\n", &["all_gather f.s ", "all_gather f.whole1 "]; "the result")]
fn changed_values(model: &str, lines: &str, has: &[&str]) {
    let model = if model.contains("attention") { format!("{ATTENTION}{model}") } else { model.to_string() };
    check_model(&this_test(), &model, NODES, lines, has);
}

/// That a value is gathered is told on standard error, and the program is the same with or without somebody who reads it.
#[test]
fn gathering_is_told() {
    let dir = folder("compile-gather-note");
    std::fs::write(dir.join("f.logical.moonlet"), "f(x : {t:8, h:4}):\n  a = softmax(x, over=t)\n  return a\n").unwrap();
    std::fs::write(dir.join("g.topo.moonlet"), NODES).unwrap();
    let place = dir.join("g.place.moonlet");
    let on = |lines: &str| {
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        let (code, out, err) = compiles(&place, &[]);
        assert_eq!(code, 0, "{err}");
        [out, err]
    };
    let [out, err] = on("  node,chip: t\n");
    assert!(out.starts_with("topology\n") && !out.contains("note"), "{out}");
    let (place, rest) = err.split_once(": note: ").unwrap();
    assert!(place.ends_with("f.logical.moonlet:2:7"), "{err}");
    assert_eq!(rest.trim_end(), "`t` of `x` is gathered over `chip`, `node`, because this step cannot read its pieces. Each `chip` receives 96 bytes and holds 128\n  | a = softmax(x, over=t)\n  |     ^\n  help: to write it in the placement: `x → whole`");
    // the line does the same, and then there is nothing to tell
    assert_eq!(on("  node,chip: t\n  x → whole\n"), [out, String::new()]);
    // nothing has to be gathered
    assert_eq!(on("  chip: h\n")[1], "");
}

/// The plan is the one of `a → whole`, and only the other line has something to tell.
#[test]
fn a_line_that_does_not_send_less_is_told() {
    let dir = folder("compile-again-note");
    std::fs::write(dir.join("f.logical.moonlet"), "f(x : {t:8, h:4}):\n  a = silu(x)\n  return a\n").unwrap();
    std::fs::write(dir.join("g.topo.moonlet"), NODES).unwrap();
    let place = dir.join("g.place.moonlet");
    let on = |line: &str| {
        std::fs::write(&place, format!("place f on G:\n  chip: t\n  {line}\n")).unwrap();
        compiles(&place, &[])
    };
    let (code, out, err) = on("a → chip: h");
    assert_eq!((code, err.split_once("g.place.moonlet:").unwrap().1.trim_end()), (0, "3:3: warning: `a` is gathered, because it is returned. Each `chip` receives 64 bytes and holds 128\n  | a → chip: h\n  | ^"));
    assert_eq!(on("a → whole"), (0, out, String::new()));
}

const LAYERS: &str = "g(x : {t:4, h:4}, s : {h, p:3}, w : {h, k:6}, v : {k, h}, r : {p, h}):
  a = x *[h] w
  b = a *[k] v
  c = b *[h] s
  return c *[p] r

f(x : {t, m:5}, e : {m, h}, c : {h, q:3}, d : {q, p}, w : {layer:5, h, k}, v : {layer, k, h}, r : {layer, p, h}, o : {h, n:7}):
  y = x *[m] e
  s = c *[q] d
  z = repeat g over layer (y ; s, w, v, r)
  return z *[h] o
";

/// The model multiplies every x with every y, for each i alone.
#[test_case("  node: i\n  chip: x\n", "i:5▹6/node"; "the common axis and one of the first")]
#[test_case("  node: y\n  chip: i\n", "i:5▹6/chip"; "one of the second and the common axis")]
#[test_case("  node: x\n  chip: y\n", "x:3▹4/node, y:4/chip"; "one of each")]
#[test_case("  node,chip: i\n", "i:5▹8/(node·chip)"; "only the common axis, and a device with nothing but padding")]
fn products_that_match_along_an_axis(lines: &str, has: &str) {
    let model = "f(a : {i:5, x:3}, b : {i, y:4}, c : {y, i}):\n  p = outer(silu(a), b)\n  return p * c + outer(a, c) * 0.5\n";
    check_model(&this_test(), model, NODES, lines, &["mul ", has]);
}

/// Groups of devices with their own layers: blocks of other sizes, several levels, a part of a level.
#[test]
fn divided_layers() {
    let six = "level chip device\nlevel node = chip × 6  nvswitch bw=900\n";
    check_model("layers", LAYERS, NODES, "  node: layer (1·4)\n  chip: k\n", &["ib:sd1@0: send", "group=chip op=sum"]);
    check_model("layers-digits", LAYERS, NODES, "  node,chip: layer\n", &["ib:sd2@1: send g@1 group=node·chip from=0·1 to=1·0"]);
    check_model("layers-part", LAYERS, six, "  chip: (layer:2 · h:3)\n", &["group=chip.a from=0 to=1"]);
    // two values go from layer to layer, and change places
    let two = "g(x : {t:4, h:4}, z : {t, h}, w : {h, k:6}, v : {k, h}):\n  a = x *[h] w\n  b = z *[h] w\n  return b *[k] v, a *[k] v\n\nf(x : {t, h}, c : {t, h}, w : {layer:4, h, k}, v : {layer, k, h}, o : {h, n:3}):\n  y, z = repeat g over layer (x, c ; w, v)\n  return z *[h] o\n";
    check_model("layers-written-out", two, NODES, "  node: layer\n  chip: h\n", &["send", "group=node from=0 to=1"]);
}

/// A loop over layers computes what the layers do, also with a loop on each node. The layers here are three small products each.
#[test_case("loop", "  chip: k\n", 1; "one loop")]
#[test_case("loop-nodes", "  node: layer (1·4)\n  chip: k\n", 2; "a loop for each node")]
fn layers_in_a_loop(name: &str, lines: &str, loops: usize) {
    let dir = folder(&format!("compile-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), LAYERS).unwrap();
    let place = |file: &str, topology: &str, lines: &str| {
        std::fs::write(dir.join(format!("{file}.topo.moonlet")), topology).unwrap();
        let place = dir.join(format!("{file}.place.moonlet"));
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        place
    };
    let text = compile_with(&["--loops"], &place("many", NODES, lines));
    assert_eq!(text.matches(": loop l:").count(), loops, "{text}");
    // the reference has no loop, so a mistake in how they are written out cannot be on both sides
    same(&dir, &compile(&place("one", ALONE, "")), &text);
}

/// The systems of the tests of the compiler, on up to 18 devices.
#[test]
fn the_products_of_the_compiler() {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests");
    let dir = folder("compile-products");
    let model = std::fs::read_to_string(from.join("logical/product.logical.moonlet")).unwrap();
    std::fs::write(dir.join("product.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("one.topo.moonlet"), ALONE).unwrap();
    let place = dir.join("one.place.moonlet");
    std::fs::write(&place, "place product on G:\n").unwrap();
    let whole = compile(&place);
    for name in ["digits", "digits-back", "padded", "stages", "product-ffn", "product-hidden"] {
        same(&dir, &whole, &std::fs::read_to_string(from.join(format!("systems/{name}.system.moonlet"))).unwrap());
    }
}

/// Both parts of the chips have two, so only their names tell them apart.
#[test_case(PAIRS, "  chip: (kv · g)\n", "split chip = chip.a:2 × chip.b:2"; "one level")]
#[test_case(PAIRS, "  chip: (g · kv)\n", "g:2/chip.a"; "the other axis outside")]
#[test_case("level chip device\nlevel node = chip × 8  nvswitch bw=900\n", "  chip: (kv · g · t)\n", "t:2/chip.c"; "three parts")]
fn parts_of_the_same_size(topology: &str, lines: &str, has: &str) {
    let model = "f(x : {t:2, h:5}, q : {h, kv:2, g:2}, k : {h, kv}, v : {g}, o : {kv, h}):
  a = (x *[h] q) * (x *[h] k)
  s = a *[g] v
  return s *[kv] o
";
    check_model(&this_test(), model, topology, lines, &[has, "all_reduce"]);
}

/// Layers in layers: the same as with the inner ones written out in the model.
#[test_case("  node: t\n  chip: h\n", "u_l1@3 : {h:6/chip}"; "the axes of the values are divided")]
#[test_case("  node: n\n  chip: t\n", "ib:sd1@1: send"; "the outer layers are divided")]
fn layers_in_layers(lines: &str, has: &str) {
    let model = "inner(x, w):
  return silu(x * w) + w

outer(x, v, u, g):
  y = repeat inner over m (x ; v)
  z = repeat inner over m (y ; u)
  return z * (u *[m] g)

f(x : {t:4, h:6}, v : {m:2, h}, u : {n:4, m, h}, g : {n, m}):
  y = repeat outer over n (x ; v, u, g)
  return silu(y)
";
    let written_out = "inner(x, w):
  return silu(x * w) + w

outer(x, v, u, g):
  return inner(inner(inner(inner(x, v[m=0]), v[m=1]), u[m=0]), u[m=1]) * (u *[m] g)

f(x : {t:4, h:6}, v : {m:2, h}, u : {n:4, m, h}, g : {n, m}):
  y = repeat outer over n (x ; v, u, g)
  return silu(y)
";
    check_model(&this_test(), model, NODES, lines, &[has]);
    let dir = folder(&format!("compile-{}-written-out", this_test()));
    let on = |model: &str| {
        std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
        std::fs::write(dir.join("one.topo.moonlet"), ALONE).unwrap();
        let place = dir.join("one.place.moonlet");
        std::fs::write(&place, "place f on G:\n").unwrap();
        compile(&place)
    };
    same(&dir, &on(written_out), &on(model));
}

/// A state that goes from token to token, and what each token reads of it: the same as with every token written out in the model.
#[test_case("  chip: h\n", "axis=tok index=2"; "no token waits for another device")]
#[test_case("  node: d\n  chip: h\n", "join "; "two axes")]
fn a_state_for_each_token(lines: &str, has: &str) {
    let step = "step(S, k, v):
  S = S + outer(k, v - S *[d] k)
  return S, (S *[d] k) * 2

f(k : {tok:3, h:6, d:4}, v : {tok, h}, S : {h, d}):
  q = silu(k)
  u = v * 3
";
    let model = format!("{step}  last, all = repeat step over tok (S ; q, u)\n  y = all * v\n  return last, y\n");
    let written_out = format!("{step}  S0, a = step(S, q[tok=0], u[tok=0])
  S1, b = step(S0, q[tok=1], u[tok=1])
  last, c = step(S1, q[tok=2], u[tok=2])
  one = convert(position(e) + 1, to=f32)
  y = join(outer(one, a), outer(one, b), outer(one, c), e, e, e -> tok) * v
  return last, y
");
    check_model(&this_test(), &model, NODES, lines, &[has]);
    let dir = folder(&format!("compile-{}-written-out", this_test()));
    let on = |model: &str| {
        std::fs::write(dir.join("f.logical.moonlet"), format!("dim e:1\n\n{model}")).unwrap();
        std::fs::write(dir.join("one.topo.moonlet"), ALONE).unwrap();
        let place = dir.join("one.place.moonlet");
        std::fs::write(&place, "place f on G:\n").unwrap();
        compile(&place)
    };
    same(&dir, &on(&written_out), &on(&model));
}

const STEP: &str = "step(x, w):\n  return silu(x) * w\n\n";
const OUTER: &str = "outer(x, v):\n  return repeat step over b (x ; v)\n\n";

/// Layers on two nodes that need all of `m`, of which every chip has a piece. Both nodes have `m`, so all devices gather it, once.
#[test_case("return repeat g over layer (x ; w, m)", "  nvswitch:ag1: all_gather m group=chip"; "an input")]
#[test_case("return repeat g over layer (x ; w, m * 2)", "  nvswitch:ag1: all_gather mul group=chip"; "what is computed before the layers")]
#[test_case("y = repeat cells over layer (m ; w)\n  return repeat g over layer (x ; w, y)", "all_gather cells@3.to0 group=chip"; "what a layer made, which each node gathers in its layers")]
#[test_case("y = repeat cells over layer (m ; w)\n  return repeat g over layer (x ; w, y * 2)", "all_gather mul.to0 group=chip"; "what is computed from a layer")]
#[test_case("y = repeat cells over layer[0..1] (m ; w)\n  return repeat g over layer (x ; w, y)", "all_gather y.to1 group=chip"; "what a layer made that is written out")]
#[test_case("y = repeat g over layer[0..1] (x ; w, m)\n  return repeat pieces over layer[2..3] (y ; w, m)", "  nvswitch:ag1: all_gather m group=chip"; "layers that are written out, of which some read the pieces")]
fn layers_that_gather_what_all_of_them_read(lines: &str, has: &str) {
    let others = [("repeat pieces", "pieces(x, w, m):\n  return x * w + sum(m, over=k)\n\n"), ("repeat cells", "cells(x, w):\n  return x * w\n\n")];
    let others: String = others.iter().filter(|(call, _)| lines.contains(call)).map(|o| o.1).collect();
    let model = format!("g(x, w, m):\n  return x * w + (rename(x, h -> k) *[k] m)\n\n{others}f(x : {{t:4, h:4}}, w : {{layer:4, h}}, m : {{k:4, h}}):\n  {lines}\n");
    check_model(&this_test(), &model, NODES, "  node: layer\n  chip: h\n", &[has]);
}

/// Each layer of a weight in a group is one file with one name, `p_b@1`, whether its layers stay together, are written out, or both.
#[test_case("return repeat g over layer (x ; w, p)", 4; "all layers")]
#[test_case("return repeat g over layer[1..3] (x ; w, p)", 3; "some layers")]
#[test_case("y = repeat g over layer (x ; w, p)\n  return repeat g over layer[1..2] (y ; w, p)", 4; "all layers, and some of them again")]
#[test_case("y = repeat g over layer[1..2] (x ; w, p)\n  return repeat g over layer (y ; w, p)", 4; "some layers, and then all")]
fn files_of_a_group(lines: &str, files: usize) {
    let model = format!("params P:\n  b : {{h}}\n\ng(x, w, p):\n  return x * w + p.b\n\nf(x : {{t:4, h:6}}, w : {{layer:4, h}}, p : P over layer):\n  {lines}\n");
    let dir = folder(&format!("compile-{}", this_test()));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("f.topo.moonlet"), NODES).unwrap();
    let place = dir.join("f.place.moonlet");
    // 6 is not a multiple of 4, so an entry is padded too
    for divided in ["", "  chip: h\n", "  node: layer\n  chip: h\n"] {
        std::fs::write(&place, format!("place f on G:\n{divided}")).unwrap();
        for options in [&[][..], &["--loops"]] {
            let (code, system, err) = compiles(&place, options);
            assert_eq!(code, 0, "{err}");
            let own: Vec<&str> = system.lines().filter_map(|l| l.split_once(": load p_b")?.1.split(' ').next()).collect();
            // in a loop, one line loads those of all rounds
            let kept = own.contains(&"@l");
            assert!(!system.contains("p_b_l") && (kept || own.len() == files), "{divided}{options:?}\n{system}");
            assert_eq!(kept, !options.is_empty() && lines.starts_with("return repeat g over layer ("), "{system}");
        }
    }
}

/// Layers that are written out read an input along both axes. The weights in a group have the files that they have in
/// [`files_of_layers_in_layers`].
#[test_case("layer, sub", "over layer (x ; w, u, p)", "  node: layer\n  chip: h\n", &["load u[layer:3=2, sub:2=1, h] ← ext → u_l2_l1 : {h:4/chip} f32 @node:1", "load p_b_l1@2 "]; "all layers")]
#[test_case("sub, layer", "over layer[1..2] (x ; w, u, p)", "  node: layer\n  chip: t\n", &["load u[sub:2=0, layer:3=2, h] ← ext → u_l2_l0 : {h:4} f32 ^chip @node:1", "load p_b_l0@1 "]; "some layers")]
#[test_case("layer, sub", "over layer (x ; w, u, p)", "  chip: h\n", &["load u[layer:3=0, sub:2=0, h] ", "load p_b_l1@0 "]; "layers on all nodes")]
fn layers_in_layers_that_are_written_out(axes: &str, repeat: &str, lines: &str, has: &[&str]) {
    let model = format!("dim layer:3, sub:2\n\nparams P:\n  b : {{sub:2, h}}\n\ninner(x, u, b):\n  return x * u + b\n\nstep(x, w, u, p : P):\n  y = repeat inner over sub (x ; u, p.b)\n  return y, y * w\n\nf(x : {{t:4, h:4}}, w : {{layer, h}}, u : {{{axes}, h}}, p : P over layer):\n  y, all = repeat step {repeat}\n  return y + all[layer=2]\n");
    check_model(&this_test(), &model, NODES, lines, has);
    // the number of a file is the outer layer, and a loop over the inner ones cannot have that as its round
    let place = folder(&format!("compile-{}-loops", this_test())).join("f.place.moonlet");
    for (file, text) in [("f.logical", &model), ("f.topo", &NODES.to_string()), ("f.place", &format!("place f on G:\n{lines}"))] {
        std::fs::write(place.with_file_name(format!("{file}.moonlet")), text).unwrap();
    }
    let (code, system, err) = compiles(&place, &["--loops"]);
    assert!(code == 0 && !system.contains("load p_b_l1@l") | system.contains("loop l:3") && !system.contains("load p_b_l2"), "{err}{system}");
}

/// Layers in layers of a weight in a group: the outer layer is the number after `@`, and the inner one is in the name.
#[test_case("params P:\n  b : {layer:3, sub:2, h}\n", "p : P", "p.b", "p_b"; "a weight with both axes")]
#[test_case("params P:\n  b : {sub:2, h}\n", "p : P over layer", "p.b", "p_b"; "a group for each outer layer")]
#[test_case("params Q:\n  b : {h}\n\nparams P:\n  s : Q over sub\n", "p : P over layer", "p.s.b", "p_s_b"; "a group in a group")]
fn files_of_layers_in_layers(group: &str, input: &str, weight: &str, file: &str) {
    let model = format!("dim layer:3, sub:2\n\n{group}\ninner(x, b):\n  return x * b + x\n\nouter(x, b):\n  return repeat inner over sub (x ; b)\n\nf(x : {{t:4, h:4}}, {input}):\n  return repeat outer over layer (x ; {weight})\n");
    let own: Vec<String> = (0..2).flat_map(|sub| (0..3).map(move |l| format!("load {file}_l{sub}@{l} "))).collect();
    check_model(&this_test(), &model, NODES, "  chip: h\n", &own.iter().map(|n| n.as_str()).collect::<Vec<_>>());
}

/// The same model with other placements has the same result, also by name, so that the files can be compared.
#[test_case("", "net(x : {t:4, h:6}, v : {a:4, h}):\n  return repeat step over a (x ; v)\n", "a"; "one repeat")]
#[test_case(OUTER, "net(x : {t:4, h:6}, v : {a:4, b:2, h}):\n  return repeat outer over a (x ; v)\n", "a"; "layers in layers")]
#[test_case(OUTER, "net(x : {t:4, h:6}, v : {b:4, h}):\n  return outer(x, v)\n", "b"; "layers of a function that is called")]
fn placements_of_layers(outer: &str, model: &str, layer: &str) {
    let dir = folder(&format!("compile-{}", this_test()));
    std::fs::write(dir.join("f.logical.moonlet"), format!("{STEP}{outer}{model}")).unwrap();
    std::fs::write(dir.join("f.topo.moonlet"), NODES).unwrap();
    let on = |lines: &str| {
        let place = dir.join("f.place.moonlet");
        std::fs::write(&place, format!("place net on G:\n{lines}")).unwrap();
        compile(&place)
    };
    let whole = on("");
    for (lines, sends) in [("  chip: h\n".to_string(), false), ("  node: t\n".to_string(), false), (format!("  node: {layer}\n"), true), (format!("  node: {layer}\n  chip: h\n"), true)] {
        let divided = on(&lines);
        assert_eq!(divided.contains(": send "), sends, "{divided}");
        same(&dir, &whole, &divided);
    }
}

/// Layers of a group that are called one by one are not divided. The plan is the one without the line, and `moonlet compile` says where the line is.
#[test]
fn layers_that_no_line_divides() {
    let dir = folder(&this_test());
    let model = "dim n:2\n\nparams P:\n  w : {h}\n\ng(x, p):\n  return x * p.w\n\nf(x : {t:8, h:4}, p : P over n):\n  return g(g(x, p[n=0]), p[n=1])\n";
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("two.topo.moonlet"), NODES).unwrap();
    let place = dir.join("f.place.moonlet");
    let on = |lines: &str| {
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        compiles(&place, &[])
    };
    let (code, plan, err) = on("  chip: h\n  node: n\n");
    assert!(code == 0 && err.contains("f.place.moonlet:3:9: warning: the entries of `n` are read one by one, by their numbers, so this changes nothing"), "{err}");
    assert_eq!(on("  chip: h\n"), (0, plan, String::new()));
}

/// Only what is placed needs all sizes. A missing one is said once, and not as a warning too.
#[test_case(&["compile"], "{t, h:4}", false; "compile")]
#[test_case(&["show"], "{t, h:4}", false; "show")]
#[test_case(&["compile", "--stop-after", "flatten"], "{t, h:4}", true; "only the model")]
#[test_case(&["compile"], "{t:8, h:4}", true; "in another function")]
fn an_axis_without_a_size(args: &[&str], shape: &str, good: bool) {
    let dir = folder(&format!("compile-size-{}-{good}-{}", args.join("").replace('-', ""), shape.len()));
    std::fs::write(dir.join("f.logical.moonlet"), format!("part(y : {{s, h}}):\n  return silu(y)\n\nf(x : {shape}):\n  return silu(x)\n")).unwrap();
    std::fs::write(dir.join("one.topo.moonlet"), ALONE).unwrap();
    let place = dir.join("f.place.moonlet");
    std::fs::write(&place, "place f on G:\n").unwrap();
    let o = Command::new(MOONLET).args(args).args(three(&place)).output().unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!((o.status.success(), o.stdout.is_empty()), (good, !good), "{err}");
    if good {
        assert!(err.contains("warning: the size of the axis `s` is not known"), "{err}");
    } else {
        assert!(err.contains("f.logical.moonlet:4:3: the axis `t` of `x` has no size, so `f` cannot be compiled") && !err.contains("warning"), "{err}");
    }
}

/// Layers that give several values, or read entries of what is computed, are one loop with `--loops`. The reference has none.
#[test_case("g(s, x):\n  s = s * x\n  return s, s", "  a, b = repeat g over tok (s ; x * 1)\n  return a, b\n", 1; "one value for the next layer and the outside")]
#[test_case("g(a, b, x):\n  return b, a * x, b + x", "  a, b, c = repeat g over tok (s, w ; x * 1)\n  return a, b, c\n", 1; "two values that change places")]
#[test_case("g(a, x):\n  return a, a * x", "  a, c = repeat g over tok (s * 1 ; x * 1)\n  return a, c\n", 1; "a value that stays")]
#[test_case("g(a, x, w):\n  return w, a * x, x, w", "  a, c, d, e = repeat g over tok (s ; x * 1, w)\n  a = a * 1\n  return a, c, d, e\n", 1; "layers that give back what they get")]
#[test_case("g(a, x):\n  a = a * x\n  return a, convert(a, to=bf16), position(h) * 2", "  a, c, i = repeat g over tok (s ; x * 1)\n  c = convert(c, to=f32)\n  i = convert(i, to=f32)\n  return a, c, i\n", 1; "other element types")]
#[test_case("g(a, x):\n  a = a * x\n  return a, exp(a), silu(a)", "  _a, c, e = repeat g over tok (s ; x * 1)\n  return e\n", 1; "only one result is read")]
#[test_case("g(a, x):\n  a = a * x\n  return a, exp(a)", "  a, c = repeat g over tok (s ; x * 1)\n  e, y = repeat g over tok (a ; c)\n  z = c[tok=2]\n  return e, y, z\n", 2; "a loop after a loop, and one entry")]
#[test_case("g(a, x):\n  return a * x", "  return repeat g over tok (s ; x * 1)\n", 1; "one value and entries that are computed")]
#[test_case("g(a, b):\n  return a * b, a + b", "  a, b = repeat g over tok (s, w ;)\n  return a, b\n", 1; "nothing that depends on the number of the layer")]
#[test_case("k(a, x):\n  return a * x\ng(a, x):\n  a = repeat k over d (a ; x)\n  return a, exp(a)", "  a, c = repeat g over tok (s ; x * 1)\n  return a, c\n", 1; "layers inside of a layer")]
#[test_case("g(count, x):\n  s = count * x\n  s_in = s + x\n  return s_in, s", "  last = x * 1\n  ones = x * 2\n  a, c = repeat g over tok (s ; last)\n  e = ones * c\n  return a, e\n", 1; "names that a loop uses itself")]
#[test_case("g(a, x):\n  a = a * x\n  return a, outer(a, convert(position(tok), to=f32))", "  a, c = repeat g over tok (s ; x * 1)\n  y = c[tok=1]\n  return a, y\n", 0; "results that are no tensor")]
#[test_case("k(a, x):\n  return a * x\ng(a, w, x):\n  a = repeat k over d (a ; w)\n  return a, a * x", "  a, c = repeat g over tok (s ; v, x * 1)\n  return a, c\n", 1; "entries of an input for layers in a layer")]
#[test_case("g(a, x):\n  a = a * x\n  return a, exp(a)", "  a, c = repeat g over tok (s ; x)\n  return a, c\n", 1; "entries of an input")]
#[test_case("g(a, x):\n  a = a + rename(x, h -> k)\n  return a, exp(a)", "  z = convert(position(k), to=f32)\n  a, c = repeat g over tok (z ; x * 1)\n  return a, c\n", 0; "divided only after the first layer")]
fn layers_that_have_to_be_a_loop(functions: &str, lines: &str, loops: usize) {
    let dir = folder(&this_test());
    let model = format!("dim tok:4, h:3, k:3, d:2\n{functions}\nf(x : {{tok, h}}, s : {{h}}, w : {{h}}, v : {{d, h}}):\n{lines}");
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    let place = |file: &str, topology: &str, lines: &str| {
        std::fs::write(dir.join(format!("{file}.topo.moonlet")), topology).unwrap();
        let place = dir.join(format!("{file}.place.moonlet"));
        std::fs::write(&place, format!("place f on G:\n{lines}")).unwrap();
        place
    };
    let whole = compile(&place("one", ALONE, ""));
    let text = compile_with(&["--loops"], &place("many", NODES, "  chip: h\n"));
    assert_eq!(text.matches(": loop l:").count(), loops, "{text}");
    same(&dir, &whole, &text);
}

/// What `--loops` says about layers that are written one by one all the same.
#[test_case(4, "x", "chip: h", "f.place.moonlet: warning: layers are written one by one and not as a loop: what `g` returns for the next layer has `k:4/chip` instead of `k:4`"; "an input that is divided after the first layer")]
#[test_case(4, "p.x", "chip: h", "f.logical.moonlet:9:10: warning: the layers of `g` are written one by one and not as a loop: `p_x` is an input of which single entries are read"; "a weight")]
#[test_case(4, "x * 1", "chip: h", "f.place.moonlet: warning: layers are written one by one and not as a loop: what `g` returns for the next layer has `k:4/chip` instead of `k:4`"; "divided after the first layer")]
#[test_case(1, "x * 1", "chip: h", ""; "one layer is no loop")]
fn why_there_is_no_loop(tok: usize, x: &str, line: &str, why: &str) {
    let weight = x.starts_with("p.");
    let dir = folder(&this_test());
    std::fs::write(dir.join("f.logical.moonlet"), format!("{}dim tok:{tok}, h:4, k:4\ng(a, x):\n  a = a + rename(x, h -> k)\n  return a, exp(a)\nf({}):\n  z = convert(position(k), to=f32)\n  a, c = repeat g over tok (z ; {x})\n  return a, c\n", if weight { "params W:\n  x : {tok, h}\n" } else { "" }, if weight { "p : W" } else { "x : {tok, h}" })).unwrap();
    std::fs::write(dir.join("g.topo.moonlet"), NODES).unwrap();
    let place = dir.join("f.place.moonlet");
    std::fs::write(&place, format!("place f on G:\n  {line}\n")).unwrap();
    let (code, out, err) = compiles(&place, &["--loops"]);
    assert_eq!((code, out.contains(": loop ")), (0, false), "{err}");
    assert!(err.contains(why) && err.is_empty() == why.is_empty(), "{err}");
    // and nothing else is different
    assert_eq!(out, compile(&place));
}

/// A mistake in the placement is told once, as without `--loops`; and a loop can be compiled that has too many rounds to be compared.
#[test]
fn loops_that_cannot_be_compared() {
    let dir = folder(&this_test());
    let place = dir.join("f.place.moonlet");
    let compiled = |tok: usize, line: &str, options: &[&str]| {
        std::fs::write(dir.join("f.logical.moonlet"), format!("dim tok:{tok}, h:4\ng(a, x):\n  a = a + x\n  return a, exp(a)\nf(x : {{tok, h}}, s : {{h}}):\n  a, c = repeat g over tok (s ; x * 1)\n  return a, c\n")).unwrap();
        std::fs::write(dir.join("g.topo.moonlet"), NODES).unwrap();
        std::fs::write(&place, format!("place f on G:\n  {line}\n")).unwrap();
        compiles(&place, options)
    };
    let (with, without) = (compiled(4, "chip: tok", &["--loops"]), compiled(4, "chip: tok", &[]));
    assert_eq!((with.0, &with), (1, &without));
    for (tok, why) in [(20_000, "without loops, the program would have more than 100000 instructions"), (200_000, "which cannot be written out: ")] {
        let (code, out, err) = compiled(tok, "chip: h", &["--loops"]);
        assert!(code == 0 && out.contains(&format!(": loop l:{tok} carry ")) && err.contains("warning: the result was not compared with the model") && err.contains(why), "{err}");
    }
}
