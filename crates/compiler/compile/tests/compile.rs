//! From three texts to the text of a system.

mod common;
use common::changes::Random;
use common::*;
use moonlet::System;
use moonlet::ops::{ForTools, InParts, Instructions};
use moonlet_compile::{Context, Failure, Flat, Ir, IrError, Pass, Pipeline, PipelineError, Mistake, Problem};
use moonlet_logical::{flatten, File, Options};
use std::path::Path;
use std::sync::Arc;
use test_case::test_case;

/// Context and model of a placement file.
fn read(file: &Path) -> (Context, Flat) {
    let place = text(file);
    let [model, machine] = files_of(file.parent().unwrap(), &place);
    (Context::new(place.parse().unwrap(), topology(&machine)), flat(&model))
}

fn four_chips(model: &str, lines: &str) -> (Context, Flat) {
    let t = topology("level chip device\nlevel node = chip × 4  nvswitch bw=900\n");
    (Context::new(format!("place f on G:\n{lines}").parse().unwrap(), t), flat(model))
}

fn system((cx, model): (Context, Flat)) -> System {
    match Pipeline::standard().run(&cx, model, None).unwrap_or_else(|e| panic!("{e}")).ir {
        Ir::System(s) => s,
        other => panic!("{other}"),
    }
}

/// Why it is not compiled.
fn refused((cx, model): (Context, Flat)) -> String {
    match Pipeline::standard().run(&cx, model, None) {
        Err(Failure::Problems { problems, .. }) => problems.iter().map(|p| p.problem.message.clone()).collect::<Vec<_>>().join("\n"),
        Err(e) => panic!("{e}"),
        Ok(done) => panic!("{}", done.ir),
    }
}

/// The products are also run, one process per device, and compared with the undivided one: `moonlet-tools/tests/compile.rs`.
#[test]
fn whole_systems() {
    let all = placements(&root().join("tests/systems"));
    assert_eq!(all.len(), 10);
    for p in all {
        let want = text(Path::new(&p.to_str().unwrap().replace(".place.moonlet", ".system.moonlet")));
        assert!(system(read(&p)).to_string() == want, "{}", p.display());
    }
}

/// The names of devices, levels and links mean nothing: with others, the compiler writes the same system with those names.
#[test]
fn names_of_the_machine_mean_nothing() {
    // every word of a text that is one of the names
    let renamed = |text: &str, names: &[(&str, &str)]| -> String {
        let words = text.split_inclusive(|c: char| !c.is_alphanumeric() && c != '_');
        words.map(|w| {
            let end = w.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '_').len();
            names.iter().find(|(old, _)| *old == &w[..end]).map_or(w.to_string(), |(_, new)| format!("{new}{}", &w[end..]))
        }).collect()
    };
    let lines = |t: &str| t.lines().map(String::from).collect::<std::collections::BTreeSet<_>>();
    let levels = [("chip", "core"), ("node", "board"), ("pod", "shelf"), ("rack", "hall")];
    // The canonical order of lines goes by the names of the links (SPEC 1.2). So only names in the same alphabetical order
    // promise the same bytes; with others, the lines are the same, but can stand in another order.
    let same_order = [("ib", "bus"), ("nvlink", "cable"), ("nvswitch", "fabric"), ("pcie", "lane")];
    let other_order = [("ib", "lane"), ("nvlink", "fabric"), ("nvswitch", "cable"), ("pcie", "bus")];
    for file in placements(&root().join("tests/systems")) {
        let (_, model) = read(&file);
        let place = text(&file);
        let [_, machine] = files_of(file.parent().unwrap(), &place);
        let want = text(Path::new(&file.to_str().unwrap().replace(".place.moonlet", ".system.moonlet")));
        for links in [same_order, other_order] {
            let names = [levels, links].concat();
            let cx = Context::new(renamed(&place, &names).parse().unwrap(), topology(&renamed(&machine, &names)));
            let (got, want) = (system((cx, model.clone())).to_string(), renamed(&want, &names));
            assert!(got.contains("core:ld1") && !got.contains("chip"), "{got}");
            assert!(lines(&got) == lines(&want) && (links != same_order || got == want), "{}:\n{got}", file.display());
        }
    }
}

#[test]
fn threads_change_nothing() {
    let dir = root().join("tests/systems");
    let axes = ["kv", "ffn", "vocab", "(kv · g)", "(kv:2 · g)", "g", "hd"];
    let set = crate::lines;
    let mut r = Random(5);
    let mut systems = 0;
    let mut stops = 0;
    for k in 0..150 {
        let (mut cx, model) = read(&dir.join("layers-ffn.place.moonlet"));
        let lines: String = (0..1 + r.below(3)).map(|_| format!("  chip: {}\n", axes[r.below(axes.len())])).collect();
        cx.placement = format!("place model on G:\n{lines}").parse().unwrap();
        cx.topology = topology(&format!("level chip device\nlevel node = chip × {}  switch\n", [2, 3, 4, 8, 16][r.below(5)]));
        if r.below(2) == 0 {
            let both = ["node,chip: ffn\n  ffn → (chip·node)", "node,chip: ffn", "node: ffn\n  chip: kv", "node: kv\n  chip: ffn", "node: layer\n  chip: ffn", "chip: layer\n  node: hd"][r.below(6)];
            cx.placement = format!("place model on G:\n  {both}\n").parse().unwrap();
            cx.topology = topology(&format!("level chip device\nlevel node = chip × {}  switch\nlevel pod = node × {}  ib\n", 2 + r.below(3), 2 + r.below(2)));
        }
        let mut run = |threads, loops| {
            (cx.threads, cx.loops) = (threads, loops);
            match Pipeline::standard().run(&cx, model.clone(), None) {
                Ok(done) => Ok(done.ir.to_string()),
                Err(Failure::Problems { problems, .. }) => Err(problems.iter().map(|m| m.show(("p", ""), ("m", ""))).collect::<String>()),
                Err(e) => panic!("{k}: {lines}{e}"),
            }
        };
        let one = run(1, false);
        assert!(one == run(4, false) && one == run(4, false), "{lines}");
        let loops = run(1, true);
        assert!(loops == run(4, true), "{lines}");
        match (&one, &loops) {
            (Ok(a), Ok(b)) => assert_eq!(set(&System::parse("loops", b).unwrap().unroll().unwrap()), set(&System::parse("layers", a).unwrap()), "{lines}"),
            _ => assert_eq!(one, loops, "{lines}"),
        }
        *if one.is_ok() { &mut systems } else { &mut stops } += 1;
    }
    assert!(systems > 40 && stops > 40, "{systems} systems, {stops} stops");
}

/// The lines of a system without loops, in any order: with a loop, the inputs of a layer are loaded next to it.
fn lines(s: &System) -> std::collections::BTreeSet<String> {
    s.to_string().lines().map(String::from).collect()
}

/// Layers in a loop are the same lines as layers one by one, once the loop is written out.
#[test]
fn loops_written_out_are_the_layers() {
    for p in placements(&root().join("tests/systems")) {
        let (mut cx, model) = read(&p);
        let one_by_one = system((cx.clone(), model.clone()));
        cx.loops = true;
        let loops = system((cx, model));
        let layers = ["layers-ffn", "layers-heads", "pipeline"].iter().any(|n| p.to_string_lossy().contains(n));
        assert_eq!(loops.to_string().contains(": loop l:"), layers, "{}", p.display());
        assert!(layers || loops == one_by_one, "{}", p.display());
        assert_eq!(lines(&loops.unroll().unwrap()), lines(&one_by_one), "{}", p.display());
    }
}

/// A node that computes several layers has one loop, and the value goes from loop to loop with a `send`.
#[test]
fn a_loop_for_every_node() {
    let (mut cx, model) = read(&root().join("tests/systems/pipeline.place.moonlet"));
    cx.loops = true;
    let s = system((cx, model)).to_string();
    let mut at = 0;
    for part in [
        "chip:lp1: loop l:1 carry x@l=embed → residual2@0 : {tok:4, hidden:16} f32 ^chip @node:0  after(nvswitch:ar1, chip:ld3, chip:ld4)",
        "yield residual2@l\n  ib:sd1@0: send residual2@0 group=node",
        "chip:lp2: loop l:1..2 carry x@l=residual2@0.to1 → residual2@2 : {tok:4, hidden:16} f32 ^chip @node:1  after(ib:sd1@0, chip:ld3, chip:ld4)",
    ] {
        at += s[at..].find(part).unwrap_or_else(|| panic!("no {part}\n{s}"));
    }
}

/// Names of the model that would be in the way: a level `l`, and an input that is called like what goes from layer to layer.
#[test]
fn names_in_a_loop() {
    let model = "g(x : {t:8}, w : {t}):\n  return x * w\n\nf(y : {t:8}, x : {layer:2, t}):\n  return repeat g over layer (y ; x)\n";
    let t = topology("level chip device\nlevel l = chip × 2  nvswitch bw=900\nlevel pod = l × 2  ib bw=50\n");
    let mut cx = Context::new("place f on G:\n  l: t\n".parse().unwrap(), t);
    let one_by_one = system((cx.clone(), flat(model)));
    cx.loops = true;
    let loops = system((cx, flat(model)));
    assert!(loops.to_string().contains(": loop l_2:2 carry x_in@l_2=y → "), "{loops}");
    assert_eq!(lines(&loops.unroll().unwrap()), lines(&one_by_one));
}

/// What `flatten` makes with its option `loops`.
fn flat_with_loops(model: &str) -> Flat {
    flatten(&File::parse(model).unwrap(), Options { loops: true, ..Options::default() }).unwrap().0
}

const TOKENS: &str = "m(x, u):\n  return x * u\n\ng(s, x, w):\n  s = s * x + w\n  return s, silu(s)\n\nf(x : {tok:3, t:8}, s : {t}, w : {t}, u : {layer:4, t}):\n  s = repeat m over layer (s ; u)\n  y, all = repeat g over tok (s ; x * 2, w)\n  return y, all\n";

/// Layers that have to be a loop are one also if nobody asks for other loops, for any number of threads. The devices that have the state do
/// all rounds.
#[test]
fn layers_that_are_always_a_loop() {
    let t = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let mut cx = Context::new("place f on G:\n  node: layer\n  chip: t\n".parse().unwrap(), t);
    let one = system((cx.clone(), flat_with_loops(TOKENS)));
    let text = one.to_string();
    let line = text.lines().find(|l| l.contains(": loop ")).unwrap_or_else(|| panic!("{text}"));
    assert_eq!(text.matches(": loop ").count(), 1, "{text}");
    assert!(line.contains(" l:3 carry s@l=") && line.contains("@node:1, ") && one.verify().unwrap().violations.is_empty(), "{text}");
    cx.threads = 4;
    assert_eq!(system((cx.clone(), flat_with_loops(TOKENS))).to_string(), text);
    cx.loops = true;
    assert_eq!(system((cx, flat_with_loops(TOKENS))).to_string().matches(": loop ").count(), 3);
}

/// Only what somebody reads is made for all rounds, and each element type has its ones once. Numbers need no other ones.
#[test_case("y, a, b", &["f32"], 2; "one type twice")]
#[test_case("y, a", &["f32"], 1; "a result that nobody reads")]
#[test_case("y, i", &[], 1; "numbers")]
#[test_case("y, i, a, c", &["f32", "bf16"], 3; "three types")]
fn the_ones_of_a_loop(returned: &str, ones: &[&str], made: usize) {
    let model = format!("g(s, x):\n  s = s * x\n  return s, silu(s), exp(s), convert(s, to=bf16), position(t) * 2\nf(x : {{tok:3, t:8}}, s : {{t}}):\n  y, a, b, c, i = repeat g over tok (s ; x * 2)\n  return {returned}\n");
    let text = system((four_chips("f(x : {t:8}):\n  return x\n", "  chip: t\n").0, flat_with_loops(&model))).to_string();
    let types: Vec<&str> = text.lines().filter(|l| l.contains(": convert y.ones[")).map(|l| l.split("} ").nth(1).unwrap().split(' ').next().unwrap()).collect();
    assert_eq!((&types[..], text.matches(": mul y.ones").count()), (ones, made), "{text}");
}

/// A loop waits for what it gives back without computing anything with it.
#[test]
fn a_loop_that_yields_what_it_was_given() {
    let model = "g(s, x, w):\n  return w, s * x\nf(x : {tok:3, t:8}, s : {t}, w : {t}):\n  y, all = repeat g over tok (s ; x * 2, w)\n  z = y * 2\n  return z, all\n";
    let one = system((four_chips("f(x : {t:8}):\n  return x\n", "  chip: t\n").0, flat_with_loops(model)));
    assert!(one.verify().unwrap().violations.is_empty(), "{one}");
}

/// Other layers cannot be a loop, and these cannot be written one by one.
#[test_case(&TOKENS.replace("tok:3", "tok:4"), "  chip: tok\n", "not supported yet: a loop over `tok`, which is divided, so other devices compute other layers"; "the axis of the layers is divided")]
#[test_case("g(s, x, w):\n  s = s * x\n  return s, w\nf(x : {tok:4, t:8}, s : {t}, w : {t}):\n  y, z = repeat g over tok (s, w ; x * 2)\n  return y, z\n", "  chip: tok\n", "not supported yet: `f`: `x` is read as a whole, but the layers of `tok` are divided"; "a value is computed from the entries")]
#[test_case("g(s, x):\n  return x, s\nf(x : {t:8}, s : {t}):\n  y, z = repeat g over tok (s, x ;)\n  y = y * 2\n  z = z * 2\n  return y, z\n\ndim tok:3\n", "  chip: t\n", "the layers of `g` cannot be a loop: a layer gives back what it gets, so there is nothing to repeat"; "nothing is computed")]
#[test_case("g(s, x):\n  s = s + rename(x, t -> k)\n  return s, silu(s)\nf(x : {tok:3, t:8}):\n  y, all = repeat g over tok (convert(position(k), to=f32) ; x * 2)\n  return y, all\n\ndim k:8\n", "  chip: t\n", "the layers of `g` have to give what they get"; "divided after the first layer")]
#[test_case(&TOKENS.replace("  y, all", "  z = x * 2\n  y, all").replace("; x * 2", "; z"), "  z → chip: t\n", "`f`: the layers read `z`, of which a line of the placement asks for pieces"; "pieces of what the layers look up")]
#[test_case(&TOKENS.replace("x : {tok:3,", "x : {k:4,").replace("; x * 2", "; rename(x * 2, k -> tok)").replace("w : {t}", "w : {t}, e : {tok:4}").replace("return y, all\n", "return y, all, e * 2\n").replace("e * 2\n", "e2\n").replace("  y, all =", "  e2 = e * 2\n  y, all ="), "  chip: k\n", "`f`: the layers look up entries of "; "what the layers look up is divided under another name")]
#[test_case("g(s, x, w):\n  return w, s * x\nf(x : {tok:3, t:8}, s : {t}, w : {t}):\n  y, all = repeat g over tok (s ; x * 2, w)\n  return y, all\n", "  chip: t\n", "`f` returns its input `w`, which is divided"; "an input goes through the layers")]
fn no_loop_is_possible(model: &str, lines: &str, why: &str) {
    let found = refused((four_chips("f(x : {t:8}):\n  return x\n", lines).0, flat_with_loops(model)));
    assert!(found.contains(why), "{found}");
}

/// Layers that cannot be a loop are written one by one, and a warning says why.
#[test_case("g(x : {t:8}, w : {t}):\n  return x\n\nf(x : {t:8}, w : {layer:2, t}):\n  y = repeat g over layer (x ; w)\n  return silu(y)\n", "gives back what it gets"; "nothing is computed")]
#[test_case("g(x : {t:8}, w : {t}):\n  return x * w\n\nh(x : {t:8}, w : {t}):\n  return x + w\n\nf(x : {t:8}, w : {layer:2, t}):\n  y = repeat g over layer (x ; w)\n  return repeat h over layer (y ; w)\n", "another `repeat` reads the same stack"; "two repeats share their inputs")]
fn layers_that_are_no_loop(model: &str, why: &str) {
    let (mut cx, model) = four_chips(model, "  chip: t\n");
    let one_by_one = system((cx.clone(), model.clone()));
    cx.loops = true;
    let done = Pipeline::standard().run(&cx, model, None).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(done.ir.to_string(), one_by_one.to_string());
    assert!(done.warnings.iter().any(|w| w.warning && w.message.contains(why)), "{:?}", done.warnings);
}

const SORT: &str = "op sort x{*, over} -> {*, over} whole over\n\nf(x : {tok:8, hidden:6}):\n  y = sort(x, over=hidden)\n  return y\n";

/// An instruction that nothing here knows by name: only its definition is given, by the model or also to the compiler.
#[test]
fn a_new_instruction() {
    let with = |def: &str| {
        let (mut cx, model) = four_chips(SORT, "  chip: tok\n");
        let mut all = Instructions::standard();
        all.add(def.parse::<moonlet::OpDef>().unwrap()).unwrap();
        cx.instructions = Arc::new(all);
        (cx, model)
    };
    let want = "\
topology
  level chip device
  level node = chip × 4  nvswitch bw=900

op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:8/chip, hidden:6} f32
  chip:e1: sort x[tok/chip, hidden] over=hidden → f.s : {tok:8/chip, hidden:6} f32  after(chip:ld1)
  nvswitch:ag1: all_gather f.s group=chip axis=tok order=[0 1 2 3] → f : {tok:8, hidden:6} f32 ^  after(chip:e1)
  return f
";
    assert_eq!(system(four_chips(SORT, "  chip: tok\n")).to_string(), want);
    assert_eq!(system(with("sort x{*, over} → {*, over} whole over")).to_string(), want);
    // its line says that it needs all of the axis
    let gathered = system(four_chips(&SORT.replace("hidden:6", "hidden:8"), "  chip: hidden\n")).to_string();
    assert!(gathered.contains("chip:e1: sort x.whole1[tok, hidden] over=hidden"), "{gathered}");
    let why = refused(with("sort x{*} → {*}"));
    assert!(why.contains("the model defines `sort x{*, over} → {*, over} whole over`, but the compiler has another definition of `sort`: `sort x{*} → {*}`"), "{why}");
}

/// Several operands, a whole number, and several results.
#[test]
fn operations_of_the_model() {
    let model = "op pick x{*, over}, at{over} n=number -> {*, over}, {*, k} i32 whole over, k <= over
op relu x{*} -> {*}

f(x : {t:8, h:4}, w : {h}):
  a, b = pick(relu(x), w, over=h, n=3, k=best:2)
  return a
";
    let s = system(four_chips(model, "  chip: t\n")).to_string();
    assert!(s.contains("\nop pick x{*, over}, at{over} n=number → {*, over}, {*, k} i32 whole over, k ≤ over\nop relu x{*} → {*}\n\nprogram"), "{s}");
    assert!(s.contains("pick a_relu[t/chip, h], w[h] over=h k=best:2 n=3 → f.s : {t:8/chip, h:4} f32, b : {t:8/chip, best:2} i32"), "{s}");
}

/// `part_of_all` divides every cell by the sum over an axis, and says how to do that if the axis is divided.
#[test]
fn an_instruction_in_parts() {
    let with = |size: usize| {
        let (mut cx, model) = four_chips(&SORT.replace("tok:8, hidden:6", &format!("tok:4, hidden:{size}")), "  chip: hidden\n");
        let def = |text: &str| text.parse::<moonlet::OpDef>().unwrap();
        let mut all = Instructions::standard();
        // the line of the model is the same definition, but only this one says how to do it in parts
        all.add(def("sort x{*, over} → {*, over} whole over").with(ForTools { parts: Some(InParts { sum: "total", apply: "divide_by", suffix: "all" }), ..ForTools::default() })).unwrap();
        all.add(def("total x{*, over} → {*} sum over")).unwrap();
        all.add(def("divide_by x{*, over}, all{*} → {*, over} keep over")).unwrap();
        cx.instructions = Arc::new(all);
        (cx, model)
    };
    let s = system(with(8)).to_string();
    let want = "  chip:e1: total x[tok, hidden/chip] over=hidden → f.all.p : {tok:4} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce f.all.p group=chip op=sum order=[0 1 2 3] → f.all : {tok:4} f32 ^  after(chip:e1)
  chip:e2: divide_by x[tok, hidden/chip], f.all[tok] over=hidden → f.s : {tok:4, hidden:8/chip} f32  after(chip:ld1, nvswitch:ar1)
";
    assert!(s.contains(want), "{s}");
    // with padding too: the actual size is in the type
    assert!(system(with(6)).to_string().contains("divide_by x[tok, hidden/chip], f.all[tok] over=hidden → "));
}

/// Attributes after the axis go to the second part.
#[test_case("rmsnorm(x, over=h)", "1e-5"; "the number that is meant if none is written")]
#[test_case("rmsnorm(x, over=h, eps=0.000001)", "1e-6"; "another form of the number")]
#[test_case("rmsnorm(x, over=h, eps=0)", "0"; "zero")]
fn the_parts_of_an_instruction_with_a_number(call: &str, eps: &str) {
    let norm = |lines: &str| system(four_chips(&format!("f(x : {{t:8, h:6}}):\n  return {call}\n"), lines)).to_string();
    let divided = norm("  chip: h\n");
    assert!(divided.contains("sumsq x[t, h/chip] over=h → ") && divided.contains(&format!(" over=h eps={eps} → ")), "{divided}");
    let whole = norm("  chip: t\n");
    assert!(whole.contains(&format!("rmsnorm x[t/chip, h] over=h eps={eps} → ")), "{whole}");
}

/// Both parts of a divided `rmsnorm` are on the devices of their layer.
#[test]
fn rmsnorm_over_a_divided_axis() {
    let model = "layer(x : {t:8, h:4}, w : {h}):\n  a = rmsnorm(x, over=h)\n  return a * w\n\nf(x : {t:8, h:4}, w : {n:2, h}):\n  y = repeat layer over n (x ; w)\n  return y\n";
    let (mut cx, model) = four_chips(model, "  node: n\n  chip: h\n");
    cx.topology = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let s = system((cx, model)).to_string();
    for line in [
        "sumsq x[t, h/chip] over=h → a@0.ss.p : {t:8} f32 +chip @node:0",
        "all_reduce a@0.ss.p group=chip op=sum order=[0 1] → a@0.ss : {t:8} f32 ^chip @node:0",
        "over=h → a@1.ss.p : {t:8} f32 +chip @node:1",
    ] {
        assert!(s.contains(line), "{line}\n{s}");
    }
}

/// The plan divides nothing over a level of one device, and its types name it all the same (N1).
#[test_case("  node: t\n", 1, 2, "x : {t:8/node} f32 ^chip"; "the inner one, beside pieces")]
#[test_case("  node: layer\n", 1, 2, "x : {t:8} f32 ^chip @node:0"; "the inner one, beside an owner")]
#[test_case("  chip: t\n", 2, 1, "x : {t:8/chip} f32 ^node"; "the outer one")]
#[test_case("", 1, 2, "x : {t:8} f32 ^\n"; "nothing is divided")]
fn a_level_of_one_device(lines: &str, chips: usize, nodes: usize, want: &str) {
    let (mut cx, model) = four_chips(TWO_LAYERS, lines);
    cx.topology = topology(&format!("level chip device\nlevel node = chip × {chips}  nvswitch bw=900\nlevel pod = node × {nodes}  ib bw=50\n"));
    let s = system((cx, model)).to_string();
    assert!(s.contains(want), "{want}\n{s}");
}

const PRODUCT: &str = "f(x : {t:8, h:4}, w : {h, o:16}):\n  y = x *[h] w\n  return y\n";
const TWO_LAYERS: &str = "g(x : {t:8}, w : {t}):\n  return x * w\n\nf(x : {t:8}, w : {layer:2, t}):\n  return repeat g over layer (x ; w)\n";

/// What the compiler cannot do is said, and never compiled to something else. Here because of a line of the topology.
// also if no line of the placement uses the level that differs
#[test_case("level node[1] = chip × 3  pcie bw=64", PRODUCT, "node: h", "not supported yet: a topology where not every `node` has the same number of `chip`. `node[1]` has 3"; "nodes of different sizes")]
#[test_case("level node[1] = chip × 4  nvlink bw=64", PRODUCT, "chip: t", "not supported yet: communication over the 4 devices of `chip`: `node[1]` has `nvlink` links and the others have `pcie`"; "nodes with different links")]
#[test_case("edge chip[0, 0] — chip[1, 0]  eth bw=9  replace pod", TWO_LAYERS, "node: layer", "not supported yet: communication over the 2 devices of `node`: its links, `ib`, are replaced"; "links that are replaced")]
fn topologies_that_are_not_supported(line: &str, model: &str, place: &str, want: &str) {
    let (mut cx, model) = four_chips(model, &format!("  {place}\n"));
    cx.topology = topology(&format!("level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=9\n{line}\n"));
    let why = refused((cx, model));
    assert!(why.starts_with(want), "{why}");
}

/// A link more never stops the compiler: without stages for it, the plan is the one without the link, and a warning says so.
#[test_case("edge chip[n, 0] — chip[n, 1]  nvlink bw=900", "chip: h", Some("they join parts of different sizes (2, 1, 1), and it is not defined how such parts add up their sums"); "between two chips of every node")]
#[test_case("edge chip[n, 0] — chip[n, 1]  nvlink bw=900\nedge chip[n, 2] — chip[n, 3]  fiber bw=900", "chip: h", Some("several kinds of links have `bw=900` between them, but a stage has one kind"); "of two kinds")]
#[test_case("edge chip[0, 0] — chip[0, 1]  nvlink bw=900\nedge chip[0, 2] — chip[0, 3]  nvlink bw=900", "chip: h", Some("they do not join them in the same way everywhere, but the IR has the same stages for all groups"); "in one node only")]
#[test_case("edge chip[n, 0] — chip[n, 1]  nvlink bw=900", "chip: o", None; "nothing is added up")]
fn faster_links_that_no_stages_can_use(line: &str, place: &str, why: Option<&str>) {
    let (mut cx, model) = four_chips(PRODUCT, &format!("  {place}\n"));
    let mut on = |line: &str| {
        cx.topology = topology(&format!("level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=9\n{line}\n"));
        Pipeline::standard().run(&cx, model.clone(), None).unwrap_or_else(|e| panic!("{e}"))
    };
    let lines = |ir: &moonlet_compile::Ir| ir.to_string().split_once("\nprogram\n").unwrap().1.to_string();
    let (with, without) = (on(line), on(""));
    assert_eq!(lines(&with.ir), lines(&without.ir));
    let said: Vec<&str> = with.warnings.iter().map(|w| w.message.as_str()).collect();
    let want = why.map(|why| format!("the sums over the 4 devices of `chip` use only `pcie` links and not the faster ones: {why}"));
    assert_eq!(said, want.iter().map(|w| w.as_str()).collect::<Vec<_>>());
}

/// Chips 0, 1 and 2 have faster links of two kinds between them, and chip 3 has none.
#[test_case(false; "every layer by itself")]
#[test_case(true; "layers as loops")]
fn what_is_sent_over_faster_links(loops: bool) {
    let model = "g(x : {t:8}, w : {t}):\n  return x * w\n\nf(x : {t:8}, w : {layer:8, t}):\n  return repeat g over layer (x ; w)\n";
    let (cx, model) = four_chips(model, "  chip: layer\n");
    let t = topology("level chip device\nlevel node = chip × 4  pcie bw=64\nedge chip[0] — chip[1]  nvlink bw=900\nedge chip[0] — chip[2]  nvlink bw=900\nedge chip[1] — chip[2]  fiber bw=300\n");
    let s = system((Context { topology: t, loops, ..cx }, model));
    let sent: Vec<String> = s.program.every().iter().filter(|p| p.instr.op.mnemonic() == "send").map(|p| format!("{} {}", p.binary, p.instr.op.to_string().split_once("group=chip ").unwrap().1)).collect();
    assert_eq!(sent, ["nvlink from=0 to=1", "fiber from=1 to=2", "pcie from=2 to=3"], "{s}");
    assert_eq!(s.verify().unwrap().violations, vec![]);
}

/// The chips of a node are in a ring of faster links, and nothing else joins the nodes.
#[test]
fn what_is_gathered_over_faster_links() {
    let ring: String = (0..4).map(|k| format!("edge chip[n, {k}] — chip[n, {}]  nvlink bw=900\n", (k + 1) % 4)).collect();
    let made = |lines: &str, edges: &str| {
        let (cx, model) = four_chips(PRODUCT, lines);
        let t = topology(&format!("level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=50\n{edges}"));
        let s = system((Context { topology: t, ..cx }, model));
        s.program.instrs.iter().filter(|p| p.binary.as_str() != "chip").map(|p| format!("{}:{}", p.binary, p.instr.id)).collect::<Vec<_>>()
    };
    assert_eq!(made("  node: h\n  chip: t\n", &ring), ["ib:ar1", "nvlink:ag1"]);
    assert_eq!(made("  node,chip: t\n", &ring), ["nvlink:ag1", "ib:ag2"]);
    assert_eq!(made("  node,chip: t\n", ""), ["pcie:ag1", "ib:ag2"]);
}

/// Only the chips change what they have, so the ring in each node is enough.
#[test_case(4, " bw=900" => "nvlink"; "faster")]
#[test_case(3, " bw=900" => "nvlink"; "a chain")]
#[test_case(4, "" => "pcie"; "of an unknown bandwidth")]
fn what_is_divided_again_over_faster_links(edges: usize, bw: &str) -> String {
    let edges: String = (0..edges).map(|k| format!("edge chip[n, {k}] — chip[n, {}]  nvlink{bw}\n", (k + 1) % 4)).collect();
    let (cx, model) = four_chips("f(x : {t:8, h:8, b:2}):\n  a = softmax(x, over=h)\n  return softmax(a, over=t)\n", "  node: b\n  chip: t\n  a → chip: h\n");
    let t = topology(&format!("level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=50\n{edges}"));
    let s = system((Context { topology: t, ..cx }, model));
    assert_eq!(s.verify().unwrap().violations, vec![]);
    s.program.instrs.iter().find(|p| p.instr.op.mnemonic() == "all_to_all").unwrap_or_else(|| panic!("{s}")).binary.to_string()
}

/// A sum over a part of a level has no stages with any links, so nothing is said about faster ones.
#[test]
fn a_faster_link_and_a_sum_over_a_part_of_a_level() {
    let (mut cx, model) = four_chips(PRODUCT, "  chip: (h:2 · t)\n");
    cx.topology = topology("level chip device\nlevel node = chip × 8  pcie bw=64\nedge chip[0] — chip[1]  nvlink bw=900\n");
    let done = Pipeline::standard().run(&cx, model, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(done.ir.to_string().contains("all_reduce f.p group=chip.a op=sum") && done.warnings.is_empty(), "{:?} {}", done.warnings, done.ir);
}

/// What cannot be compiled because of what the model does with a divided axis.
#[test_case(&PRODUCT.replace("return y", "return y, y"), "h", "`f` returns `y` twice"; "one result twice")]
#[test_case(&PRODUCT.replace("return y", "return y, silu(y)"), "h", "`f` returns several values, and result 2 has no name in it"; "a result without a name")]
#[test_case("g(x : {t:8, h:4}):\n  y = silu(x)\n  return y\n\nf(x : {t:8, h:4}):\n  z = exp(x)\n  return z, g(x)\n", "h", "`f` returns several values, and result 2 has no name in it"; "only another function gives it a name")]
#[test_case(&PRODUCT.replace("return y", "return y, x"), "h", "not supported yet: `f` returns its input `x`, which is divided"; "a divided input is the second result")]
// only its gathered form could be returned
#[test_case("f(x : {t:8, h:4}):\n  y = silu(x)\n  return x\n", "t", "not supported yet: `f` returns its input `x`, which is divided"; "a divided input is returned")]
#[test_case(
    "layer(x : {t:8, h:4}, w : {h, k:4}):\n  y = x *[h] w\n  return rename(y, k -> h)\n\nf(x : {t:8, h:4}, all : {n:3, h, k:4}):\n  return repeat layer over n (x ; all)\n",
    "k",
    "the layers of `layer` have to give what they get, because each reads the result of the one before. They get `{t:8, h:4} f32 ^` and give `{t:8, h:4/chip} f32`";
    "the result of a layer is divided and its input is not"
)]
#[test_case(
    "layer(x : {t:8, h:4}, w : {h}):\n  return x * w\n\nf(x : {t:8, h:4}, all : {n:4, h}, b : {n, h}):\n  y = repeat layer over n (x ; all)\n  return y *[h] b\n",
    "n",
    "not supported yet: `f`: `b` is read as a whole, but the layers of `n` are divided";
    "divided layers that are read at once"
)]
#[test_case(
    "layer(x : {t:8, h:4}, w : {h}):\n  return x\n\nf(x : {t:8, h:4}, all : {n:4, h}):\n  return repeat layer over n (x ; all)\n",
    "n",
    "the layers of `layer` give back one of their inputs";
    "divided layers that give back an input"
)]
// the result of two groups of devices, and no layer to say where it is computed
#[test_case(
    "layer(x : {t:8, h:4}, w : {h}):\n  y = x * w\n  return y, silu(y)\n\nf(x : {t:8, h:4}, all : {n:4, h}):\n  y, more = repeat layer over n (x ; all)\n  return y + more[n=1]\n",
    "n",
    "`f`: the placement does not say which devices compute";
    "values of two layers after the last one"
)]
fn models_that_cannot_be_divided_like_that(model: &str, axis: &str, want: &str) {
    let why = refused(four_chips(model, &format!("  chip: {axis}\n")));
    assert!(why.contains(want), "{why}\ninstead of {want}");
}

const ODD_HALVES: &str = "f(x : {t:8, h:5}):\n  a = silu(x)\n  b = rotate_half(a, axis=h)\n  return b\n";

/// If the model is the reason, another placement would not help, so the message does not ask for one.
#[test_case("t"; "another axis")]
#[test_case("x.t"; "another axis of one input")]
#[test_case("h"; "the axis itself, with padding")]
fn what_no_placement_can_compile(axis: &str) {
    let want = "`f`: `rotate_half` is not possible, however it is divided: `h` has 5 cells, but only an even number can be cut into two halves, in `b = a⟨π h⟩`";
    assert_eq!(refused(four_chips(ODD_HALVES, &format!("  chip: {axis}\n"))), want);
}

/// Padded cells are 0 after every instruction, so they can be added up, whatever made the value.
#[test]
fn sums_over_padding() {
    let program = |lines: &str, model: &str| system(four_chips(model, lines)).to_string();
    let s = program("  chip: h\n", "f(x : {t:8, h:6}):\n  a = silu(x)\n  return a *[h] rename(a, t -> u)\n");
    assert!(s.contains("matmul a[t, h/chip], u[u, h/chip] contract=h → f.p : {t:8, u:8} f32 +chip"), "{s}");
    let s = program("  chip: h\n", "f(x : {t:8, h:6}):\n  return rmsnorm(silu(x), over=h)\n");
    assert!(s.contains("sumsq silu[t, h/chip] over=h → f.ss.p : {t:8} f32 +chip"), "{s}");
    // x.h alone is divided, so w has to be padded before a piece of it can be read
    let one = program("  chip: x.h\n", "f(x : {t:8, h:6}, w : {h, o:3}):\n  return x *[h] w\n");
    assert!(one.contains("chip:pd1: pad w axis=h 6→8 → w.pad1 : {h:6▹8/chip, o:3} f32"), "{one}");
    // layers that each read what the one before made
    let layers = "layer(x : {t:8, h:6}, w : {h}):\n  a = x * w\n  s = x *[h] rename(x, t -> u)\n  return silu(a)\n\nf(x : {t:8, h:6}, all : {n:3, h}):\n  return repeat layer over n (x ; all)\n";
    assert!(program("  chip: h\n", layers).contains("load all[n:3=2, h] ← ext → all@2 : {h:6▹8/chip}"));
}

/// One mistake does not hide another one, and what depends on it is not reported.
#[test]
fn several_mistakes() {
    let model = "f(x : {t:8, h:4}):\n  a = unflatten(x, t -> p:2, r)\n  b = silu(a)\n  c = unflatten(rmsnorm(x, over=h), t -> p:2, r)\n  d = b + c\n  return d\n";
    let why = refused(four_chips(model, "  chip: t\n"));
    assert_eq!(why.lines().count(), 2, "{why}");
}

/// A value that is read by the layers and after them, and one that each layer has for itself.
#[test]
fn layers() {
    let model = "layer(x : {t:8, h:4}, w : {h}, all : {h}):\n  a = x * w\n  return a * all\n\nf(x : {t:8, h:4}, w : {n:2, h}, all : {h}):\n  first = x * all\n  y = repeat layer over n (first ; w, all)\n  z = y + first\n  return z\n";
    let s = system(four_chips(model, "  chip: t\n")).to_string();
    let want = "  chip:ld1: load x ← ext → x : {t:8/chip, h:4} f32
  chip:ld1@0: load w[n:2=0, h] ← ext → w@0 : {h:4} f32 ^
  chip:ld1@1: load w[n:2=1, h] ← ext → w@1 : {h:4} f32 ^
  chip:ld2: load all ← ext → all : {h:4} f32 ^
  chip:e1: mul x[t/chip, h], all[h] → first : {t:8/chip, h:4} f32  after(chip:ld1, chip:ld2)
  chip:e1@0: mul first[t/chip, h], w@0[h] → a@0 : {t:8/chip, h:4} f32  after(chip:e1, chip:ld1@0)
  chip:e2@0: mul a@0[t/chip, h], all[h] → layer@0 : {t:8/chip, h:4} f32  after(chip:e1@0, chip:ld2)
  chip:e1@1: mul layer@0[t/chip, h], w@1[h] → a@1 : {t:8/chip, h:4} f32  after(chip:e2@0, chip:ld1@1)
  chip:e2@1: mul a@1[t/chip, h], all[h] → layer@1 : {t:8/chip, h:4} f32  after(chip:e1@1, chip:ld2)
  chip:e2: add layer@1[t/chip, h], first[t/chip, h] → f.s : {t:8/chip, h:4} f32  after(chip:e2@1, chip:e1)
  nvswitch:ag1: all_gather f.s group=chip axis=t order=[0 1 2 3] → f : {t:8, h:4} f32 ^  after(chip:e2)
  return f
";
    assert_eq!(s.split("program\n").nth(1).unwrap(), want);

    // the layers give back what they get
    let nothing = model.replace("return a * all", "return x");
    let s = system(four_chips(&nothing, "  chip: t\n")).to_string();
    assert!(s.contains("chip:e2: add first[t/chip, h], first[t/chip, h] → f.s : {t:8/chip, h:4} f32  after(chip:e1)"), "{s}");

    // each layer has its own entry of w, so it cannot be read as a whole
    let both = model.replace("return z", "return softmax(w, over=n)");
    let why = refused(four_chips(&both, "  chip: t\n"));
    assert!(why.contains("`w` is read by the layers one by one, and also as a whole"), "{why}");
}

/// Layers on different devices: what comes before, between and after them, and what several of them read.
#[test]
fn divided_layers() {
    let model = "layer(x : {t:8, h:4}, w : {h}, s : {h}):\n  a = x * w\n  return a * s\n\nf(x : {t:8, h:4}, w : {n:3, h}, c : {h}, o : {h}):\n  first = silu(x)\n  s = silu(c)\n  y = repeat layer over n (first ; w, s)\n  return y * o\n";
    let program = |model: &str, levels: &str, lines: &str| {
        let (mut cx, model) = four_chips(model, lines);
        cx.topology = topology(&format!("level chip device\n{levels}"));
        system((cx, model)).to_string().split("program\n").nth(1).unwrap().to_string()
    };
    let two = "level node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
    let want = "  chip:ld1: load x ← ext → x : {t:8/chip, h:4} f32 @node:0
  chip:ld1@0: load w[n:3=0, h] ← ext → w@0 : {h:4} f32 ^chip @node:0
  chip:ld1@1: load w[n:3=1, h] ← ext → w@1 : {h:4} f32 ^chip @node:1
  chip:ld1@2: load w[n:3=2, h] ← ext → w@2 : {h:4} f32 ^chip @node:1
  chip:ld2: load c ← ext → c : {h:4} f32 ^
  chip:ld3: load o ← ext → o : {h:4} f32 ^chip @node:1
";
    let s = program(model, two, "  node: n (1·2)\n  chip: t\n");
    assert!(s.starts_with(want), "{s}");
    let lines = |s: &str, what: &str| s.lines().filter(|l| l.contains(what)).map(|l| l.trim().to_string()).collect::<Vec<_>>();
    // all layers read s, so every device computes it
    assert_eq!(lines(&s, ": silu c"), ["chip:e2: silu c[h] → s : {h:4} f32 ^  after(chip:ld2)"]);
    assert_eq!(lines(&s, ": send"), ["ib:sd1@0: send layer@0 group=node from=0 to=1 → layer@0.to1 : {t:8/chip, h:4} f32 @node:1  after(chip:e2@0)"]);
    assert_eq!(lines(&s, "mul layer@0"), ["chip:e1@1: mul layer@0.to1[t/chip, h], w@1[h] → a@1 : {t:8/chip, h:4} f32 @node:1  after(ib:sd1@0, chip:ld1@1)"]);
    // only the last devices return something
    assert_eq!(lines(&s, "all_gather").len(), 1);
    assert!(lines(&s, "all_gather")[0].contains("^chip @node:1"), "{s}");

    // over two levels: the link is that of the outermost level that changes
    let s = program(&model.replace("n:3", "n:5"), two, "  node,chip: n (2·1·1·1)\n");
    let sends: Vec<String> = lines(&s, ": send").iter().map(|l| l.split(" →").next().unwrap().to_string()).collect();
    assert_eq!(sends, ["nvswitch:sd1@1: send layer@1 group=chip from=0 to=1", "ib:sd2@2: send layer@2 group=node·chip from=0·1 to=1·0", "nvswitch:sd3@3: send layer@3 group=chip from=0 to=1"]);

    // the devices of one level divided among layers and an axis
    let s = program(&model.replace("n:3", "n:2"), "level node = chip × 6  nvswitch bw=900\n", "  chip: (n:2 · t:3)\n");
    assert!(s.contains("send layer@0 group=chip.a from=0 to=1 → layer@0.to1 : {t:8▹9/chip.b, h:4} f32 @chip.a:1"), "{s}");
}

/// Two values go from layer to layer, so the layers are written out one by one. They are divided all the same.
#[test]
fn divided_layers_that_are_written_out() {
    let model = "layer(x : {t:8, h:4}, z : {t, h}, w : {h}):\n  y = x * w\n  return y, z + y\n\nf(x : {t:8, h:4}, w : {n:4, h}):\n  y, z = repeat layer over n (x, x ; w)\n  return y + z\n";
    let s = system(four_chips(model, "  chip: n (1·1·1·1)\n")).to_string();
    for k in 1..4 {
        assert_eq!(s.lines().filter(|l| l.contains(": send") && l.contains(&format!("from={} to={k}", k - 1))).count(), 2, "{s}");
        assert!(s.lines().any(|l| l.contains(&format!("load w[n:4={k}, h] ")) && l.ends_with(&format!("@chip:{k}"))), "{s}");
    }
}

/// Another axis with layers, which is not divided: each repeat is where its layers of the divided axis need it.
#[test]
fn layers_of_two_axes() {
    let functions = ["enc", "layer", "dec"].map(|n| format!("{n}(x : {{t:8, h:4}}, w : {{h}}):\n  return x * w\n\n")).concat();
    let model = functions + "f(x : {t:8, h:4}, a : {m:3, h}, b : {n:4, h}, c : {m, h}):\n  y = repeat enc over m (x ; a)\n  z = repeat layer over n (y ; b)\n  return repeat dec over m (z ; c)\n";
    let s = system(four_chips(&model, "  chip: n\n")).to_string();
    for (name, k) in [("a[m:3=0, h]", 0), ("a[m:3=2, h]", 0), ("b[n:4=0, h]", 0), ("b[n:4=3, h]", 3), ("c[m:3=0, h]", 3), ("c[m:3=2, h]", 3)] {
        assert!(s.lines().any(|l| l.contains(&format!("load {name} ")) && l.ends_with(&format!("@chip:{k}"))), "{name}: {s}");
    }
    assert_eq!(s.matches(": send").count(), 3, "{s}");
}

/// A pass of another crate: returns another value.
struct Rename(&'static str);
impl Pass for Rename {
    type From = Flat;
    type To = Flat;
    fn name(&self) -> &str {
        "rename"
    }
    fn run(&self, _: &Context, mut ir: Flat) -> Result<(Flat, Vec<Problem>), Vec<Mistake>> {
        ir.functions[0].returns = vec![self.0.to_string()];
        Ok((ir, vec![]))
    }
}

/// Reads and makes systems.
struct Break(bool);
impl Pass for Break {
    type From = System;
    type To = System;
    fn name(&self) -> &str {
        "break"
    }
    fn run(&self, _: &Context, mut ir: System) -> Result<(System, Vec<Problem>), Vec<Mistake>> {
        if self.0 {
            ir.program.instrs.retain(|i| i.instr.op.mnemonic() != "all_gather");
        }
        Ok((ir, vec![]))
    }
}

#[test]
fn passes_have_to_fit() {
    let mut p = Pipeline::standard();
    let names = |p: &Pipeline| p.passes().into_iter().map(|p| p.name).collect::<Vec<_>>();
    assert_eq!(p.push(Rename("y")).unwrap_err().to_string(), "the pass `rename` reads the logical IR, but `time` before it makes the plan");
    assert_eq!(p.insert_before("conditions", Break(false)).unwrap_err().to_string(), "the pass `break` makes the plan, but `conditions` after it reads the logical IR");
    assert_eq!(p.insert_after("nothing", Break(false)).unwrap_err().to_string(), "there is no pass `nothing`. There is `conditions`, `divide`, `exchange`, `locate`, `loops`, `lower`, `time`");
    assert!(matches!(p.insert_after("nothing", Break(false)), Err(PipelineError::NoPass { known, .. }) if known == ["conditions", "divide", "exchange", "locate", "loops", "lower", "time"]));
    p.push(Break(false)).unwrap();
    assert_eq!(p.push(Break(false)).unwrap_err().to_string(), "there is a pass `break` already");
    p.insert_before("conditions", Rename("y")).unwrap();
    assert_eq!(names(&p), ["rename", "conditions", "divide", "exchange", "locate", "loops", "lower", "time", "break"]);

    let (cx, model) = four_chips("f(x : {t:8}):\n  y = silu(x)\n  return y\n", "  chip: t\n");
    let mut seen = vec![];
    let done = p.watch(&cx, model.clone(), Some("lower"), &mut |name, ir| seen.push((name.to_string(), ir.kind().to_string()))).unwrap();
    assert_eq!(seen.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), [("rename", "logical IR"), ("conditions", "logical IR"), ("divide", "divided IR"), ("exchange", "divided IR"), ("locate", "divided IR"), ("loops", "divided IR"), ("lower", "plan")]);
    assert_eq!(done.times.iter().map(|t| t.0.as_str()).collect::<Vec<_>>(), ["rename", "conditions", "divide", "exchange", "locate", "loops", "lower"]);
    // the wrong kind at the start
    let system = system((cx.clone(), model.clone()));
    assert_eq!(p.run(&cx, system, None).unwrap_err().to_string(), "the pass `rename` reads the logical IR, but it is given the plan");
}

/// A mistake of a pass is found directly after it, and is not blamed on the input.
#[test]
fn wrong_passes_are_named() {
    let (cx, model) = four_chips("f(x : {t:8}):\n  y = silu(x)\n  return y\n", "  chip: t\n");
    let mut p = Pipeline::standard();
    p.insert_before("divide", Rename("nowhere")).unwrap();
    let e = p.run(&cx, model.clone(), None).unwrap_err().to_string();
    assert_eq!(e, "`rename` is wrong, which is a mistake of the compiler and not of the input: `f` returns `nowhere`, which is not there");
    let mut p = Pipeline::standard();
    p.push(Break(true)).unwrap();
    let e = p.run(&cx, model, None).unwrap_err();
    assert!(matches!(&e, Failure::Wrong { pass, what: IrError::Violation { .. } } if pass == "break"), "{e}");
}

/// `f` with an input `x`, whose layers are `step`.
fn steps(x: &str, body: &str) -> String {
    format!("step(x : {{t:8, h:4}}, w : {{h}}):\n  return silu(x) * w\n\nf({x} : {{t:8, h:4}}, v : {{n:4, h}}):\n{body}")
}

fn name_of_the_result(model: &str, lines: &str) -> String {
    system(four_chips(model, lines)).returns[0].to_string()
}

/// Whatever the placement divides, the result has the name of the function.
#[test_case("f(x : {t:8, h:4}):\n  y = silu(x)\n  return y\n", "f"; "without layers")]
#[test_case(&steps("x", "  return repeat step over n (x ; v)\n"), "f"; "the result of layers")]
#[test_case(&steps("x", "  y = repeat step over n (x ; v)\n  return repeat step over n (y ; v)\n"), "f"; "layers after layers")]
#[test_case(&steps("x", "  y = repeat step over n (x ; v)\n  z = silu(y)\n  return y\n"), "f"; "something else reads it under the name that it has in the model")]
#[test_case(&steps("x", "  all = step(shift(all, n, +1, fill=x), v)\n  y = all[n=3]\n  z = all[n=3]\n  u = silu(z)\n  return y\n"), "f"; "the last layer is read under two names")]
#[test_case(&steps("x", "  f = silu(x)\n  y = repeat step over n (f ; v)\n  return y + f\n"), "f"; "another value of the model has the name")]
// the name of an input comes from outside
#[test_case(&steps("f", "  return repeat step over n (f ; v)\n"), "f.new"; "an input has the name")]
#[test_case(&steps("x", "  y = silu(x)\n  return repeat step over n (y ; v)\n").replace("return silu(x) * w", "return x"), "f"; "the layers give back what they get")]
fn the_name_of_the_result(model: &str, name: &str) {
    let mut placements = vec!["", "  chip: t\n", "  chip: h\n"];
    if model.contains("v :") && !model.contains("return x\n") {
        placements.push("  chip: n\n");
    }
    for lines in placements {
        assert_eq!(name_of_the_result(model, lines), name, "{lines}");
    }
}

/// What makes each of several results: its id, its name and its type.
fn results(lines: &str, body: &str) -> Vec<String> {
    let t = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let s = system((Context::new(format!("place f on G:\n{lines}").parse().unwrap(), t), flat(&steps("x", body))));
    let made = |r: &moonlet::ValueName| s.program.instrs.iter().find(|p| p.instr.out.name == *r).unwrap();
    s.returns.iter().map(made).map(|p| format!("{}: {}", p.instr.id, p.instr.out)).collect()
}

const WHOLE: &str = "{t:8, h:4} f32";

/// Each result is made whole, at the devices that have it, and has its name of the model.
#[test_case("  chip: h\n  k → whole\n", "  y = silu(x)\n  k = exp(y)\n  return y, k\n", &["ag2: y", "ag1: k"], [" ^", " ^"]; "a line changes the second")]
#[test_case("  chip: h\n", "  k = exp(x)\n  y = softmax(k, over=h)\n  return y, k\n", &["e2: y", "ag1: k"], [" ^", " ^"]; "the first reads all of the second, which is gathered once")]
#[test_case("  node: n\n  chip: h\n", "  k = silu(x)\n  y = repeat step over n (x ; v)\n  z = y * k\n  return z, k\n", &["ag1: z", "ag2: k"], [" ^chip @node:1", " ^"]; "all devices have the second")]
#[test_case("  node: n\n  chip: h\n", "  k = exp(x)\n  y = repeat step over n (x ; v)\n  return k, y\n", &["ag1: k", "ag2: y"], [" ^", " ^chip @node:1"]; "the last node has the second")]
#[test_case("  chip: t\n", "  k = repeat step over n (x ; v)\n  y = exp(k)\n  return y, k\n", &["ag1: y", "ag2: k"], [" ^", " ^"]; "the last layer makes the second")]
#[test_case("", "  k = repeat step over n (x ; v)\n  y = exp(k)\n  return y, k\n", &["e1: y", "e2@3: k"], [" ^", " ^"]; "the last layer makes it whole")]
fn several_results(lines: &str, body: &str, made: &[&str], tails: [&str; 2]) {
    let want: Vec<String> = made.iter().zip(tails).map(|(m, o)| format!("{m} : {WHOLE}{o}")).collect();
    assert_eq!(results(lines, body), want);
}

/// Axes that lines keep divided, next to those that are gathered.
#[test_case("  chip: h\n  chip: k.h\n", &["y : {t:8, h:4} f32 ^", "k : {t:8, h:4/chip} f32 ^node"]; "the second")]
#[test_case("  chip: h\n  chip: k.h, y.h\n", &["y : {t:8, h:4/chip} f32 ^node", "k : {t:8, h:4/chip} f32 ^node"]; "both")]
#[test_case("  node: t\n  chip: h\n  chip: k.h\n", &["y : {t:8, h:4} f32 ^", "k : {t:8, h:4/chip} f32 ^node"]; "the other axis is gathered")]
#[test_case("  node: t\n  chip: h\n  chip: k.h\n  node: k.t\n", &["y : {t:8, h:4} f32 ^", "k : {t:8/node, h:4/chip} f32"]; "two axes in two lines")]
#[test_case("  node,chip: h\n  node,chip: k.h\n", &["y : {t:8, h:4} f32 ^", "k : {t:8, h:4/(node·chip)} f32"]; "over two levels")]
#[test_case("  node,chip: h\n  h → (chip·node)\n  node,chip: k.h\n", &["y : {t:8, h:4} f32 ^", "k : {t:8, h:4/(chip·node)} f32"]; "in another order")]
#[test_case("  chip: t\n  k → chip: h\n  chip: k.h\n", &["", "`h` of `k` is not divided, so there is nothing to keep"]; "a line lets others read pieces of what is whole")]
fn results_that_stay_divided(lines: &str, want: &[&str]) {
    let t = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let made = (Context::new(format!("place f on G:\n{lines}").parse().unwrap(), t), flat("f(x : {t:8, h:4}):\n  k = silu(x)\n  y = exp(k)\n  return y, k\n"));
    if want[0].is_empty() {
        return assert_eq!(refused(made), want[1]);
    }
    let s = system(made);
    let found: Vec<String> = s.returns.iter().map(|r| s.program.instrs.iter().find(|p| p.instr.out.name == *r).unwrap().instr.out.to_string()).collect();
    assert_eq!(found, want);
}

/// `y` needs all of `h`, but `k` is also divided by `t`.
#[test]
fn a_result_of_which_a_step_needed_more_but_not_all() {
    let t = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let made = (Context::new("place f on G:\n  node: t\n  chip: h\n".parse().unwrap(), t), flat("f(x : {t:8, h:4}):\n  k = silu(x)\n  y = softmax(k, over=h)\n  return y, k\n"));
    let s = system(made);
    let found: Vec<String> = s.returns.iter().map(|r| s.program.instrs.iter().find(|p| p.instr.out.name == *r).unwrap().instr.out.to_string()).collect();
    assert_eq!(found, ["y : {t:8, h:4} f32 ^", "k : {t:8, h:4} f32 ^"], "{s}");
}

/// The mistake is in the placement, also if it is found only when the values are divided.
#[test]
fn a_result_that_is_divided_over_other_levels() {
    let text = "place f on G:\n  node,chip: h\n  chip: y.h\n";
    let t = topology("level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n");
    let Err(Failure::Problems { problems, .. }) = Pipeline::standard().run(&Context::new(text.parse().unwrap(), t), flat("f(x : {t:8, h:4}):\n  y = silu(x)\n  return y\n"), None) else { panic!("it is compiled") };
    let said = problems[0].show(("p", text), ("m", ""));
    assert_eq!(said, "p:3:9: `h` of `y` is divided over `node,chip`, and not over `chip`\n  | chip: y.h\n  |       ^\n  help: write `node,chip: y.h`\n");
}

/// Only the last layer is called like that, and the two values that change names do not mix.
#[test]
fn the_names_of_other_values() {
    let s = system(four_chips(&steps("x", "  return repeat step over n (x ; v)\n"), "")).to_string();
    assert!(s.contains("→ step@2 : ") && !s.contains("step@3 : ") && s.contains("chip:e2@3: mul silu@3[t, h], v@3[h] → f : "), "{s}");
    let s = system(four_chips(&steps("x", "  f = silu(x)\n  y = f * f\n  return y\n"), "")).to_string();
    assert!(s.contains("silu x[t, h] → y : ") && s.contains("mul y[t, h], y[t, h] → f : "), "{s}");
    let s = system(four_chips(&steps("x", "  f = rmsnorm(x, over=h)\n  y = f * rmsnorm(f, over=h)\n  return y\n"), "  chip: h\n")).to_string();
    assert!(s.contains("→ y.ss.p : ") && s.contains(", y.ss[t] over=h ") && !s.contains("f.ss"), "{s}");
}

/// An input that is returned keeps its name. If it is divided, no name is left for the whole value.
#[test_case("  y = silu(x)\n  return x\n"; "directly")]
#[test_case("  return repeat step over n (x ; v)\n"; "by layers")]
fn the_name_of_a_returned_input(body: &str) {
    let model = steps("x", body).replace("return silu(x) * w", "return x");
    assert_eq!(name_of_the_result(&model, ""), "x");
    assert!(refused(four_chips(&model, "  chip: t\n")).contains("`f` returns its input `x`, which is divided"));
}

/// The text for people says for every value how it is divided, and which rule says so.
#[test]
fn divided_text() {
    let (cx, model) = read(&root().join("tests/systems/product-hidden.place.moonlet"));
    let done = Pipeline::standard().run(&cx, model, Some("locate")).unwrap();
    assert_eq!(done.ir.to_string(), text(&root().join("tests/systems/product-hidden.divided")));
    // with the reasons for the order of the communication, for its stages and for the padding
    for name in ["pipeline", "norm", "padded", "stages"] {
        let (cx, model) = read(&root().join(format!("tests/systems/{name}.place.moonlet")));
        let done = Pipeline::standard().run(&cx, model, Some("locate")).unwrap();
        assert_eq!(done.ir.to_string(), text(&root().join(format!("tests/systems/{name}.divided"))));
    }
    let Ir::Divided(d) = done.ir else { unreachable!() };
    let y = d.values("product").unwrap().into_iter().find(|(n, _)| *n == "product").unwrap();
    assert_eq!(y.1.to_string(), "{tok:8, ffn:16} f32 ^");
}

#[test]
fn everything_can_go_to_other_threads() {
    fn both<T: Send + Sync + 'static>() {}
    both::<(Context, Pipeline, Ir, Failure, moonlet_compile::Divided)>();
}

/// Row numbers are `i32`, also if they get to the lookup under another name or through layers. All else is `f32`.
#[test]
fn ids_are_whole_numbers() {
    let model = "\
layer(x, W, table, ids, more):
  return x * W * table[vocab=ids] * table[vocab=more]

f(x : {t:4, h:8}, W : {n:2, h}, E : {vocab:8, h}, ids : {s:4} i32, more : {n, t} i32, w : {t}):
  a = E[vocab=rename(ids, s -> t)] * w
  return repeat layer over n (x * a ; W, E, rename(ids, s -> t), more)
";
    let s = system(four_chips(model, "  chip: h\n"));
    let whole = |v: &&moonlet::Value| v.ty.elem == moonlet::dtype::i32();
    let outs = || s.program.instrs.iter().flat_map(|p| p.instr.outs());
    let names: Vec<String> = outs().filter(whole).map(|v| v.name.to_string()).collect();
    assert_eq!(names, ["ids", "more@0", "more@1", "a_t", "t"], "{s}");
    assert!(outs().filter(|v| !whole(v)).all(|v| v.ty.elem == moonlet::dtype::f32()), "{s}");
}

/// The lines of a system without the topology, ids and order.
fn made(s: &System) -> Vec<String> {
    s.program.instrs.iter().map(|p| p.instr.outs().map(|v| format!("{} {}", v.name, v.ty.elem)).collect::<Vec<_>>().join(", ")).collect()
}

/// Every line has the element type that the model says.
#[test]
fn element_types() {
    let model = "f(x : {t:4, h:8} bf16, w : {h, k:8} bf16):\n  y = silu(convert(x *[h] w, to=f32))\n  return convert(y, to=bf16)\n";
    let s = system(four_chips(model, "  chip: h\n"));
    assert_eq!(made(&s), ["x bf16", "w bf16", "y_dot.p bf16", "y_dot bf16", "y_f32 f32", "y f32", "f bf16"], "{s}");
}

/// Cells that share a scale: `block` along an axis, or all of them.
struct Scaled {
    name: &'static str,
    block: usize,
    whole: bool,
}

impl moonlet::DType for Scaled {
    fn name(&self) -> &str {
        self.name
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells
    }
    fn block_size(&self) -> usize {
        self.block
    }
    fn supports_addition(&self) -> bool {
        false
    }
    fn has_single_scale(&self) -> bool {
        self.whole
    }
    fn precision(&self) -> moonlet::dtype::Precision {
        moonlet::dtype::Precision::Digits(2)
    }
}

/// A model with element types from outside of this crate, for four chips.
fn scaled(model: &str, lines: &str) -> (Context, Flat) {
    let (mut cx, _) = four_chips("f(x : {t:4}):\n  return silu(x)\n", lines);
    let mut known = moonlet::ops::Instructions::standard();
    known.dtypes_mut().add(Scaled { name: "grouped", block: 4, whole: false }).unwrap();
    known.dtypes_mut().add(Scaled { name: "one_scale", block: 1, whole: true }).unwrap();
    let flat = moonlet_logical::flatten_with(&moonlet_logical::File::parse(model).unwrap(), Default::default(), known.dtypes()).unwrap().0;
    cx.instructions = Arc::new(known);
    (cx, flat)
}

#[test_case("f(x : {t:4, h:8} bf16, w : {h, k:16} grouped(k)):\n  return x *[h] w\n", &["x bf16", "w grouped(k)", "f.s bf16"]; "a weight")]
#[test_case("f(w : {h:8, k:32} grouped(k)):\n  return flatten(unflatten(w, k -> a:8, b), a, b -> all)\n", &["w grouped(k)", "a_b grouped(b)", "f.s grouped(all)"]; "axes that are taken apart and put together")]
#[test_case("f(w : {h:8, k:16} grouped(k)):\n  return w[h=3]\n", &["w grouped(k)", "f.s grouped(k)"]; "one entry of another axis")]
fn an_element_type_from_outside(model: &str, want: &[&str]) {
    let s = system(scaled(model, "  chip: k\n"));
    assert_eq!(made(&s)[..want.len()], *want, "{s}");
}

#[test_case("f(x : {t:4, h:8} bf16, w : {h, k:8} grouped(k)):\n  return x *[h] w\n", "  chip: k\n", "4 neighbouring cells of `grouped` share a scale, but 4 pieces of `k` in `w` have 2 each"; "a weight")]
#[test_case("f(w : {h:8, k:8}):\n  return convert(w, to=grouped(k))\n", "  chip: k\n", "4 pieces of `k` in `f` have 2 each"; "a value that is converted")]
#[test_case("f(w : {h:8, k:8}):\n  return convert(w, to=one_scale)\n", "  chip: k\n", "`f`: all cells of `one_scale` share a scale, but every device has only a piece of the value"; "a scale for all cells")]
#[test_case("f(w : {h:8, k:8}):\n  a = silu(w)\n  return convert(a, to=one_scale)\n", "  a → chip: k\n", "`f`: all cells of `one_scale` share a scale, but every device has only a piece of the value"; "a scale for all cells, of which only a piece is read")]
fn cells_that_share_a_scale_stay_together(model: &str, lines: &str, want: &str) {
    let e = refused(scaled(model, lines));
    assert!(e.contains(want), "{e}");
}

/// `ag1`, `aa1` and `tr1` make one value after the other, and none of them has the name of another.
#[test]
fn gathered_exchanged_and_trimmed() {
    let topology = "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
    let cx = Context::new(moonlet_compile::Placement::parse("place f on G:\n  node,chip: w\n  a → node: t\n").unwrap(), moonlet::Topology::parse("g", topology).unwrap());
    let s = system((cx, flat("f(x : {t:2, w:12}):\n  a = softmax(x, over=t)\n  return softmax(a, over=w)\n"))).to_string();
    assert!(["→ a.g1 ", "→ a.x1 ", "→ a.again1 "].iter().all(|n| s.contains(n)), "{s}");
}

/// Four neighbours are on one chip before and after it, so no scale is sent in pieces.
#[test]
fn groups_are_sent_whole() {
    let s = system(scaled("f(w : {t:8, h:16}):\n  a = convert(w, to=grouped(h))\n  return softmax(convert(a, to=f32), over=t)\n", "  chip: t\n  a → chip: h\n"));
    assert!(s.to_string().contains("all_to_all a ") && made(&s).contains(&"a.again1 grouped(h)".to_string()), "{s}");
}

/// A line of the placement names the weight, and not one of its layers, which have no names of their own in the plan.
#[test]
fn a_layer_of_a_weight_has_no_name() {
    let model = "dim layer:4, h:4\n\nparams W:\n  w : {h}\n\none(x, p : W):\n  return x * p.w\n\nf(x : {h}, p : W over layer):\n  return repeat one over layer[0..2] (x, p)\n";
    let e = refused(four_chips(model, "  chip: p_w_l1.h\n"));
    assert!(e.contains("`f` has no input `p_w_l1`"), "{e}");
    assert!(system(four_chips(model, "  chip: p.w.h\n")).to_string().contains("load p_w@1 ← ext → p_w@1 : {h:4/chip}"));
}

/// Weights in a group have a file for each layer, as a program in PyTorch has a tensor for each. Only what the function gets by itself is one file.
#[test_case("params W:\n  w : {h}\n\n", "p : W over layer", "layer (x, p)", "load p_w@1 ← ext → p_w@1 "; "a group for each layer")]
#[test_case("params W:\n  w : {layer, h}\n\n", "p : W", "layer (x, p.w)", "load p_w@1 ← ext → p_w@1 "; "a weight with the axis of the layers")]
#[test_case("params W:\n  w : {layer, h}\n\n", "p : W", "layer[0..2] (x, p.w)", "load p_w@1 ← ext → p_w@1 "; "a weight whose layers are written out")]
#[test_case("", "w : {h, layer}", "layer (x, w)", "load w[h, layer:4=1] ← ext → w@1 "; "an input whose last axis is that of the layers")]
fn files_of_layers(group: &str, input: &str, repeat: &str, line: &str) {
    let own = if input.contains("over") { "p.w" } else { "p" };
    let model = format!("dim layer:4, h:4\n\n{group}one(x, p{}):\n  return x * {own}\n\nf(x : {{h}}, {input}):\n  return repeat one over {repeat}\n", if input.contains("over") { " : W" } else { "" });
    let s = system(four_chips(&model, "")).to_string();
    assert!(s.contains(line), "{s}");
}

const TWO_PRODUCTS: &str = "f(x : {t:8, h:4}, u : {h, w:8}, d : {w, h}, v : {h, w}):\n  a = silu(x *[h] u) *[w] d\n  return a *[h] v\n";

/// Without loops the lines stand in the order in which a piece is computed while others are on their way; what the chips divide is cut on each.
#[test_case("  chip: w\n  time: t:2\n", "m1_i0 e1_i0 m2_i0 ar1_i0 m1_i1 e1_i1 m2_i1 ar1_i1 m3_i0 m3_i1"; "the second piece before the second product of the first")]
#[test_case("  chip: w\n  time: h:2\n", "m1_i0 m1_i1 e1 m2_i0 ar1_i0 m2_i1 ar1_i1 m3_i0 m3_i1"; "an axis that is summed away")]
#[test_case("  time: w:2\n", "m1_i0 e1_i0 m2_i0 m1_i1 e1_i1 m2_i1 m3_i0 m3_i1"; "nothing to wait for")]
fn the_order_of_pieces(lines: &str, want: &str) {
    let s = system(four_chips(TWO_PRODUCTS, lines));
    let old = |id: &str| ["m1", "m2", "m3", "ar1", "e1"].contains(&id.split("_i").next().unwrap());
    let all: Vec<String> = s.program.instrs.iter().map(|p| p.instr.id.to_string()).filter(|id| old(id)).collect();
    assert_eq!(all.join(" "), want, "{s}");
    assert!(s.verify().unwrap().violations.is_empty(), "{s}");
}

const ALONE: &str = "the rounds of `t` do not overlap, so nothing is computed while a round communicates\nhelp: ";
const HBM: &str = "memory hbm of chip  dram size=";

/// What is said about the rounds of a loop, and the head of the loop. Without a head, no loops are asked for.
#[test_case("  chip: w\n  time: t:4\n", "", "loop i:4", "write `time: t:4 ahead=1`, because a round communicates once"; "one communication")]
#[test_case("  chip: w, k\n  time: t:4\n", "", "loop i:4", "write `time: t:4 ahead=2`, because a round communicates 2 times in a row"; "two")]
#[test_case("  chip: w, k\n  time: t:2\n", "", "loop i:2", "write `time: t:2 ahead=1`, because a round communicates 2 times in a row, and there are no more pieces"; "fewer pieces than that")]
#[test_case("  chip: w, k\n  time: t:4\n", "1MiB", "loop i:4", "write `time: t:4 ahead=2`, because a round communicates 2 times in a row. Then up to 7296 bytes of `hbm` are used, and not 5248 bytes"; "what it needs")]
#[test_case("  chip: w, k\n  time: t:4\n", "7KiB", "loop i:4", "write `time: t:4 ahead=1`, because a round communicates 2 times in a row, and more does not fit into the memory. Then up to 6272 bytes of `hbm` are used, and not 5248 bytes"; "not enough memory for all")]
#[test_case("  chip: w, k\n  time: t:4\n", "6KiB", "loop i:4", "there is not enough memory for rounds that overlap. With more pieces, each of them needs less"; "not enough memory")]
#[test_case("  chip: w\n  time: t:4 ahead=2\n", "", "", "`ahead=2` changes nothing, because the pieces are written out\nhelp: only the rounds of a loop need it: `moonlet compile --loops`"; "written out")]
#[test_case("  chip: w\n  time: t:4\n", "", "", ""; "written out without ahead")]
#[test_case("  chip: w, k\n  time: t:4 ahead=2\n", "", "loop i:4 ahead=2", ""; "it is there")]
#[test_case("  chip: w, k\n  time: t:4 ahead=1\n", "", "loop i:4 ahead=1", ""; "a smaller one is wanted")]
#[test_case("  chip: w, k\n  time: t:4 ahead=0\n", "", "loop i:4", ""; "they are not to overlap")]
#[test_case("  time: t:4 ahead=0\n", "", "loop i:4", ""; "they are not to overlap, and do not communicate")]
#[test_case("  chip: w\n  time: t:4 ahead=0\n", "", "", "`ahead=0` changes nothing, because the pieces are written out\nhelp: only the rounds of a loop need it: `moonlet compile --loops`"; "not to overlap, but written out")]
#[test_case("  time: t:4\n", "", "loop i:4", ""; "no communication")]
#[test_case("  time: t:4 ahead=1\n", "", "loop i:4", "`ahead=1` changes nothing, because no round communicates"; "ahead without communication")]
fn rounds_that_overlap(lines: &str, memory: &str, head: &str, want: &str) {
    let memory = if memory.is_empty() { String::new() } else { format!("{HBM}{memory}\n") };
    let t = topology(&format!("level chip device\nlevel node = chip × 4  nvswitch bw=900\n{memory}"));
    let lines = lines.replace("chip: w, k", "chip: u.w, d.w, e.k, g.k");
    let cx = Context { loops: !head.is_empty(), ..Context::new(format!("place f on G:\n{lines}").parse().unwrap(), t) };
    let model = flat("f(x : {t:128, h:4}, u : {h, w:8}, d : {w, h}, e : {h, k:8}, g : {k, h}):\n  a = silu(x *[h] u) *[w] d\n  return silu(a *[h] e) *[k] g\n");
    let done = Pipeline::standard().run(&cx, model, None).unwrap();
    let said: Vec<String> = done.warnings.iter().map(|p| [&p.message].into_iter().cloned().chain(p.help.iter().map(|h| format!("help: {h}"))).collect::<Vec<_>>().join("\n")).collect();
    let want = if want.starts_with("write") || want.starts_with("there") { format!("{ALONE}{want}\nhelp: if they are not to overlap, write `time: t:{} ahead=0`, and nothing is said", &head[7..]) } else { want.to_string() };
    assert_eq!(said.join("\n"), want);
    let text = done.ir.to_string();
    assert!(if head.is_empty() { !text.contains(": loop ") } else { text.contains(&format!(": {head} → ")) }, "{text}");
}

/// Every reason why there are no pieces, and what to do.
#[test_case(false, "t:7", "  chip: t\n  time: t:2\n", "the devices pad `t`, so its pieces cannot be written one by one"; "padding")]
#[test_case(true, "t:20", "  chip: t\n  time: t:2\n", "a device has 5 of the entries of `t`, padding included, and rounds of equal size cannot be 2 pieces of them"; "uneven rounds")]
#[test_case(false, "t:8", "  chip: t\n  time: t:3\n", "`t` has 2 entries on a device, so there are no 3 pieces of them"; "too few")]
#[test_case(false, "t:4", "  chip: t\n  time: t:2\n", "`t` has 1 entry on a device, so there are no 2 pieces of it"; "a single one")]
#[test_case(false, "t:4", "  time: h:2\n", "`h` has 1 entry, so there are no 2 pieces of it"; "a single one in all")]
#[test_case(true, "t:9", "  time: t:8\n", "all rounds have the same size, so 8 rounds of 9 entries of `t` would leave the last one empty"; "an empty round")]
fn no_such_pieces(loops: bool, size: &str, lines: &str, want: &str) {
    let (mut cx, model) = four_chips(&format!("f(x : {{{size}, h:1}}):\n  return silu(x)\n"), lines);
    cx.loops = loops;
    assert_eq!(refused((cx, model)), want);
}

/// The size of the whole axis is in what `rmsnorm_apply` computes, and a type says that of a piece.
#[test]
fn a_mean_needs_the_size_of_the_axis() {
    let s = system(four_chips("f(x : {t:3, h:8}):\n  return rmsnorm(x, over=h, eps=1e-5)\n", "  chip: h\n  time: h:2\n")).to_string();
    assert!(s.contains("sumsq x.i1[") && s.contains("rmsnorm_apply x[t, h/chip]"), "{s}");
}

/// With pieces that do not have to be there at the same time, less memory is enough.
#[test_case("", "`hbm` holds 8 KiB, but this line needs 16640 bytes there"; "at once")]
#[test_case("  time: t:8\n", ""; "in pieces")]
fn memory_for_pieces(line: &str, want: &str) {
    let t = topology("level chip device\nlevel node = chip × 4  nvswitch bw=900\nmemory hbm of chip  dram size=8KiB\n");
    let cx = Context { loops: true, ..Context::new(format!("place f on G:\n{line}").parse().unwrap(), t) };
    let model = flat("f(x : {t:64, h:2}, u : {h, w:32}, d : {w, h}):\n  return silu(x *[h] u) *[w] d\n");
    match Pipeline::standard().run(&cx, model, None) {
        Ok(_) => assert_eq!(want, ""),
        Err(e) => assert!(!want.is_empty() && e.to_string().contains(want), "{e}"),
    }
}
