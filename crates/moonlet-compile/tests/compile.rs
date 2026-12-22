//! From three texts to the text of a system.

mod common;
use common::*;
use moonlet::System;
use moonlet::ops::Instructions;
use moonlet_compile::{Context, Failure, Flat, Ir, Pass, Pipeline, Placement, Problem};
use std::path::Path;
use std::sync::Arc;

/// Context and model of a placement file.
fn read(file: &Path) -> (Context, Flat) {
    let p = Placement::parse(&text(file)).unwrap();
    let uses = p.uses.clone().unwrap();
    let at = |name: &str| text(&file.parent().unwrap().join(name));
    (Context::new(p, topology(&at(&uses.topology.file))), flat(&at(&uses.logical.file)))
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
        Err(Failure::Problems { problems, .. }) => problems.iter().map(|p| p.message.clone()).collect::<Vec<_>>().join("\n"),
        Err(e) => panic!("{e}"),
        Ok(done) => panic!("{}", done.ir),
    }
}

/// The products are also run, one process per device, and compared with the undivided one: `moonlet-tools/tests/compile.rs`.
#[test]
fn whole_systems() {
    let all = placements(&root().join("tests/systems"));
    assert_eq!(all.len(), 8);
    for p in all {
        let want = text(Path::new(&p.to_str().unwrap().replace(".place.moonlet", ".ir")));
        assert!(system(read(&p)).to_string() == want, "{}", p.display());
    }
}

#[test]
fn threads_change_nothing() {
    let dir = root().join("tests/systems");
    let axes = ["kv", "ffn", "vocab", "(kv · g)", "(kv:2 · g)", "g", "hd"];
    let mut r = Random(5);
    let mut systems = 0;
    let mut stops = 0;
    for k in 0..150 {
        let (mut cx, model) = read(&dir.join("layers-ffn.place.moonlet"));
        let lines: String = (0..1 + r.below(3)).map(|_| format!("  chip: {}\n", axes[r.below(axes.len())])).collect();
        cx.placement = format!("place model on G:\n{lines}").parse().unwrap();
        cx.topology = topology(&format!("level chip device\nlevel node = chip × {}  switch\n", [2, 3, 4, 8, 16][r.below(5)]));
        if r.below(2) == 0 {
            let both = ["node,chip: ffn\n  ffn → (chip·node)", "node,chip: ffn", "node: ffn\n  chip: kv", "node: kv\n  chip: ffn"][r.below(4)];
            cx.placement = format!("place model on G:\n  {both}\n").parse().unwrap();
            cx.topology = topology(&format!("level chip device\nlevel node = chip × {}  switch\nlevel pod = node × {}  ib\n", 2 + r.below(3), 2 + r.below(2)));
        }
        let mut run = |threads| {
            cx.threads = threads;
            match Pipeline::standard().run(&cx, model.clone(), None) {
                Ok(done) => Ok(done.ir.to_string()),
                Err(Failure::Problems { problems, .. }) => Err(shown(&problems, "")),
                Err(e) => panic!("{k}: {lines}{e}"),
            }
        };
        let one = run(1);
        assert!(one == run(4) && one == run(4), "{lines}");
        *if one.is_ok() { &mut systems } else { &mut stops } += 1;
    }
    assert!(systems > 40 && stops > 40, "{systems} systems, {stops} stops");
}

const SORT: &str = "f(x : {tok:8, hidden:6}):\n  y = sort(x, over=hidden)\n  return y\n";

/// An instruction that nothing here knows by name: only its definition is given.
#[test]
fn a_new_instruction() {
    let with_sort = |lines: &str| {
        let (mut cx, model) = four_chips(SORT, lines);
        let mut all = Instructions::standard();
        all.add("sort x{*, over} → {*, over} whole over".parse::<moonlet::OpDef>().unwrap()).unwrap();
        cx.instructions = Arc::new(all);
        (cx, model)
    };
    let want = "\
topology
  level chip device
  level node = chip × 4  nvswitch bw=900

op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:8/chip, hidden:6}
  chip:e1: sort x[tok/chip, hidden] over=hidden → y.s : {tok:8/chip, hidden:6}  after(chip:ld1)
  nvswitch:ag1: all_gather y.s group=chip axis=tok order=[0 1 2 3] → y : {tok:8, hidden:6} ^  after(chip:e1)
  return y
";
    assert_eq!(system(with_sort("  chip: tok\n")).to_string(), want);
    let mut wide = with_sort("  chip: hidden\n");
    wide.1 = flat(&SORT.replace("hidden:6", "hidden:8"));
    let why = refused(wide);
    assert!(why.contains("does not fit sort") && why.contains("hidden"), "{why}");
    assert_eq!(refused(four_chips(SORT, "  chip: tok\n")), "f: there is no instruction sort, in 'y = sort over hidden (x)'");
}

/// What the compiler cannot do is said, and never compiled to something else.
#[test]
fn stops() {
    let product = "f(x : {t:8, h:4}, w : {h, o:16}):\n  y = x *[h] w\n  return y\n";
    let two = "level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=9\n";
    let on = |more: &str, lines: &str| {
        let (mut cx, model) = four_chips(product, lines);
        cx.topology = topology(&format!("{two}{more}"));
        refused((cx, model))
    };
    // also if no line of the placement uses the level that differs
    let uneven = on("level node[1] = chip × 3  pcie bw=64\n", "  node: h\n");
    assert!(uneven.starts_with("not supported yet: a topology where not every node has the same number of chip. node[1] has 3"), "{uneven}");
    let parts = on("edge chip[n, 0] — chip[n, 1]  nvlink bw=900\n", "  chip: h\n");
    assert!(parts.contains("communication over the 4 devices of chip: links with bw=64 join parts of different sizes (2, 1, 1)"), "{parts}");
    let kinds = on("level node[1] = chip × 4  nvlink bw=64\n", "  chip: t\n");
    assert!(kinds.contains("node[1] has nvlink links and the others have pcie"), "{kinds}");
    let cases = [
        // softmax needs all of t
        ("f(x : {t:8, h:4}):\n  y = softmax(x, over=t)\n  return y\n".to_string(), "t", "f: the placement does not fit softmax: axis t must exist and be neither split nor padded: {t:8/chip, h:4}, in 'y = softmax over t (x)'"),
        // two results
        (product.replace("return y", "return y, x"), "h", "not supported yet: f returns 2 values. The IR has one result"),
        // only its gathered form could be returned
        ("f(x : {t:8, h:4}):\n  y = silu(x)\n  return x\n".to_string(), "t", "not supported yet: f returns its input x, which is divided"),
        // the result of a layer is divided, its input is not
        (
            "layer(x : {t:8, h:4}, w : {h, k:4}):\n  y = x *[h] w\n  return rename(y, k -> h)\n\nf(x : {t:8, h:4}, all : {n:3, h, k:4}):\n  return repeat layer over n (x ; all)\n".to_string(),
            "k",
            "the layers of layer have to give what they get, because each reads the result of the one before. They get {t:8, h:4} ^ and give {t:8, h:4/chip}",
        ),
        // the layers themselves
        ("layer(x : {t:8, h:4}, w : {h}):\n  return x * w\n\nf(x : {t:8, h:4}, all : {n:4, h}):\n  return repeat layer over n (x ; all)\n".to_string(), "n", "not supported yet: dividing the layers of n"),
    ];
    for (model, axis, want) in cases {
        let why = refused(four_chips(&model, &format!("  chip: {axis}\n")));
        assert!(why.contains(want), "{why}\ninstead of {want}");
    }
}

/// If an axis has padding, the cells that it adds must not change a sum.
#[test]
fn sums_over_padding() {
    let program = |model: &str| system(four_chips(model, "  chip: h\n")).to_string();
    // silu may write anything there, but w has zeros in these cells
    let s = program("f(x : {t:8, h:6}, w : {h, o:3}):\n  a = silu(x)\n  return a *[h] w\n");
    assert!(s.contains("chip:pd2: pad w axis=h 6→8 value=0 → w.pd : {h:6▹8{0}/chip, o:3}  after(chip:ld2)"), "{s}");
    // both factors went through silu
    let why = refused(four_chips("f(x : {t:8, h:6}):\n  a = silu(x)\n  return a *[h] rename(a, t -> u)\n", "  chip: h\n"));
    assert!(why.contains("matmul would add up the cells that padding adds to h, and nothing says that they are still 0 in a"), "{why}");
    // x.h alone is divided, so w has to be padded before a piece of it can be read
    let one = system(four_chips("f(x : {t:8, h:6}, w : {h, o:3}):\n  return x *[h] w\n", "  chip: x.h\n")).to_string();
    assert!(one.contains("chip:pd2: pad w axis=h 6→8 value=0 → w.pad1 : {h:6▹8{0}/chip, o:3}"), "{one}");
    // the first layer gets zeros, and the others get what the one before made of them
    let layers = |last: &str| format!("layer(x : {{t:8, h:6}}, w : {{h}}):\n  a = x * w\n  s = x *[h] rename(x, t -> u)\n  return {last}\n\nf(x : {{t:8, h:6}}, all : {{n:3, h}}):\n  return repeat layer over n (x ; all)\n");
    assert!(program(&layers("a")).contains("pad all@2"), "zeros stay zeros");
    let why = refused(four_chips(&layers("silu(a)"), "  chip: h\n"));
    assert!(why.contains("nothing says that they are still 0"), "{why}");
}

/// One mistake does not hide another one, and what depends on it is not reported.
#[test]
fn several_mistakes() {
    let model = "f(x : {t:8, h:4}):\n  a = softmax(x, over=t)\n  b = silu(a)\n  c = rmsnorm(x, over=t)\n  d = b + c\n  return d\n";
    let why = refused(four_chips(model, "  chip: t\n"));
    assert_eq!(why.lines().count(), 2, "{why}");
}

/// A value that is read by the layers and after them, and one that each layer has for itself.
#[test]
fn layers() {
    let model = "layer(x : {t:8, h:4}, w : {h}, all : {h}):\n  a = x * w\n  return a * all\n\nf(x : {t:8, h:4}, w : {n:2, h}, all : {h}):\n  first = x * all\n  y = repeat layer over n (first ; w, all)\n  z = y + first\n  return z\n";
    let s = system(four_chips(model, "  chip: t\n")).to_string();
    let want = "  chip:ld1: load x ← ext → x : {t:8/chip, h:4}
  chip:ld1@0: load w@0 ← ext → w@0 : {h:4} ^
  chip:ld1@1: load w@1 ← ext → w@1 : {h:4} ^
  chip:ld2: load all ← ext → all : {h:4} ^
  chip:e1: mul x[t/chip, h], all[h] → first : {t:8/chip, h:4}  after(chip:ld1, chip:ld2)
  chip:e1@0: mul first[t/chip, h], w@0[h] → a@0 : {t:8/chip, h:4}  after(chip:e1, chip:ld1@0)
  chip:e2@0: mul a@0[t/chip, h], all[h] → layer@0 : {t:8/chip, h:4}  after(chip:e1@0, chip:ld2)
  chip:e1@1: mul layer@0[t/chip, h], w@1[h] → a@1 : {t:8/chip, h:4}  after(chip:e2@0, chip:ld1@1)
  chip:e2@1: mul a@1[t/chip, h], all[h] → layer@1 : {t:8/chip, h:4}  after(chip:e1@1, chip:ld2)
  chip:e2: add layer@1[t/chip, h], first[t/chip, h] → z.s : {t:8/chip, h:4}  after(chip:e2@1, chip:e1)
  nvswitch:ag1: all_gather z.s group=chip axis=t order=[0 1 2 3] → z : {t:8, h:4} ^  after(chip:e2)
  return z
";
    assert_eq!(s.split("program\n").nth(1).unwrap(), want);

    // the layers give back what they get
    let nothing = model.replace("return a * all", "return x");
    let s = system(four_chips(&nothing, "  chip: t\n")).to_string();
    assert!(s.contains("chip:e2: add first[t/chip, h], first[t/chip, h] → z.s : {t:8/chip, h:4}  after(chip:e1)"), "{s}");

    // each layer has its own entry of w, so it cannot be read as a whole
    let both = model.replace("return z", "return softmax(w, over=n)");
    let why = refused(four_chips(&both, "  chip: t\n"));
    assert!(why.contains("w is read by the layers one by one, and also as a whole"), "{why}");
}

/// A pass of another crate: returns another value.
struct Rename(&'static str);
impl Pass for Rename {
    type From = Flat;
    type To = Flat;
    fn name(&self) -> &str {
        "rename"
    }
    fn run(&self, _: &Context, mut ir: Flat) -> Result<(Flat, Vec<Problem>), Vec<Problem>> {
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
    fn run(&self, _: &Context, mut ir: System) -> Result<(System, Vec<Problem>), Vec<Problem>> {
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
    assert_eq!(p.push(Rename("y")).unwrap_err(), "the pass rename reads the logical IR, but lower before it makes the system IR");
    assert_eq!(p.insert_before("divide", Break(false)).unwrap_err(), "the pass break makes the system IR, but divide after it reads the logical IR");
    assert_eq!(p.insert_after("nothing", Break(false)).unwrap_err(), "there is no pass nothing. There is divide, lower");
    p.push(Break(false)).unwrap();
    assert_eq!(p.push(Break(false)).unwrap_err(), "there is a pass break already");
    p.insert_before("divide", Rename("y")).unwrap();
    assert_eq!(names(&p), ["rename", "divide", "lower", "break"]);

    let (cx, model) = four_chips("f(x : {t:8}):\n  y = silu(x)\n  return y\n", "  chip: t\n");
    let mut seen = vec![];
    let done = p.watch(&cx, model.clone(), Some("lower"), &mut |name, ir| seen.push((name.to_string(), ir.kind().to_string()))).unwrap();
    assert_eq!(seen.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), [("rename", "logical IR"), ("divide", "divided IR"), ("lower", "system IR")]);
    assert_eq!(done.times.iter().map(|t| t.0.as_str()).collect::<Vec<_>>(), ["rename", "divide", "lower"]);
    // the wrong kind at the start
    let system = system((cx.clone(), model.clone()));
    assert_eq!(p.run(&cx, system, None).unwrap_err().to_string(), "the pass rename reads the logical IR, but it is given the system IR");
}

/// A mistake of a pass is found directly after it, and is not blamed on the input.
#[test]
fn wrong_passes_are_named() {
    let (cx, model) = four_chips("f(x : {t:8}):\n  y = silu(x)\n  return y\n", "  chip: t\n");
    let mut p = Pipeline::standard();
    p.insert_before("divide", Rename("nowhere")).unwrap();
    let e = p.run(&cx, model.clone(), None).unwrap_err().to_string();
    assert_eq!(e, "rename is wrong, which is a mistake of the compiler and not of the input: f returns nowhere, which is not there");
    let mut p = Pipeline::standard();
    p.push(Break(true)).unwrap();
    let e = p.run(&cx, model, None).unwrap_err();
    assert!(matches!(&e, Failure::Wrong { pass, .. } if pass == "break"), "{e}");
}

/// The text for people says for every value how it is divided, and which rule says so.
#[test]
fn divided_text() {
    let (cx, model) = read(&root().join("tests/systems/product-hidden.place.moonlet"));
    let done = Pipeline::standard().run(&cx, model, Some("divide")).unwrap();
    assert_eq!(done.ir.to_string(), text(&root().join("tests/systems/product-hidden.divided")));
    // with the reasons for the order of the communication, for its stages and for the padding
    for name in ["padded", "stages"] {
        let (cx, model) = read(&root().join(format!("tests/systems/{name}.place.moonlet")));
        let done = Pipeline::standard().run(&cx, model, Some("divide")).unwrap();
        assert_eq!(done.ir.to_string(), text(&root().join(format!("tests/systems/{name}.divided"))));
    }
    let Ir::Divided(d) = done.ir else { unreachable!() };
    let y = d.values("product").unwrap().into_iter().find(|(n, _)| *n == "y").unwrap();
    assert_eq!(y.1.to_string(), "{tok:8, ffn:16} ^");
}

#[test]
fn everything_can_go_to_other_threads() {
    fn both<T: Send + Sync + 'static>() {}
    both::<(Context, Pipeline, Ir, Failure, moonlet_compile::Divided)>();
}
