//! Models that a placement cannot be compiled for, and what is said about them: `tests/stops/<subject>.txt`.
//!
//! Each case begins with `--- <why>`, then come the lines of the placement, an empty line, and the model. A comment under a line
//! of the model is what is said about that line. `tests/gathers` has models that are compiled, but not without communication that the
//! placement does not ask for; there the comments are what is said about that.
//!
//! `BLESS=1 cargo test -p moonlet-compile --test stops` writes the comments. Read the changes before you keep them.

mod common;
use common::*;
use moonlet::shapes::draw;
use moonlet_compile::{Context, Failure, Flat, Mistake, Pipeline, Placement, Within};
use moonlet_logical::flat::Site;
use moonlet_logical::Pos;
use test_case::test_case;

const TOPOLOGY: &str = "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";

fn context(lines: &str) -> (Context, String) {
    let text = format!("place f on G:\n{lines}\n");
    (Context::new(Placement::parse(&text).unwrap_or_else(|p| panic!("{}", shown(&p, &text))), topology(TOPOLOGY)), text)
}

fn mistakes(cx: &Context, model: Flat) -> Vec<Mistake> {
    match Pipeline::standard().run(cx, model, None) {
        Err(Failure::Problems { problems, .. }) => problems,
        Err(e) => panic!("{e}"),
        Ok(done) => panic!("it is compiled:\n{}", done.ir),
    }
}

/// The model with what is said about gathering.
fn with_notes(title: &str, lines: &str, model: &str) -> String {
    let (cx, _) = context(lines);
    let done = Pipeline::standard().run(&cx, flat(model), None).unwrap_or_else(|e| panic!("{title}: {e}"));
    assert!(!done.gathers.is_empty(), "{title}: nothing is gathered");
    let mut under = vec![String::new(); model.lines().count()];
    for g in &done.gathers {
        let at = g.site.pos.place(model).unwrap_or_else(|| panic!("{title}: no place for {g}"));
        under[at.line - 1] += &format!("#{}^ {g}\n", " ".repeat(at.column.max(2) - 2));
    }
    model.lines().zip(under).map(|(line, said)| format!("{line}\n{said}")).collect()
}

/// The model with its comments.
fn with_comments(title: &str, lines: &str, model: &str) -> String {
    let (cx, placement) = context(lines);
    let mut under = vec![String::new(); model.lines().count()];
    for m in mistakes(&cx, flat(model)) {
        let p = &m.problem;
        assert_eq!(m.within, Within::Model, "{title}: {}", p.message);
        let at = p.pos.place(model).unwrap_or_else(|| panic!("{title}: no place for {}", p.message));
        // the first column has the #
        let indent = " ".repeat(at.column.max(2) - 2);
        let said = &mut under[at.line - 1];
        *said += &format!("#{indent}^ {}\n", p.message);
        draw(&p.shapes).lines().for_each(|l| *said += &format!("#{indent}| {}\n", &l[2..]));
        p.help.iter().for_each(|h| *said += &format!("#{indent}help: {h}\n"));
        p.calls.iter().for_each(|(f, pos)| *said += &format!("#{indent}in {f}, called in: {}\n", pos.line(model).unwrap().1));
        m.divided.iter().for_each(|pos| *said += &format!("#{indent}divided in: {}\n", pos.line(&placement).unwrap().1));
    }
    model.lines().zip(under).map(|(line, said)| format!("{line}\n{said}")).collect()
}

#[test_case("stops", with_comments, 18; "models that are not compiled")]
#[test_case("gathers", with_notes, 15; "models with communication that the placement does not ask for")]
fn messages(folder: &str, with: fn(&str, &str, &str) -> String, least: usize) {
    let said = |l: &str| l.strip_prefix('#').is_some_and(|l| {
        let l = l.trim_start();
        ["^ ", "| ", "help: ", "divided in: "].iter().any(|s| l.starts_with(s)) || l.starts_with("in ") && l.contains(", called in: ")
    });
    let mut n = 0;
    for path in files(&root().join("tests").join(folder), ".txt") {
        let now = text(&path);
        let rest: String = now.lines().filter(|l| !said(l)).map(|l| format!("{l}\n")).collect();
        let mut parts = rest.split("\n--- ");
        let mut want = parts.next().unwrap().to_string();
        for part in parts {
            let (title, rest) = part.split_once('\n').unwrap();
            let (lines, model) = rest.split_once("\n\n").unwrap_or_else(|| panic!("{title}: no empty line after the placement"));
            want += &format!("\n--- {title}\n{lines}\n\n{}", with(title, lines, &format!("{}\n", model.trim_end())));
            n += 1;
        }
        if std::env::var_os("BLESS").is_some() {
            std::fs::write(&path, want).unwrap();
        } else {
            assert!(now == want, "{} should be\n{want}", path.display());
        }
    }
    assert!(n >= least, "{n} cases");
}

const NORM: &str = "norm(a, w):\n  return unflatten(a * w, h -> p:2, r)\n\nf(x : {t:8, h:8}, w : {h}):\n  return norm(x, w)\n";

/// The comments in the files leave out how it looks.
#[test]
fn both_files() {
    let (cx, placement) = context("  chip: h\n  node: t");
    let all: String = mistakes(&cx, flat(NORM)).iter().map(|m| m.show(("p", &placement), ("m", NORM))).collect();
    let want = "m:2:10: `f`: the placement does not fit `unflatten`: the 4 parts of `chip` cannot share 2 cells of `p` equally, so a piece would end inside of one, in `f = unflatten norm_mul {h → p:2, r:4}`\n  | return unflatten(a * w, h -> p:2, r)\n  |        ^\n  help: one level cannot cut two axes: use two levels, with 2 parts for `p` and 2 for the next axis, or at most 2 parts\n  in norm, called in line 5: return norm(x, w)\n  divided in p:2: chip: h\n";
    assert_eq!(all, want);
    // a mistake in the placement alone is still shown there
    let (cx, placement) = context("  chip: hh");
    let all: String = mistakes(&cx, flat(NORM)).iter().map(|m| m.show(("p", &placement), ("m", NORM))).collect();
    assert_eq!(all, "p:2:9: there is no axis `hh` in `f`\n  | chip: hh\n  |       ^\n  help: did you mean `h`?\n");
}

/// In the order of the file, and each once, although a line can name several axes.
#[test]
fn lines_that_divide() {
    let place = "place f on G:\n  node: t\n  chip: (h · k)\n";
    let divided = ["k", "t", "h"].map(|a| Pos::at(place.rfind(a).unwrap())).into();
    let m = Mistake { divided, ..Mistake::at(&Site { pos: Pos::at(2), ..Site::default() }, "no") };
    assert_eq!(m.show(("p", place), ("m", "f(x)")), "m:1:3: no\n  | f(x)\n  |   ^\n  divided in p:2: node: t\n  divided in p:3: chip: (h · k)\n");
}

fn without_sites(mut f: Flat) -> Flat {
    f.functions.iter_mut().for_each(|f| {
        f.site = Site::default();
        f.steps.iter_mut().for_each(|s| s.site = Site::default());
    });
    f
}

/// A model that no text belongs to is the same model. Then only the message says which step it is.
#[test]
fn a_model_without_a_text() {
    let (with, without) = (flat(NORM), without_sites(flat(NORM)));
    assert_eq!(with, without);
    assert_eq!(with.to_string(), without.to_string());
    let (cx, placement) = context("  chip: h");
    let all: String = mistakes(&cx, without).iter().map(|m| m.show(("p", &placement), ("m", ""))).collect();
    let first = "p: `f`: the placement does not fit `unflatten`: the 4 parts of `chip` cannot share 2 cells of `p` equally, so a piece would end inside of one, in `f = unflatten norm_mul {h → p:2, r:4}`\n  help: ";
    assert!(all.starts_with(first) && all.ends_with("\n  divided in p:2: chip: h\n") && !all.contains(" | "), "{all}");
}

const LAYERS: &str = "g(x, w):\n  return x * w\n\nf(x : {t:8}, w : {layer:2, t}):\n  return repeat g over layer (x ; w)\n";
const PRODUCT: &str = "f(x : {t:8, h:8}, w : {h, o:4}):\n  y = x *[h] w\n  return y\n";

/// Then it is still said which computation needs the communication.
#[test_case("node: layer", LAYERS, "5:10", "return repeat g over layer (x ; w)\n  |        ^"; "from layer to layer")]
#[test_case("node: h", PRODUCT, "2:9", "y = x *[h] w\n  |       ^"; "the sum of a product")]
#[test_case("node: h", "f(x : {t:8, h:8}):\n  y = softmax(x, over=h)\n  return y\n", "2:7", "y = softmax(x, over=h)\n  |     ^"; "an axis that is gathered")]
#[test_case("node: t", PRODUCT, "3:3", "return y\n  | ^"; "the pieces of the result")]
fn links_that_cannot_be_used(line: &str, model: &str, place: &str, code: &str) {
    let mut cx = context(&format!("  {line}")).0;
    cx.topology = topology(&format!("{TOPOLOGY}edge chip[0, 0] — chip[1, 0]  eth bw=9  replace pod\n"));
    let all: String = mistakes(&cx, flat(model)).iter().map(|m| m.show(("p", ""), ("m", model))).collect();
    let said = all.lines().take(3).collect::<Vec<_>>().join("\n");
    assert!(said.starts_with(&format!("m:{place}: ")) && said.contains("not supported yet: communication over the 2 devices of `node`: its links") && said.ends_with(&format!("\n  | {code}")), "{said}");
}

/// Devices with a memory of their own. The compiler leaves all values in the default one.
fn with_memory(compute: &str) -> String {
    format!("{TOPOLOGY}memory dram of chip  dram size=1GiB\nmemory s of chip  scratchpad size=1MiB  from dram\ncompute {compute} in s\n")
}

#[test_case("node: t", "matmul", "m:2:9: `f`: `matmul` is not possible with values in `dram`, because the topology says: `compute matmul in s`, in "; "a computation of the model")]
#[test_case("chip: t", "silu, trim", "p: `trim` is not possible with values in `dram`, because the topology says: `compute silu, trim in s`\n"; "an instruction that padding needs")]
fn only_in_another_memory(line: &str, compute: &str, said: &str) {
    let model = PRODUCT.replace("t:8", "t:7");
    let mut cx = context(&format!("  {line}")).0;
    cx.topology = topology(&with_memory(compute));
    let all: String = mistakes(&cx, flat(&model)).iter().map(|m| m.show(("p", ""), ("m", &model))).collect();
    assert!(all.starts_with(said) && all.contains("\n  help: a placement cannot bring values into another memory yet. "), "{all}");
}

/// The same for the lines that a loop needs to count its rounds.
#[test]
fn a_loop_only_in_another_memory() {
    let model = "g(s, x):\n  s = s + x\n  return s, silu(s)\nf(x : {tok:3, t:8}, s : {t}):\n  z = exp(x)\n  y, all = repeat g over tok (s ; z)\n  return y, all\n";
    let looped = moonlet_logical::Options { loops: true, ..Default::default() };
    let flat = moonlet_logical::flatten(&model.parse().unwrap(), looped).unwrap().0;
    let mut cx = context("  chip: t").0;
    cx.topology = topology(&with_memory("lookup"));
    let all: String = mistakes(&cx, flat).iter().map(|m| m.show(("p", ""), ("m", model))).collect();
    assert!(all.starts_with("p: `lookup` is not possible with values in `dram`, "), "{all}");
}

/// It is the placement that needs too much, and not the compiler that is wrong.
#[test]
fn more_than_the_memory_has() {
    let mut cx = context("  chip: h").0;
    cx.topology = topology(&format!("{TOPOLOGY}memory dram of chip  dram size=1KiB\n"));
    let all: String = mistakes(&cx, flat(&PRODUCT.replace("t:8", "t:4096"))).iter().map(|m| m.show(("p", ""), ("m", PRODUCT))).collect();
    assert!(all.contains("`dram` holds 1 KiB, but this line needs ") && all.ends_with("\n  help: divide it over more devices, or give the topology more memory\n"), "{all}");
}

/// If no line is in the way, the program is the one for the same devices without a word about memory.
#[test]
fn memory_changes_nothing_else() {
    let program = |t: &str| {
        let mut cx = context("  chip: h").0;
        cx.topology = topology(t);
        let text = Pipeline::standard().run(&cx, flat(PRODUCT), None).unwrap().ir.to_string();
        text[text.find("\nprogram").unwrap()..].to_string()
    };
    assert_eq!(program(&with_memory("silu")), program(TOPOLOGY));
}
