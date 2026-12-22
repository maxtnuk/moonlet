//! Models that a placement cannot be compiled for, and what is said about them: `tests/stops/<subject>.txt`.
//!
//! Each case begins with `--- <why>`, then come the lines of the placement, an empty line, and the model. A comment under a line
//! of the model is what is said about that line.
//!
//! `BLESS=1 cargo test -p moonlet-compile --test stops` writes the comments. Read the changes before you keep them.

mod common;
use common::*;
use moonlet_compile::{Context, Failure, Flat, Mistake, Pipeline, Placement, Within};
use moonlet_logical::flat::Site;
use moonlet_logical::Pos;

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
        p.help.iter().for_each(|h| *said += &format!("#{indent}help: {h}\n"));
        p.calls.iter().for_each(|(f, pos)| *said += &format!("#{indent}in {f}, called in: {}\n", pos.line(model).unwrap().1));
        m.divided.iter().for_each(|pos| *said += &format!("#{indent}divided in: {}\n", pos.line(&placement).unwrap().1));
    }
    model.lines().zip(under).map(|(line, said)| format!("{line}\n{said}")).collect()
}

#[test]
fn messages() {
    let said = |l: &str| l.strip_prefix('#').is_some_and(|l| {
        let l = l.trim_start();
        ["^ ", "help: ", "divided in: "].iter().any(|s| l.starts_with(s)) || l.starts_with("in ") && l.contains(", called in: ")
    });
    let mut n = 0;
    for path in files(&root().join("tests/stops"), ".txt") {
        let now = text(&path);
        let rest: String = now.lines().filter(|l| !said(l)).map(|l| format!("{l}\n")).collect();
        let mut parts = rest.split("\n--- ");
        let mut want = parts.next().unwrap().to_string();
        for part in parts {
            let (title, rest) = part.split_once('\n').unwrap();
            let (lines, model) = rest.split_once("\n\n").unwrap_or_else(|| panic!("{title}: no empty line after the placement"));
            want += &format!("\n--- {title}\n{lines}\n\n{}", with_comments(title, lines, &format!("{}\n", model.trim_end())));
            n += 1;
        }
        if std::env::var_os("BLESS").is_some() {
            std::fs::write(&path, want).unwrap();
        } else {
            assert!(now == want, "{} should be\n{want}", path.display());
        }
    }
    assert!(n >= 20, "{n} cases");
}

const NORM: &str = "norm(a, w):\n  return softmax(a * w, over=h)\n\nf(x : {t:8, h:8}, w : {h}):\n  return norm(x, w)\n";

/// The comments in the files leave out how it looks.
#[test]
fn both_files() {
    let (cx, placement) = context("  chip: h\n  node: t");
    let all: String = mistakes(&cx, flat(NORM)).iter().map(|m| m.show(("p", &placement), ("m", NORM))).collect();
    let want = "m:2:10: f: the placement does not fit softmax: axis h must exist and be neither split nor padded: {t:8/node, h:8/chip} f64, in 'f = softmax over h (norm_mul)'
  | return softmax(a * w, over=h)
  |        ^
  help: divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it
  in norm, called in line 5: return norm(x, w)
  divided in p:2: chip: h
";
    assert_eq!(all, want);
    // a mistake in the placement alone is still shown there
    let (cx, placement) = context("  chip: hh");
    let all: String = mistakes(&cx, flat(NORM)).iter().map(|m| m.show(("p", &placement), ("m", NORM))).collect();
    assert_eq!(all, "p:2:9: there is no axis hh in f\n  | chip: hh\n  |       ^\n  help: did you mean h?\n");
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
    let first = "p: f: the placement does not fit softmax: axis h must exist and be neither split nor padded: {t:8, h:8/chip} f64, in 'f = softmax over h (norm_mul)'\n  help: ";
    assert!(all.starts_with(first) && all.ends_with("\n  divided in p:2: chip: h\n") && !all.contains(" | "), "{all}");
}

/// Then it is still said which computation needs the communication.
#[test]
fn links_that_cannot_be_used() {
    let replaced = topology(&format!("{TOPOLOGY}edge chip[0, 0] — chip[1, 0]  eth bw=9  replace pod\n"));
    let at = |cx: &Context, model: &str| {
        let all: Vec<String> = mistakes(cx, flat(model)).iter().map(|m| m.show(("p", ""), ("m", model))).collect();
        all.concat().lines().take(3).collect::<Vec<_>>().join("\n")
    };
    let layers = "g(x, w):\n  return x * w\n\nf(x : {t:8}, w : {layer:2, t}):\n  return repeat g over layer (x ; w)\n";
    let product = "f(x : {t:8, h:8}, w : {h, o:4}):\n  y = x *[h] w\n  return y\n";
    for (line, model, place, code) in [
        ("  node: layer", layers, "5:10", "return repeat g over layer (x ; w)\n  |        ^"),
        ("  node: h", product, "2:9", "y = x *[h] w\n  |       ^"),
        ("  node: t", product, "3:3", "return y\n  | ^"),
    ] {
        let mut cx = context(line).0;
        cx.topology = replaced.clone();
        let said = at(&cx, model);
        assert!(said.starts_with(&format!("m:{place}: ")) && said.contains("not supported yet: communication over the 2 devices of node: its links") && said.ends_with(&format!("\n  | {code}")), "{said}");
    }
}
