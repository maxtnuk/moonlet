//! `moonlet show` with the name of a line. The two lines of a small model are in `docs/plan/why.md`; see `docs.rs`.

mod common;

use common::{compiles, output, three, tool, folder, moonlet, s, this_test};
use std::path::{Path, PathBuf};
use test_case::test_case;

fn corpus(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../moonlet/tests/corpus").join(file)
}

/// Lines of the file itself define `tops` and `warp`. Nobody else has heard of them.
const OWN: &str = "topology
  level chip device
  level node = chip × 4  nvswitch bw=900

op tops x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over
op warp x{*, a, b} → {*, a} keep a, sum b

program
  chip:ld1: load x ← ext → x : {tok:8/chip, h:16} f64
  chip:e1: silu x[tok/chip, h] → s : {tok:8/chip, h:16} f64  after(chip:ld1)
  nvswitch:ag1: all_gather s group=chip axis=tok order=[0 1 2 3] → g : {tok:8, h:16} f64 ^  after(chip:e1)
  chip:e2: silu g[tok/chip, h] → p : {tok:8/chip, h:16} f64  after(nvswitch:ag1)
  chip:e3: rename g[tok, h] tok→t → r : {t:8, h:16} f64 ^  after(nvswitch:ag1)
  chip:e4: flatten r[t, h] t,h→th → th : {th:128} f64 ^  after(chip:e3)
  chip:e5: tops th[th] over=th k=best:2 → v : {best:2} f64 ^, n : {best:2} i32 ^  after(chip:e4)
  chip:e6: warp g[tok, h] a=h b=tok → q : {h:16} f64 ^  after(nvswitch:ag1)
  return v
";

#[test]
fn instructions_of_the_file_and_axes_with_other_names() {
    let file = folder("why-own").join("x.system.moonlet");
    std::fs::write(&file, OWN).unwrap();
    let (code, out, err) = moonlet(&["show", s(&file), "nvswitch:ag1"]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, "\
nvswitch:ag1  all_gather s → g  among chip, over nvswitch
  state      tok:8/chip: each chip has 1 of 4 pieces of tok
  made by    e1 silu keeps tok
             ld1 load x reads only the device's piece of tok
  needed by  e2 silu reads only the device's piece of tok of g
             e5 tops needs all of th (whole th)
             e6 warp sums over tok (sum tok): with pieces, the result would be a
               partial sum
             on the way, e3 rename keeps tok as t
             on the way, e4 flatten keeps t as th
");
}

#[test_case("valid/ops-innet", "sw.node:nr1", "\
sw.node:nr1  switch_reduce o.p → o.c1  among chip, over sw.node
  state      +chip.a +chip.b: each device has only a part of the sum
  adds       order=[0 1 2 3 4 5 6 7]
  made by    chip.a: m5 matmul sums over kv (sum kv), and kv is split over
               chip.a
             m1 matmul, m2 matmul, e3 rotate_half, e4 mul, e5 rotate_half, and 8
               more keep kv
             ld3 load W, ld4 load V, ld5 load O read only the device's piece of
               kv
             chip.b: m5 matmul sums over g (sum g), and g is split over chip.b
             m1 matmul, e3 rotate_half, e4 mul, m3 matmul, e9 softmax, and 3
               more keep g
             ld3 load W, ld5 load O read only the device's piece of g
  needed by  e12 add needs the complete sum
             on the way, nr2 switch_reduce passes it on
"; "a switch, and digits of a level with different reasons")]
#[test_case("valid/stage-2", "pcie:ar2", "\
pcie:ar2  all_reduce y.p1 → y  among chip in the groups {0 2} {1 3}, over pcie
  state      +chip: each chip has only a part of the sum
  made by    m1 matmul sums over hidden (sum hidden), and hidden is split over
               chip
             ar1 all_reduce passes it on
             ld1 load x, ld2 load W read only the device's piece of hidden
  needed by  the result y must be the complete sum
"; "a stage")]
#[test_case("loops/layers", "ib:sd1@1", "\
ib:sd1@1  send r@1 → r@1.to1  from node:0 to node:1, over ib
  state      @node:0: only the devices of node:0 have r@1
  made by    e2@1 add makes r@1 there
  needed by  on node:1, e1@2 mul, e2@2 add read r@1.to1
"; "a send")]
#[test_case("sections/prep-train", "pcie:mv1", "\
train/pcie:mv1  move x → x  from prep to train, over pcie
  state      only the device of the program prep has x
  made by    prep/cpu:m1 matmul makes x there
  needed by  m1 matmul reads x
             hidden:4/chip: each chip has 1 of 2 pieces of hidden
"; "a move")]
#[test_case("pieces/nested", "noc:ag1", "\
noc:ag1  all_gather product → y  among core, over noc
  state      tok:256/core: each core has 1 of 4 pieces of tok
  made by    m1 matmul in lp2, e1 mul in lp1, e2 silu in lp3 keep tok
             lp1 loop, lp2 loop in lp1, lp3 loop in lp1 pass it on
             ld1 load x reads only the device's piece of tok
  needed by  the result y is returned whole
"; "through the rounds of loops")]
fn an_answer(file: &str, id: &str, want: &str) {
    let (code, out, err) = moonlet(&["show", s(&corpus(&format!("{file}.system.moonlet"))), id]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, want);
}

#[test_case("loops/layers", "nvswitch:ar1@l", "is in a loop over layers, so give the number of a round: `nvswitch:ar1@0`, "; "a line of all rounds")]
#[test_case("loops/layers", "nvswitch:ar9", "there is no line `nvswitch:ar9`; the lines that communicate are `nvswitch:ar1@0`, "; "no such line")]
#[test_case("loops/layers", "chip:e1@0", "this line is not communication, every device does it by itself: `chip:e1@0: mul "; "a line that computes")]
#[test_case("pieces/joined", "core:m1", "this line is not communication"; "a line that computes in a loop")]
#[test_case("sections/ping-pong", "pcie:mv1", "several lines have the name `pcie:mv1`; give the program or the loop too: `a/pcie:mv1`, `b/pcie:mv1`"; "a name that two programs have")]
fn no_answer(file: &str, id: &str, says: &str) {
    let (code, out, err) = moonlet(&["show", s(&corpus(&format!("{file}.system.moonlet"))), id]);
    assert!(code == 1 && out.is_empty() && err.contains(says), "{code}: {err}");
}

/// In every round, each chip has a piece of `h`, of the piece of `a` that all chips read in this round. The second loop has the same names.
const ROUNDS: &str = "topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {a:64, h:16} f64 ^
  chip:ld2: load s0 ← ext → s0 : {h:16} f64 ^
  chip:lp1: loop i:8 carry s=s0 → s8 : {h:16} f64 ^, y : {a:64, h:16} f64 ^  after(chip:ld1, chip:ld2)
    chip:e1: mul x[a/i, h/chip], s[h/chip] → p : {a:64/i, h:16/chip} f64
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → y.i : {a:64/i, h:16} f64 ^  after(chip:e1)
    chip:e2: silu s[h/chip] → r : {h:16/chip} f64
    nvswitch:ag2: all_gather r group=chip axis=h order=[0 1 2 3] → s.n : {h:16} f64 ^  after(chip:e2)
    yield s.n, y.i
  chip:lp2: loop i:8 → z : {h:16} f64 ^  after(chip:lp1)
    chip:e1: sumsq y[a/(i·chip), h] over=a → p : {h:16} f64 +chip +i
    nvswitch:ar1: all_reduce p group=chip op=sum order=[0 1 2 3] → q : {h:16} f64 ^ +i  after(chip:e1)
    yield q
  return z
";

#[test_case("lp1/nvswitch:ag1", "\
nvswitch:ag1  all_gather p → y.i
    among chip, over nvswitch, in every round of lp1 (i = 0..7)
  state      h:16/chip: each chip has 1 of 4 pieces of h
             a:64/i: every round of i takes 1 of 8 pieces of a
  made by    e1 mul keeps h
             e1 mul reads only the device's piece of h of x, which every device
               has whole
             e1 mul reads only the device's piece of h of s, which every device
               has whole
  needed by  e1 sumsq in lp2 does not work with pieces of h: `y` is read cut as
               `{a:64/(i·chip), h:16/chip} f64`, where digit `chip` appears
               twice
             on the way, lp1 loop passes it on
"; "a piece of a device in the piece of a round")]
#[test_case("nvswitch:ag2", "\
nvswitch:ag2  all_gather r → s.n
    among chip, over nvswitch, in every round of lp1 (i = 0..7)
  state      h:16/chip: each chip has 1 of 4 pieces of h
  made by    e2 silu keeps h
             e2 silu reads only the device's piece of h of s, which every device
               has whole
  needed by  lp1 loop carries it from round to round as s, and begins with s0,
               which is whole
             e1 mul, e2 silu read only the device's piece of h of s
             nobody: s8 is neither read nor returned
             on the way, lp1 loop passes it on
"; "what the next round needs")]
#[test_case("nvswitch:ar1", "\
nvswitch:ar1  all_reduce p → q
    among chip, over nvswitch, in every round of lp2 (i = 0..7)
  state      +chip: each chip has only a part of the sum
             +i: every round of i has only a part of the sum
  adds       ((0 + 1) + 2) + 3, by the place in the group
  made by    e1 sumsq sums over a (sum a), and a is split over chip
             e1 sumsq reads only the device's piece of a of y, which every
               device has whole
  needed by  the result z must be the complete sum
             on the way, lp2 loop passes it on
"; "a sum over devices in a sum over rounds")]
fn in_rounds(id: &str, want: &str) {
    let file = folder(&format!("why-rounds-{}", id.replace([':', '/'], "-"))).join("x.system.moonlet");
    std::fs::write(&file, ROUNDS).unwrap();
    let (code, out, err) = moonlet(&["show", s(&file), id]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, want);
}

const FOUR: &str = "topology\n  level core device\n  level chip = core × 4  noc bw=64\n\nprogram\n";

#[test_case("  core:ld1: load x ← ext → x : {a:4} f64 ^\n  noc:bc1: broadcast x group=core root=0 → y : {a:4} f64 ^  after(core:ld1)\n  return y\n", "noc:bc1", "one device has the value of this line"; "a root")]
#[test_case("  core:ld1: load x ← ext → x : {a:4/core} f64\n  core:e1: silu x[a] → y : {a:4} f64 ^  after(core:ld1)\n  return y\n", "core:e1", "the plan has 1 violation, so nobody can say what a line is for"; "a mistake")]
fn refused(program: &str, id: &str, says: &str) {
    let file = folder(&format!("why-refused-{}", id.replace(':', "-"))).join("x.system.moonlet");
    std::fs::write(&file, format!("{FOUR}{program}")).unwrap();
    let (code, out, err) = moonlet(&["show", s(&file), id]);
    assert!(code == 1 && out.is_empty() && err.contains(says), "{code}: {err}");
}

/// Every line of communication outside of loops has an answer that names all three parts, within the width.
#[test]
fn all_communication() {
    let mut asked = 0;
    for dir in ["valid", "sections", "memory", "pieces"] {
        for f in std::fs::read_dir(corpus(dir)).unwrap().map(|e| e.unwrap().path()) {
            let text = std::fs::read_to_string(&f).unwrap();
            let mut section = String::new();
            for line in text.lines().filter(|l| !l.starts_with("    ")) {
                if let Some(head) = line.strip_prefix("program ") {
                    section = format!("{}/", head.split(' ').next().unwrap());
                }
                let Some((id, rest)) = line.trim_start().split_once(": ") else { continue };
                if !["all_reduce", "all_gather", "switch_reduce", "send", "move"].contains(&rest.split(' ').next().unwrap()) || line.starts_with("op ") {
                    continue;
                }
                let (code, out, err) = moonlet(&["show", s(&f), &format!("{section}{id}")]);
                assert_eq!((code, err.as_str()), (0, ""), "{} {id}", f.display());
                assert!(["\n  state ", "\n  made by ", "\n  needed by "].iter().all(|p| out.contains(p)), "{out}");
                assert!(out.lines().all(|l| l.chars().count() <= 80), "{out}");
                asked += 1;
            }
        }
    }
    assert!(asked > 60, "{asked}");
}

/// Axes change their names on the way from `x` and `V` to the result.
const NAMES: &str = "f(x : {tok:8, hidden:16}, W : {kv:4, d:4, out:8}, V : {out, hidden}):
  s = silu(unflatten(x, hidden -> kv:4, d:4))
  y = s *[kv, d] W
  h = silu(y *[out] V)
  t = unflatten(h, hidden -> a:4, b:4)
  return rename(flatten(t, a, b -> all), tok -> t)
";
const TWO: &str = "f(x : {tok:8, hidden:6}, W : {hidden, ffn:12}, V : {ffn, hidden}):\n  return silu(x *[hidden] W) *[ffn] V\n";
const LAYERS: &str = "g(x : {tok, h}, W : {h, ffn}, V : {ffn, h}):\n  return x + silu(x *[h] W) *[ffn] V\n\nf(x : {tok:8, h:8}, W : {layer:4, h, ffn:12}, V : {layer, ffn, h}):\n  return repeat g over layer (x ; W, V)\n";
const PODS: &str = "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";

/// Writes `<name>.place.moonlet`, and its model and topology.
fn placement(folder: &Path, name: &str, model: &str, lines: &str) -> PathBuf {
    std::fs::write(folder.join(format!("{name}.logical.moonlet")), model).unwrap();
    std::fs::write(folder.join("pods.topo.moonlet"), PODS).unwrap();
    let file = folder.join(format!("{name}.place.moonlet"));
    std::fs::write(&file, format!("place f on G:\n{lines}")).unwrap();
    file
}

fn compiled(folder: &Path, placement: &Path, options: &[&str]) -> PathBuf {
    let file = folder.join("x.system.moonlet");
    let (code, _, err) = compiles(placement, &[&["-o", s(&file)], options].concat());
    assert_eq!(code, 0, "{err}");
    file
}

/// `placement` and the files next to it are those that the plan was made from.
fn from(system: &Path, id: &str, placement: &Path, options: &[&str]) -> (i32, String, String) {
    output(tool(&["show", s(system), id]).args(three(placement).iter().flat_map(|f| ["--from", f])).args(options))
}

/// What stands after `begins at`, and the warnings.
fn begins(system: &Path, id: &str, placement: &Path) -> (String, String) {
    let (code, out, err) = from(system, id, placement, &["--width", "1000"]);
    assert_eq!(code, 0, "{err}");
    let (before, said) = out.split_once("  begins at  ").unwrap_or_else(|| panic!("{out}"));
    assert_eq!(moonlet(&["show", s(system), id, "--width", "1000"]).1, before, "without the placement, the rest is the same");
    let folder = format!("{}/", s(placement.parent().unwrap()));
    (said.replace("\n             ", "\n").replace(&folder, "").trim_end().to_string(), err.replace(&folder, ""))
}

const CACHE: &str = "f(q : {tok:8, ffn:4}, kc : {tok, ffn}):\n  kc = q + kc\n  y = silu(kc)\n  return y, kc\n";
const OF_NAMES: &str = "  chip: x.hidden, W.kv\n  chip: V.hidden\n  node: tok\n";
const OF_TWO: &str = "  # both levels\n  node,chip: ffn\n  ffn → (chip·node)\n";
const OF_LAYERS: &str = "  node: layer\n  chip: ffn\n";

#[test_case(NAMES, OF_NAMES, "nvswitch:ar1", &[], "x.place.moonlet:2: chip: x.hidden, W.kv"; "unflatten")]
#[test_case(NAMES, OF_NAMES, "nvswitch:ag1", &[], "x.place.moonlet:3: chip: V.hidden"; "unflatten and flatten and rename")]
#[test_case(NAMES, OF_NAMES, "ib:ag2", &[], "x.place.moonlet:4: node: tok"; "rename")]
#[test_case(TWO, OF_TWO, "nvswitch:ar1", &[], "x.place.moonlet:3: node,chip: ffn"; "an axis over two levels, the inner one")]
#[test_case(TWO, OF_TWO, "ib:ar2", &[], "x.place.moonlet:3: node,chip: ffn"; "an axis over two levels, the outer one")]
#[test_case(TWO, "  chip: V.ffn\n  chip: W.ffn\n", "nvswitch:ar1", &[], "x.place.moonlet:2: chip: V.ffn\nx.place.moonlet:3: chip: W.ffn"; "an axis that two lines divide")]
#[test_case(TWO, "  chip: W.ffn\n", "nvswitch:ar1", &[], "x.place.moonlet:2: chip: W.ffn\nno line of x.place.moonlet divides ffn of V"; "the other operand is cut to fit")]
#[test_case(LAYERS, OF_LAYERS, "nvswitch:ar1@0", &[], "x.place.moonlet:3: chip: ffn"; "layers one by one")]
#[test_case(LAYERS, OF_LAYERS, "nvswitch:ar1@1", &["--loops"], "x.place.moonlet:3: chip: ffn"; "a loop over layers")]
#[test_case(LAYERS, OF_LAYERS, "ib:sd1@1", &["--loops"], "x.place.moonlet:2: node: layer"; "a send")]
// the input kc is whole, and the result with its name is not
#[test_case(CACHE, "  chip: q.ffn\n  chip: kc.new.ffn\n", "nvswitch:ag1", &[], "x.place.moonlet:2: chip: q.ffn\nno line of x.place.moonlet divides ffn of kc"; "a result next to an input")]
fn the_line_of_the_placement(model: &str, lines: &str, id: &str, options: &[&str], want: &str) {
    let folder = folder(&this_test());
    let place = placement(&folder, "x", model, lines);
    let system = compiled(&folder, &place, options);
    assert_eq!(begins(&system, id, &place), (want.to_string(), String::new()));
}

/// The system was made from other lines than those that are asked about.
#[test_case(TWO, "  chip: ffn\n", "  node: ffn\n", "nvswitch:ar1", "no line: W has pieces of ffn over chip, but the placement divides it over node, in y.place.moonlet:2: node: ffn\nno line: V has pieces of ffn over chip, but the placement divides it over node, in y.place.moonlet:2: node: ffn", "W has pieces of ffn over chip, but the placement divides it over node"; "over other devices")]
#[test_case(TWO, "  chip: ffn\n", "  node: tok\n", "nvswitch:ar1", "no line of y.place.moonlet divides ffn of W, V", "x has all of tok"; "not at all")]
#[test_case(TWO, "  chip: ffn\n  node: tok\n", "  chip: ffn\n", "nvswitch:ar1", "y.place.moonlet:2: chip: ffn", "x has pieces of tok over node, but no line"; "only something else is different")]
#[test_case(LAYERS, "  node: layer (2·2)\n", "  node: layer (1·3)\n", "ib:sd1@1", "no line: e2@1 add is not where the placement has layer 1, which is node:1, in y.place.moonlet:2: node: layer (1·3)", "W@1 is on node:0"; "layers on other devices")]
#[test_case(LAYERS, "  node: layer (2·2)\n", "  chip: h\n", "ib:sd1@1", "no line of y.place.moonlet divides layers", "x has all of h"; "layers that are not divided")]
#[test_case(LAYERS, "  node: layer (2·2)\n", "  chip: layer (1·1·1·1)\n", "ib:sd1@1", "no line: the placement divides layer over chip, and not over node, in y.place.moonlet:2: chip: layer (1·1·1·1)", "W@0 is on node:0"; "layers over another level")]
fn another_placement(model: &str, lines: &str, asked: &str, id: &str, want: &str, warning: &str) {
    let folder = folder(&this_test());
    let system = compiled(&folder, &placement(&folder, "x", model, lines), &[]);
    let (said, err) = begins(&system, id, &placement(&folder, "y", model, asked));
    assert_eq!(said, want);
    assert!(err.starts_with(&format!("x.system.moonlet: warning: this is not what y.place.moonlet makes: {warning}")), "{err}");
}

/// A system for `TWO`, with rounds over `tok`. The compiler makes no such loops.
const BY_HAND: &str = "topology
  level chip device
  level node = chip × 4  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:6} f32 ^
  chip:ld2: load W ← ext → W : {hidden:6, ffn:12/chip} f32 ^node
  chip:ld3: load V ← ext → V : {ffn:12, hidden:6} f32 ^
  chip:lp1: loop i:4 → f : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:m1: matmul x[tok/i, hidden], W[hidden, ffn/chip] contract=hidden → dot : {tok:8/i, ffn:12/chip} f32 ^node
    chip:e1: silu dot[tok/i, ffn/chip] → silu : {tok:8/i, ffn:12/chip} f32 ^node  after(chip:m1)
    chip:m2: matmul silu[tok/i, ffn/chip], V[ffn/chip, hidden] contract=ffn → f.p : {tok:8/i, hidden:6} f32 ^node +chip  after(chip:e1)
    nvswitch:ar1: all_reduce f.p group=chip op=sum order=[0 1 2 3] → f.i : {tok:8/i, hidden:6} f32 ^  after(chip:m2)
    yield f.i
  return f
";

/// The first line can still be explained if the result is computed in another way.
#[test]
fn with_another_line() {
    let folder = folder("why-another-line");
    let place = placement(&folder, "x", TWO, "  chip: ffn\n");
    let system = folder.join("x.system.moonlet");
    assert_eq!(compiles(&place, &["-o", s(&system)]).0, 0);
    let text = std::fs::read_to_string(&system).unwrap();
    let by = text.lines().find(|l| l.contains(" → f : ")).unwrap().trim().split(": ").next().unwrap();
    let longer = text.replace("  return f\n", &format!("  chip:x1: scale f[tok, hidden] by=1 → g : {{tok:8, hidden:6}} f32 ^  after({by})\n  return g\n"));
    assert_ne!(longer, text);
    std::fs::write(&system, longer).unwrap();
    let (said, err) = begins(&system, "nvswitch:ar1", &place);
    assert_eq!(said, "x.place.moonlet:2: chip: ffn");
    assert!(err.starts_with("x.system.moonlet: warning: it is not certain that this computes the model of x.place.moonlet: ") && err.lines().count() == 1, "{err}");
}

#[test]
fn written_by_hand() {
    let folder = folder("why-by-hand");
    let system = folder.join("x.system.moonlet");
    std::fs::write(&system, BY_HAND).unwrap();
    let place = placement(&folder, "x", TWO, "  chip: ffn\n");
    let (said, err) = begins(&system, "nvswitch:ar1", &place);
    assert_eq!(said, "x.place.moonlet:2: chip: ffn");
    let warnings: Vec<&str> = err.lines().collect();
    // its loop is compared with the model, and computes the same
    assert_eq!(warnings.len(), 1, "{err}");
    assert_eq!(warnings[0], "x.system.moonlet: warning: this is not what x.place.moonlet makes: V has all of ffn, but the placement divides it over chip, in x.place.moonlet:2: chip: ffn");
}

/// A loop that carries a value and makes pieces cannot be compared with the model, and that is said.
#[test]
fn a_loop_that_cannot_be_compared() {
    let folder = folder(&this_test());
    let system = folder.join("x.system.moonlet");
    let text = BY_HAND.replace("loop i:4 → ", "loop i:4 carry s=x → last : {tok:8, hidden:6} f32 ^, ").replace("yield ", "yield s, ");
    assert_ne!(text, BY_HAND);
    std::fs::write(&system, text).unwrap();
    let (said, err) = begins(&system, "nvswitch:ar1", &placement(&folder, "x", TWO, "  chip: ffn\n"));
    assert_eq!(said, "x.place.moonlet:2: chip: ffn");
    assert!(err.contains("x.system.moonlet: warning: this was not compared with the model of x.place.moonlet: "), "{err}");
}

/// The rounds cut what the devices have, so `V.r` is split over `chip` and `i`. The placement knows only `chip`.
#[test]
fn rounds_that_cut_the_same_axis() {
    let folder = folder(&this_test());
    let system = folder.join("x.system.moonlet");
    let head = &BY_HAND[..BY_HAND.find("  chip:lp1").unwrap()];
    std::fs::write(&system, format!("{head}  chip:lp1: loop i:3 → f : {{tok:8, hidden:6}} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:c1: silu V[ffn/(chip·i), hidden] → V.r : {{ffn:12/(chip·i), hidden:6}} f32 ^node
    chip:m1: matmul x[tok, hidden], W[hidden, ffn/(chip·i)] contract=hidden → dot : {{tok:8, ffn:12/(chip·i)}} f32 ^node
    chip:e1: silu dot[tok, ffn/(chip·i)] → silu : {{tok:8, ffn:12/(chip·i)}} f32 ^node  after(chip:m1)
    chip:m2: matmul silu[tok, ffn/(chip·i)], V.r[ffn/(chip·i), hidden] contract=ffn → f.p : {{tok:8, hidden:6}} f32 ^node +chip +i  after(chip:c1, chip:e1)
    nvswitch:ar1: all_reduce f.p group=chip op=sum order=[0 1 2 3] → f.i : {{tok:8, hidden:6}} f32 ^ +i  after(chip:m2)
    yield f.i
  return f
")).unwrap();
    let place = placement(&folder, "x", TWO, "  chip: ffn\n");
    let (said, err) = begins(&system, "nvswitch:ar1", &place);
    assert_eq!(said, "x.place.moonlet:2: chip: ffn");
    assert!(!err.contains("this is not what"), "{err}");
}

#[test_case("two", "  chip: fnn\n", "there is no axis `fnn`"; "a mistake in the placement")]
#[test_case("names", "  chip: tok\n", "x.system.moonlet was not made from names.place.moonlet: it computes something else than the model"; "another model")]
fn placements_that_do_not_fit(name: &str, lines: &str, says: &str) {
    let folder = folder(&this_test());
    let system = compiled(&folder, &placement(&folder, "x", TWO, "  chip: ffn\n"), &[]);
    let place = placement(&folder, name, if name == "two" { TWO } else { NAMES }, lines);
    let (code, out, err) = from(&system, "nvswitch:ar1", &place, &[]);
    let err = err.replace(&format!("{}/", s(&folder)), "");
    assert!(code == 1 && out.is_empty() && err.contains(says), "{code}: {err}");
}

#[test_case("sections/prep-train", "pcie:mv1", "a placement is for one program without a name"; "several programs")]
#[test_case("valid/stage-2", "pcie:ar2", "is for other devices than the placement: chip 4, and not node 2, chip 4 as in "; "other devices")]
fn systems_that_do_not_fit(file: &str, id: &str, says: &str) {
    let place = placement(&folder(&this_test()), "x", TWO, "  chip: ffn\n");
    let (code, out, err) = from(&corpus(&format!("{file}.system.moonlet")), id, &place, &[]);
    assert!(code == 1 && out.is_empty() && err.contains(says), "{code}: {err}");
}

/// Four chips add their parts of y.
const SUM: &str = "topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, h:16/chip} f64
  chip:ld2: load w ← ext → w : {h:16/chip, o:4} f64
  chip:m1: matmul x[tok, h/chip], w[h/chip, o] contract=h → y.p : {tok:8, o:4} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y : {tok:8, o:4} f64 ^  after(chip:m1)
  return y
";

/// What is said of the line about the order, and what `show` adds to it, for all devices and for one.
#[test_case("chip", "[0 1 2 3]" => ("((0 + 1) + 2) + 3, by the place in the group".to_string(), "among 0-3".to_string(), "with 0 2 3, over nvswitch".to_string()); "from left to right")]
#[test_case("chip", "[[0 1] [2 3]]" => ("(0 + 1) + (2 + 3), by the place in the group".to_string(), "among 0-3 order=[[0 1] [2 3]]".to_string(), "with 0 2 3, over nvswitch, order=[[0 1] [2 3]]".to_string()); "in pairs")]
#[test_case("chip", "any" => ("in any order (order=any): the last digits are not promised".to_string(), "among 0-3 order=any".to_string(), "with 0 2 3, over nvswitch, order=any".to_string()); "not promised")]
#[test_case("chip[{0 1 2 3}]", "[2 3 1 0]" => ("((2 + 3) + 1) + 0, by the place in the group".to_string(), "among 0-3 order=[2 3 1 0]".to_string(), "with 0 2 3, over nvswitch, order=[2 3 1 0]".to_string()); "one stage")]
fn the_order_of_a_sum(group: &str, order: &str) -> (String, String, String) {
    let file = folder(&this_test()).join("x.system.moonlet");
    std::fs::write(&file, SUM.replace("group=chip op=sum order=[0 1 2 3]", &format!("group={group} op=sum order={order}"))).unwrap();
    let after = |args: &[&str], start: &str| {
        let (code, out, err) = moonlet(args);
        assert_eq!((code, err.as_str()), (0, ""));
        out.lines().find_map(|l| Some(l[l.find(start)? + start.len()..].trim().to_string())).unwrap_or_else(|| panic!("{start}: {out}"))
    };
    let all = after(&["show", s(&file)], "all_reduce y  ");
    (after(&["show", s(&file), "nvswitch:ar1"], "adds "), all[all.find("among").unwrap()..].to_string(), after(&["show", s(&file), "--device", "1"], "└ "))
}
