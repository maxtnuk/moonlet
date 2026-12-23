//! `moonlet why`. The two lines of a small model are in `docs/reading-the-ir.md`; see `docs.rs`.

mod common;

use common::{folder, moonlet, s};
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
    let (code, out, err) = moonlet(&["why", s(&file), "nvswitch:ag1"]);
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
  state      +chip⟨4⟩ +chip⟨2⟩: each device has only a part of the sum
  made by    chip⟨4⟩: m5 matmul sums over kv (sum kv), and kv is split over
               chip⟨4⟩
             m1 matmul, m2 matmul, e3 rotate_half, e4 mul, e5 rotate_half, and 8
               more keep kv
             ld3 load W, ld4 load V, ld5 load O read only the device's piece of
               kv
             chip⟨2⟩: m5 matmul sums over g (sum g), and g is split over chip⟨2⟩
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
    let (code, out, err) = moonlet(&["why", s(&corpus(&format!("{file}.system.moonlet"))), id]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, want);
}

#[test_case("loops/layers", "nvswitch:ar1@l", "is in a loop over layers, so give the number of a round: nvswitch:ar1@0, "; "a line of all rounds")]
#[test_case("loops/layers", "nvswitch:ar9", "there is no line nvswitch:ar9; the lines that communicate are nvswitch:ar1@0, "; "no such line")]
#[test_case("loops/layers", "chip:e1@0", "this line is not communication, every device does it by itself: chip:e1@0: mul "; "a line that computes")]
#[test_case("pieces/joined", "core:m1", "this line is not communication"; "a line that computes in a loop")]
#[test_case("sections/ping-pong", "pcie:mv1", "several lines have the name pcie:mv1; give the program or the loop too: a/pcie:mv1, b/pcie:mv1"; "a name that two programs have")]
fn no_answer(file: &str, id: &str, says: &str) {
    let (code, out, err) = moonlet(&["why", s(&corpus(&format!("{file}.system.moonlet"))), id]);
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
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → y.i : {a:64/i, h:16} f64 ^chip  after(chip:e1)
    chip:e2: silu s[h/chip] → r : {h:16/chip} f64
    nvswitch:ag2: all_gather r group=chip axis=h order=[0 1 2 3] → s.n : {h:16} f64 ^  after(chip:e2)
    yield s.n, y.i
  chip:lp2: loop i:8 → z : {h:16} f64 ^  after(chip:lp1)
    chip:e1: sumsq y[a/(i·chip), h] over=a → p : {h:16} f64 +chip +i
    nvswitch:ar1: all_reduce p group=chip op=sum → q : {h:16} f64 ^chip +i  after(chip:e1)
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
  needed by  e1 sumsq in lp2 does not work with pieces of h: y is read cut as
               {a:64/(i·chip), h:16/chip} f64, where digit chip appears twice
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
  made by    e1 sumsq sums over a (sum a), and a is split over chip
             e1 sumsq reads only the device's piece of a of y, which every
               device has whole
  needed by  the result z must be the complete sum
             on the way, lp2 loop passes it on
"; "a sum over devices in a sum over rounds")]
fn in_rounds(id: &str, want: &str) {
    let file = folder(&format!("why-rounds-{}", id.replace([':', '/'], "-"))).join("x.system.moonlet");
    std::fs::write(&file, ROUNDS).unwrap();
    let (code, out, err) = moonlet(&["why", s(&file), id]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, want);
}

const FOUR: &str = "topology\n  level core device\n  level chip = core × 4  noc bw=64\n\nprogram\n";

#[test_case("  core:ld1: load x ← ext → x : {a:4} f64 ^\n  noc:bc1: broadcast x group=core root=0 → y : {a:4} f64 ^  after(core:ld1)\n  return y\n", "noc:bc1", "one device has the value of this line"; "a root")]
#[test_case("  core:ld1: load x ← ext → x : {a:4/core} f64\n  core:e1: silu x[a] → y : {a:4} f64 ^  after(core:ld1)\n  return y\n", "core:e1", "violations, so nobody can say what a line is for"; "a mistake")]
fn refused(program: &str, id: &str, says: &str) {
    let file = folder(&format!("why-refused-{}", id.replace(':', "-"))).join("x.system.moonlet");
    std::fs::write(&file, format!("{FOUR}{program}")).unwrap();
    let (code, out, err) = moonlet(&["why", s(&file), id]);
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
                let (code, out, err) = moonlet(&["why", s(&f), &format!("{section}{id}")]);
                assert_eq!((code, err.as_str()), (0, ""), "{} {id}", f.display());
                assert!(["\n  state ", "\n  made by ", "\n  needed by "].iter().all(|p| out.contains(p)), "{out}");
                assert!(out.lines().all(|l| l.chars().count() <= 80), "{out}");
                asked += 1;
            }
        }
    }
    assert!(asked > 60, "{asked}");
}
