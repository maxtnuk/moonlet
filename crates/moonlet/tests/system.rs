//! System files: reading, printing, order, and verification of the lines that are not instructions.

mod common;

use common::{system, valid};
use moonlet::{topology, ParseError, System, Topology};
use moonlet::verify::{Rule, SystemFinding, SystemReport};
use std::collections::BTreeSet;
use test_case::test_case;

fn rules(f: &[SystemFinding]) -> BTreeSet<String> {
    f.iter().map(|f| f.rule.to_string()).collect()
}

const HIDDEN_CHIP: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
";

/// The smallest complete example, also used in the documentation.
#[test]
fn smallest_example() {
    let s = System::parse("x", HIDDEN_CHIP).unwrap();
    assert_eq!(s, valid("hidden-chip"));
    assert_eq!(s.verify().unwrap(), SystemReport::default());
}

// ---------------- order ----------------

/// Only the instruction names, in the order written.
fn order(files: &[(&str, &str)]) -> String {
    let topology = valid("ffn-chip-node").topology;
    let mut each: Vec<Vec<String>> = files.iter().map(|(b, t)| t.lines().map(|l| format!("{b}:{l}")).collect()).collect();
    let s = system(topology.clone(), &each.concat(), "z");
    let t = s.to_string();
    assert_eq!(System::parse("x", &t).unwrap().to_string(), t);
    // does not depend on the order in which binaries are listed
    each.reverse();
    assert_eq!(system(topology, &each.concat(), "z").to_string(), t);
    s.program.instrs.iter().map(|p| p.instr.id.to_string()).collect::<Vec<_>>().join(" ")
}

fn load(id: &str, after: &str) -> String {
    let after = if after.is_empty() { String::new() } else { format!("  after({after})") };
    format!("{id}: load {id} ← ext → {id} : {{}} f64 ^{after}\n")
}

#[test]
fn order_puts_ready_links_before_the_leaf() {
    let chip = load("a", "") + &load("b", "") + &load("c", "nvswitch:s, ib:r");
    assert_eq!(order(&[("chip", &chip), ("nvswitch", &load("s", "chip:a")), ("ib", &load("r", "chip:a"))]), "a r s b c");
}

/// The order of lines within a binary changes only if it contradicts after.
#[test]
fn order_changes_a_binary_only_when_needed() {
    // s2 waits only for a, but follows s1 in its binary, so it does not overtake it
    let chip = load("a", "") + &load("b", "");
    assert_eq!(order(&[("chip", &chip), ("nvswitch", &(load("s1", "chip:b") + &load("s2", "chip:a")))]), "a b s1 s2");
    // written backwards within one binary
    assert_eq!(order(&[("chip", &(load("b", "chip:a") + &load("a", "") + &load("c", "")))]), "a b c");
    // after has no cycle, but the line orders of the two binaries block each other
    let chip = load("p1", "nvswitch:q2") + &load("p2", "");
    let link = load("q1", "chip:p2") + &load("q2", "");
    assert_eq!(order(&[("chip", &chip), ("nvswitch", &link)]), "q2 p1 p2 q1");
    // one pass gives s b a. Only a second one sees that b, now the first of its binary, does not have to wait for s
    let first = load("a", "ib:b") + &load("b", "");
    assert_eq!(order(&[("ib", &first), ("nvswitch", &load("s", ""))]), "b a s");
}

/// An after that forms a cycle or names something missing is still ordered, so that the verifier can report it.
#[test]
fn order_is_total() {
    assert_eq!(order(&[("chip", &(load("a", "chip:b") + &load("b", "chip:a") + &load("c", "chip:nothing")))]), "c a b");
    assert_eq!(order(&[("chip", &load("a", "chip:a"))]), "a");
}

#[test]
fn printing_sorts_hand_built_programs() {
    let mut s = valid("ops-kv-g");
    let t = s.to_string();
    let n = s.program.instrs.len();
    // keeps the order within each binary and mixes only between binaries
    s.program.instrs.sort_by(|a, b| a.binary.cmp(&b.binary));
    assert_eq!((s.program.instrs.len(), s.to_string()), (n, t));
}

// ---------------- strict reading ----------------

// the topology
#[test_case("topology\n", "# comment\ntopology\n", 1, "comments (`#`)"; "a comment before the file")]
#[test_case("  level chip", "    level chip", 2, "this line is `level chip device`"; "four spaces in the topology")]
#[test_case("× 2  nvswitch", "× 2 nvswitch", 3, "this line is `level node = chip × 2  nvswitch bw=900`"; "one space before a link")]
#[test_case("bw=900", "bw=900 # fast", 3, "comments (`#`)"; "a comment in the topology")]
#[test_case("bw=900", "bw=1.250", 3, "this line is `level node = chip × 2  nvswitch bw=1.25`"; "a zero at the end of a bandwidth")]
#[test_case("bw=900", "bw=900.0", 3, "this line is `level node = chip × 2  nvswitch bw=900`"; "a whole bandwidth with a point")]
#[test_case("bw=900", "bw=1e3", 3, "found `1e3`"; "a bandwidth with an exponent")]
#[test_case("bw=900", "speed=900", 3, "expected end of line"; "an unknown field of a link")]
#[test_case("chip × 2", "gpu × 2", 1, "no level groups `chip`"; "a group of something else")]
// around the program
#[test_case("bw=900\n\n", "bw=900\n", 4, "a blank line"; "no blank line before the program")]
#[test_case("program\n", "\nprogram\n", 5, "expected `program`"; "two blank lines before the program")]
#[test_case("  return y\n", "", 10, "return"; "no return")]
#[test_case("  return y\n", "  return y\n\n", 11, "must be the last line"; "a blank line at the end")]
#[test_case("  return y\n", "  return y", 10, "newline"; "no newline at the end")]
#[test_case("  return y\n", "  return y,x\n", 10, "expected end of line"; "no space between two values")]
#[test_case("  return y\n", "  return y, \n", 10, "expected value name"; "nothing after the comma")]
#[test_case("  return y\n", "  return y\n# comment\n", 11, "comments (`#`)"; "a comment at the end")]
#[test_case("  return y\n", "  return y  # comment\n", 10, "comments (`#`)"; "a comment after the values")]
#[test_case("  return y\n", "  return y\n  return x\n", 11, "must be the last line"; "two lines")]
#[test_case("  return y\n", "  return \n", 10, "expected value name"; "return of nothing")]
// instructions
#[test_case("  chip:ld1", "chip:ld1", 6, "indented by two spaces"; "no spaces before an instruction")]
#[test_case("  chip:ld1", "  ld1", 6, "expected instruction name"; "an instruction without a binary")]
#[test_case("  chip:ld1", "\n  chip:ld1", 6, "indented by two spaces"; "a blank line in the program")]
#[test_case("  chip:ld1", "  # comment\n  chip:ld1", 6, "comments (`#`)"; "a comment in the program")]
fn reading_is_strict(from: &str, to: &str, line: usize, why: &str) {
    let t = HIDDEN_CHIP.replacen(from, to, 1);
    assert_ne!(t, HIDDEN_CHIP);
    let e = System::parse("x", &t).unwrap_err();
    assert_eq!((e.file.as_str(), e.line), ("x", line), "{e}");
    assert!(e.reason.to_string().contains(why), "{e}");
}

#[test]
fn reading_wants_the_canonical_order() {
    let mut l: Vec<_> = HIDDEN_CHIP.lines().collect();
    l.swap(7, 8);
    let e = System::parse("x", &(l.join("\n") + "\n")).unwrap_err();
    assert_eq!((e.line, e.reason.to_string().as_str()), (8, "`chip:m1` (line 9) has to stand here in the canonical order (SPEC 1.2)\n    help: move line 9 here"));
}

// ---------------- split · return ----------------

/// What the verifier says about `ops-kv-digits` with another line `split`, or without one.
fn with_split(line: &str) -> Result<SystemReport, ParseError> {
    let s = valid("ops-kv-digits").to_string();
    let old = s.lines().skip_while(|l| *l != "program").nth(1).unwrap();
    assert!(old.starts_with("  split chip = chip.a:"), "{old}");
    let new = if line.is_empty() { String::new() } else { format!("  {line}\n") };
    System::parse("x", &s.replacen(&format!("{old}\n"), &new, 1)).map(|s| s.verify().unwrap())
}

#[test]
fn without_a_split_line_digits_have_no_meaning() {
    assert!(rules(&with_split("").unwrap().violations).contains("L1"));
}

#[test_case("split chip = chip.a:2 × chip.b:3", "product of the digits"; "another product")]
#[test_case("split gpu = gpu.a:2 × gpu.b:2", "a level of the topology"; "no such level")]
fn split_lines_that_break_sp1(line: &str, why: &str) {
    let found = with_split(line).unwrap().violations;
    assert!(found.iter().any(|f| f.rule == Rule::SP1 && f.at.is_none() && f.detail.contains(why)), "{found:?}");
}

#[test_case("split chip = chip.a:4", "two or more"; "one digit")]
#[test_case("split chip = node.a:2 × chip.b:2", "expected `chip.a`, found `node.a`"; "a digit of another level")]
#[test_case("split chip = chip.a:4 × chip.c:2", "expected `chip.b`, found `chip.c`: the digits of `chip` are named a, b, c and so on, the outermost first\n    help: write `chip.b`"; "a letter is left out")]
#[test_case("split chip = chip.b:4 × chip.a:2", "expected `chip.a`, found `chip.b`"; "the innermost first")]
#[test_case("split chip = chip.a:4 × chip.a:2", "expected `chip.b`, found `chip.a`"; "a letter twice")]
#[test_case("split chip = chip⟨4⟩ × chip⟨2⟩", "`chip⟨4⟩` is not a name for a digit of `chip`\n    help: write `split chip = chip.a:4 × chip.b:2`"; "counts for names")]
#[test_case("split chip = chip.a × chip.b", "expected `:`"; "no counts")]
#[test_case("split chip = chip.a:4 × chip.b:2 ", "expected end of line"; "a space at the end")]
fn split_lines_that_cannot_be_read(line: &str, why: &str) {
    let e = with_split(line).unwrap_err();
    assert!(e.reason.to_string().contains(why), "{e}");
}

/// The digits of `chip` have the letters of an axis, a level and a value here.
#[test]
fn a_digit_is_not_an_axis_a_level_or_a_value() {
    let text = "topology
  level chip device
  level a = chip × 4  nvswitch bw=900
  level b = a × 2  ib bw=50

program
  split chip = chip.a:2 × chip.b:2
  chip:a: load chip.a ← ext → chip.a : {a:4/chip.a, b:4/a} f64 ^chip.b
  chip:b: silu chip.a[a/chip.a, b/a] → chip.b : {a:4/chip.a, b:4/a} f64 ^chip.b  after(chip:a)
  return chip.b
";
    let s = System::parse("x", text).unwrap();
    assert_eq!(s.to_string(), text);
    let r = s.verify().unwrap();
    assert!(r.violations.is_empty() && r.notes.is_empty(), "{r:?}");
    // a level with the name of a digit would make the two the same
    let e = System::parse("x", &text.replace("level a = chip", "level chip.a = chip")).unwrap_err();
    assert_eq!(e.line, 3, "{e}");
}

#[test]
fn return_must_be_made() {
    let run = |ret: &str| System::parse("x", &HIDDEN_CHIP.replace("return y", ret)).unwrap().verify().unwrap();
    let r = run("return z");
    let f = &r.violations[0];
    assert_eq!((r.violations.len(), f.rule, f.line, &f.at), (1, Rule::RT3, 10, &None));
    assert_eq!(f.to_string(), "RT3  (line 10): no instruction makes `z`, which is returned");
    // returns the partial sum and drops y
    let r = run("return y.p");
    let f = &r.violations[0];
    assert_eq!((r.violations.len(), f.rule, f.line, rules(&r.notes)), (1, Rule::RT4, 10, BTreeSet::from(["RT1".to_string()])));
}

/// Line numbers are those of the one file.
#[test]
fn findings_point_into_the_file() {
    let t = HIDDEN_CHIP.replace("+chip  after", "^  after");
    let r = System::parse("x", &t).unwrap().verify().unwrap();
    let f = r.violations.iter().find(|f| f.rule == Rule::OP2).unwrap();
    assert_eq!(f.to_string(), "OP2  chip:m1 (line 8): `matmul` of these inputs gives `{tok:8, ffn:16} f64 +chip`, but the line says `{tok:8, ffn:16} f64 ^`\n    help: write `y.p : {tok:8, ffn:16} f64 +chip`");
    assert!(t.lines().nth(7).unwrap().starts_with("  chip:m1: "));
}

// ---------------- topology ----------------

const RAIL: &str = "\
level chip device
level node = chip × 4  nvswitch bw=900
level cluster = node × 2  ib bw=50
element nic[n, 0..1] nic
edge chip[n, c] — nic[n, c/2]  pcie bw=64
edge nic[0, i] — nic[1, i]  ib bw=50  replace cluster
";

#[test]
fn loose_topology_prints_one_way() {
    let loose = "# rail\n\nedge chip[n,c] — nic[n, c/2] pcie bw=64  # per GPU\nlevel cluster=node × 2 ib";
    assert!(Topology::parse("x", loose).is_err()); // spaces around '=' are needed to separate the words
    let loose = "# rail\n\nedge chip[n,c] — nic[n, c/2] pcie bw=64  # per GPU\nlevel cluster = node × 2 ib bw=50\nlevel node    = chip × 4\tnvswitch bw=900\n\
                 edge nic[0, i] — nic[1, i]   ib bw=50 replace cluster\nelement nic[n, 0..1] nic\nlevel chip device\n";
    let t = Topology::parse("x", loose).unwrap();
    assert_eq!(t.to_string(), RAIL);
    assert_eq!(Topology::parse("x", RAIL).unwrap(), t);
}

/// Links and memories have the same number after `bw=`.
#[test]
fn a_bandwidth_need_not_be_whole() {
    let text = |a: &str, b: &str, c: &str| {
        format!("level chip device\nlevel node = chip × 2  eth bw={a}\nedge chip[0] — chip[1]  usb bw={b}\nmemory ram of node  dram size=1GiB\nmemory near of chip  scratchpad size=1MiB  from ram bw={c}\n")
    };
    let t = Topology::parse("x", &text("0.1250", "1.0", "12.80")).unwrap();
    assert_eq!(t.to_string(), text("0.125", "1", "12.8"));
    assert_eq!(Topology::parse("x", &t.to_string()).unwrap(), t);
    let system = |t: &str| HIDDEN_CHIP.replacen("bw=900", t, 1);
    assert_eq!(System::parse("x", &system("bw=0.125")).unwrap().to_string(), system("bw=0.125"));
}

#[test]
fn graph_expands_elements_and_edges() {
    let g = Topology::parse("x", RAIL).unwrap().graph().unwrap();
    // 8 devices, 3 switches, 4 nics; links: 8 inside nodes, 8 pcie, 2 rail (the 2 of cluster were removed)
    assert_eq!((g.elements.len(), g.edges.len()), (15, 18));
    let e: Vec<_> = g.edges.iter().map(|e| format!("{} {} {}", e.a, e.b, e.link)).collect();
    assert_eq!((e[7].as_str(), e[11].as_str(), e[17].as_str()), ("chip[1,3] sw.node[1] nvswitch bw=900", "chip[1,1] nic[1,0] pcie bw=64", "nic[0,1] nic[1,1] ib bw=50"));
    assert_eq!(g.binaries().iter().map(|b| b.as_str()).collect::<Vec<_>>(), ["chip", "ib", "nic", "nvswitch", "pcie", "sw.cluster", "sw.node"]);
    let l = Topology::parse("x", RAIL).unwrap().levels().unwrap();
    assert_eq!(l.switches.iter().map(|s| (s.element.as_str(), s.level.as_str())).collect::<Vec<_>>(), [("sw.node", "chip")]);
}

#[test]
fn graph_follows_overrides_and_inserts() {
    let g = |more: &str| Topology::parse("x", &format!("level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel cluster = node × 2  ib bw=50\n{more}")).unwrap().graph().unwrap();
    let plain = g("");
    let over = g("level node[1] = chip × 2  pcie bw=64\n");
    assert_eq!((over.elements.len(), over.edges.iter().filter(|e| e.link.kind.as_str() == "pcie").count()), (plain.elements.len() - 2, 2));
    // an insert without a link changes neither elements nor links
    let thin = g("insert pair = chip × 2 in node\n");
    assert_eq!((&thin.elements, &thin.edges), (&plain.elements, &plain.edges));
    assert_eq!(thin.levels.iter().map(|l| (l.sub.as_str(), l.count)).collect::<Vec<_>>(), [("node", 2), ("pair", 2), ("chip", 2)]);
    let own = g("insert pair = chip × 2 in node  line bw=900\n");
    assert_eq!((own.elements.len(), own.edges.iter().filter(|e| e.level.as_ref().is_some_and(|l| l.as_str() == "node")).count()), (plain.elements.len() + 4, 4));
}

/// The links of a level without a switch.
#[test_case("ring", 4, "0-1 1-2 2-3 3-0"; "ring of 4")]
#[test_case("ring", 2, "0-1"; "ring of 2 has one link")]
#[test_case("ring", 1, ""; "ring of 1")]
#[test_case("line", 4, "0-1 1-2 2-3"; "line of 4")]
#[test_case("line", 2, "0-1"; "line of 2")]
#[test_case("line", 1, ""; "line of 1")]
#[test_case("full", 4, "0-1 0-2 0-3 1-2 1-3 2-3"; "full of 4")]
#[test_case("full", 2, "0-1"; "full of 2")]
#[test_case("full", 1, ""; "full of 1")]
fn members_joined_without_a_switch(shape: &str, n: usize, want: &str) {
    let text = format!("level core device\nlevel board = core × {n}  wire bw=100  {shape}\n");
    let t = Topology::parse("x", &text).unwrap();
    assert_eq!(t.to_string(), text);
    let g = t.graph().unwrap();
    let number = |e: &topology::ElementId| e.index[0].to_string();
    assert_eq!(g.edges.iter().map(|e| format!("{}-{}", number(&e.a), number(&e.b))).collect::<Vec<_>>().join(" "), want);
    // no switch
    assert_eq!(g.elements.len(), n);
}

/// A grid as a level for each direction, and levels with and without a switch together.
#[test]
fn graph_joins_members_without_a_switch() {
    let g = |text: &str| Topology::parse("x", text).unwrap().graph().unwrap();
    // 4×4: a ring through the cores at the same place of every row (the outer level comes first), and a ring in every row
    let grid = "level core device\nlevel row = core × 4  wire bw=100  ring\nlevel grid = row × 4  wire bw=100  ring\n";
    let t = g(grid);
    assert_eq!((t.elements.len(), t.edges.len()), (16, 32));
    assert_eq!(format!("{}-{} {}-{}", t.edges[0].a, t.edges[0].b, t.edges[31].a, t.edges[31].b), "core[0,0]-core[1,0] core[3,3]-core[3,0]");
    // a switch above a ring links to its devices
    let quads = g("level core device\nlevel quad = core × 4  wire bw=30  full\nlevel server = quad × 2  pcie bw=32\n");
    assert_eq!((quads.elements.len(), quads.edges.len()), (9, 20));
    let t = Topology::parse("x", &format!("# torus\n{}", grid.replace("  ring", " ring"))).unwrap();
    assert_eq!(t.to_string(), grid);
    // a ring above a switch: the devices at the same place of each group are joined
    let boards = g("level core device\nlevel board = core × 2  bus bw=10\nlevel rack = board × 3  wire bw=100  ring\n");
    let wires: Vec<_> = boards.edges.iter().filter(|e| e.link.kind.as_str() == "wire").map(|e| format!("{}-{}", e.a, e.b)).collect();
    assert_eq!(wires, ["core[0,0]-core[1,0]", "core[0,1]-core[1,1]", "core[1,0]-core[2,0]", "core[1,1]-core[2,1]", "core[2,0]-core[0,0]", "core[2,1]-core[0,1]"]);
    assert_eq!(boards.elements.len(), 6 + 3);
}

/// One line for a star: that chip 2 is also joined with itself changes nothing.
#[test]
fn a_star_of_edges() {
    let g = Topology::parse("x", "level chip device\nlevel node = chip × 4  pcie bw=64\nedge chip[c] — chip[2]  nvlink bw=900\n").unwrap().graph().unwrap();
    let fast: Vec<_> = g.edges.iter().filter(|e| e.level.is_none()).map(|e| format!("{}-{}", e.a, e.b)).collect();
    assert_eq!(fast, ["chip[0]-chip[2]", "chip[1]-chip[2]", "chip[2]-chip[2]", "chip[3]-chip[2]"]);
}

#[test_case("insert h = chip × 2 in x\n", "`x` is joined without a switch (`ring`), and a level cannot be inserted into it yet"; "insert")]
#[test_case("level x[1] = chip × 4  l bw=1\n", "`x` is joined without a switch, and a group of it cannot be different yet"; "override")]
#[test_case("edge chip[0, 0] — chip[0, 1]  m bw=1  replace y\n", "joins devices with `m`, the links of level `y` that are replaced"; "edge of the same kind")]
fn shapes_that_are_refused(more: &str, why: &str) {
    let text = format!("level chip device\nlevel x = chip × 4  l bw=1  ring\nlevel y = x × 2  m\n{more}");
    let e = Topology::parse("x", &text).unwrap_err();
    assert!(e.reason.to_string().contains(why), "{e}");
}

// the whole topology
#[test_case("level node = chip × 4  nvswitch\n", 0, "device`"; "no devices")]
#[test_case("level chip device\n", 0, "no level groups the devices"; "only devices")]
#[test_case("level chip device\nlevel gpu device\n", 2, "two device levels"; "two kinds of devices")]
#[test_case("level chip device\nlevel node = chip × 0  nvswitch\n", 2, "1 or more"; "a group of nothing")]
// a line after two levels that are right
#[test_case(&after_two("level pod = chip × 4  ib"), 0, "two levels group `chip`"; "two groups of the same")]
#[test_case(&after_two("level chip = node × 4  ib"), 0, "single chain"; "levels in a circle")]
#[test_case(&after_two("link a b"), 3, "`level`, `insert`, `element`, `edge`, `memory` or `compute`"; "an unknown line")]
#[test_case(&after_two("element nic[c] nic\nedge chip[c] — gpu[c] pcie"), 0, "there is no `gpu`, only `chip`, `nic`, `sw.node`: `edge"; "an edge to nothing")]
#[test_case(&after_two("level pod = node × 2  ib\nedge chip[1] — chip[0]  nvlink"), 0, "`chip` needs 2 numbers, the outermost first, and `chip[1]` has 1: the last one is `chip[1,3]`"; "an edge with too few numbers")]
#[test_case(&after_two("edge chip[n, 0] — chip[n, 1]  nvlink"), 0, "`chip` needs 1 number, the outermost first, and `chip[n, 0]` has 2: the last"; "an edge with too many numbers")]
#[test_case(&after_two("edge chip[c] — chip[9/2]  nvlink"), 0, "there is no `chip[9/2]`: the last one is `chip[3]`"; "an edge to a number that is not there")]
#[test_case(&after_two("edge chip[0] — chip[0]  nvlink"), 0, "it only joins `chip[0]` with itself: `edge chip[0] — chip[0]  nvlink`"; "an edge from a device to itself")]
#[test_case(&after_two("edge chip[c] — chip[c]  nvlink"), 0, "it only joins `chip[0]` with itself: `edge chip[c] — chip[c]  nvlink`"; "an edge from every device to itself")]
#[test_case(&after_two("element nic[0..1] nic\nedge nic[1] — nic[1]  ib"), 0, "it only joins `nic[1]` with itself"; "an edge from an element to itself")]
#[test_case(&after_two("element nic[0..1] nic\nedge chip[0] — nic[1]  pcie\nedge nic[0/0] — chip[0]  pcie"), 5, "division by 0"; "a division by 0")]
#[test_case(&after_two("element nic[c] nic\nedge chip[c] — nic[c] pcie replace pod"), 0, "no level `pod`"; "replace of an unknown level")]
#[test_case(&after_two("element nic[c] nic\nelement nic[0..1] nic"), 0, "element `nic[0]` appears twice"; "an element twice")]
#[test_case(&after_two("element nvswitch[c] x"), 0, "also the name of an element"; "an element with the name of a link")]
#[test_case(&after_two("level pod = node × 2  ib bw=0"), 3, "above 0; if it is not known, leave out `bw=`"; "a bandwidth of 0")]
#[test_case(&after_two("level pod = node × 2  ib bw=-1"), 3, "found `-1`"; "a bandwidth below 0")]
#[test_case(&after_two("level pod = node × 2  ib bw="), 3, "found nothing"; "no bandwidth")]
#[test_case(&after_two("level pod = node × 2  ib bw=inf  ring"), 3, "found `inf`"; "a bandwidth without end")]
#[test_case(&after_two("insert pair = chip × 3 in node"), 0, "does not divide"; "an insert that does not divide its level")]
#[test_case(&after_two("level node[1] = chip × 2  nvswitch"), 0, "no `node[1]`"; "another size for a group that is not there")]
fn broken_topology_says_why(text: &str, line: usize, why: &str) {
    let e = Topology::parse("x", text).unwrap_err();
    assert!(e.line == line && e.reason.to_string().contains(why), "{e}");
}

fn after_two(lines: &str) -> String {
    format!("level chip device\nlevel node = chip × 4  nvswitch\n{lines}\n")
}
