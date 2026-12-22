//! System files: reading, printing, order, and verification of the lines that are not instructions.

mod common;

use test_case::test_case;
use common::{system, valid};
use moonlet::verify::*;
use moonlet::*;
use std::collections::BTreeSet;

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
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
";

/// The smallest complete example, also used in the documentation.
#[test]
fn smallest_example() {
    let s = System::parse("x", HIDDEN_CHIP).unwrap();
    assert_eq!(s, valid("hidden-chip"));
    assert_eq!(verify_system(&s).unwrap(), SystemReport::default());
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

fn broken(from: &str, to: &str) -> (usize, String) {
    let t = HIDDEN_CHIP.replacen(from, to, 1);
    assert_ne!(t, HIDDEN_CHIP, "{from}");
    let e = System::parse("x", &t).unwrap_err();
    assert_eq!(e.file, "x");
    (e.line, e.reason)
}

#[test]
fn reading_is_strict() {
    for (from, to, line, why) in [
        ("topology\n", "# comment\ntopology\n", 1, "expected 'topology'"),
        ("  level chip", "    level chip", 2, "this line is 'level chip device'"),
        ("× 2  nvswitch", "× 2 nvswitch", 3, "this line is 'level node = chip × 2  nvswitch bw=900'"),
        ("bw=900", "bw=900 # fast", 3, "comments (#)"),
        ("bw=900", "speed=900", 3, "expected end of line"),
        ("chip × 2", "gpu × 2", 1, "no level groups chip"),
        ("bw=900\n\n", "bw=900\n", 4, "a blank line"),
        ("program\n", "\nprogram\n", 5, "expected 'program'"),
        ("  chip:ld1", "chip:ld1", 6, "indented by two spaces"),
        ("  chip:ld1", "  ld1", 6, "expected instruction name"),
        ("  chip:ld1", "\n  chip:ld1", 6, "indented by two spaces"),
        ("  chip:ld1", "  # comment\n  chip:ld1", 6, "expected a binary name"),
        ("  return y\n", "", 10, "return"),
        ("  return y\n", "  return y\n\n", 11, "must be the last line"),
        ("  return y\n", "  return y", 10, "newline"),
        ("  return y\n", "  return y, x\n", 10, "expected end of line"),
        ("  return y\n", "  return \n", 10, "expected value name"),
    ] {
        let (l, r) = broken(from, to);
        assert!(l == line && r.contains(why), "{from:?} → {to:?}: {l}: {r}");
    }
}

#[test]
fn reading_wants_the_canonical_order() {
    let mut l: Vec<_> = HIDDEN_CHIP.lines().collect();
    l.swap(7, 8);
    let e = System::parse("x", &(l.join("\n") + "\n")).unwrap_err();
    assert_eq!((e.line, e.reason.as_str()), (8, "canonical order has chip:m1 here (SPEC 1.2)"));
}

// ---------------- split · return ----------------

#[test]
fn split_lines_name_the_digits() {
    let s = valid("ops-kv-digits");
    let t = s.to_string();
    let line = t.lines().skip_while(|l| *l != "program").nth(1).unwrap();
    assert!(line.starts_with("  split chip = chip⟨"), "{line}");
    let run = |new: &str| {
        let new = if new.is_empty() { String::new() } else { format!("  {new}\n") };
        System::parse("x", &t.replacen(&format!("{line}\n"), &new, 1)).map(|s| verify_system(&s).unwrap())
    };
    // without the line, chip⟨n⟩ has no meaning
    assert!(rules(&run("").unwrap().violations).contains("L1"));
    for (new, why) in [
        ("split chip = chip⟨2⟩ × chip⟨3⟩", "product of the digits"),
        ("split gpu = gpu⟨2⟩ × gpu⟨2⟩", "a level of the topology"),
        ("split chip = chip⟨2⟩ × chip⟨2⟩", "two digits have the same name"),
    ] {
        let r = run(new).unwrap();
        assert!(r.violations.iter().any(|f| f.rule == Rule::SP1 && f.at.is_none() && f.detail.contains(why)), "{new}: {:?}", r.violations);
    }
    for (new, why) in [("split chip = chip⟨4⟩", "two or more"), ("split chip = node⟨2⟩ × chip⟨2⟩", "expected chip⟨n⟩"), ("split chip = chip⟨4⟩ × chip⟨2⟩ ", "expected end of line")] {
        let e = run(new).unwrap_err();
        assert!(e.reason.contains(why), "{new}: {e}");
    }
}

#[test]
fn return_must_be_made() {
    let run = |ret: &str| verify_system(&System::parse("x", &HIDDEN_CHIP.replace("return y", ret)).unwrap()).unwrap();
    let r = run("return z");
    let f = &r.violations[0];
    assert_eq!((r.violations.len(), f.rule, f.line, &f.at), (1, Rule::RT3, 10, &None));
    assert_eq!(f.to_string(), "RT3  (line 10): some instruction must make the returned value z");
    // returns the partial sum and drops y: there is no rule, so it is only noted
    let r = run("return y.p");
    assert_eq!((r.violations.len(), rules(&r.notes)), (0, BTreeSet::from(["RT1".to_string(), "RT2".to_string()])));
}

/// Line numbers are those of the one file.
#[test]
fn findings_point_into_the_file() {
    let t = HIDDEN_CHIP.replace("+chip  after", "^  after");
    let r = verify_system(&System::parse("x", &t).unwrap()).unwrap();
    let f = r.violations.iter().find(|f| f.rule == Rule::MM2).unwrap();
    assert_eq!(f.to_string(), "MM2  chip:m1 (line 8): the output must be {tok:8, ffn:16} f64 +chip, found {tok:8, ffn:16} f64 ^");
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

#[test_case("insert h = chip × 2 in x\n", "x is joined without a switch (ring), and a level cannot be inserted into it yet"; "insert")]
#[test_case("level x[1] = chip × 4  l bw=1\n", "x is joined without a switch, and a group of it cannot be different yet"; "override")]
#[test_case("edge chip[0, 0] — chip[0, 1]  m bw=1  replace y\n", "joins devices with m, the links of level y that are replaced"; "edge of the same kind")]
fn shapes_that_are_refused(more: &str, why: &str) {
    let text = format!("level chip device\nlevel x = chip × 4  l bw=1  ring\nlevel y = x × 2  m\n{more}");
    let e = Topology::parse("x", &text).unwrap_err();
    assert!(e.reason.contains(why), "{e}");
}

#[test]
fn broken_topology_says_why() {
    let two = "level chip device\nlevel node = chip × 4  nvswitch\n";
    for (text, line, why) in [
        ("level node = chip × 4  nvswitch\n".to_string(), 0, "device'"),
        ("level chip device\n".to_string(), 0, "no level groups the devices"),
        ("level chip device\nlevel gpu device\n".to_string(), 2, "two device levels"),
        ("level chip device\nlevel node = chip × 0  nvswitch\n".to_string(), 2, "1 or more"),
        (format!("{two}level pod = chip × 4  ib\n"), 0, "two levels group chip"),
        (format!("{two}level chip = node × 4  ib\n"), 0, "single chain"),
        (format!("{two}link a b\n"), 3, "level, insert, element or edge"),
        (format!("{two}element nic[c] nic\nedge chip[c] — gpu[c] pcie\n"), 0, "connects no elements"),
        (format!("{two}element nic[c] nic\nedge chip[c] — nic[c] pcie replace pod\n"), 0, "no level pod"),
        (format!("{two}element nic[c] nic\nelement nic[0..1] nic\n"), 0, "element nic[0] appears twice"),
        (format!("{two}element nvswitch[c] x\n"), 0, "also the name of an element"),
        (format!("{two}insert pair = chip × 3 in node\n"), 0, "does not divide"),
        (format!("{two}level node[1] = chip × 2  nvswitch\n"), 0, "no node[1]"),
    ] {
        let e = Topology::parse("x", &text).unwrap_err();
        assert!(e.line == line && e.reason.contains(why), "{text}{e}");
    }
}
