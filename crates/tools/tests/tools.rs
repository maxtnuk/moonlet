//! The command-line tool, run on the sample corpus of `moonlet`.

use moonlet::System;
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../moonlet/tests/corpus")
}

fn tmp() -> &'static Path {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
}

fn text(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Standard output is followed by standard error.
fn run(args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).args(args).env("TMPDIR", tmp()).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
}

/// split → join gives back the system text. The corpus has most of the core instructions, and digits, stages, owners and padding.
#[test]
fn split_and_join_round_trip() {
    for row in text(&corpus().join("valid.tsv")).lines().skip(1) {
        let name = row.split('\t').next().unwrap();
        let (file, parts) = (corpus().join(format!("valid/{name}.system.moonlet")), tmp().join(format!("{name}.parts")));
        let (file_s, parts_s) = (file.to_str().unwrap(), parts.to_str().unwrap());
        let _ = std::fs::remove_dir_all(&parts);
        let (code, out) = run(&["split", file_s, "-o", parts_s]);
        assert!(code == 0 && out.contains("p0.prog"), "{name}: {out}");
        assert_eq!(run(&["show", parts_s, "--text"]), (0, text(&file)), "{name}");
        // an existing folder is left alone
        let (code, out) = run(&["split", file_s, "-o", parts_s]);
        assert!(code == 2 && out.contains("already exists"), "{name}: {out}");
        std::fs::write(parts.join("devices.txt"), "").unwrap();
        assert_eq!(run(&["show", parts_s, "--text"]).0, 1, "{name}");
    }
}

/// `--memory` prints how many bytes are used and how many there are, also if all is well.
#[test]
fn how_much_of_a_memory_is_used() {
    let at = |f: &str| corpus().join(f).to_str().unwrap().to_string();
    let (code, out) = run(&["check", "--memory", &at("memory/product.system.moonlet")]);
    assert!(code == 0 && out.contains("\n  memory dram: 1179648 of 17179869184 bytes at core:ld2 (line 10): W 4 × 262144, x 4 × 32768\n"), "{out}");
    assert!(out.contains("\n  memory scratch: 425984 of 524288 bytes at core:m1 (line 13): W.s 262144, product.s 131072, x.s 32768\n"), "{out}");
    assert!(!run(&["check", &at("memory/product.system.moonlet")]).1.contains("  memory "));
    let (code, out) = run(&["check", &at("valid/hidden-chip.system.moonlet"), "--memory"]);
    assert!(code == 0 && out.contains("\n  memory is not counted: the topology has no memory lines\n"), "{out}");
    assert_eq!(run(&["check", "--memories", &at("valid/hidden-chip.system.moonlet")]).0, 2);
}

/// All values fit, but device 0 has more than half of the memory that it shares. Only `--memory` says so, and it is no error.
#[test]
fn a_device_that_needs_more_than_its_part() {
    let file = tmp().join("uneven.system.moonlet");
    std::fs::write(&file, "topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of chip  dram size=64KiB

program
  core:ld1: load x ← ext → x : {h:5000} f32 @core:0
  core:e1: silu x[h] → y : {h:5000} f32 @core:0  after(core:ld1)
  return y
").unwrap();
    let note = "  note ME4  core:e1 (line 8): this line needs 40000 bytes of `dram` on device 0 (`core:0`), but each of the 2 devices that share it has a part of 32 KiB: `x` 20000 bytes, `y` 20000 bytes; all values together fit\n";
    let (code, out) = run(&["check", "--memory", "--json", file.to_str().unwrap()]);
    assert!(code == 0 && out.contains(note) && out.contains("0 violations, 1 note\n") && out.contains("\"ME4\": 1"), "{out}");
    let (code, out) = run(&["check", file.to_str().unwrap()]);
    assert!(code == 0 && !out.contains("ME4") && out.contains("0 violations, 0 notes\n"), "{out}");
}

/// The programs of the devices say in which memory a value is, and the CPU runs them, also the rounds of a loop.
#[test_case("product", "f32 +core in scratch  after("; "one more memory")]
#[test_case("layers", "f32 in l1  after("; "two more, and a loop")]
fn other_memories_are_carried(name: &str, in_a_program: &str) {
    let (file, dir) = (corpus().join(format!("memory/{name}.system.moonlet")), tmp().join(format!("memory-{name}")));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let (file, parts) = (file.to_str().unwrap(), dir.join("parts").to_str().unwrap().to_string());
    assert_eq!(run(&["split", file, "-o", &parts]).0, 0);
    // a loop is written out
    let whole = System::parse(name, &text(Path::new(file))).unwrap();
    assert_eq!(run(&["show", &parts, "--text"]), (0, whole.unroll().unwrap().to_string()));
    assert!(text(&dir.join("parts/p0.prog")).contains(in_a_program));
    if name == "layers" {
        let (code, out) = run(&["run", "--times", &parts, "--random", "1", "--repeat", "1"]);
        assert!(code == 0 && out.contains("note: ordinary memory stands for l1, l2: "), "{out}");
    }
}

#[test]
fn exit_codes_tell_mistakes_from_misuse() {
    let at = |f: &str| corpus().join(f).to_str().unwrap().to_string();
    let good = at("valid/ops-kv-g.system.moonlet");
    let changed = |name: &str, new: &str| {
        let (whole, old) = (text(&corpus().join("valid/hidden-chip.system.moonlet")), "{tok:8, ffn:16} f64 +chip");
        assert!(whole.contains(old), "{whole}");
        let file = tmp().join(name);
        std::fs::write(&file, whole.replace(old, new)).unwrap();
        file.to_str().unwrap().to_string()
    };
    // a partial sum that is marked as whole, and a type without its closing brace
    let (bad, unreadable) = (changed("bad.system.moonlet", "{tok:8, ffn:16} f64 ^"), changed("unreadable.system.moonlet", "{tok:8, ffn:16 f64 +chip"));
    let (code, out) = run(&["check", &good]);
    assert!(code == 0 && out.contains(" 0 violations"), "{out}");
    let (code, out) = run(&["check", &bad]);
    assert!(code == 1 && out.contains("violation OP2  chip:m1 (line 8): "), "{out}");
    // the violations of all files together
    let (code, out) = run(&["check", &good, &bad]);
    assert!(code == 1 && out.ends_with("\n2 files: 2 violations, 0 notes\n"), "{out}");
    // one unreadable file does not stop the others
    let (code, out) = run(&["check", &unreadable, &good, "--json"]);
    assert!(code == 1 && out.contains("violation F1 ") && out.contains("{\"files\": 2,") && out.contains("\"parse_errors\": 1"), "{out}");
    for misuse in [&["check"][..], &["check", "no-such-file"], &["check", "--no-such-option", &good], &["no-such-command"], &[]] {
        assert_eq!(run(misuse).0, 2, "{misuse:?}");
    }
}

#[test]
fn a_topology_is_shown_in_canonical_form() {
    let canonical = System::parse("stage-2", &text(&corpus().join("valid/stage-2.system.moonlet"))).unwrap().topology.to_string();
    let file = tmp().join("stage-2.topo.moonlet");
    std::fs::write(&file, format!("# by hand\n\n{}", canonical.replace("  ", "    "))).unwrap();
    let (code, out) = run(&["show", file.to_str().unwrap()]);
    assert!(code == 0 && out.contains("levels: chip 4 pcie; binaries: chip nvlink nvsw pcie sw.node"), "{out}");
    assert!(out.ends_with(&canonical), "{out}");
    // a level joined without a switch says how
    std::fs::write(&file, canonical.replace("pcie bw=64", "pcie bw=64  ring")).unwrap();
    let (code, out) = run(&["show", file.to_str().unwrap()]);
    assert!(code == 0 && out.contains("6 elements, 8 links, levels: chip 4 pcie ring; binaries: chip nvlink nvsw pcie"), "{out}");
}

/// `moonlet show` and `moonlet check` with models: `--text` and the exit codes. What is shown is in the documents, see `docs.rs`.
#[test]
fn logical_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/logical");
    let run = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).current_dir(&root).args(args).output().unwrap();
        (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
    };
    let mlp = "examples/mlp.logical.moonlet";
    assert_eq!((run(&["show", mlp]).0, run(&["show", "examples/mistakes.logical.moonlet"]).0), (0, 1));
    assert_eq!(run(&["show", "--text", mlp]), (0, text(&root.join(mlp))));
    // a warning is not a mistake
    let unused = tmp().join("unused.logical.moonlet");
    std::fs::write(&unused, "f(x : {t:8}):\n  y = silu(x)\n  return x\n").unwrap();
    let (code, out) = run(&["show", unused.to_str().unwrap()]);
    assert!(code == 0 && out.contains("warning: nothing reads `y`"), "{out}");
    let (code, out) = run(&["check", unused.to_str().unwrap()]);
    assert!(code == 0 && out.contains(": 0 mistakes, 1 warning\n") && out.contains("warning: nothing reads `y`") && !out.contains('{'), "{out}");
    let (code, out) = run(&["check", "examples/mistakes.logical.moonlet", mlp]);
    assert!(code == 1 && out.contains("mlp.logical.moonlet: 0 mistakes, 0 warnings\n") && out.contains("there is no axis `hiden`") && !out.contains("topology"), "{out}");
    assert_eq!((run(&["show"]).0, run(&["show", "--form", mlp]).0, run(&["show", "missing.logical.moonlet"]).0), (2, 2, 2));
}

/// A placement of `mlp` in the examples. The plan is printed.
fn placed(name: &str) -> [&str; 7] {
    let topology = if name == "mistakes" { "two-nodes" } else { name };
    ["examples/mlp", "--topo", topology, "--place", name, "-o", "-"]
}

/// Runs in the folder of the crate `moonlet-compile`.
fn compile(args: &[&str]) -> (i32, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile");
    let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).current_dir(&root).arg("compile").args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
}

#[test_case(&[]; "no file")]
#[test_case(&["--chek", "examples/again"]; "an unknown option")]
#[test_case(&["missing"]; "a file that is not there")]
#[test_case(&["--stop-after", "all", "examples/again"]; "stop after no pass")]
#[test_case(&["--print-after", "nothing", "examples/again"]; "print after an unknown pass")]
#[test_case(&["--list-passes", "--times"]; "times of a list")]
#[test_case(&["--threads", "0", "examples/again"]; "no threads")]
fn wrong_use_of_compile_is_an_error(args: &[&str]) {
    assert_eq!(compile(args).0, 2);
}

/// `moonlet compile`: the exit codes and the options. What it prints is in the documents, see `docs.rs`.
#[test]
fn placement_files() {
    let one = placed("one-node");
    assert_eq!(compile(&placed("mistakes")).0, 1);
    // divided layers
    let (code, said) = compile(&placed("two-nodes"));
    assert!(code == 0 && said.contains("  ib:sd1@2: send mlp@2 group=node from=0 to=1 → mlp@2.to1 : "), "{said}");
    // what cannot be compiled: said, with exit code 1
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("compile-stops");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f.logical.moonlet"), "f(x : {t:8, h:4}):\n  return flatten(rename(x, t -> u), h, u -> k)\n").unwrap();
    std::fs::write(dir.join("f.topo.moonlet"), "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let stops = dir.join("f.place.moonlet");
    std::fs::write(&stops, "place f on G:\n  chip: t\n").unwrap();
    let [model, topology] = ["f.logical.moonlet", "f.topo.moonlet"].map(|f| dir.join(f).display().to_string());
    let stops = stops.to_str().unwrap();
    let (code, said) = compile(&[&model, &topology, stops]);
    assert!(code == 1 && said.contains("the placement does not fit `flatten`"), "{said}");
    // the model is in another folder, and the function of the step is not the one that is placed
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::write(dir.join("models/g.logical.moonlet"), r#"# a comment
turn(a):
  return rotate_half(a, over=h)

f(x : {t:8, h:5}):
  y = turn(x)
  return y + x
"#).unwrap();
    let model = dir.join("models/g.logical.moonlet");
    let (code, said) = compile(&[stops, &topology, model.to_str().unwrap()]);
    assert!(code == 1 && said.starts_with(&format!("{}:3:10: `rotate_half` is not possible", model.display())), "{said}");
    assert!(said.ends_with(r#"
  | return rotate_half(a, over=h)
  |        ^
  in turn, called in line 6: y = turn(x)
"#), "{said}");

    // what is printed on the way does not change the result
    let (code, all) = compile(&[&["--print-after", "all", "--times", "--threads", "4"], &one[..]].concat());
    let system = compile(&one).1;
    assert!(code == 0 && all.starts_with(system.split_once("examples/mlp: model").unwrap().0), "{all}");
    let heads: Vec<&str> = all.lines().filter(|l| l.starts_with("# after ")).collect();
    assert_eq!(heads, ["# after flatten", "# after conditions", "# after divide", "# after exchange", "# after locate", "# after loops", "# after lower", "# after time"]);
    assert!(all.contains("\nlower: "), "{all}");
}
