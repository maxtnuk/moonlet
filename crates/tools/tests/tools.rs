//! The command-line tool, run on the sample corpus of `moonlet`.

use moonlet::System;
use std::path::{Path, PathBuf};
use std::process::Command;

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../moonlet/tests/corpus")
}

fn tmp() -> &'static Path {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
}

fn text(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Exit code, and standard output followed by standard error.
fn run(args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
}

/// split → join gives back the system text. The corpus covers all 18 core instructions, digits, stages, owners and padding.
#[test]
fn split_and_join_round_trip() {
    for row in text(&corpus().join("valid.tsv")).lines().skip(1) {
        let name = row.split('\t').next().unwrap();
        let (file, parts) = (corpus().join(format!("valid/{name}.ir")), tmp().join(format!("{name}.parts")));
        let (file_s, parts_s) = (file.to_str().unwrap(), parts.to_str().unwrap());
        let _ = std::fs::remove_dir_all(&parts);
        let (code, out) = run(&["split", file_s, "-o", parts_s]);
        assert!(code == 0 && out.contains("p0.prog"), "{name}: {out}");
        assert_eq!(run(&["join", parts_s]), (0, text(&file)), "{name}");
        // an existing folder is left alone
        let (code, out) = run(&["split", file_s, "-o", parts_s]);
        assert!(code == 2 && out.contains("already exists"), "{name}: {out}");
        std::fs::write(parts.join("run.plan"), "").unwrap();
        assert_eq!(run(&["join", parts_s]).0, 1, "{name}");
    }
}

#[test]
fn exit_codes_tell_mistakes_from_misuse() {
    let at = |f: &str| corpus().join(f).to_str().unwrap().to_string();
    let (good, bad, unreadable) = (at("valid/ops-kv-g.ir"), at("invalid/mm2-tail-caret.ir"), at("invalid/f1-brace.ir"));
    let (code, out) = run(&["check", &good]);
    assert!(code == 0 && out.contains(" 0 violations"), "{out}");
    let (code, out) = run(&["check", &bad]);
    assert!(code == 1 && out.contains("violation MM2  chip:m1 (line 8): "), "{out}");
    // one unreadable file does not stop the others
    let (code, out) = run(&["check", &unreadable, &good]);
    assert!(code == 1 && out.contains("violation F1 ") && out.contains("{\"files\": 2,") && out.contains("\"parse_errors\": 1"), "{out}");
    for misuse in [&["check"][..], &["check", "no-such-file"], &["check", "--no-such-option", &good], &["no-such-command"], &[]] {
        assert_eq!(run(misuse).0, 2, "{misuse:?}");
    }
}

#[test]
fn topo_prints_the_canonical_form() {
    let canonical = System::parse("stage-2", &text(&corpus().join("valid/stage-2.ir"))).unwrap().topology.to_string();
    let file = tmp().join("stage-2.topo");
    std::fs::write(&file, format!("# by hand\n\n{}", canonical.replace("  ", "    "))).unwrap();
    let (code, out) = run(&["topo", file.to_str().unwrap()]);
    assert!(code == 0 && out.contains("levels: chip 4 pcie; binaries: chip nvlink nvsw pcie sw.node"), "{out}");
    assert!(out.ends_with(&canonical), "{out}");
}

/// `moonlet logical`: the README of the crate shows what really comes out, and `--format` and the exit codes work.
#[test]
fn logical_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/logical");
    let run = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).current_dir(&root).arg("logical").args(args).output().unwrap();
        (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
    };
    let readme = text(&root.join("README.md"));
    let shown: Vec<(&str, &str)> = readme.split("```console\n$ moonlet logical ").skip(1).map(|s| s.split("```").next().unwrap().split_once('\n').unwrap()).collect();
    assert_eq!(shown.len(), 2);
    for (n, (file, output)) in shown.into_iter().enumerate() {
        assert_eq!(run(&[file]), (n as i32, output.to_string()));
    }
    let mlp = "examples/mlp.logical.moonlet";
    assert!(readme.contains(&format!("```text\n{}```", text(&root.join(mlp)))));
    assert_eq!(run(&["--format", mlp]), (0, text(&root.join(mlp))));
    // a warning is not a mistake
    let unused = tmp().join("unused.logical.moonlet");
    std::fs::write(&unused, "f(x : {t:8}):\n  y = silu(x)\n  return x\n").unwrap();
    let (code, out) = run(&[unused.to_str().unwrap()]);
    assert!(code == 0 && out.contains("warning: nothing reads y"), "{out}");
    assert_eq!((run(&[]).0, run(&["--form", mlp]).0, run(&["missing"]).0), (2, 2, 2));
}

/// The README of `moonlet-compile` shows what the command says.
#[test]
fn placement_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile");
    let run = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_moonlet")).current_dir(&root).arg("compile").args(args).output().unwrap();
        (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap() + &String::from_utf8(o.stderr).unwrap())
    };
    let (path, place) = (root.join("README.md"), "examples/two-nodes.place.moonlet");
    let mut readme = text(&path);
    let one = "examples/one-node.place.moonlet";
    let shown: [(&[&str], i32); 5] = [
        (&[one], 0),
        (&["--stop-after", "divide", one], 0),
        (&["--list-passes"], 0),
        (&["--check", place], 0),
        (&["--check", "examples/mistakes.place.moonlet"], 1),
    ];
    for (args, code) in shown {
        let head = format!("```console\n$ moonlet compile {}\n", args.join(" "));
        let start = readme.find(&head).unwrap() + head.len();
        let end = start + readme[start..].find("```").unwrap();
        let (status, said) = run(args);
        assert_eq!(status, code);
        if std::env::var_os("BLESS").is_some() {
            readme.replace_range(start..end, &said);
            std::fs::write(&path, &readme).unwrap();
        } else {
            assert_eq!(readme[start..end], said);
        }
    }
    assert!(readme.contains(&format!("```text\n{}```", text(&root.join(one)))));
    assert!(readme.contains(&format!("```text\n{}```", text(&root.join(place)))));
    for wrong in [&[][..], &["--chek", place], &["--check", "missing"], &["--stop-after", "all", one], &["--print-after", "nothing", one], &["--check", "--times", one], &["--threads", "0", one]] {
        assert_eq!(run(wrong).0, 2, "{wrong:?}");
    }
    // divided layers
    let (code, said) = run(&[place]);
    assert!(code == 0 && said.contains("  ib:sd1@2: send mlp@2 group=node from=0 to=1 → mlp@2.to1 : "), "{said}");
    // what cannot be compiled: said, with exit code 1
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("compile-stops");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f.logical.moonlet"), "f(x : {t:8, h:4}):\n  return softmax(x, over=t)\n").unwrap();
    std::fs::write(dir.join("f.topo.moonlet"), "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let stops = dir.join("f.place.moonlet");
    std::fs::write(&stops, "use f.logical.moonlet\nuse f.topo.moonlet\nplace f on G:\n  chip: t\n").unwrap();
    let (code, said) = run(&[stops.to_str().unwrap()]);
    assert!(code == 1 && said.contains("the placement does not fit softmax"), "{said}");

    // what is printed on the way does not change the result
    let (code, all) = run(&["--print-after", "all", "--times", "--threads", "4", one]);
    let system = run(&[one]).1;
    assert!(code == 0 && all.starts_with(&system), "{all}");
    let heads: Vec<&str> = all.lines().filter(|l| l.starts_with("# after ")).collect();
    assert_eq!(heads, ["# after flatten", "# after divide", "# after lower"]);
    assert!(all.contains("\nlower: "), "{all}");
}
