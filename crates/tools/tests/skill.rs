//! The skill in `skills/pytorch-to-moonlet`: what it shows compiles, and what its script compares is the same as in PyTorch.
//!
//! The second part needs PyTorch in the `python3` of this computer, and is left out without it.

mod common;

use common::{folder, moonlet, MOONLET};
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn skill() -> PathBuf {
    root().join("skills/pytorch-to-moonlet")
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The model files in a page: the blocks that begin with sizes or an operation. A placement begins with `use`.
fn models(page: &str) -> Vec<&str> {
    let blocks = page.split("```").skip(1).step_by(2).filter_map(|b| b.strip_prefix("text\n"));
    blocks.filter(|b| !b.starts_with("use ")).collect()
}

/// The functions that begin a line, with their inputs. Those without types are only for other functions.
fn functions(model: &str) -> Vec<&str> {
    let heads = model.lines().filter(|l| l.ends_with("):") && !l.starts_with(' '));
    heads.filter(|l| l.contains(" : ")).map(|l| l.split('(').next().unwrap()).collect()
}

/// Python with PyTorch, if there is one.
fn python(args: &[&str]) -> Option<(bool, String)> {
    let run = |args: &[&str]| Command::new("python3").args(args).env("PYTHONDONTWRITEBYTECODE", "1").env("CUDA_VISIBLE_DEVICES", "").env("TMPDIR", env!("CARGO_TARGET_TMPDIR")).output();
    if !run(&["-c", "import torch, numpy"]).is_ok_and(|o| o.status.success()) {
        eprintln!("not run, python3 has no PyTorch");
        return None;
    }
    let o = run(args).unwrap();
    Some((o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr)))
}

#[test]
fn every_function_that_it_shows_compiles() {
    let dir = folder("skill-models");
    std::fs::write(dir.join("one.topo.moonlet"), "level chip device\nlevel node = chip x 1  nvswitch bw=900\n").unwrap();
    let mut count = 0;
    for page in ["SKILL.md", "operations.md"] {
        for model in models(&read(&skill().join(page))) {
            std::fs::write(dir.join("shown.logical.moonlet"), model).unwrap();
            for f in functions(model) {
                let place = dir.join("one.place.moonlet");
                std::fs::write(&place, format!("use shown.logical.moonlet\nuse one.topo.moonlet\n\nplace {f} on G:\n")).unwrap();
                let (code, _, said) = moonlet(&["compile", place.to_str().unwrap()]);
                assert_eq!(code, 0, "{page}, {f}: {said}");
                count += 1;
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(count > 50, "only {count} functions were found");
}

/// The skill is copied without the rest of the repository, so it has its own copy of the table `names`.
#[test]
fn the_table_of_names_is_that_of_the_package() {
    let same = read(&skill().join("scripts/names.py")) == read(&root().join("crates/frontend/python/src/moonlet/_log_names.py"));
    assert!(same, "copy crates/frontend/python/src/moonlet/_log_names.py to skills/pytorch-to-moonlet/scripts/names.py");
}

#[test]
fn every_pair_is_the_same_in_pytorch() {
    let (pairs, page) = (root().join("crates/tools/tests/skill/pairs.py"), skill().join("operations.md"));
    if let Some((good, said)) = python(&[pairs.to_str().unwrap(), page.to_str().unwrap(), MOONLET]) {
        assert!(good, "{said}");
    }
}

/// The list of those that `moonlet follow` does not recognise is in the script.
#[test]
fn follow_says_of_the_pairs_what_it_said_before() {
    let (follows, page) = (root().join("crates/tools/tests/skill/follows.py"), skill().join("operations.md"));
    if let Some((good, said)) = python(&[follows.to_str().unwrap(), page.to_str().unwrap(), MOONLET]) {
        assert!(good, "{said}");
    }
}

#[test]
fn check_says_what_is_wrong_and_what_is_not_proven() {
    let (cases, script) = (root().join("crates/tools/tests/skill/verdicts.py"), skill().join("scripts/check.py"));
    if let Some((good, said)) = python(&[cases.to_str().unwrap(), script.to_str().unwrap(), MOONLET]) {
        assert!(good, "{said}");
    }
}

#[test]
fn check_compares_the_llama_example_and_finds_a_mistake() {
    let example = root().join("examples/llama-mlp");
    let dir = folder("skill-check");
    let (script, given) = (skill().join("scripts/check.py"), example.join("translated.py"));
    let check = |model: &Path| python(&[script.to_str().unwrap(), given.to_str().unwrap(), model.to_str().unwrap(), "--moonlet", MOONLET]);
    let right = example.join("mlp.logical.moonlet");
    if let Some((good, said)) = check(&right) {
        assert!(good && said.contains("gate and up exchanged: noticed") && said.ends_with("the same as the module, for 3 seeds\n"), "{said}");
        let wrong = dir.join("wrong.logical.moonlet");
        std::fs::write(&wrong, read(&right).replace("silu(x *[hidden] gate) * (x *[hidden] up)", "silu(x *[hidden] up) * (x *[hidden] gate)")).unwrap();
        let (good, said) = check(&wrong).unwrap();
        assert!(!good && said.contains("DIFFERENT") && said.contains("The first step after which nothing is the same:"), "{said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
