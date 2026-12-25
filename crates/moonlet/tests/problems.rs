//! Mistakes that new users make in a plan, each in a folder of `problems`: the plan with the mistake, what is said about it, and the plan without it.
//!
//! A new one is a new folder with `broken.system.moonlet` and `fixed.system.moonlet`. `BLESS=1 cargo test -p moonlet --test problems` writes
//! `says.txt`. Read it before you keep it.

use moonlet::SystemFile;
use std::fs::{read_dir, read_to_string, write};
use std::path::{Path, PathBuf};

fn problems() -> Vec<PathBuf> {
    let mut all: Vec<_> = read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/problems")).unwrap().map(|f| f.unwrap().path()).collect();
    all.sort();
    assert!(all.len() >= 9);
    all
}

fn plan(problem: &Path, which: &str) -> String {
    read_to_string(problem.join(format!("{which}.system.moonlet"))).unwrap()
}

fn says(plan: &str) -> String {
    match SystemFile::parse("plan", plan) {
        Err(e) => format!("{} {e}\n", e.rule.unwrap()),
        Ok(file) => file.verify().unwrap().violations.iter().map(|f| format!("{f}\n")).collect(),
    }
}

#[test]
fn what_is_said() {
    let mut wrong = String::new();
    for p in problems() {
        let (file, now) = (p.join("says.txt"), says(&plan(&p, "broken")));
        if std::env::var_os("BLESS").is_some() {
            write(&file, &now).unwrap();
        }
        if read_to_string(&file).unwrap_or_default() != now {
            wrong += &format!("{}\n{now}", p.display());
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

#[test]
fn the_repaired_plans_keep_the_rules() {
    for p in problems() {
        assert_eq!(says(&plan(&p, "fixed")), "", "{}", p.display());
    }
}

/// What the first help says to write is in the repaired plan, and was not there before.
#[test]
fn the_help_can_be_pasted() {
    for p in problems() {
        let (broken, says) = (plan(&p, "broken"), says(&plan(&p, "broken")));
        let help = says.lines().find_map(|l| l.trim_start().strip_prefix("help: ")).unwrap_or_else(|| panic!("no help: {says}"));
        let text = help.strip_prefix("write ").or(help.strip_prefix("instead, return the result of ")).or(help.strip_prefix("instead, read the result of ")).or(help.strip_prefix("did you mean ")).unwrap();
        let text = [" in place of ", ", or correct ", "?"].iter().fold(text, |t, end| t.split(end).next().unwrap());
        let new = plan(&p, "fixed").lines().filter(|l| !broken.lines().any(|b| b == *l)).any(|l| l.contains(text));
        assert!(new, "{}: {help}", p.display());
    }
}
