//! The commands and numbers in the pages about the cost: they are run again, and what a page shows must be in the output.

use std::process::Command;

const COMMAND: &str = "moonlet-cost ";

fn page(name: &str) -> String {
    let path = format!("{}/../../../{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The commands of a page, and the text from each to the next heading.
fn commands(page: &str) -> Vec<(&str, &str)> {
    let blocks = page.split("```bash\n").skip(1).map(|b| b.split_once("```\n").unwrap());
    blocks.flat_map(|(block, after)| block.lines().filter(|l| l.starts_with(COMMAND)).map(move |l| (l, after.split("\n## ").next().unwrap()))).collect()
}

/// What a command prints, run in the folder of this crate as the pages say.
fn printed(command: &str) -> String {
    let here = std::path::Path::new(env!("CARGO_BIN_EXE_moonlet-cost")).parent().unwrap();
    let path = format!("{}:{}", here.display(), std::env::var("PATH").unwrap());
    let o = Command::new("bash").args(["-c", &format!("set -o pipefail; {command}")]).current_dir(env!("CARGO_MANIFEST_DIR")).env("PATH", path).output().unwrap();
    assert!(o.status.success(), "{command}\n{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

/// The table is the end of the output, as the page says.
#[test]
fn the_table_of_two_plans() {
    let page = page("docs/cost.md");
    let [(command, after)] = commands(&page)[..] else { panic!("one command is in the page") };
    let shown: Vec<&str> = after.lines().filter(|l| l.starts_with('|')).collect();
    let printed = printed(command);
    let end: Vec<&str> = printed.trim_end().lines().rev().take(shown.len()).collect::<Vec<_>>().into_iter().rev().collect();
    assert!(shown.len() > 3 && shown == end, "docs/cost.md shows\n{}\ninstead of\n{}", shown.join("\n"), end.join("\n"));
}

#[test]
fn the_facts_read_by_a_model_in_python() {
    let page = page("crates/compiler/cost/facts.md");
    let [(command, after)] = commands(&page)[..] else { panic!("one command is in the page") };
    let shown = after.split("```text\n").nth(1).and_then(|t| t.split("```").next()).unwrap();
    assert_eq!(shown, printed(command));
    // the README says the same command
    assert!(commands(include_str!("../README.md")).iter().any(|c| c.0 == command));
}

#[test]
fn what_is_hidden() {
    let page = page("docs/cost/overlap.md");
    let shown = page.split("```text\n").nth(1).and_then(|t| t.split("```").next()).unwrap();
    assert_eq!(shown, printed("moonlet-cost --constants example.constants --loaded tests/ir/two-batches.system.moonlet | grep -A 9 '^- basic'"));
}

/// The names in the first column of the tables are those of the JSON.
#[test]
fn the_names_of_the_facts() {
    let page = page("crates/compiler/cost/facts.md");
    let json = printed("moonlet-cost --facts tests/ir/ffn-node-chip.system.moonlet ../../../examples/matmul-4-cores.system.moonlet");
    let first = page.lines().filter_map(|l| l.strip_prefix("| `")?.split(" |").next());
    let names: Vec<&str> = first.flat_map(|c| c.split('`').step_by(2)).collect();
    assert!(names.len() > 8, "{names:?}");
    names.iter().for_each(|n| assert!(json.contains(&format!("\"{n}\":")), "{n} is not in\n{json}"));
}

/// The file of constants that the page shows can be read.
#[test]
fn the_constants_of_the_page() {
    let page = page("docs/cost.md");
    let shown = page.split("```text\n").nth(1).unwrap().split("```").next().unwrap();
    assert!(shown.contains("muls_per_s"));
    moonlet_cost::models::Basic::parse(shown).unwrap();
}
