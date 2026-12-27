//! The part of the script that decides where a line stands, which no test of the data can see. It needs `node`.
use serde_json::{Value, json};
use std::process::Command;
use test_case::test_case;

/// The rows of a lane, and what has none. A line is `[step, [lines it waits for]]`.
fn piled(lines: &Value, clock: &str, open: bool) -> Option<Value> {
    let script = format!(
        "{}\nconst lines = {lines}, D = {{ lines: lines.map(([, after]) => ({{ after }})) }}, S = {{ tall: new Set({}) }};
        const p = piled({{ id: '{clock}' }}, {{ devices: [0] }}, {{ name: 'chip', shown: lines.map(([a], i) => ({{ i, a }})) }}), ids = all => all.map(step => step.map(s => s.i));
        console.log(JSON.stringify([ids(p.rows), ids(p.more)]));",
        include_str!("../src/script/pile.js"),
        if open { "['0 chip']" } else { "" },
    );
    let out = Command::new("node").args(["-e", &script]).output();
    assert!(out.is_ok() || std::env::var_os("CI").is_none(), "there is no command node, and in CI no test may be left out");
    let out = out.ok()?;
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    Some(serde_json::from_slice(&out.stdout).unwrap())
}

#[test_case(json!([[0, []], [0, []], [1, [1]], [2, [0, 2]]]), "together", false, json!([[[0, 3], [1, 2]], []]); "a branch keeps its row and the upper one goes on")]
#[test_case(json!([[0, []], [0, []], [1, [1]], [1, []]]), "together", false, json!([[[0, 3], [1, 2]], []]); "a new line takes the first free row")]
#[test_case(json!([[0, []], [0, []], [0, []], [0, []]]), "together", false, json!([[[0], [1], [2], [3]], []]); "four have a row each")]
#[test_case(json!([[0, []], [0, []], [0, []], [0, []], [0, []], [1, [4]]]), "together", false, json!([[[0, 5], [1], [2]], [[3, 4]]]); "of five the last two are more")]
#[test_case(json!([[0, []], [0, []], [0, []], [0, []], [0, []], [1, [4]]]), "together", true, json!([[[0], [1], [2], [3], [4, 5]], []]); "after a click all five have a row")]
#[test_case(json!([[0, []], [1, []]]), "order", false, json!([[[0, 1]], []]); "other times have one row")]
fn rows(lines: Value, clock: &str, open: bool, is: Value) {
    match piled(&lines, clock, open) {
        Some(rows) => assert_eq!(rows, is),
        None => eprintln!("not checked: there is no command node"),
    }
}
