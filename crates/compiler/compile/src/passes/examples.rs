//! Tests the texts in the comments of the passes, so that they stay true: see the end of [`crate::passes`].

use crate::Context;
use crate::pass::Pipeline;
use moonlet::Topology;
use test_case::test_case;

const OVERVIEW: &str = include_str!("mod.rs");

/// The text blocks of a comment at the top of a file: the first line without its `#`, and the others.
fn blocks(file: &str) -> Vec<(String, String)> {
    let doc: String = file.lines().map_while(|l| l.strip_prefix("//!")).map(|l| format!("{}\n", l.strip_prefix(' ').unwrap_or(l))).collect();
    let all = doc.split("```text\n").skip(1).map(|b| b.split("```").next().unwrap());
    all.map(|b| b.split_once('\n').unwrap()).map(|(head, rest)| (head.strip_prefix("# ").expect("a line that says what it is").to_string(), rest.to_string())).collect()
}

/// What a program is after `pass`, with loops unless it ends in `, without loops`.
fn after(program: &str, pass: &str) -> String {
    let (pass, loops) = pass.strip_suffix(", without loops").map_or((pass, true), |p| (p, false));
    let part = |what: &str| blocks(OVERVIEW).into_iter().find(|(h, _)| *h == format!("{program}: {what}")).unwrap_or_else(|| panic!("no {what} of {program}")).1;
    let flat = crate::passes::testing::flat_with_loops(&part("model"));
    if pass == "flatten" {
        return flat.to_string();
    }
    let topology = Topology::parse("g", &part("topology")).unwrap();
    let cx = Context { loops, ..Context::new(part("placement").parse().unwrap(), topology) };
    Pipeline::standard().run(&cx, flat, Some(pass)).unwrap().ir.to_string()
}

/// Whether whole lines of `text` are `block`, in this order. `…` stands for any lines.
fn shows(text: &str, block: &str) -> bool {
    let text = format!("\n{text}\n");
    let mut rest = &text[..];
    block.split("…\n").all(|part| {
        let found = rest.split_once(&format!("\n{part}"));
        // the next part can begin with the next line
        rest = found.map_or("", |(before, _)| &rest[before.len() + part.len()..]);
        found.is_some()
    })
}

#[test_case(OVERVIEW, &["flatten", "divide", "lower"]; "overview")]
#[test_case(include_str!("conditions.rs"), &["flatten", "conditions"]; "conditions")]
#[test_case(include_str!("divide/mod.rs"), &["flatten", "divide"]; "divide")]
#[test_case(include_str!("locate.rs"), &["divide", "locate"]; "locate")]
#[test_case(include_str!("loops.rs"), &["locate", "loops"]; "loops")]
#[test_case(include_str!("lower/mod.rs"), &["divide", "lower", "lower"]; "lower")]
#[test_case(include_str!("time/mod.rs"), &["lower", "time", "time, without loops"]; "time")]
#[test_case(include_str!("lower/rounds.rs"), &["flatten", "divide", "lower"]; "rounds")]
fn examples(file: &str, passes: &[&str]) {
    let mut seen = vec![];
    for (head, block) in blocks(file) {
        let Some((program, pass)) = head.split_once(" after ") else { continue };
        let now = after(program, pass);
        assert!(shows(&now, &block), "{head} is\n{now}\nand not\n{block}");
        seen.push(pass.to_string());
    }
    assert_eq!(seen, passes);
}

/// In the overview, where the public pipeline is described, and for the command.
#[test]
fn tables() {
    let passes: Vec<String> = Pipeline::standard().passes().iter().map(|p| format!("| `{}` | {} | {} |", p.name, p.from, p.to)).collect();
    for file in [OVERVIEW, include_str!("../pass/pipeline.rs")] {
        let rows: Vec<&str> = file.lines().filter_map(|l| l.trim_start().trim_start_matches('/').trim_start_matches('!').trim_start().strip_prefix("| `")).collect();
        assert_eq!(rows.len(), passes.len(), "{rows:?}");
        assert!(rows.iter().zip(&passes).all(|(r, p)| format!("| `{r}").starts_with(p)), "{rows:?}");
    }
}

/// Every pass says the same things in the same order.
#[test_case(include_str!("conditions.rs"); "conditions")]
#[test_case(include_str!("divide/mod.rs"); "divide")]
#[test_case(include_str!("locate.rs"); "locate")]
#[test_case(include_str!("loops.rs"); "loops")]
#[test_case(include_str!("lower/mod.rs"); "lower")]
#[test_case(include_str!("time/mod.rs"); "time")]
fn headings(file: &str) {
    let all: Vec<&str> = file.lines().map_while(|l| l.strip_prefix("//!")).filter_map(|l| l.strip_prefix(" # ")).filter(|h| !h.contains(" after ")).collect();
    assert_eq!(all[..3], ["Example", "What is decided here", "What is not decided here"]);
}

#[test]
fn what_a_block_shows() {
    let text = "a\n  b\nc\nd";
    for (block, want) in [("a\n  b\n", true), ("  b\nc\n", true), ("a\n…\nd\n", true), ("a\n…\n  b\n", true), ("b\n", false), ("d\n…\na\n", false), ("a\nc\n", false)] {
        assert_eq!(shows(text, block), want, "{block}");
    }
}
