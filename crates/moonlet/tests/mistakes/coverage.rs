//! Every rule has a sample. A test cannot see the arguments of the cases, so this reads the source of the other files.

use std::collections::BTreeSet;

const SPEC: &str = include_str!("../../../../SPEC.md");

const SAMPLES: [&str; 14] = [
    include_str!("communication.rs"),
    include_str!("compute.rs"),
    include_str!("grammar.rs"),
    include_str!("loops.rs"),
    include_str!("marks.rs"),
    include_str!("memory.rs"),
    include_str!("operands.rs"),
    include_str!("padding.rs"),
    include_str!("pieces.rs"),
    include_str!("programs.rs"),
    include_str!("stages.rs"),
    include_str!("topology.rs"),
    include_str!("undecided.rs"),
    include_str!("values.rs"),
];

/// Rules without a sample, and why.
const WITHOUT: [(&[&str], &str); 3] = [
    (&["NM2", "PM2", "RA2", "RN2"], "the output must equal the input, in all of them: verify.rs"),
    (&["OP1", "OP2"], "need an instruction that a file defines: ops.rs"),
    (&["CV1", "DT1", "DT2", "DT3", "DT4", "DT6"], "need element types that the test adds: dtype.rs"),
];

/// `F1`, `MM2`: one or two capital letters and a number.
fn is_rule(word: &str) -> bool {
    let number = word.trim_start_matches(|c: char| c.is_ascii_uppercase());
    (1..=2).contains(&(word.len() - number.len())) && number.parse::<u8>().is_ok()
}

/// The rule of `#[test_case("base", "rule", …`.
fn rule_of(line: &str) -> Option<&str> {
    line.strip_prefix("#[test_case(\"")?.split('"').nth(2).filter(|r| is_rule(r))
}

#[test]
fn every_rule_has_a_sample() {
    let rules: BTreeSet<_> = SPEC.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| is_rule(w)).collect();
    let samples: BTreeSet<_> = SAMPLES.iter().flat_map(|file| file.lines()).filter_map(rule_of).collect();
    let without: BTreeSet<_> = WITHOUT.iter().flat_map(|(rules, _)| *rules).copied().collect();
    let none = BTreeSet::new();
    assert_eq!(&samples - &rules, none, "samples of rules that SPEC.md does not have");
    assert_eq!(&without - &rules, none, "in WITHOUT, but SPEC.md does not have them");
    assert_eq!(&without & &samples, none, "in WITHOUT, but they have a sample now: take them out");
    assert_eq!(&(&rules - &samples) - &without, none, "rules without a sample: add one here, or say in WITHOUT why not");
}
