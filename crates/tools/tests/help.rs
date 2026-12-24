//! `moonlet --help`, and what it says when it is called in a wrong way.

mod common;

use common::moonlet;
use test_case::test_case;

/// The commands that `moonlet --help` lists.
fn commands() -> Vec<String> {
    let (code, out, err) = moonlet(&["--help"]);
    assert!(code == 0 && err.is_empty(), "{err}");
    let listed: Vec<_> = out.lines().filter_map(|l| l.strip_prefix("  ")?.split_whitespace().next().map(String::from)).collect();
    assert!(listed.contains(&"compile".to_string()), "{out}");
    listed
}

#[test]
fn every_command_says_how_to_call_it_and_nothing_of_the_others() {
    let all = commands();
    for c in &all {
        let (code, out, err) = moonlet(&[c, "--help"]);
        assert!(code == 0 && err.is_empty() && out.starts_with(&format!("moonlet {c}: ")), "{c}: {out}{err}");
        let usage: Vec<_> = out.lines().filter_map(|l| l.strip_prefix("  moonlet ")).collect();
        assert!(!usage.is_empty() && usage.iter().all(|u| u.split(' ').next() == Some(c)), "{out}");
        // an option for processes that `moonlet` starts is nothing for people
        assert!(!out.contains("--values") && !out.contains("--measure"), "{out}");
    }
}

#[test_case(&["split"], "<system file> is missing"; "no file")]
#[test_case(&["split", "a"], "-o is missing"; "a missing option")]
#[test_case(&["split", "a", "-o"], "-o needs <new folder> after it"; "an option without its value")]
#[test_case(&["split", "a", "b", "-o", "c"], "b is too much"; "too many files")]
#[test_case(&["split", "--what"], "there is no option --what"; "an unknown option")]
#[test_case(&["compile", "--list-passes", "--loops"], "--list-passes and --loops do not go together"; "options that do not go together")]
#[test_case(&["compile", "a", "--threads", "0"], "--threads needs a number from 1: 0"; "no threads")]
fn wrong_usage(args: &[&str], why: &str) {
    let (code, out, err) = moonlet(args);
    assert!(code == 2 && out.is_empty() && err.starts_with(why), "{err}");
    let usage = err.lines().any(|l| l.starts_with(&format!("  moonlet {} ", args[0])));
    // a wrong value is no wrong usage
    assert_eq!(usage, !why.contains("a number"), "{err}");
    assert!(!err.contains("moonlet check"), "{err}");
}

#[test]
fn an_unknown_command_lists_all() {
    let (code, out, err) = moonlet(&["nope"]);
    assert!(code == 2 && out.is_empty() && err.starts_with("there is no command nope\n"), "{err}");
    assert!(commands().iter().all(|c| err.contains(&format!("\n  {c} "))), "{err}");
}

#[test_case(&["why", "a", "bus:ar1"], "there is no moonlet why any more. Use moonlet show <system file> <instruction>\n"; "a command")]
#[test_case(&["join"], "there is no moonlet join any more. Use moonlet show <folder> --text\n"; "without anything else")]
#[test_case(&["compile", "a", "--check"], "there is no moonlet compile --check any more. Use moonlet show <placement>, or moonlet check\n"; "an option")]
fn what_was_there_once_says_what_does_it_now(args: &[&str], says: &str) {
    assert_eq!(moonlet(args), (2, String::new(), says.to_string()));
}
