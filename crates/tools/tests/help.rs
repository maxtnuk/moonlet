mod common;

use common::moonlet;
use test_case::test_case;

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

#[test_case(&["split"], "`<plan>` is missing"; "no file")]
#[test_case(&["run", "a"], "`--inputs` is missing"; "a missing option")]
#[test_case(&["split", "a", "-o"], "`-o` needs `<new folder>` after it"; "an option without its value")]
#[test_case(&["split", "a", "b", "-o", "c"], "`b` is too much"; "too many files")]
#[test_case(&["compile", "--list-passes", "--loops"], "`--list-passes` and `--loops` do not go together"; "options that do not go together")]
#[test_case(&["compile", "a", "--threads", "0"], "`--threads` needs a number from 1: 0"; "no threads")]
fn wrong_usage(args: &[&str], why: &str) {
    let (code, out, err) = moonlet(args);
    assert!(code == 2 && out.is_empty() && err.starts_with(why), "{err}");
    let usage = err.lines().any(|l| l.starts_with(&format!("  moonlet {} ", args[0])));
    // a wrong value is no wrong usage
    assert_eq!(usage, !why.contains("a number"), "{err}");
    assert!(!err.contains("moonlet check"), "{err}");
}

/// The error is all that is printed, so nobody has to look for it.
#[test_case(&["folow", "a"], "there is no command `folow`\n  help: did you mean `follow`?\n"; "a command")]
#[test_case(&["comp"], "there is no command `comp`\n  help: did you mean `compile`?\n"; "the start of a command")]
#[test_case(&["help", "folow"], "there is no command `folow`\n  help: did you mean `follow`?\n"; "help for it")]
#[test_case(&["--verson"], "there is no command `--verson`\n  help: did you mean `--version`?\n"; "an option without a command")]
#[test_case(&["nope"], "there is no command `nope`\n  help: there is `compile`, `check`, `show`, `same`, `follow`, `run`, `split` and `build`. `moonlet --help` says what each does\n"; "nothing like it")]
#[test_case(&["show", "a", "--topology", "b"], "there is no option `--topology`\n  help: did you mean `--topo`?\n"; "an option")]
#[test_case(&["split", "--what"], "there is no option `--what`\n  help: there is `-o`\n"; "no option like it")]
#[test_case(&["run", "a", "--value"], "there is no option `--value`\n  help: there is `--inputs`"; "an option for processes is not named")]
fn a_name_that_is_not_there(args: &[&str], says: &str) {
    let (code, out, err) = moonlet(args);
    assert!(code == 2 && out.is_empty() && err.starts_with(says), "{err}");
    assert!(err.lines().count() == 2 && !err.contains("usage"), "{err}");
}

#[test]
fn help_and_the_version() {
    let (code, list, err) = moonlet(&["help"]);
    assert!(code == 0 && err.is_empty() && list == moonlet(&["--help"]).1 && list == moonlet(&["help", "help"]).1, "{list}{err}");
    for c in commands() {
        assert_eq!(moonlet(&["help", &c]), moonlet(&[&c, "--help"]));
        assert_eq!(moonlet(&["--help", &c]).0, 0);
    }
    let version = (0, format!("moonlet {}\n", env!("CARGO_PKG_VERSION")), String::new());
    assert_eq!(["--version", "-V"].map(|v| moonlet(&[v])), [version.clone(), version]);
    // without a command it is still wrong usage
    assert_eq!(moonlet(&[]), (2, String::new(), list));
}

#[test_case(&["why", "a", "bus:ar1"], "there is no moonlet why any more. Use moonlet show <plan> <instruction>\n"; "a command")]
#[test_case(&["join"], "there is no moonlet join any more. Use moonlet show <folder> --text\n"; "without anything else")]
#[test_case(&["compile", "a", "--check"], "there is no moonlet compile --check any more. Use moonlet show <placement>, or moonlet check\n"; "an option")]
fn what_was_there_once_says_what_does_it_now(args: &[&str], says: &str) {
    assert_eq!(moonlet(args), (2, String::new(), says.to_string()));
}
