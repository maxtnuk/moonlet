//! What the runs of `runs.txt` say without a plan. PyTorch wrote these logs, and each says whether the values of the run were right.

use moonlet_follow::seen::{seen, Seen};

const LOG: &str = "moonlet recording 1\n";

/// The name of each run, whether it was right, and what is seen in it.
fn runs() -> Vec<(&'static str, bool, Seen)> {
    let one = |run: &'static str| {
        let (head, text) = run.split_once('\n').expect("a name, and more");
        let logs: Vec<_> = text.split(LOG).skip(1).enumerate().map(|(k, l)| (format!("rank{k}.rec"), format!("{LOG}{l}"))).collect();
        (head.split(" | ").next().unwrap(), head.ends_with("| right"), seen(&logs, &|_, _, _| None).unwrap_or_else(|e| panic!("{head}: {e}")))
    };
    include_str!("runs.txt").split("=== ").skip(1).map(one).collect()
}

/// A wrong word about a right run is worse than none.
#[test]
fn nothing_stands_out_in_a_right_run() {
    let all = runs();
    let right: Vec<_> = all.iter().filter(|r| r.1).collect();
    assert!(right.len() > 200);
    for (name, _, s) in right {
        assert_eq!(s.found, [], "{name}");
    }
}

/// These can be told without a plan. That the others are wrong is not in the log: a scale of 0.4 can be wanted.
#[test]
fn what_stands_out_in_wrong_runs() {
    let all = runs();
    let said: Vec<&str> = all.iter().filter(|r| r.2.found.iter().any(|f| !f.text.starts_with("stopped: "))).map(|r| r.0).collect();
    let known = [
        "product/async no wait",
        "product/async, used before wait",
        "product/functional no wait",
        "product/one rank skips",
        "product/no reduce",
        "product/twice",
        "ffn on four/other group",
        "ffn on four/all ranks",
        "rows/no sum",
        "gathers-without-order/two orders, groups 2",
        "divided/mlp, not reduced",
        "kinds/sum, only its own",
        "kinds/sum, and reduced",
        "kinds/sum, one rank gathers",
        "kinds/pieces, reduced twice",
        "kinds/groups, sum over the other ranks",
        "scattered/one rank skips",
        "rows to columns/one rank skips",
        "alone/instead",
        "handed out/async, used before wait",
        "handed out/one rank skips",
        "exchanged/one rank skips",
    ];
    assert_eq!(said, known);
}
