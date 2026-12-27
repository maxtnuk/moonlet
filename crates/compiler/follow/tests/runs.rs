//! Runs of small programs in PyTorch, whose logs are in `runs.txt`. `crates/frontend/python/tests/torch_runs.py` has the programs and writes
//! that file, and says there whether the values of each run were right. That is not given to `follow`, so it shows whether an answer is wrong.
//!
//! So these tests need no PyTorch. After a change of that file, or of what is logged:
//!
//! ```bash
//! python crates/frontend/python/tests/torch_runs.py crates/compiler/follow/tests/runs.txt
//! ```

use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_follow::{follow, Answer, Finding};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use test_case::test_case;

struct Run {
    system: String,
    right: bool,
    /// One for each rank.
    logs: Vec<String>,
}

const LOG: &str = "moonlet recording 1\n";

static RUNS: LazyLock<BTreeMap<String, Run>> = LazyLock::new(|| {
    let each = parts(include_str!("runs.txt")).map(|(head, text)| {
        let [name, system, values] = head.split(" | ").collect::<Vec<_>>()[..] else { panic!("{head}") };
        let logs = text.split(LOG).skip(1).map(|l| format!("{LOG}{l}")).collect();
        (name.to_string(), Run { system: system.into(), right: values == "right", logs })
    });
    each.collect()
});

fn parts(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.split("=== ").skip(1).map(|p| p.split_once('\n').expect("a name, and more"))
}

/// The text of a system of `systems.txt`, or of an example.
fn text(name: &str) -> String {
    let own = parts(include_str!("systems.txt")).find(|(n, _)| *n == name).map(|(_, t)| t.to_string());
    let (folder, file) = name.split_once('/').unwrap_or((name, "right"));
    own.unwrap_or_else(|| std::fs::read_to_string(format!("{}/../../../examples/reported-bugs/{folder}/{file}.system.moonlet", env!("CARGO_MANIFEST_DIR"))).unwrap())
}

fn answer(system: &str, logs: &[String]) -> Result<Answer, String> {
    let system = System::parse("s", system).map_err(|e| e.to_string())?;
    let logs: Vec<(String, String)> = logs.iter().enumerate().map(|(k, l)| (format!("rank{k}.rec"), l.clone())).collect();
    follow(&system, &logs, &Instructions::standard()).map_err(|e| e.to_string())
}

/// `matches`, or the first thing that is said after the ranks.
fn said(run: &str, system: Option<&str>) -> String {
    let r = &RUNS[run];
    match answer(&text(system.unwrap_or(&r.system)), &r.logs).unwrap() {
        Answer::Matches(notes) | Answer::MatchesIf(_, notes) => [vec!["matches".into()], notes].concat().join("\n"),
        Answer::Different(f) => format!("different: {}", list(&f)),
        Answer::LooksEqual(f) => format!("looks equal: {}", list(&f)),
        Answer::Unclear(f) => format!("unclear: {}", list(&f)),
    }
}

/// The only one of these programs that PyTorch 2.14 logs in a way that needs a rule: `at[no] = 0` is `index_put_` there. `torch_runs.py` wrote it too.
#[test]
fn an_earlier_version_of_pytorch() {
    let (_, text) = parts(include_str!("torch-2.14.txt")).next().expect("a run");
    let logs: Vec<String> = text.split(LOG).skip(1).map(|l| format!("{LOG}{l}")).collect();
    assert!(logs.len() == 2 && logs.iter().all(|l| l.contains("aten::index_put_(")));
    assert!(matches!(answer(&self::text("rows"), &logs), Ok(Answer::Matches(_))));
}

/// `in` and `out` say which module computes something, and that changes no answer.
#[test]
fn modules_change_no_answer() {
    let with_modules = |log: &String| {
        let begins = |l: &str| l.starts_with("aten::") || l.starts_with("begin ");
        log.lines().map(|l| if begins(l) { format!("in layers.0\nin layers.0.a b\n{l}\nout layers.0.a b\nout layers.0\n") } else { format!("{l}\n") }).collect::<String>()
    };
    for (name, run) in RUNS.iter() {
        let logs: Vec<_> = run.logs.iter().map(with_modules).collect();
        assert_ne!(logs, run.logs, "{name}");
        let [with, without] = [&logs, &run.logs].map(|l| format!("{:?}", answer(&text(&run.system), l)));
        assert_eq!(with, without, "{name}");
    }
}

/// Each new tensor is added up in a group of one rank before anything reads it.
#[test]
fn groups_of_one_rank_change_no_answer() {
    let alone = |(rank, log): (usize, &String)| {
        let made = |line: &str| {
            let (id, rest) = line.strip_prefix("aten::")?.split_once(") -> %")?.1.split_once(":float")?;
            // a view, or a tensor that others are views of, has the cells of another one too
            rest.split_once('&')?.1.starts_with(&format!("{id} ")).then(|| id.to_string())
        };
        let one = |(n, line): (usize, &str)| match made(line) {
            Some(id) => format!("{line}\nbegin {0} c10d::allreduce_(tensors=[%{id}]) group own{rank} [{rank}] reduce sum @ own.py:1\nwaited {0}\n", 1000 + n),
            None => format!("{line}\n"),
        };
        log.lines().enumerate().map(one).collect::<String>()
    };
    let mut added = 0;
    for (name, run) in RUNS.iter() {
        let logs: Vec<_> = run.logs.iter().enumerate().map(alone).collect();
        added += usize::from(logs != run.logs);
        let [with, without] = [&logs, &run.logs].map(|l| format!("{:?}", answer(&text(&run.system), l)));
        // what is said of a run that does not match can name another call
        let [with, without] = [&with, &without].map(|a| if a.starts_with("Ok(Match") { a } else { a.split('[').next().unwrap() });
        assert_eq!(with, without, "{name}");
    }
    assert!(added > 300, "{added}");
}

fn list(found: &[Finding]) -> String {
    found.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("\n")
}

/// Only here is something wrong that a log cannot show: the cells of an input were wrong before the run began. In the first one, both ranks
/// have the first piece of the weights, and do not say which one they have.
const NOT_SEEN: [&str; 2] = ["module/same piece", "scales/wrong"];

#[test]
fn nothing_wrong_matches() {
    let matching = |right: bool| RUNS.iter().filter(move |(n, r)| r.right == right && said(n, None).starts_with("matches")).map(|(n, _)| n.as_str());
    assert_eq!(matching(false).collect::<Vec<_>>(), NOT_SEEN);
    assert_eq!((RUNS.len(), matching(true).count()), (503, 193));
}

/// The system is the one of the run, or the one given.
#[test_case("product/right", None => "matches"; "a product")]
#[test_case("product/async and wait", None => "matches"; "waited for")]
#[test_case("stages/right", None => "matches"; "two stages")]
#[test_case("stages/batch", None => "matches"; "two stages, messages in one batch")]
#[test_case("stages/x later", None => "matches"; "two stages, messages in another order on both sides")]
#[test_case("product/no start", None => "matches"; "the piece of the system")]
#[test_case("product/same piece", None => "different: rank 1: its piece of `w` begins at another cell than in the plan\n  run    [0, 0]\n          ^\n  plan   [2, 0]\n          ^"; "the wrong piece")]
#[test_case("softmax/right", None => "matches"; "softmax")]
#[test_case("gathers-without-order/b first, groups 1", None => "matches\nevery rank does `nvswitch:ag2` before `nvswitch:ag1`, and the plan has them in the other order; no value depends on it"; "another order")]
#[test_case("gathers-without-order/b first, groups 1", Some("gathers-without-order/wrong") => "matches"; "an order where the system has none")]
#[test_case("module/right", None => "matches"; "a module that says its inputs itself")]
#[test_case("kinds/sum, stack", None => "matches\n`all_gather` and a sum for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 192 bytes and gets 384, and in the plan it gives 192 and gets 192"; "parts that are gathered and added up")]
#[test_case("kinds/pieces, pad", None => "matches\n`all_reduce` of pieces among zeros for `nvswitch:ag1`, which is an `all_gather` in the plan. A rank gives 128 bytes and gets 128, and in the plan it gives 64 and gets 128"; "pieces that are added up")]
#[test_case("kinds/groups, neither", None => "matches"; "the kinds of the system")]
#[test_case("kinds/turned, stack", None => "matches\n`all_gather` and a sum for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 192 bytes and gets 384, and in the plan it gives 192 and gets 192"; "parts in another order")]
#[test_case("scattered/tensor", None => "matches\n`reduce_scatter` for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 192 bytes and gets 96, and in the plan it gives 192 and gets 192"; "a reduce_scatter")]
#[test_case("scattered/columns of a larger tensor", None => "matches\n`reduce_scatter` for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 192 bytes and gets 96, and in the plan it gives 192 and gets 192"; "a reduce_scatter that copies what has gaps")]
#[test_case("scattered and gathered/right", None => "matches\n`reduce_scatter` and an `all_gather` for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 288 bytes and gets 288, and in the plan it gives 192 and gets 192"; "a reduce_scatter and an all_gather")]
#[test_case("rows to columns/list", None => "matches\n`all_to_all` for `nvswitch:ag1`, which is an `all_gather` in the plan. A rank gives 48 bytes and gets 48, and in the plan it gives 48 and gets 96"; "an all_to_all of lists")]
#[test_case("rows to columns/tensor", None => "matches\n`all_to_all` for `nvswitch:ag1`, which is an `all_gather` in the plan. A rank gives 48 bytes and gets 48, and in the plan it gives 48 and gets 96"; "an all_to_all of one tensor")]
#[test_case("exchanged/list", None => "matches"; "an all_to_all of lists, as in the plan")]
#[test_case("exchanged/tensor", None => "matches"; "an all_to_all of one tensor, as in the plan")]
#[test_case("exchanged/functional", None => "matches"; "a functional all_to_all, as in the plan")]
#[test_case("exchanged/async", None => "matches"; "an all_to_all that is waited for, as in the plan")]
#[test_case("exchanged on two levels/right", None => "matches"; "an all_to_all there and one back")]
#[test_case("exchanged/gathered", None => "matches\n`all_gather` for `nvswitch:aa1`, which is an `all_to_all` in the plan. A rank gives 48 bytes and gets 96, and in the plan it gives 48 and gets 48"; "an all_gather for an all_to_all")]
#[test_case("exchanged on two levels/with a gather back", None => "matches\n`all_gather` for `nvswitch:aa2`, which is an `all_to_all` in the plan. A rank gives 96 bytes and gets 192, and in the plan it gives 96 and gets 96"; "an all_gather for one of two all_to_all")]
#[test_case("exchanged/gathered", Some("rows-to-columns") => "matches"; "an all_gather, as in the plan")]
#[test_case("exchanged/among zeros", None => "matches\n`all_reduce` of pieces among zeros for `nvswitch:aa1`, which is an `all_to_all` in the plan. A rank gives 96 bytes and gets 96, and in the plan it gives 48 and gets 48"; "an all_reduce for an all_to_all")]
#[test_case("alone/average", None => "matches"; "a mean in a group of one rank")]
#[test_case("alone/functional", None => "matches"; "functions in a group of one rank")]
#[test_case("alone/list", None => "matches"; "an all_gather in a group of one rank")]
#[test_case("alone/broadcast", None => "matches"; "a broadcast in a group of one rank")]
#[test_case("alone/all_to_all", None => "matches"; "an all_to_all in a group of one rank")]
#[test_case("alone/reduce_scatter", None => "matches"; "a reduce_scatter in a group of one rank")]
#[test_case("alone/columns", None => "matches"; "columns in a group of one rank, which gloo leaves as they are")]
#[test_case("alone/async", None => "matches"; "waited for in a group of one rank")]
#[test_case("alone/after", None => "matches"; "a sum once more in a group of one rank")]
#[test_case("handed out/from rank 0", None => "matches\n`broadcast` of `x`, which every device loads in the plan"; "one rank reads an input")]
#[test_case("handed out/another rank changes it before", None => "matches\n`broadcast` of `x`, which every device loads in the plan"; "what a rank had before a broadcast is gone")]
#[test_case("handed out/the result once more", None => "matches\n`broadcast` of `y`, which every device has in the plan"; "a broadcast of the result")]
#[test_case("handed out to three/to one pair, and then to the others", None => "matches\n`broadcast` of `x`, which every device that takes part loads in the plan"; "two steps of broadcasts")]
#[test_case("handed out to three/the result, of one part", None => "matches\n`broadcast` of `y`, which every device that takes part has in the plan"; "a broadcast among some ranks")]
#[test_case("mean of windows/pool", None => "matches"; "the mean of windows")]
#[test_case("not contiguous/turned", None => "matches"; "turned round in memory on every rank")]
#[test_case("not contiguous/columns", None => "unclear: rank 0 1, torch_runs.py:2091: `all_reduce` of a tensor that is not contiguous. Gloo gives wrong numbers for it, without an error. Call it on `y.contiguous()`"; "columns, which have gaps in memory")]
#[test_case("windows/pad", None => "matches"; "a convolution with zeros in front")]
#[test_case("windows/cut off", None => "matches"; "a convolution of which the last windows are cut off")]
#[test_case("two windows/padding", None => "matches"; "a convolution of images")]
#[test_case("two windows/pad at the end", None => "matches"; "more windows than the system has")]
#[test_case("largest of windows/pool", None => "matches"; "the largest cells of windows")]
#[test_case("largest of windows/pad", None => "matches"; "the same with cells of -inf around")]
#[test_case("module/by keyword", None => "matches"; "an argument with its name")]
#[test_case("module/function", None => "matches"; "a function that says its inputs itself")]
#[test_case("module/no names", None => "unclear: rank 0 1: the run reads `down_proj.weight`, `up_proj.weight`, which the plan does not load, and the plan loads `down`, `up`, which the run does not name"; "names that the system does not have")]
fn all_that_is_said(run: &str, system: Option<&str>) -> String {
    said(run, system)
}

#[test_case("product/f64", "different: rank 0 1: the input `x` is `f64`, and `f32` in the plan"; "element types")]
#[test_case("product/function", "unclear: rank 0 1, torch_runs.py:"; "exp and then log")]
#[test_case("product/alias", "memory that was written through another tensor"; "another tensor on the same memory")]
#[test_case("product/async no wait", ": the result is not `y`: the result of the `all_reduce` at "; "never waited")]
#[test_case("product/async, used before wait", "is used before it is waited for"; "waited too late")]
#[test_case("product/async, asked in a loop", ": the result is not `y`"; "waited in another way")]
#[test_case("product/written by NumPy", "unclear: rank 0 1, torch_runs.py:"; "cells that others can change")]
#[test_case("product/other cells", "a tensor `f32[2, 8]` that the recording does not explain"; "a tensor with other cells")]
#[test_case("product/send and receive", "looks equal: rank 0, torch_runs.py:122: `send` of `y.p` to rank 1, which the plan does not do, or not so often"; "messages in the place of a reduction")]
#[test_case("stages/received in the other order", "rank 3, torch_runs.py:1500: cell [7, 4] of `y`"; "messages in another order")]
#[test_case("stages/received in the other order", "`matmul` of `x` and `down`, which the plan does not compute"; "which value came instead")]
#[test_case("stages/to the other one", "different: "; "messages to another rank")]
#[test_case("stages/sent too early", "`matmul` of `wide_dot` and `down`, which the plan does not compute"; "a value from before a step")]
#[test_case("stages/nothing sent", "different: rank 0 1: never does `cable:sd1`: `send` of `wide`"; "no messages")]
#[test_case("stages/only one received", ", which does not receive it"; "a message that nobody receives")]
#[test_case("padded/right", "matches"; "an axis that is padded")]
#[test_case("padded/padded first", "matches"; "an axis that is padded before the softmax")]
#[test_case("padded/not trimmed", "the result has 24 cells, and `y` has 20 in the plan"; "padding in the result")]
#[test_case("padded/backwards", "different: rank 0 1, torch_runs.py:"; "padded pieces in another order")]
#[test_case("padded piece/right", "matches"; "a piece without its padding")]
#[test_case("padded piece/with zeros", "matches"; "a piece with its padding")]
#[test_case("padded piece/with other cells", "of `y` is 0.25, and 0 in the plan"; "padding that is not 0")]
#[test_case("layer/right", "matches"; "a layer whose tokens are divided unevenly")]
#[test_case("layer/padded, sdpa", "matches"; "a layer whose tokens are padded, with attention in one operation")]
#[test_case("layer/positions from 0", "different: rank 0, torch_runs.py:"; "a layer in which each rank counts from 0")]
#[test_case("layer/mask one further", "different: rank 0, torch_runs.py:"; "a layer in which a token sees the next one")]
#[test_case("layer/padding is seen", "different: rank 0, torch_runs.py:"; "a layer in which padding is seen")]
#[test_case("stages/one more", "unclear: rank 0, torch_runs.py:"; "a message too many")]
#[test_case("stages/in two parts", "unclear: rank 0, torch_runs.py:"; "a value in two messages")]
#[test_case("stages/in one message", "looks equal: "; "two values in one message")]
#[test_case("stages/by a factor", "looks equal: "; "a factor that is taken off by the receiver")]
#[test_case("product/one rank skips", "waits in `all_reduce` of `y.p` `f32[6, 8]`, and rank 1 finished without it"; "a rank that does not come")]
#[test_case("product/no reduce", "`y.p` is only this rank's part of a sum, and torch_runs.py:"; "no sum")]
#[test_case("product/max", ": `all_reduce` computes `max`, and `y` is a sum"; "another reduction")]
#[test_case("product/twice", ": `all_reduce` of `y`, which every rank has whole, so it is counted 2 times"; "added twice")]
#[test_case("divided/table", "matches"; "a table that PyTorch divided")]
#[test_case("divided/table, not reduced", "never does `nvswitch:ar1`: `all_reduce` of `y.p`"; "a table that PyTorch divided, without the sum")]
#[test_case("divided/mlp", "matches"; "weights that PyTorch divided, with their axes the other way round")]
#[test_case("divided/mlp on four", "matches"; "weights that PyTorch divided over two axes of a mesh")]
#[test_case("divided/padded", "matches"; "a tensor that PyTorch divided unevenly")]
#[test_case("divided/mlp, not reduced", "`mlp.p` is only this rank's part of a sum, and torch_runs.py:"; "a sum that PyTorch did not do")]
#[test_case("divided/mlp, no silu", "`matmul` of `wide_dot` and `down`, which the plan does not compute"; "a step left out between divided weights")]
#[test_case("divided/mlp, ranks in another order", "rank 0: its piece of `up` begins at another cell than in the plan\n  run    [8, 0]\n          ^\n  plan   [0, 0]\n          ^"; "divided over the ranks in another order")]
#[test_case("divided/mlp on four, the other way round", "rank 1: its piece of `up` begins at another cell than in the plan\n  run    [0, 0]\n          ^\n  plan   [8, 0]\n          ^"; "divided along the other axis of the mesh")]
#[test_case("divided/mlp, a weight in parts", "unclear: "; "a weight in parts")]
#[test_case("module/names exchanged", "different: rank 0 1, torch_runs.py:"; "a table with the wrong weights")]
#[test_case("module/no reduce", "`mlp.p` is only this rank's part of a sum, and torch_runs.py:"; "a module without the sum")]
#[test_case("module/once more", "did not finish: RuntimeError: a log is about one call"; "a second call")]
#[test_case("ffn cut along ffn/no silu", "`matmul` of `wide_dot` and `down`, which the plan does not compute. The "; "a step left out")]
#[test_case("ffn cut along ffn/up for down", "`matmul` of `wide` and `up`, which the plan does not compute"; "a weight with the same shape")]
#[test_case("ffn cut along hidden/joined backwards", "the pieces of `mlp.s` are joined in the order [1, 0]"; "backwards")]
#[test_case("ffn on four/other group", "`all_reduce` of `mlp.p` over the ranks [0, 2], which have different pieces of it; `bus:ar1` of the plan is over the ranks [0, 1]"; "another group")]
#[test_case("norm/another eps", "different: rank 0 1, torch_runs.py:"; "another eps, and it is known where")]
#[test_case("norm/another eps", "`rmsnorm` of `x` `over=hidden eps=0.01`, and the plan has `eps=0.1`. The "; "another eps")]
#[test_case("norm/eps outside the root", "different: rank 0 1, torch_runs.py:"; "the eps in another place")]
#[test_case("norm/mean over tok", "a part of an `rmsnorm` that is used for something else"; "a mean over another axis")]
#[test_case("norm in bf16/all in bf16", "unclear: rank 0 1, torch_runs.py:"; "rounded at every step")]
#[test_case("embedding/one table twice", " and `y_lookup`, which the plan does not compute"; "the wrong table")]
#[test_case("numbers/the other way round", "different: rank 0 1, torch_runs.py:"; "a difference the other way round is one for sure")]
#[test_case("attention/repeat", "`matmul` of `q` and `k`, but the plan does this along other axes"; "repeated in another order")]
#[test_case("attention/sdpa with its own scale", "`scale by=0.5773502691896258` of `p_dot`, which the plan does not compute"; "a scale that the system does not have")]
#[test_case("chains/twice as much", "`softmax` of `c_mul_2`, which the plan does not compute"; "a wrong factor before a softmax")]
#[test_case("chains/no factor", "`softmax` of `b_mul`, which the plan does not compute"; "no factor before a softmax")]
#[test_case("chains/the factor over all", "`sub · 0.7 - 1.4`, and `sub · 0.7 - 2.0` in the plan"; "a wrong number before an exchange")]
#[test_case("chains/a number less after", " is `mul`, and `f` in the plan"; "a number that does not come after the exchange")]
#[test_case("chains/large numbers in between", "as in the plan, but computed in steps that can lose digits"; "digits that are lost")]
#[test_case("angles/no mask", "`softmax` of `probs_mul`, which the plan does not compute"; "no mask")]
#[test_case("angles/no minus", "different: rank 0 1, torch_runs.py:"; "a rotation without a minus")]
#[test_case("angles/another scale", "different: rank 0 1, torch_runs.py:"; "another scale before a mask")]
#[test_case("angles/keys from 1", "different: rank 0 1, torch_runs.py:"; "keys that are one token off")]
#[test_case("products/a number too early", "`scale by=0.3` of `s_mul`, which the plan does not compute"; "a number of only one term")]
#[test_case("products/another sign", "`sub` of `s_mul` and `u`, which the plan does not compute"; "another sign in a product")]
#[test_case("angles/another theta", "different: rank 0 1, torch_runs.py:"; "other angles")]
#[test_case("angles/no minus", "halves of `q`, joined in another way than `rotate_half` does"; "a rotation without a minus")]
#[test_case("scaled-rows/no zeros", "with some row for each token whose row is on another rank"; "a product of rows without zeros")]
#[test_case("rows/no zeros", "rows of a table, with some row for each token whose row is on another rank"; "rows that are not 0")]
#[test_case("rows/no sum", "`y.p` is only this rank's part of a sum, and torch_runs.py:"; "rows that are not added up")]
#[test_case("rows/a row less", "different: rank 0 1, torch_runs.py:"; "a row less than the table has")]
#[test_case("last/the one before", "`matmul` of `x` and `w`, which the plan does not compute"; "another entry")]
#[test_case("last/after the product", "looks equal: rank 0 1, torch_runs.py:"; "an entry that is taken later")]
#[test_case("scaled/by the square root of t", "`scale` of `p_dot` `by=0.5`, and `by=0.5773502691896258` in the plan"; "another number")]
#[test_case("numbers/the other way round", " is `add`, and `f` in the plan"; "a difference the other way round")]
#[test_case("extremes/the smaller one", "`clamp_min` of `e` `by=0`, which the plan does not compute. The "; "the smaller one for the larger one")]
#[test_case("extremes/another bound", "`clamp_max` of `b` `by=0.5`, and the plan has `by=1`. The "; "another bound")]
#[test_case("extremes/upper bound first", "`clamp_max` of `a` `by=1`, which the plan does not compute. The "; "bounds in another order")]
#[test_case("extremes/only one bound", "`sqrt` of `b`, which the plan does not compute. The "; "a bound left out")]
#[test_case("entropy/a factor taken off later", "unclear: rank 0 1, torch_runs.py:"; "a factor in a logarithm that is taken off later")]
#[test_case("entropy/exp for log", "`exp` of `p`, which the plan does not compute. The "; "exp for log")]
#[test_case("exact gelu/right", "matches"; "the exact gelu")]
#[test_case("exact gelu/x.erf", "matches"; "the exact gelu by hand")]
#[test_case("exact gelu/torch.erf", "unclear: rank 0 1, torch_runs.py:"; "the exact gelu with a half that comes first")]
#[test_case("exact gelu/with tanh", "different: rank 0 1, torch_runs.py:"; "gelu with tanh for the exact one")]
#[test_case("exact gelu/before the reduce", "different: rank 0 1, torch_runs.py:"; "a gelu of a part of the sum")]
#[test_case("entropy/log_softmax", "matches\n`log_softmax` is the logarithm of a `softmax` in the plan."; "a formula that is less exact in the system")]
#[test_case("extremes/no root", "`add` of `c` and `e`, which the plan does not compute. The "; "a root left out")]
#[test_case("extremes/bounds that are tensors", "looks equal: rank 0 1, torch_runs.py:"; "bounds that are not in the text")]
#[test_case("extremes/relu with wrong numbers", "`b · -1.0 + 0.5`, which the plan does not compute. The "; "a wrong number before a relu")]
#[test_case("largest/a piece each", "`amax` of `x`, over cells that are not all of an axis"; "the largest of each piece")]
#[test_case("largest/the smallest", "`amin` reads `s_causal` of the plan, and nothing that it makes is known as a value of the plan"; "the smallest")]
#[test_case("largest/over tok", "`amax` of `s_causal`, but the plan does this along other axes"; "the largest along another axis")]
#[test_case("largest/no mask", "`amax` of `s`, which the plan does not compute"; "no mask")]
#[test_case("chosen/sorted", "`sort`, which is not understood here"; "the first ones of a sort")]
#[test_case("chosen/one by one", "`amax` of `s`, which the plan does not compute"; "the largest one, and then the largest of the others")]
#[test_case("chosen/the smallest", "`topk`, which is not understood here"; "the smallest ones")]
#[test_case("chosen/swapped", " is `i.s`, and `v` in the plan"; "the numbers in the place of the cells")]
#[test_case("sums/mean of each piece", "`scale by=0.3333333333333333` of `d.p`, which the plan does not compute. The "; "a mean of a piece of the cells")]
#[test_case("sums/each alone", "`all_reduce` of `c.p`, which the plan does not do"; "each sum reduced by itself")]
#[test_case("sums/no reduce", "`f.p` is only this rank's part of a sum, and torch_runs.py:"; "sums that nobody added up")]
#[test_case("sums/reduced twice", "`all_reduce` of `d.p`, which the plan does not do"; "one of two sums reduced twice")]
#[test_case("sums/other axis", "`sum` of `a`, but the plan does this along other axes. The "; "a sum over another axis")]
#[test_case("sums/all dimensions", "`sum` along several dimensions reads `x` of the plan, and nothing that it makes is known as a value of the plan. The "; "a sum over all cells")]
#[test_case("softmax/by hand", "unclear: rank 0 1, torch_runs.py:"; "written out by hand")]
#[test_case("softmax/over the other axis", "`softmax` of `x`, but the plan does this along other axes"; "along another axis")]
#[test_case("scalar-added-too-often/wrong", "`add` of `s.p` and `b`, before the ranks added up their parts, so the `all_reduce` in torch_runs.py:"; "a number added on every rank")]
#[test_case("token-from-a-piece/wrong", "`topk` of `logits.s`, over cells that are not all of an axis"; "the largest of a piece")]
#[test_case("mean-of-means/wrong", "`div` of `sum.p` and `n.p`, before the ranks added up their parts"; "a mean of means")]
#[test_case("pieces-in-another-layout/wrong", " is `y` with its cells in another order"; "axes in another order")]
#[test_case("gathers-without-order/two orders, groups 1", "puts different values together: rank 0 gives `a` at "; "two values in one gather")]
#[test_case("kinds/groups, both", "matches\n`all_gather` and a sum for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 32 bytes and gets 64, and in the plan it gives 32 and gets 32\n`all_reduce` of pieces among zeros for `ib:ag1`, "; "two kinds")]
#[test_case("kinds/four parts, in pairs", "`all_gather` and a sum for `nvswitch:ar1`, `nvswitch:ar2`, which are each an `all_reduce` in the plan. A rank gives 120 bytes and gets 480, and"; "the same twice")]
#[test_case("kinds/turned, the first", "different: rank 0 1"; "one of the parts in another order")]
#[test_case("mean of windows/only what is there", "`avg_pool2d`, which is not understood here"; "a mean of fewer cells at the ends")]
#[test_case("kinds/turned, one by one", "looks equal: rank 0 1, torch_runs.py:"; "parts that were turned round and are taken one by one")]
#[test_case("kinds/turned, one by one", "`all_gather` of `y.p`, whose parts go into `aten::select` at torch_runs.py:"; "where they were lost")]
#[test_case("kinds/turned, the same one twice", "different: rank 0 1, torch_runs.py:"; "one of the turned parts twice")]
#[test_case("kinds/turned, chunks", "looks equal: "; "parts that were turned round and cut")]
#[test_case("kinds/turned, rolled", "looks equal: "; "parts in the order of a roll")]
#[test_case("kinds/turned, rolled, one twice", "different: "; "one part twice after a roll")]
#[test_case("kinds/turned, multiplied", "different: "; "the product of the parts")]
#[test_case("kinds/turned, numbers", "unclear: "; "parts by numbers that the recording does not have")]
#[test_case("kinds/turned, halves", "looks equal: "; "parts that are exchanged once more")]
#[test_case("scattered/in another order", "different: rank 0 1, torch_runs.py:"; "pieces of a reduce_scatter in another order")]
#[test_case("scattered/one rank gives them in another order", "different: rank 0 1, torch_runs.py:"; "one rank gives its pieces in another order")]
#[test_case("scattered/max", "different: "; "a reduce_scatter with another reduction")]
#[test_case("scattered/after the sum", "different: "; "a reduce_scatter of what is a sum already")]
#[test_case("scattered/async, used before wait", "is used before it is waited for"; "a reduce_scatter that is used too early")]
#[test_case("scattered/async, written before wait", "for which it has not waited"; "a write to what a reduce_scatter reads")]
#[test_case("alone/instead", ": `all_reduce` of `y.p` in a group of one rank, and `nvswitch:ar1` is over the ranks [0, 1] in the plan"; "a sum in groups of one rank")]
#[test_case("alone/into columns", "`all_to_all` of a tensor that is not contiguous"; "an all_to_all into columns in a group of one rank")]
#[test_case("scattered/each alone", "`reduce_scatter` of `s.p` in a group of one rank, and `nvswitch:ar1` is over the ranks [0, 1] in the plan"; "a reduce_scatter in groups of one rank")]
#[test_case("scattered/one rank skips", "different: rank 0 1: calls that do not fit met"; "a rank without the reduce_scatter")]
#[test_case("scattered/into columns of a larger tensor", "unclear: rank 0 1, torch_runs.py:"; "a reduce_scatter into a tensor with gaps")]
#[test_case("scattered/turned on one rank", "Call it on `y.contiguous()`"; "a reduce_scatter of a tensor that one rank has turned")]
#[test_case("scattered and gathered/in another order", "the pieces of `y` are joined in the order [1, 0]"; "gathered in another order")]
#[test_case("rows to columns/in another order", "`nvswitch:ag2` gets another piece of `b.s` than in the plan"; "an all_to_all of parts in another order")]
#[test_case("rows to columns/one rank gives them in another order", "different: "; "one rank gives its parts in another order")]
#[test_case("rows to columns/joined in another order", "the pieces of `a` are joined in the order [1, 0]"; "what comes from an all_to_all in another order")]
#[test_case("rows to columns/each alone", "different: "; "an all_to_all in groups of one rank")]
#[test_case("rows to columns/one rank skips", "different: rank 0 1: calls that do not fit met"; "a rank without the all_to_all")]
#[test_case("rows to columns/async, used before wait", "is used before it is waited for"; "an all_to_all that is used too early")]
#[test_case("rows to columns/into columns of a larger tensor", "unclear: rank 0 1, torch_runs.py:"; "an all_to_all into a tensor with gaps")]
#[test_case("rows to columns/back and once more", "unclear: rank 0 1, torch_runs.py:"; "more all_to_all than the system has all_gather")]
#[test_case("exchanged/in another order", "`nvswitch:aa1` gives other pieces of `a` than in the plan"; "an all_to_all in the plan, and parts in another order")]
#[test_case("exchanged/one rank gives them in another order", "`nvswitch:aa1` gives other pieces of `a` than in the plan"; "an all_to_all in the plan, and one rank gives its parts in another order")]
#[test_case("exchanged/joined in another order", "the pieces of `a` are joined in the order [1, 0]"; "an all_to_all in the plan, and what comes from it in another order")]
#[test_case("exchanged/each alone", "different: "; "an all_to_all in the plan, and groups of one rank")]
#[test_case("exchanged/one rank skips", "different: rank 0 1: calls that do not fit met"; "an all_to_all in the plan, and a rank without it")]
#[test_case("exchanged/async, used before wait", "is used before it is waited for"; "an all_to_all in the plan that is used too early")]
#[test_case("exchanged/back and once more", "unclear: rank 0 1, torch_runs.py:"; "more all_to_all than the plan has")]
#[test_case("exchanged/gathered, and the columns of the other rank", "`nvswitch:ag1` gets another piece of `b.s` than in the plan"; "an all_gather for an all_to_all, and then the wrong columns")]
#[test_case("exchanged on two levels/over the nodes", "`all_to_all` of `a`, for which the plan has no `all_to_all` or `all_gather` over these ranks"; "an all_to_all between the wrong ranks")]
#[test_case("exchanged on two levels/back in another order", "different: "; "an all_to_all back, and the rows in another order")]
#[test_case("exchanged with padding/right", "looks equal: "; "an all_to_all of padded pieces")]
#[test_case("exchanged with padding/zeros in front", "different: "; "an all_to_all of pieces with the padding on the other side")]
#[test_case("handed out/async, used before wait", "the result of the `broadcast` at torch_runs.py:"; "a broadcast that is used too early")]
#[test_case("handed out/from another rank", "different: rank 1, torch_runs.py:"; "a broadcast from a rank that does not have it")]
#[test_case("handed out/rank 0 changes it before", "different: "; "the root changes what it hands out")]
#[test_case("handed out/another rank changes it after", "different: "; "one rank changes what it got")]
#[test_case("handed out/another rank goes on with what it had", "different: "; "one rank goes on with what it had before the broadcast")]
#[test_case("handed out/one rank skips", "different: rank 0 1: calls that do not fit met"; "a rank without the broadcast")]
#[test_case("handed out/turned on one rank", "`broadcast` of a tensor that is not contiguous"; "a broadcast into a tensor that one rank has turned")]
#[test_case("handed out/each piece of the result", "unclear: rank 0: never does `nvswitch:ag1`"; "a broadcast from each rank for an all_gather")]
#[test_case("handed out to three/in pairs", "different: rank 2, torch_runs.py:"; "a broadcast in groups that do not have it")]
#[test_case("windows/cut off at the other end", "rank 0 1, torch_runs.py:1977: cell"; "a convolution that sees later tokens")]
#[test_case("windows/turned round", "rank 0 1, torch_runs.py:1977: cell"; "a weight that is turned round")]
#[test_case("two windows/rows for columns", "over windows of `x` that were not found in the plan"; "a weight with rows for columns")]
#[test_case("largest of windows/zeros around", "different: "; "the largest cells with zeros around")]
#[test_case("largest of windows/rows, then columns", "looks equal"; "the largest of the largest")]
#[test_case("kinds/sum, one twice", "rank 0 1, torch_runs.py:1738: cell [3, 0] of `y` is 36.1797, and 2.6553 in the plan"; "a part that is added twice")]
#[test_case("kinds/sum, one rank forgets", "different: rank 0 1, torch_runs.py:1701: `all_gather` of `y.p`, which the plan does not do"; "parts that one rank does not add up")]
#[test_case("kinds/sum, one rank gathers", "calls that do not fit met, number 0 of group 0"; "one rank with another kind")]
#[test_case("kinds/sum, and reduced", "`all_reduce` of `y`, which every rank has whole, so it is counted 2 times"; "added up in both ways")]
#[test_case("kinds/sum, not used, and reduced", "different: rank 0 1, torch_runs.py:1701: `all_gather` of `y.p`, which the plan does not do"; "a gather that nobody needs")]
#[test_case("kinds/pieces, other order", "rank 0 1, torch_runs.py:1820: cell"; "pieces in the places of others")]
#[test_case("kinds/pieces, reduced twice", "`all_reduce` of `y.s`, which every rank has whole"; "pieces that are added up twice")]
#[test_case("kinds/groups, sum over the other ranks", "different: "; "parts of other ranks")]
#[test_case("kinds/four parts, of both sums", "different: "; "parts of two sums")]
#[test_case("gathers-without-order/two orders, groups 2", "and rank 1 waits in `all_gather` of `b`"; "ranks that wait for each other")]
#[test_case("gathers-without-order/two orders, groups 2, overlap", "different: rank 1: begins `nvswitch:ag2` before `nvswitch:ag1`, and rank 0 begins them in the other order"; "ranks that could have waited for each other")]
fn what_is_said(run: &str, want: &str) {
    let said = said(run, None);
    assert!(said.contains(want), "{said}");
}

/// The answer names the operation that made the part, not the line that says what the result is.
#[test]
fn a_sum_that_is_missing() {
    let log = &RUNS["product/no reduce"].logs[0];
    let line = |start: &str, has: &str| log.lines().find(|l| l.starts_with(start) && l.contains(has)).unwrap().split_once(" @ ").unwrap().1;
    let (made, read) = (line("aten::", " -> %5:"), line("result ", ""));
    let Answer::Different(found) = answer(&text(&RUNS["product/no reduce"].system), &RUNS["product/no reduce"].logs).unwrap() else { panic!() };
    assert_eq!(found[0].to_string(), format!("rank 0 1, {made}: `y.p` is only this rank's part of a sum, and {read} uses it before an `all_reduce` adds up the parts. The run never does that one, `nvswitch:ar1` in the plan"));
    assert_eq!(found[0].help, Some(format!("add up what {made} makes with an `all_reduce` over the ranks [0, 1], before {read} uses it")));
    assert_eq!(found.len(), 1, "{found:?}");
}

/// The system says no order for the two gathers, so none is worth a note. Ranks with different orders are still wrong.
#[test_case("one order, groups 1", "matches"; "one order, one group")]
#[test_case("one order, groups 2", "matches"; "one order, two groups")]
#[test_case("b first, groups 2", "matches"; "the other order, two groups")]
#[test_case("two orders, groups 1", "puts different values together: rank 0 gives `a` at "; "two orders, one group")]
#[test_case("two orders, groups 2", "and rank 1 waits in `all_gather` of `b`"; "two orders, two groups")]
fn a_system_without_an_order(run: &str, want: &str) {
    let said = said(&format!("gathers-without-order/{run}"), Some("gathers-without-order/wrong"));
    assert!(if want == "matches" { said == want } else { said.starts_with("different: ") && said.contains(want) }, "{said}");
}

/// Angles, masks and rotations are made in many ways, and all of them are known.
#[test]
fn numbers_without_an_input() {
    let ours = |n: &str| ["angles/", "turns/", "scaled-rows/"].iter().any(|p| n.starts_with(p));
    // that only the distance between two tokens counts is not known
    for (name, run) in RUNS.iter().filter(|(n, _)| ours(n) && *n != "angles/all from 1") {
        assert_eq!(said(name, None).starts_with("matches"), run.right, "{name}: {}", said(name, None));
    }
}

/// A run that has the right numbers in another way is never called wrong.
#[test]
fn numbers_in_another_way() {
    let ours = |n: &str| ["chains/", "products/", "angles/", "stages/", "padded"].iter().any(|p| n.starts_with(p));
    for (name, _) in RUNS.iter().filter(|(n, r)| ours(n) && r.right) {
        assert!(!said(name, None).starts_with("different"), "{name}");
    }
}

/// The runs that match, once more with one mistake in the system: in one line, whatever `moonlet check` lets through.
#[test_case(0; "part 1")]
#[test_case(1; "part 2")]
#[test_case(2; "part 3")]
#[test_case(3; "part 4")]
#[test_case(4; "part 5")]
#[test_case(5; "part 6")]
#[test_case(6; "part 7")]
#[test_case(7; "part 8")]
fn a_mistake_in_the_system(part: usize) {
    let (mut tried, mut slipped) = (0, vec![]);
    // all of these runs are the same but for the angles and the masks, which are none of the mistakes here
    let one = |n: &str| !n.starts_with("angles/") || matches!(n, "angles/with exp" | "angles/is_causal");
    for (name, run) in right(part, |n, r| if one(n) { text(&r.system).lines().count() } else { 0 }) {
        let system = text(&run.system);
        let (head, body) = system.split_once("\nprogram\n").unwrap();
        let lines: Vec<&str> = body.lines().collect();
        let mut seen = BTreeSet::from([body.trim_end().to_string()]);
        for (k, line) in lines.iter().enumerate() {
            for new in broken(line, &lines) {
                let changed = [&lines[..k], &[new.as_str()], &lines[k + 1..]].concat().join("\n");
                let text = format!("{head}\nprogram\n{changed}\n");
                if !seen.insert(changed) || !System::parse("s", &text).is_ok_and(|s| s.verify().is_ok_and(|v| v.violations.is_empty())) {
                    continue;
                }
                tried += 1;
                if matches!(answer(&text, &run.logs), Ok(Answer::Matches(_))) {
                    slipped.push(format!("{name}: {}", new.trim()));
                }
            }
        }
    }
    assert_eq!(slipped.join("\n"), "");
    assert!(tried > 150, "{tried}");
}

/// Each `part` below has a case, so that the parts run at the same time, and each has the time that CI allows for one test.
const PARTS: usize = 8;

/// The runs of one part that match, but for those with a `size` of 0. Runs of the same size go to different parts, so that all parts have about as
/// much to do, also with more runs than today.
fn right(part: usize, size: impl Fn(&str, &Run) -> usize) -> impl Iterator<Item = (&'static String, &'static Run)> {
    let sized = RUNS.iter().filter(|(_, r)| r.right).map(|(n, r)| (size(n, r), n, r));
    let mut all: Vec<_> = sized.filter(|(size, ..)| *size > 0).collect();
    all.sort_by_key(|(size, name, _)| (*size, *name));
    all.into_iter().skip(part).step_by(PARTS).map(|(_, n, r)| (n, r)).filter(|(n, _)| said(n, None).starts_with("matches"))
}

/// One line of a system with other names, axes, operations and so on.
fn broken(line: &str, all: &[&str]) -> Vec<String> {
    let mut new: Vec<String> = [
        ("order=[0 1]", "order=[1 0]"), (" silu ", " softmax "), (" add ", " mul "), (" mul ", " add "), (" div ", " add "), ("over=k ", "over=tok "), ("k=best:1", "k=best:2"), ("best:1", "best:2"),
        ("f,two→g", "two,f→g"), ("g→f:4,two:2", "g→two:2,f:4"), ("f32", "f64"), ("f64", "f32"), ("group=core", "group=board"), ("group=board", "group=core"),
        (" maximum ", " minimum "), (" minimum ", " maximum "), (" clamp_min ", " clamp_max "), (" clamp_max ", " clamp_min "), ("by=1", "by=0.5"), (" sqrt ", " silu "), (" log ", " exp "), (" erf ", " silu "), (" sum ", " sumsq "), (" amax ", " sum "), ("eps=0.1", "eps=0.01"), ("over=hidden", "over=tok"), ("over=t ", "over=g "), (" rmsnorm ", " softmax "), ("contract=hd", "contract=kv"), ("lookup a[", "lookup b["),
    ].iter().filter(|(a, _)| !(a.starts_with("order=") && line.contains("op=sum"))).map(|(a, b)| line.replace(a, b)).collect(); // a + b is b + a
    let made: Vec<&str> = all.iter().filter_map(|l| l.rsplit_once(" → ")?.1.split_once(" : ")).map(|x| x.0).collect();
    let Some((left, rest)) = line.split_once(" → ") else {
        // a result can have its padding or not, so a value is the same result before `trim`
        let same = |m: &&&str| all.iter().any(|l| l.contains(&format!(": trim {m} ")) && l.contains(&format!(" → {} : ", line.trim_start().trim_start_matches("return "))));
        return made.iter().filter(|m| !same(m)).map(|m| format!("  return {m}")).collect();
    };
    // every value that is read, as every other one
    for (at, _) in left.match_indices(' ').filter(|(k, _)| *k > 2) {
        let name = &left[at + 1..];
        let name = &name[..name.find(['[', ' ', ',']).unwrap_or(name.len())];
        if made.contains(&name) {
            // two lines can make the same numbers: `position axis=tok`
            let makes = |m: &str| all.iter().find_map(|l| l.split_once(&format!(" → {m} : "))?.0.split_once(": ")).map(|x| x.1).filter(|x| x.starts_with("position "));
            // the windows before the first row: 1 − a is larger than r just where it is larger than 2 · r
            let twice = |m: &str| left.contains(" causal_") && name.strip_suffix("_scale").is_some_and(|r| m == format!("{r}_position"));
            let others = made.iter().filter(|m| (makes(m).is_none() || makes(m) != makes(name)) && !twice(m));
            new.extend(others.map(|m| format!("{} {m}{} → {rest}", &left[..at], &left[at + 1 + name.len()..])));
        }
    }
    // two operands exchanged. With their own axes that is a mistake only for div, and otherwise the values are, with the axes of the other
    if let Some((op, reads)) = left.split_once("[").and_then(|(a, _)| a.rsplit_once(' ')).map(|(op, _)| (op, &left[op.len() + 1..]))
        && let Some((a, b)) = reads.split_once("], ")
        && let Some((b, attrs)) = b.split_once(']')
    {
        let ((x, ax), (y, ay)) = (a.split_once('[').unwrap(), b.split_once('[').unwrap());
        if op.ends_with(" div") || ax != ay {
            new.push(format!("{op} {y}[{ax}], {x}[{ay}]{attrs} → {rest}"));
        }
    }
    new
}

/// The runs that match, once more with one mistake in the log of the last rank.
#[test_case(0; "part 1")]
#[test_case(1; "part 2")]
#[test_case(2; "part 3")]
#[test_case(3; "part 4")]
#[test_case(4; "part 5")]
#[test_case(5; "part 6")]
#[test_case(6; "part 7")]
#[test_case(7; "part 8")]
fn a_mistake_in_a_log(part: usize) {
    let (mut tried, mut slipped) = (0, vec![]);
    for (name, run) in right(part, |_, r| r.logs.last().unwrap().lines().count()) {
        let system = text(&run.system);
        let log: Vec<&str> = run.logs.last().unwrap().lines().collect();
        let mut one = |what: String, lines: Vec<String>| {
            if lines == log {
                return;
            }
            tried += 1;
            let mut logs = run.logs.clone();
            *logs.last_mut().unwrap() = lines.join("\n") + "\n";
            if matches!(answer(&system, &logs), Ok(Answer::Matches(_))) {
                slipped.push(format!("{name}: {what}"));
            }
        };
        let after = log.iter().rposition(|l| l.starts_with("input ")).unwrap();
        for (k, line) in log.iter().enumerate().filter(|(k, l)| *k > after || l.starts_with("input ")) {
            // a rank need not name what another one hands to it, and what it had there before is gone
            let gone = log[k..].iter().filter_map(|l| l.split_once("broadcast_(tensors=[").or_else(|| l.split_once("::broadcast(input="))).any(|(_, l)| {
                let id = &l[..l.find([']', ',']).unwrap()];
                line.starts_with("input ") && line.split([' ', ':']).any(|w| w == id) || line.contains(&format!("_(self=!{id},"))
            });
            if gone && log.iter().all(|l| !l.contains("broadcast") || l.contains("root_rank=0") || l.contains("src=0")) {
                continue;
            }
            // a tensor that holds nothing yet is the same without the line that makes it. What c10d writes to is already in the line that begins
            let nothing = line.starts_with("aten::empty") || line.starts_with("began ") && log[k - 1].contains(" c10d::");
            let unused = line.split_once(") -> %").and_then(|(_, made)| made.split_once(':')).is_some_and(|(id, _)| {
                !line.contains(") -> [") && log.iter().enumerate().all(|(n, l)| n == k || !l.split(|c: char| c != '%' && !c.is_ascii_digit()).any(|w| w.strip_prefix('%') == Some(id)))
            });
            // the cells that are sent stay the same, and nothing else uses this tensor
            if !nothing && !unused && !(line.starts_with("aten::squeeze_(") && name.ends_with("while it is sent")) {
                one(format!("without {line}"), without(&log, k, 1));
            }
            if line.starts_with("begin ") {
                one(format!("killed at {line}"), log[..=k].iter().map(|l| l.to_string()).collect());
            }
            // in a group of one rank the cells stay the same without it, and with one more
            let alone = line.split_once(" group ").and_then(|(_, l)| l.split_once(" [")).is_some_and(|(_, l)| l[..l.find(']').unwrap()].parse::<usize>().is_ok());
            if line.starts_with("begin ") && !alone {
                one(format!("without {line} and what follows"), without(&log, k, 3));
                let again = log[k..k + 3].iter().map(|l| l.replacen(|c: char| c.is_ascii_digit(), "9", 1));
                one(format!("twice {line}"), log[..k + 3].iter().map(|l| l.to_string()).chain(again).chain(log[k + 3..].iter().map(|l| l.to_string())).collect());
                one(format!("max in {line}"), exchanged(&log, k, "reduce sum", "reduce max"));
            }
            // every number and every choice that says what an operation computes. Views and `scale` have theirs also in the shape
            for name in ["exponent", "other", "min", "max", "alpha", "beta", "scale", "dropout_p"] {
                let Some((before, rest)) = line.split_once(&format!(" {name}=")).filter(|(_, r)| r.starts_with(|c: char| c.is_ascii_digit() || c == '-')) else { continue };
                let after = &rest[rest.find([',', ')']).unwrap()..];
                one(format!("another {name} in {line}"), exchanged(&log, k, line, &format!("{before} {name}=0.75{after}")));
            }
            one(format!("causal in {line}"), exchanged(&log, k, "is_causal=false", "is_causal=true"));
            one(format!("a sum in {line}"), exchanged(&log, k, "aten::mean(", "aten::sum("));
            one(format!("a root in {line}"), exchanged(&log, k, "aten::rsqrt(", "aten::sqrt("));
            if let Some(rest) = line.strip_prefix("input ") {
                // without a start it is the piece of the system, and with that of another rank it is not
                if let Some((tensor, at)) = rest.split_once(" at ").filter(|(_, at)| at.contains(|c: char| c.is_ascii_digit() && c != '0')) {
                    let zero: String = at.chars().map(|c| if c.is_ascii_digit() { '0' } else { c }).collect::<String>().replace("00", "0");
                    one(format!("the first piece in {line}"), exchanged(&log, k, rest, &format!("{tensor} at {zero}")));
                }
                for other in log.iter().filter_map(|l| l.strip_prefix("input ")).filter(|o| *o != rest) {
                    let (a, b) = (rest.split_once(' ').unwrap(), other.split_once(' ').unwrap());
                    let swapped = |l: &&str| if *l == *line { format!("input {} {}", b.0, a.1) } else if l.strip_prefix("input ") == Some(other) { format!("input {} {}", a.0, b.1) } else { l.to_string() };
                    one(format!("{} for {}", b.0, a.0), log.iter().map(swapped).collect());
                }
            }
        }
    }
    assert_eq!(slipped.join("\n"), "");
    assert!(tried > 150, "{tried}");
}

fn exchanged(log: &[&str], k: usize, a: &str, b: &str) -> Vec<String> {
    log.iter().enumerate().map(|(j, l)| if j == k { l.replace(a, b) } else { l.to_string() }).collect()
}

/// The log without `n` lines. The tensors that these describe are described where they are next.
fn without(log: &[&str], k: usize, n: usize) -> Vec<String> {
    let mut rest: Vec<String> = log[..k].iter().chain(&log[k + n..]).map(|l| l.to_string()).collect();
    for part in log[k..k + n].iter().flat_map(|l| l.split('%').skip(1)) {
        let Some((id, _)) = part.split_once(':').filter(|(id, _)| id.chars().all(|c| c.is_ascii_digit())) else { continue };
        let end = part.find('&').map(|e| e + 1 + part[e + 1..].find(|c: char| !c.is_ascii_digit()).unwrap_or(part.len() - e - 1)).unwrap();
        let next = rest[k..].iter_mut().find_map(|l| {
            let at = l.match_indices(&format!("%{id}")).map(|x| x.0).find(|at| !l[at + 1 + id.len()..].starts_with(|c: char| c.is_ascii_digit()))?;
            Some((l, at))
        });
        if let Some((l, at)) = next.filter(|(l, at)| !l[at + 1 + id.len()..].starts_with(':')) {
            l.replace_range(at..at + 1 + id.len(), &format!("%{}", &part[..end]));
        }
    }
    rest
}

/// Rows of other ranks that are not 0. The help is only right if the plan adds up the parts of this very lookup.
#[test_case("rows/no zeros", ["", ""], ["", ""] => true; "a lookup")]
#[test_case("scaled-rows/no zeros", ["", ""], ["", ""] => true; "a lookup in what is computed from the table")]
#[test_case("rows/no zeros", ["", ""], ["reduce sum", "reduce max"] => false; "the largest")]
#[test_case("rows/no zeros", ["  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:6, hidden:4} f32 ^  after(chip:e1)", "  chip:e2: scale y.p[tok, hidden] by=2 → s : {tok:6, hidden:4} f32 +chip  after(chip:e1)\n  nvswitch:ar1: all_reduce s group=chip op=sum order=[0 1] → y : {tok:6, hidden:4} f32 ^  after(chip:e2)"], ["", ""] => false; "a plan that adds up something else")]
fn zeros_for_the_rows_of_others(run: &str, plan: [&str; 2], log: [&str; 2]) -> bool {
    let changed = |text: &str, [from, to]: [&str; 2]| {
        assert!(text.contains(from), "{from}");
        if from.is_empty() { text.to_string() } else { text.replace(from, to) }
    };
    let logs: Vec<String> = RUNS[run].logs.iter().map(|l| changed(l, log)).collect();
    let Ok(Answer::Different(found) | Answer::Unclear(found)) = answer(&changed(&text(&RUNS[run].system), plan), &logs) else { panic!("it is not right") };
    found.iter().any(|f| f.help.as_ref().is_some_and(|h| h.contains("make the rows of these tokens 0")))
}
