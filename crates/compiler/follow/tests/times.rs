//! When the operations of a log ran, from small traces. The names, arguments and nesting are those that PyTorch 2.16 writes.

use moonlet_follow::seen::seen;
use moonlet_follow::trace::{times, Apart, Times};
use serde_json::{json, Value};
use test_case::test_case;

/// `y = silu(x @ w)`, and then the sum of `y` over both ranks.
const LOG: [&str; 9] = [
    "input x %0:float32[6,2]&0 at [0,0]",
    "input w %1:float32[2,8]&1 at [0,0]",
    "aten::mm(self=%0, mat2=%1) -> %2:float32[6,8]&2 @ f.py:3",
    "aten::silu(self=%2) -> %3:float32[6,8]&3 @ f.py:3",
    "begin 0 c10d::allreduce_(tensors=[%3], process_group=?ProcessGroup, reduce_op=?ReduceOp, sparse_indices=none, async_op=false, timeout=-1, config=none) group 0 [0,1] reduce sum @ f.py:4",
    "began 0 -> [[%3], ?Work]",
    "waited 0",
    "result %3 @ f.py:5",
    "finished",
];

/// Each has when it begins, how long it takes, its name, and its arguments. `gloo:` and `~` are in another thread, and `@4` is
/// a kernel of the event number 4.
const TRACE: [&str; 5] = ["10 9 aten::matmul [6,2] [2,8]", "11 7 aten::mm [6,2] [2,8]", "20 4 aten::silu [6,8]", "30 2 c10d::allreduce_ [[6,8]]", "31 9 gloo:all_reduce [6,8]"];

fn log(lines: &[&str], rank: usize, ranks: usize) -> String {
    format!("moonlet recording 1\nrank {rank} of {ranks}\n{}\n", lines.join("\n"))
}

fn trace(events: &[&str], rank: usize, change: impl Fn(&mut Value)) -> String {
    let event = |(id, e): (usize, &&str)| {
        let mut words = e.split(' ');
        let mut number = || words.next().unwrap().parse::<f64>().unwrap();
        let (ts, dur, name) = (number(), number(), words.next().unwrap());
        let (cat, tid, id) = match name.strip_prefix('@') {
            Some(of) => ("kernel", json!(7), of.parse().unwrap()),
            None if name.starts_with("gloo:") || name.starts_with("nccl:") => ("user_annotation", json!(2), id),
            None => ("cpu_op", json!(if name.starts_with('~') { 2 } else { 1 }), id),
        };
        let name = name.trim_start_matches('~');
        let args: Vec<&str> = words.collect();
        // `size=[2,3]` is an argument that is no tensor
        let dims: Vec<Value> = args.iter().map(|a| if a.contains('=') { json!([]) } else { serde_json::from_str(a).unwrap() }).collect();
        let kinds: Vec<&str> = args.iter().map(|a| if a.contains('=') { "Scalar" } else if a.starts_with("[[") { "TensorList" } else { "float" }).collect();
        let texts: Vec<&str> = args.iter().map(|a| a.split_once('=').map_or("", |x| x.1)).collect();
        json!({"ph": "X", "cat": cat, "name": name, "tid": tid, "ts": ts, "dur": dur, "args": {"External id": id, "Input Dims": dims, "Input type": kinds, "Concrete Inputs": texts}})
    };
    let mut events: Vec<Value> = events.iter().enumerate().map(event).collect();
    events.push(json!({"ph": "X", "cat": "Trace", "name": "PyTorch Profiler (0)", "tid": "Traces", "ts": 0, "dur": 100}));
    events.push(json!({"ph": "M", "name": "process_name", "args": {"name": "python"}}));
    let mut all = json!({"record_shapes": 1, "baseTimeNanoseconds": 1_790_000_000_000_000_000_i64, "host_name": "a", "distributedInfo": {"backend": "gloo", "rank": rank, "world_size": 2}, "traceEvents": events});
    change(&mut all);
    all.to_string()
}

/// Both ranks have this log and this trace, which `change` can change for the second one.
fn both(lines: &[&str], events: &[&str], change: impl Fn(&mut Value)) -> Result<Times, String> {
    let logs: Vec<_> = (0..2).map(|r| (format!("rank{r}.rec"), log(lines, r, 2))).collect();
    let nothing: &dyn Fn(&mut Value) = &|_| {};
    let traces: Vec<_> = (0..2).map(|r| (format!("rank{r}.trace.json"), trace(events, r, if r == 1 { &change } else { nothing }))).collect();
    times(&logs, &seen(&logs, &|_, _, _| None).unwrap(), &traces).map_err(|e| e.to_string())
}

/// The steps of a rank in microseconds: when it was called, its kernels, and its work.
fn shown(t: &Times, rank: usize) -> Vec<String> {
    let span = |s: moonlet_follow::trace::Span| format!("{}-{}", s.begin / 1000, s.end / 1000);
    let of = |r: moonlet_follow::trace::Ran| span(r.called) + &r.kernels.map_or(String::new(), |k| format!(" gpu {}", span(k))) + &r.work.map_or(String::new(), |w| format!(" work {}", span(w)));
    t.steps[rank].iter().map(|r| r.map_or("-".into(), of)).collect()
}

/// The times count from the first operation.
#[test]
fn each_operation_has_its_time() {
    let t = both(&LOG, &TRACE, |_| {}).unwrap();
    assert_eq!(shown(&t, 0), ["-", "-", "0-7", "9-13", "19-21 work 19-29", "-"]);
    assert_eq!((shown(&t, 1), t.apart), (shown(&t, 0), None));
}

/// The work of gloo begins before the GPU has made what it sends, and ends before the last copy.
#[test]
fn on_a_gpu_the_kernels_and_the_copies_count() {
    let calls = ["10 9 aten::mm [6,2] [2,8]", "20 4 aten::silu [6,8]", "30 3 c10d::allreduce_ [[6,8]]", "31 1 aten::copy_", "33 12 gloo:all_reduce [6,8]", "40 2 ~aten::copy_"];
    let events = |back: &'static str| [&calls[..], &["15 3 @0", "19 4 @0", "24 10 @1", "36 1 @3", back]].concat();
    assert_eq!(shown(&both(&LOG, &events("46 3 @5"), |_| {}).unwrap(), 0)[2..5], ["0-9 gpu 5-13", "10-14 gpu 14-24", "20-23 work 26-39"]);
    assert_eq!(shown(&both(&LOG, &events("41 1 @5"), |_| {}).unwrap(), 0)[4], "20-23 work 26-35");
}

/// The file has the inner `mm` before the operation that calls it, and `silu` begins when `mm` ends.
#[test]
fn times_that_are_the_same() {
    let events = ["10 5 aten::mm [6,2] [2,8]", "10 10 mm_and_silu [6,2] [2,8]", "15 4 aten::silu [6,8]", "20 2 c10d::allreduce_ [[6,8]]", TRACE[4]];
    assert_eq!(shown(&both(&LOG, &events, |_| {}).unwrap(), 0)[2..5], ["0-5", "5-9", "10-12 work 10-30"]);
}

/// Something of the program that only one of the two has, or has in another way: the line of the log that it takes the place of, and the events.
#[test_case(2, "aten::t(self=%1) -> %2:float32[8,2]&1 @ f.py:3", &["10 9 aten::t [2,8]", "11 7 aten::transpose [2,8] dim0=0 dim1=1"]; "what an operation calls")]
#[test_case(2, "aten::view(self=%1, size=[4, 4]) -> %2:float32[4,4]&1 @ f.py:3", &["10 9 aten::reshape [2,8] size=[4,4]", "11 7 aten::_reshape_alias [2,8] size=[4,4] stride=[4,1]"]; "the short way of reshape")]
#[test_case(2, "aten::lift_fresh(self=%2:int64[2]&2) -> %2 @ f.py:3", &["10 1 aten::empty size=[2]", "11 1 aten::to dtype=4", "12 1 aten::lift_fresh", "13 1 aten::detach_"]; "a tensor from numbers")]
#[test_case(2, "_c10d_functional::_wrap_tensor_autograd(input=%1) -> %1 @ f.py:3", &[]; "only in the recording")]
#[test_case(2, "aten::empty(size=[6, 8], dtype=none, memory_format=none) -> %2:float32[6,8]&2 @ f.py:3", &["10 9 aten::empty size=[6,8] dtype= layout= device= pin_memory=False memory_format="]; "arguments that a recording leaves out")]
#[test_case(2, "aten::mul(self=%1, other=0.5) -> %2:float32[2,8]&2 @ f.py:3", &["10 9 aten::mul [2,8] []"]; "a number that a trace does not have")]
fn the_same_in_other_words(at: usize, line: &str, events: &[&str]) {
    // a tensor of integers has another type
    let int = |all: &mut Value| all["traceEvents"].as_array_mut().unwrap().iter_mut().filter(|e| e["name"] == "aten::lift_fresh").for_each(|e| (e["args"]["Input Dims"], e["args"]["Input type"]) = (json!([[2]]), json!(["long int"])));
    let mut lines = LOG[..2].to_vec();
    lines.extend([line, "finished"]);
    let logs = vec![(String::new(), log(&lines, 0, 1))];
    let text = trace(events, 0, |all| { all["distributedInfo"]["world_size"] = json!(1); int(all) });
    let t = times(&logs, &seen(&logs, &|_, _, _| None).unwrap(), &[(String::new(), text)]).unwrap();
    assert_eq!(t.steps[0][at].is_some(), !line.contains("_wrap"));
}

const OTHER: &str = "rank0.trace.json does not have the times of rank 0: ";

#[test_case(&[2], &[] => "line 5 of the recording is `aten::silu` at f.py:3, and there the trace has `aten::matmul` of [6,2] and [2,8]"; "a line is missing")]
#[test_case(&[3], &[] => "line 6 of the recording is `c10d::allreduce_` at f.py:4, and there the trace has `aten::silu` of [6,8]"; "another line is missing")]
#[test_case(&[4, 5, 6], &[] => "the recording ends, and the trace goes on with `c10d::allreduce_` of [[6,8]]"; "the last line is missing")]
#[test_case(&[], &[(2, "20 1 aten::to [6,8]")] => "line 6 of the recording is `aten::silu` at f.py:3, and there the trace has `c10d::allreduce_` of [[6,8]]"; "an operation is missing")]
#[test_case(&[], &[(3, "30 1 aten::to [6,8]"), (4, "31 1 aten::to [6,8]")] => "line 7 of the recording is `c10d::allreduce_` at f.py:4, and the trace has nothing more"; "the last one is missing")]
#[test_case(&[], &[(2, "18 1 aten::relu [6,8]")] => "line 6 of the recording is `aten::silu` at f.py:3, and there the trace has `aten::relu` of [6,8]"; "something more within a call")]
#[test_case(&[], &[(2, "20 4 aten::relu [6,8]")] => "line 6 of the recording is `aten::silu` at f.py:3, and there the trace has `aten::relu` of [6,8]"; "another operation")]
#[test_case(&[], &[(2, "20 4 aten::silu [8,6]")] => "line 6 of the recording is `aten::silu` at f.py:3 with `self = float32 [6, 8]`, and in the trace it is `float32 [8,6]`"; "another shape")]
#[test_case(&[], &[(3, "30 2 c10d::allreduce_ [[8,6]]")] => "line 7 of the recording is `c10d::allreduce_` at f.py:4 with `tensors = [[6,8]]`, and in the trace it is `[[8,6]]`"; "another shape in a list")]
#[test_case(&[], &[(4, "29 9 gloo:all_reduce [6,8]")] => "the communication of `c10d::allreduce_` was not done when the trace ended\n  help: wait for it before the profiler ends"; "no work after the call")]
#[test_case(&[], &[(4, "31 80 gloo:all_reduce [6,8]")] => "the communication of `c10d::allreduce_` was not done when the trace ended\n  help: wait for it before the profiler ends"; "the work is cut off")]
#[test_case(&[], &[(4, "31 9 gloo:broadcast [6,8]")] => "when the communication of `c10d::allreduce_` ran cannot be told: the trace has 1 piece of work between this call and the next one, and it has to be one"; "work of another kind")]
#[test_case(&[], &[(4, "31 9 nccl:all_reduce [6,8]")] => "the communication ran on NCCL, which cannot be read here yet, only gloo"; "nccl")]
fn refused(without: &[usize], other: &[(usize, &str)]) -> String {
    let mut events = TRACE.to_vec();
    other.iter().for_each(|(k, e)| events[*k] = e);
    // a tensor has to be described where it is first
    let first = |l: &str| match without {
        [2] => l.replace("self=%2)", "self=%2:float32[6,8]&2)"),
        [3] => l.replace("tensors=[%3]", "tensors=[%3:float32[6,8]&3]"),
        _ => l.to_string(),
    };
    let lines: Vec<String> = LOG.iter().enumerate().filter(|(k, _)| !without.contains(k)).map(|(_, l)| first(l)).collect();
    let said = both(&lines.iter().map(|l| l.as_str()).collect::<Vec<_>>(), &events, |_| {}).unwrap_err();
    said.strip_prefix(OTHER).unwrap_or(&said).to_string()
}

#[test_case(|t| t["distributedInfo"]["rank"] = json!(0) => "it is from rank 0 of 2"; "another rank")]
#[test_case(|t| t["distributedInfo"]["world_size"] = json!(4) => "it is from rank 1 of 4"; "another number of ranks")]
#[test_case(|t| t["distributedInfo"] = Value::Null => "it does not say which rank it is from\n  help: make it after `init_process_group`"; "no rank")]
#[test_case(|t| t["record_shapes"] = json!(0) => "it has no shapes\n  help: make it with `torch.profiler.profile(record_shapes=True)`"; "no shapes")]
#[test_case(|t| *t = json!([1]) => "it is not what `export_chrome_trace` of `torch.profiler` writes: invalid type: integer `1`, expected a sequence at line 1 column 2"; "something else")]
fn not_the_trace_of_this_rank(change: impl Fn(&mut Value)) -> String {
    let said = both(&LOG, &TRACE, change).unwrap_err();
    said.strip_prefix("rank1.trace.json does not have the times of rank 1: ").unwrap().to_string()
}

fn later(all: &mut Value, ns: i64) {
    let base = all["baseTimeNanoseconds"].as_i64().unwrap();
    all["baseTimeNanoseconds"] = json!(base + ns);
}

/// The second rank is late. The sum takes 10 µs, so with one clock it cannot be more than that.
#[test_case(|t| later(t, 9_000) => (None, "9-16".into()); "a little")]
#[test_case(|t| later(t, 11_000) => (Some(Apart::Meeting), "0-7".into()); "so much that the clocks differ")]
#[test_case(|t| t["host_name"] = json!("b") => (Some(Apart::Hosts), "0-7".into()); "on another computer")]
fn clocks(change: impl Fn(&mut Value)) -> (Option<Apart>, String) {
    let t = both(&LOG, &TRACE, change).unwrap();
    (t.apart, shown(&t, 1)[2].clone())
}

/// This barrier is no part of the program, and lets the ranks begin together.
#[test]
fn a_barrier_before_the_first_operation_does_not_count() {
    let events = [&["1 1 aten::empty size=[1]", "3 4 c10d::barrier [1]", "3 5 gloo:barrier"], &TRACE[..]].concat();
    assert_eq!(shown(&both(&LOG, &events, |_| {}).unwrap(), 0)[2], "0-7");
    // and one that comes later is another program
    let events = [&TRACE[..], &["50 4 c10d::barrier [1]"]].concat();
    assert!(both(&LOG, &events, |_| {}).unwrap_err().ends_with("the trace goes on with `c10d::barrier` of [1]"));
}

/// With several threads, the work of the second call can begin before that of the first one.
#[test_case(["32 9", "42 9"] => ""; "one after the other")]
#[test_case(["41 9", "42 9"] => "the trace has 0 pieces of work between this call and the next one, and it has to be one"; "both after the second call")]
#[test_case(["32 9", "33 9"] => "the trace has 2 pieces of work between this call and the next one, and it has to be one"; "both before it")]
fn two_at_once(works: [&str; 2]) -> String {
    let begin = |n: usize| LOG[4].replace("begin 0", &format!("begin {n}")).replace("async_op=false", "async_op=true");
    let (a, b) = (begin(0), begin(1));
    let lines = [LOG[0], LOG[1], LOG[2], LOG[3], &a, "began 0 -> [[%3], ?Work]", &b, "began 1 -> [[%3], ?Work]", "waited 0", "waited 1", "finished"];
    let [first, second] = works.map(|w| format!("{w} gloo:all_reduce [6,8]"));
    let events = [TRACE[0], TRACE[1], TRACE[2], TRACE[3], "40 1 c10d::allreduce_ [[6,8]]", &first, &second];
    both(&lines, &events, |_| {}).map_or_else(|e| e.rsplit(": ").next().unwrap().to_string(), |_| String::new())
}

/// Of a complex product, the log is read as several operations with real numbers. All of them have the time of the one that ran.
#[test]
fn complex_numbers() {
    let lines = ["aten::mul(self=%0:complex64[2]&0, other=%1:complex64[2]&1) -> %2:complex64[2]&2 @ f.py:3", "aten::view_as_real(self=%2) -> %3:float32[2,2]&2 @ f.py:4", "finished"];
    let events = ["10 9 aten::mul [2] [2]", "20 4 aten::view_as_real [2]"];
    let complex = |all: &mut Value| {
        all["distributedInfo"]["world_size"] = json!(1);
        (all["traceEvents"][0]["args"]["Input type"], all["traceEvents"][1]["args"]["Input type"]) = (json!(["c10::complex<float>", "c10::complex<float>"]), json!(["c10::complex<float>"]));
    };
    let logs = vec![(String::new(), log(&lines, 0, 1))];
    let t = times(&logs, &seen(&logs, &|_, _, _| None).unwrap(), &[(String::new(), trace(&events, 0, complex))]).unwrap();
    let mut all: Vec<String> = shown(&t, 0).into_iter().filter(|s| s != "-").collect();
    assert!(all.len() > 2);
    all.dedup();
    assert_eq!(all, ["0-9", "10-14"]);
}

/// The program begins with a barrier of its own, and makes a tensor from numbers after it. The trace can have one more before.
#[test_case(false => ["0-1", "2-4 work 2-7", "13-14"]; "only its own")]
#[test_case(true => ["0-1", "2-4 work 2-7", "13-14"]; "one more")]
fn a_barrier_of_the_program(more: bool) -> [String; 3] {
    let lines = [
        "aten::empty(size=[1], dtype=?dtype, memory_format=none) -> %0:uint8[1]&0 @ f.py:1",
        "begin 0 c10d::barrier(tensor=%0, process_group=?ProcessGroup, device_ids=[], async_op=false, timeout=-1) group 0 [0,1] @ f.py:1",
        "began 0 -> ?Work",
        "waited 0",
        "aten::lift_fresh(self=%1:float32[3]&1) -> %1 @ f.py:2",
        "finished",
    ];
    let own = ["20 1 aten::empty size=[1] dtype= layout= device= pin_memory= memory_format=", "22 2 c10d::barrier [1]", "23 4 gloo:barrier", "30 1 aten::empty size=[3]", "32 1 aten::to [3]", "33 1 aten::lift_fresh [3]"];
    let before = ["10 1 aten::empty size=[1]", "12 2 c10d::barrier [1]", "13 4 gloo:barrier"];
    let events = [if more { &before[..] } else { &[] }, &own[..]].concat();
    // the tensor of a barrier has bytes
    let bytes = |all: &mut Value| all["traceEvents"].as_array_mut().unwrap().iter_mut().filter(|e| e["name"] == "c10d::barrier").for_each(|e| e["args"]["Input type"] = json!(["unsigned char"]));
    let logs: Vec<_> = (0..2).map(|r| (String::new(), log(&lines, r, 2))).collect();
    let traces: Vec<_> = (0..2).map(|r| (String::new(), trace(&events, r, bytes))).collect();
    let t = times(&logs, &seen(&logs, &|_, _, _| None).unwrap(), &traces).unwrap();
    shown(&t, 0).into_iter().filter(|s| s != "-").collect::<Vec<_>>().try_into().unwrap()
}
