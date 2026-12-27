//! Pages of runs, made from the text of logs. What the script draws is not tested here.

mod common;

use moonlet_follow::seen::seen;
use moonlet_follow::trace::{Apart, Ran, Span, Times};
use serde_json::{json, Value};
use test_case::test_case;

fn page(logs: &[(String, String)]) -> String {
    moonlet_view::run("my-run", &seen(logs, &|_, _, _| None).unwrap(), None).unwrap()
}

fn parsed(page: &str) -> Value {
    let json = page.split_once("<script id=\"data\" type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0;
    common::data(json)
}

/// The data of the page. Where FROM stands, rank `r` has `2 * r`, and a line after ONLY1 is only on rank 1.
fn data(ranks: usize, text: &str) -> Value {
    let own = |r: usize| text.replace("FROM", &(2 * r).to_string()).lines().filter_map(|l| if r == 1 { Some(l.trim_start_matches("ONLY1 ")) } else { Some(l).filter(|l| !l.starts_with("ONLY1")) }).map(|l| format!("{l}\n")).collect::<String>();
    let logs: Vec<_> = (0..ranks).map(|r| (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of {ranks}\n{}finished\n", own(r)))).collect();
    parsed(&page(&logs))
}

fn named<'a>(data: &'a Value, all: &str, field: &str, is: &str) -> &'a Value {
    data[all].as_array().unwrap().iter().find(|x| x[field] == is).unwrap_or_else(|| panic!("no {is} in {data}"))
}

const INPUTS: &str = "input x %0:float32[8,2]&0 at [0,FROM] of [8,4] axes tok,h\ninput W %1:float32[2,16]&1 at [FROM,0] of [4,16] axes h,o\n";
const MM: &str = "aten::mm(self=%0, mat2=%1) -> %2:float32[8,16]&2 @ f.py:3\n";
const SUM: &str = "begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=false, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\nwaited 0\nresult %2 @ f.py:5\n";

#[test_case("x", json!([[[0], [[0, 8], [0, 2]], null, 64], [[1], [[0, 8], [2, 4]], null, 64]]); "a piece each")]
#[test_case("mm.1", json!([[[0], [[0, 8], [0, 16]], [0, 2], 512], [[1], [[0, 8], [0, 16]], [1, 2], 512]]); "parts of a sum")]
#[test_case("all_reduce.1", json!([[[0, 1], [[0, 8], [0, 16]], null, 512]]); "the same on both")]
fn who_has_what(value: &str, is: Value) {
    let data = data(2, &format!("{INPUTS}{MM}{SUM}"));
    let has: Vec<Value> = named(&data, "values", "name", value)["has"].as_array().unwrap().iter().map(|h| json!([h["devices"], h["cells"], h["part"], h["bytes"]])).collect();
    assert_eq!(json!(has), is);
}

/// Without places, nothing says that it is one value, or that these are parts of one sum.
#[test]
fn a_question_mark_where_nobody_knows() {
    let text = format!("{INPUTS}{MM}").replace(" at [FROM,0] of [4,16]", "");
    let data = data(2, &text);
    for name in ["W", "mm.1"] {
        let v = named(&data, "values", "name", name);
        assert_eq!((&v["bytes"], &v["number"]), (&Value::Null, &Value::Null), "{name}");
        for h in v["has"].as_array().unwrap() {
            assert!(h["cells"].is_null() && h["part"].is_null() && h["unknown"].is_string() && h["devices"].as_array().unwrap().len() == 1, "{h}");
        }
    }
    let unsaid = data["run"]["unsaid"].as_array().unwrap();
    assert!(unsaid.iter().any(|u| u.as_str().unwrap().starts_with("where the cells of 2 of the 3 values are")), "{unsaid:?}");
}

/// The same line of the program, but another row on each rank: these are no pieces of one value.
#[test]
fn other_cells_are_another_value() {
    let data = data(2, "input x %0:float32[2,4]&0 at [FROM,0] of [4,4]\naten::select(self=%0, dim=0, index=0) -> %1:float32[4]&0 @ f.py:1\n");
    let line = named(&data, "lines", "op", "select");
    assert_eq!((&line["devices"], &line["makes"]), (&json!([0, 1]), &json!([1, 2])));
    assert_eq!([1, 2].map(|k| data["values"][k]["name"].clone()), ["x (select) of rank 0", "x (select) of rank 1"]);
    assert_eq!(data["values"][2]["type"], "{x.1:4} float32, x.0 2 of 4");
}

/// The same cells, times 10 on one rank and times 12 on the other.
#[test]
fn other_numbers_are_another_value() {
    let data = data(2, "input x %0:float32[2,4]&0 at [0,0] of [2,4]\naten::mul(self=%0, other=1FROM) -> %1:float32[2,4]&1 @ f.py:1\n");
    assert_eq!([1, 2].map(|k| data["values"][k]["name"].clone()), ["mul.1 of rank 0", "mul.1 of rank 1"]);
}

/// The names of the lines, with their ranks and when they are.
fn when(data: &Value) -> Vec<String> {
    by(data, 0)
}

fn by(data: &Value, clock: usize) -> Vec<String> {
    let (lines, spans) = (data["lines"].as_array().unwrap(), data["clocks"][clock]["spans"].as_array().unwrap());
    lines.iter().zip(spans).filter(|(l, _)| l["does"] != "load").map(|(l, s)| {
        let s: Vec<String> = s.as_array().unwrap().iter().map(|s| format!("{}-{} {}", s[0].as_f64().unwrap(), s[1].as_f64().unwrap(), s[2])).collect();
        format!("{} {}", l["at"].as_str().unwrap(), s.join(" "))
    }).collect()
}

const ASYNC: &str = "begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=true, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\n";
const SILU: &str = "aten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:6\n";

#[test_case(&format!("{MM}{SUM}") => vec!["f.py:3 mm 0-1 [0,1]", "f.py:4 all_reduce 1-2 [0,1]"]; "one after the other")]
#[test_case(&format!("{MM}{ASYNC}{SILU}{SILU}waited 0\n") => vec!["f.py:3 mm 0-1 [0,1]", "f.py:4 all_reduce 1-3 [0,1]", "f.py:6 silu 1-2 [0,1]", "f.py:6 silu (2) 2-3 [0,1]"]; "at the same time")]
#[test_case(&format!("{MM}{ASYNC}{SILU}") => vec!["f.py:3 mm 0-1 [0,1]", "f.py:4 all_reduce 1-2 [0,1]", "f.py:6 silu 1-2 [0,1]"]; "nobody waits")]
#[test_case(&format!("{MM}ONLY1 {SILU}{SUM}") => vec!["f.py:3 mm 0-1 [0,1]", "f.py:6 silu 1-2 [1]", "f.py:4 all_reduce 2-3 [0,1]"]; "it begins when the last one has come")]
#[test_case("aten::t(self=%0) -> %3:float32[2,8]&0 @ f.py:2\n" => vec!["f.py:2 t 0-0 [0,1]"]; "a view takes no step")]
fn the_order(text: &str) -> Vec<String> {
    when(&data(2, &format!("{INPUTS}{text}")))
}

/// The ranks of a line that communicates, and how many of them do it together.
#[test_case("[0,1]", "[2,3]", "sum", "sum" => json!([[[0, 1, 2, 3], 2]]); "two groups at once")]
#[test_case("[1,0]", "[2,3]", "sum", "sum" => json!([[[1, 0, 2, 3], 2]]); "in the order of the group")]
#[test_case("[0,1]", "[2,3]", "sum", "max" => json!([[[0, 1], 2], [[2, 3], 2]]); "groups that do something else")]
#[test_case("[0,1,2]", "[3]", "sum", "sum" => json!([[[0, 1, 2], 3], [[3], 1]]); "groups of several sizes")]
fn groups(a: &str, b: &str, how: &str, other: &str) -> Value {
    let log = |r: usize| {
        let (group, how) = if a.contains(&r.to_string()) { (a, how) } else { (b, other) };
        format!("moonlet recording 1\nrank {r} of 4\ninput x %2:float32[2]&2\nbegin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=false, config=none) group {} {group} reduce {how} @ f.py:4\nbegan 0 -> [[%2], ?Work]\nwaited 0\nfinished\n", usize::from(group == b))
    };
    let logs: Vec<_> = (0..4).map(|r| (format!("rank{r}.rec"), log(r))).collect();
    let data = parsed(&page(&logs));
    data["lines"].as_array().unwrap().iter().filter(|l| l["does"] == "comm").map(|l| json!([l["devices"], l["group"]])).collect()
}

/// No line can stand after those before it on both ranks. Each stands once all the same.
#[test]
fn another_order_on_each_rank() {
    let text = format!("{INPUTS}aten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:PLACE\naten::silu(self=%0) -> %4:float32[8,2]&4 @ f.py:OTHER\n");
    let own = |r: usize| text.replace("FROM", &(2 * r).to_string()).replace("PLACE", &(1 + r).to_string()).replace("OTHER", &(2 - r).to_string());
    let logs: Vec<_> = (0..2).map(|r| (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\n{}finished\n", own(r)))).collect();
    let page = page(&logs);
    assert_eq!([page.matches("\"f.py:1 silu\"").count(), page.matches("\"f.py:2 silu\"").count()], [1, 1]);
}

const IN_B: &str = "in a.1\nin a.1.b\naten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:6\nout a.1.b\nout a.1\n";

/// Of each line that computes: its name, the modules around it and the layer.
#[test_case(&format!("{IN_B}{MM}") => vec!["f.py:6 silu a.1/a.1.b 1", "f.py:3 mm  null"]; "one in a module, one in none")]
#[test_case(&format!("{IN_B}{IN_B}").replacen("%3:float32[8,2]&3", "%4:float32[8,2]&4", 1) => vec!["f.py:6 silu a.1/a.1.b 1", "f.py:6 silu (2) a.1/a.1.b 1"]; "two calls")]
#[test_case("in a.FROM\naten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:6\nout a.FROM\n" => vec!["f.py:6 silu a.0 0", "f.py:6 silu (2) a.2 2"]; "each rank in another module")]
fn modules(text: &str) -> Vec<String> {
    let data = data(2, &format!("{INPUTS}{text}"));
    let calls = &data["run"]["modules"];
    data["lines"].as_array().unwrap().iter().filter(|l| l["does"] == "compute").map(|l| {
        let mut around = vec![];
        let mut at = &l["within"];
        while let Some(k) = at.as_u64() {
            around.insert(0, calls[k as usize]["name"].as_str().unwrap());
            at = &calls[k as usize]["within"];
        }
        format!("{} {} {}", l["at"].as_str().unwrap(), around.join("/"), l["layer"])
    }).collect()
}

/// Older logs name no module, and then there is nothing to choose.
#[test_case(IN_B => (true, true); "with modules")]
#[test_case(MM => (false, false); "without")]
fn what_to_fold(text: &str) -> (bool, bool) {
    let page = page(&[("rank0.rec".into(), format!("moonlet recording 1\nrank 0 of 1\n{}{text}finished\n", INPUTS.replace("FROM", "0")))]);
    (page.contains("<select id=\"parts\""), parsed(&page)["run"].get("modules").is_some())
}

/// A page is shown to others, and an error can say where the files are.
#[test]
fn no_folders_of_an_error() {
    let logs = [("rank0.rec".to_string(), "moonlet recording 1\nrank 0 of 1\ninput x %0:float32[2]&0\nstopped FileNotFoundError: No such file: '/home/me/x.pt'\n".to_string())];
    let page = page(&logs);
    assert!(page.contains("No such file: 'x.pt'") && !page.contains("/home/me"));
}

/// All text of a log is text on the page.
#[test]
fn no_html_from_a_log() {
    let logs = [("rank0.rec".to_string(), "moonlet recording 1\nrank 0 of 1\ninput x %0:float32[2]&0\nstopped ValueError: <script>alert(1)</script>\n".to_string())];
    let page = moonlet_view::run("<b>", &seen(&logs, &|_, _, _| None).unwrap(), None).unwrap();
    assert!(!page.contains("<script>alert") && !page.contains("<b>") && page.contains("&lt;script&gt;alert"), "{page}");
}

/// A view is called after the value that has its memory, and what is computed from it is not.
#[test]
fn names_of_views() {
    let lines = "aten::t(self=%0) -> %3:float32[2,8]&0 @ f.py:1\naten::split(self=%3, split_size=4, dim=1) -> [%4:float32[2,4]&0, %5:float32[2,4]&0] @ f.py:2\naten::silu(self=%5) -> %6:float32[2,4]&6 @ f.py:3\n";
    let data = data(2, &format!("{INPUTS}{lines}"));
    let all: Vec<_> = data["values"].as_array().unwrap().iter().map(|v| (v["name"].as_str().unwrap(), v["view"].clone(), v["has"][0]["bytes"].as_u64().unwrap())).collect();
    assert_eq!(all[2..], [("x (t)", json!(["x", "t"]), 0), ("x (t, split[0])", json!(["x", "t, split[0]"]), 0), ("x (t, split[1])", json!(["x", "t, split[1]"]), 0), ("silu.1", Value::Null, 32)]);
}

/// The line that is marked. For a result, that is the line that made it.
#[test_case(&format!("{MM}{SUM}").replace("reduce sum", "reduce max") => json!([]); "nothing")]
#[test_case(&format!("{MM}result %2 @ f.py:5\n") => json!([[2]]); "the results are not added up")]
#[test_case(&format!("{MM}aten::t(self=%2) -> %7:float32[16,8]&2 @ f.py:4\nresult %7 @ f.py:5\n") => json!([[2]]); "the results are views")]
#[test_case(&format!("{MM}{SUM}").replace("result", &SUM.replace("result %2 @ f.py:5\n", "").replace("begin 0", "begin 1").replace("began 0", "began 1").replace("waited 0\n", "waited 1\nresult")) => json!([[4]]); "added twice")]
fn the_line_that_stands_out(text: &str) -> Value {
    data(2, &format!("{INPUTS}{text}"))["run"]["found"].as_array().unwrap().iter().map(|f| f["lines"].clone()).collect()
}

/// Two inputs, `mm`, `t`, an `all_reduce` and the result, of which rank 1 is later by a second. In seconds: the call, the kernels, and the work.
fn measured(kernels: bool, apart: Option<Apart>) -> Value {
    let text = format!("{INPUTS}{MM}aten::t(self=%2) -> %3:float32[16,8]&2 @ f.py:3\n{SUM}");
    let logs: Vec<_> = (0..2).map(|r| (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\n{}finished\n", text.replace("FROM", &(2 * r).to_string())))).collect();
    let of_rank = |r: i64| {
        let span = |begin: i64, end: i64| Span { begin: (r + begin) * 1_000_000_000, end: (r + end) * 1_000_000_000 };
        let ran = |called, on_gpu: Option<Span>, work| Some(Ran { called, kernels: on_gpu.filter(|_| kernels), work });
        vec![None, None, ran(span(0, 2), Some(span(3, 5)), None), ran(span(2, 3), None, None), ran(span(4, 5), None, Some(span(6, 9))), None]
    };
    let times = Times { steps: vec![of_rank(0), of_rank(1)], apart };
    parsed(&moonlet_view::run("my-run", &seen(&logs, &|_, _, _| None).unwrap(), Some(&times)).unwrap())
}

#[test]
fn on_the_cpu_a_bar_is_the_call() {
    let data = measured(false, None);
    assert_eq!(by(&data, 1), ["f.py:3 mm 0-2 [0] 1-3 [1]", "f.py:3 t 2-3 [0] 3-4 [1]", "f.py:4 all_reduce 6-9 [0] 7-10 [1]"]);
    assert_eq!(by(&data, 0)[0], "f.py:3 mm 0-1 [0,1]");
}

/// `t` has no kernel, and is where `mm` ends.
#[test]
fn on_a_gpu_a_bar_is_the_kernels() {
    assert_eq!(by(&measured(true, None), 1), ["f.py:3 mm 3-5 [0] 4-6 [1]", "f.py:3 t 5-5 [0] 6-6 [1]", "f.py:4 all_reduce 6-9 [0] 7-10 [1]"]);
}

#[test_case(false, None => (true, false); "one clock")]
#[test_case(true, Some(Apart::Hosts) => (false, true); "several clocks")]
fn how_it_was_measured(kernels: bool, apart: Option<Apart>) -> (bool, bool) {
    let data = measured(kernels, apart);
    let said = data["run"]["trace"].as_str().unwrap();
    assert!(said.contains("in another run of the program") && said.contains("kernels") == kernels, "{said}");
    assert!(!data["run"]["unsaid"].to_string().contains("no times"));
    (said.contains("taken for the same"), said.contains("cannot be compared: the ranks ran on several computers"))
}
