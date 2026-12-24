use super::*;
use test_case::test_case;

const HEAD: &str = "c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=false, config=none) group 0 [0,1]";
const MM: &str = "aten::mm(self=%0, mat2=%1) -> %2:float32[8,16]&2 @ f.py:3\n";

fn run(texts: Vec<String>, saved: Saved) -> Seen {
    let n = texts.len();
    let logs: Vec<_> = texts.into_iter().enumerate().map(|(r, t)| (format!("rank{r}"), format!("moonlet log 1\nrank {r} of {n}\n{t}"))).collect();
    seen(&logs, saved).unwrap()
}

fn nobody(_: &str, _: usize, _: usize) -> Option<bool> {
    None
}

/// Both ranks do the same. Where FROM stands, rank 1 has the second half of what has 4 cells.
fn both(text: &str) -> Vec<String> {
    (0..2).map(|r| text.replace("FROM", &(2 * r).to_string()).replace("OTHER", &(2 - 2 * r).to_string()).replace("PEER", &(1 - r).to_string()).replace("RANK", &r.to_string())).collect()
}

fn found(s: &Seen) -> Vec<String> {
    s.found.iter().map(|f| f.to_string()).collect()
}

fn product(x: &str, w: &str, rest: &str) -> Vec<String> {
    both(&format!("input x %0:float32[8,2]&0{x}\ninput W %1:float32[2,16]&1{w}\n{MM}{rest}result %2 @ f.py:9\nfinished\n"))
}

fn reduce(work: usize, how: &str) -> String {
    format!("begin {work} {HEAD} reduce {how} @ f.py:{}\nbegan {work} -> [[%2], ?Work]\nwaited {work}\n", 4 + work)
}

const X: &str = " at [0,FROM]";
const W: &str = " at [FROM,0]";
const TWICE: &str = "rank 0 1, f.py:5: all_reduce adds up the same cells of 2 ranks, which is 2 times these cells (the pieces of W, x begin where the log says)";

const AGAIN: &str = "rank 0 1, f.py:5: all_reduce adds up the same cells of 2 ranks, which is 2 times these cells (they have the result of the all_reduce at f.py:4)";

#[test_case(X, W, &reduce(0, "sum") => Vec::<String>::new(); "right")]
#[test_case(X, W, &(reduce(0, "sum") + &reduce(1, "sum")) => vec![TWICE.to_string()]; "added up twice")]
#[test_case(X, W, &(reduce(0, "sum") + &reduce(1, "avg")) => Vec::<String>::new(); "the mean of the same is the same")]
#[test_case("", "", &reduce(0, "sum") => Vec::<String>::new(); "nothing says which cells they have")]
#[test_case("", "", &(reduce(0, "sum") + &reduce(1, "sum")) => vec![AGAIN.to_string()]; "all have the result whatever they had")]
#[test_case("", "", &(reduce(0, "sum") + "aten::silu_(self=!%2) -> %2 @ f.py:8\n" + &reduce(1, "max")) => Vec::<String>::new(); "the largest of the same")]
#[test_case(X, "", &reduce(0, "sum") => Vec::<String>::new(); "one input is not said")]
#[test_case(" at [0,0]", " at [0,0]", &reduce(0, "sum") => vec!["rank 0 1, f.py:4: all_reduce adds up the same cells of 2 ranks, which is 2 times these cells (the pieces of W, x begin where the log says)".to_string()]; "both have the first half")]
#[test_case(X, W, "" => vec!["rank 0 1: the results are the parts of one sum, which nothing adds up (the pieces of W, x begin where the log says)".to_string()]; "not added up")]
#[test_case(" at [0,0]", " at [0,0]", "" => Vec::<String>::new(); "each has the whole result")]
#[test_case(" at [0,0] of [8,4]", " at [0,0] of [4,16]", "" => Vec::<String>::new(); "the same part of a sum twice")]
#[test_case(X, " at [OTHER,0]", &reduce(0, "sum") => Vec::<String>::new(); "cells that do not go together")]
fn a_product(x: &str, w: &str, rest: &str) -> Vec<String> {
    found(&run(product(x, w, rest), &nobody))
}

/// The saved cells of each input: the same on both ranks, others, or none.
#[test_case(Some(true), Some(true) => with |f: Vec<String>| assert!(f.len() == 1 && f[0].ends_with("(they have the same saved cells of W, x)"), "{f:?}"); "all the same")]
#[test_case(Some(true), Some(false) => Vec::<String>::new(); "another W")]
#[test_case(Some(true), None => Vec::<String>::new(); "W is not saved")]
fn saved_cells(x: Option<bool>, w: Option<bool>) -> Vec<String> {
    found(&run(product("", "", &reduce(0, "sum")), &|name, _, _| if name == "x" { x } else { w }))
}

#[test_case(" at [0,0]", Some(false) => 1; "others than the log says")]
#[test_case(" at [0,0]", Some(true) => 0; "as the log says")]
#[test_case(X, Some(false) => 0; "two pieces")]
fn a_place_that_is_wrong(at: &str, same: Option<bool>) -> usize {
    let s = run(both(&format!("input x %0:float32[8,2]&0{at}\nfinished\n")), &|_, _, _| same);
    s.found.iter().filter(|f| f.text.contains("the saved cells are not the same")).count()
}

#[test_case("" => "which cells of x rank 0 1 has: log.input(…, start=, whole=) says it"; "no start")]
#[test_case(" at [FROM,0]" => "how large x is: taken for [4, 3], which all ranks have together"; "no whole")]
#[test_case(" at [PEER,0]" => "what the whole x is, of which the ranks have pieces of several sizes, or with cells between them"; "cells between")]
#[test_case(" at [FROM,0] of [4,3]" => ""; "all is said")]
fn what_is_left_open(at: &str) -> String {
    run(both(&format!("input x %0:float32[2,3]&0{at}\nfinished\n")), &nobody).unsaid.join("; ")
}

const ASYNC: &str = "begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=true, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\n";

#[test_case("aten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\nwaited 0\n" => vec!["rank 0 1, f.py:5: reads the result of the all_reduce at f.py:4 before it waits for it".to_string()]; "read too early")]
#[test_case("waited 0\naten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\n" => Vec::<String>::new(); "read after")]
#[test_case("asked 0 is_completed\naten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\nwaited 0\n" => Vec::<String>::new(); "asked in another way")]
#[test_case("aten::view(self=%2, size=[128]) -> %3:float32[128]&2 @ f.py:5\nwaited 0\n" => Vec::<String>::new(); "only another shape")]
#[test_case("aten::add_(self=!%2, other=1, alpha=1) -> %2 @ f.py:5\nwaited 0\n" => with |f: Vec<String>| assert!(f[0].contains("writes to a tensor of the all_reduce at f.py:4 before it waits for it"), "{f:?}"); "written too early")]
#[test_case("aten::zero_(self=!%2) -> %2 @ f.py:5\nwaited 0\n" => vec!["rank 0 1, f.py:5: writes to a tensor of the all_reduce at f.py:4 before it waits for it".to_string()]; "written and not read")]
#[test_case("aten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:5\naten::zero_(self=!%3) -> %3 @ f.py:6\nwaited 0\n" => Vec::<String>::new(); "something else meanwhile")]
fn waiting(rest: &str) -> Vec<String> {
    found(&run(product(X, W, &format!("{ASYNC}{rest}")), &nobody))
}

fn gather(at: &str, group: &str) -> Vec<String> {
    both(&format!("input x %0:float32[2,3]&0 at {at}\nbegin 0 c10d::_allgather_base_(output_tensor=%1:float32[4,3]&1, input_tensor=%0, async_op=false, config=none) group 0 {group} @ f.py:4\nbegan 0 -> [%1, ?Work]\nwaited 0\nresult %1 @ f.py:9\nfinished\n"))
}

#[test_case("[FROM,0]", "[0,1]" => Vec::<String>::new(); "in order")]
#[test_case("[PEER,0]", "[0,1]" => Vec::<String>::new(); "cells that no piece begins at")]
#[test_case("[FROM,0]", "[1,0]" => vec!["rank 0 1, f.py:4: all_gather joins the pieces in the order [1, 0] (the pieces of x begin where the log says)".to_string()]; "in another order")]
#[test_case("[0,0]", "[0,1]" => vec!["rank 0 1, f.py:4: all_gather gathers the same cells of 2 ranks (the pieces of x begin where the log says)".to_string()]; "the same cells")]
fn a_gather(at: &str, group: &str) -> Vec<String> {
    found(&run(gather(at, group), &nobody))
}

#[test]
fn calls_that_do_not_fit() {
    let mut texts = product(X, W, &reduce(0, "sum"));
    assert!(found(&run(texts.clone(), &nobody)).is_empty());
    texts[1] = texts[1].replace("reduce sum", "reduce max");
    assert_eq!(found(&run(texts.clone(), &nobody)), ["rank 0 1: calls that do not fit meet: rank 0 has all_reduce at f.py:4 (sum), rank 1 has all_reduce at f.py:4 (max)"]);
    texts[1] = product(X, W, "").remove(1);
    assert!(found(&run(texts, &nobody)).contains(&"rank 0, f.py:4: is at the all_reduce at f.py:4, to which rank 1 never comes".to_string()));
}

/// What `%9` is on both ranks: the same value, and where its cells are.
fn cells(lines: &str) -> Vec<String> {
    let s = run(both(&format!("input x %0:float32[2,4]&0 at [FROM,0]\ninput y %1:float32[4,4]&1 at [0,0]\n{lines}result %9 @ f.py:9\nfinished\n")), &nobody);
    let all: Vec<Result<Cells, String>> = s.steps.iter().map(|r| r.last().unwrap().makes[0].cells.clone()).collect();
    let same = matches!(&all[..], [Ok(a), Ok(b)] if a.value == b.value);
    let show = |c: &Result<Cells, String>| match c {
        Err(e) => e.clone(),
        Ok(c) => c.along.as_ref().map_or("?".into(), |all| all.iter().map(|a| format!("{}/{}", a.start, a.of)).collect::<Vec<_>>().join(" ")) + &c.at.iter().map(|a| format!(" at {}/{}", a.start, a.of)).collect::<String>() + if c.is_part { " part" } else { "" },
    };
    all.iter().map(show).chain([if same { "one value".into() } else { "two values".into() }]).collect()
}

#[test_case("aten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "cell by cell")]
#[test_case("aten::mm(self=%0, mat2=%1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "rows of a product")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "a product with itself")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%0, mat2=%2) -> %9:float32[2,2]&9 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "one value", "{c:?}"); "rows by rows")]
#[test_case("aten::softmax(self=%0, dim=-1, dtype=none) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a softmax of whole rows")]
#[test_case("aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:1\n" => ["0/4 part", "0/4 part", "one value"]; "a sum over what is divided")]
#[test_case("aten::slice(self=%1, dim=0, start=FROM, end=4, step=1) -> %9:float32[2,4]&1 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "its piece of a whole")]
#[test_case("aten::slice(self=%1, dim=0, start=RANK, end=3, step=1) -> %9:float32[2,4]&1 @ f.py:1\n" => ["0/4 0/4", "0/2 0/4", "two values"]; "rows that are no piece")]
#[test_case("aten::add(self=%0, other=%1, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert_ne!(c[2], "one value", "{c:?}"); "shapes that do not fit")]
#[test_case("aten::rand(size=[4]) -> %9:float32[4]&9 @ f.py:1\n" => ["aten::rand is not known here", "aten::rand is not known here", "two values"]; "random numbers")]
#[test_case("aten::dropout(input=%0, p=0.5, train=true) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "two values"); "dropout")]
#[test_case("aten::select(self=%0, dim=0, index=0) -> %9:float32[4]&0 @ f.py:1\n" => ["0/4 at 0/4", "0/4 at 2/4", "one value"]; "one row, which is another one on each rank")]
#[test_case("aten::slice(self=%1, dim=0, start=FROM, end=4, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "rows with the same rows")]
#[test_case("aten::slice(self=%1, dim=0, start=OTHER, end=4, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "rows with other rows")]
#[test_case("input z %5:float32[2,4]&5\naten::add(self=%0, other=%5, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "with rows of which nothing says where they are")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %3:float32[4,4]&3 @ f.py:1\naten::neg(self=%3) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "the negative of a part of a sum")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %3:float32[4,4]&3 @ f.py:1\naten::silu(self=%3) -> %9:float32[4,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "a silu of a part of a sum")]
#[test_case("torch::numpy(self=%0) -> none @ f.py:1\naten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert!(c[0].contains("another library"), "{c:?}"); "memory that numpy has too")]
#[test_case("begin 0 c10d::allreduce_(tensors=[%1], sparse_indices=none, config=none) group 0 [0,1] reduce sum strides %1=[1,4] @ f.py:1\nbegan 0 -> [[%1], ?Work]\nwaited 0\naten::silu(self=%1) -> %9:float32[4,4]&9 @ f.py:1\n"
    => with |c: Vec<String>| assert!(c[0].contains("not contiguous"), "{c:?}"); "a collective of cells in another order")]
#[test_case("aten::silu(self=%0, generator=?Generator) -> %9:float32[2,4]&9 @ f.py:1\n" => ["aten::silu is not known here", "aten::silu is not known here", "two values"]; "something that the log does not show")]
#[test_case("aten::_to_copy(self=%0, dtype=?dtype, memory_format=none) -> %9:float64[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a type that the result shows")]
#[test_case("aten::empty(size=[4]) -> %9:float32[4]&9 @ f.py:1\n" => with |c: Vec<String>| assert!(c[0].contains("nothing was written")); "empty memory")]
#[test_case("aten::empty(size=[4]) -> %9:float32[4]&9 @ f.py:1\naten::zero_(self=!%9) -> %9 @ f.py:1\n" => ["0/4", "0/4", "one value"]; "empty memory with zeros")]
#[test_case("begin 0 c10d::recv_(tensors=[%1], process_group=?ProcessGroup, src=PEER, tag=0) group 0 [0,1] @ f.py:1\nbegan 0 -> ?Work\nwaited 0\naten::silu(self=%1) -> %9:float32[4,4]&9 @ f.py:1\n"
    => with |c: Vec<String>| assert_eq!(c[2], "two values", "{c:?}"); "received")]
#[test_case("aten::softmax(self=%0, dim=0, dtype=none) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a softmax of each piece")]
fn where_the_cells_are(lines: &str) -> Vec<String> {
    cells(lines)
}

/// A write to one tensor, and what another one with the same memory is then.
#[test_case("aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%1, other=2) -> %1 @ f.py:2\n" => (true, true); "the first tensor")]
#[test_case("aten::detach(self=%1) -> %2:float32[4,4]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (true, true); "a detached one")]
#[test_case("aten::slice(self=%1, dim=0, start=0, end=2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (false, true); "some rows")]
#[test_case("aten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::t(self=%1) -> %2:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (false, true); "one of the same shape with its rows as columns")]
#[test_case("aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::normal_(self=!%1) -> %1 @ f.py:2\n" => (false, true); "random numbers")]
fn a_write(lines: &str) -> (bool, bool) {
    let before = "aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\n";
    let of = |lines: &str| run(both(&format!("input y %1:float32[4,4]&1 at [0,0]\n{lines}result %9 @ f.py:9\nfinished\n")), &nobody).steps[0].last().unwrap().makes[0].cells.clone();
    (of(lines).is_ok(), of(lines) != of(before))
}

fn logs(folder: &str) -> Vec<(String, String)> {
    let at = |r: usize| format!("{}/../../../examples/{folder}/rank{r}.log", env!("CARGO_MANIFEST_DIR"));
    [0, 1].map(|r| (at(r), std::fs::read_to_string(at(r)).unwrap())).into()
}

/// The runs in the repository. Those of `llama-mlp` do not say which cells the ranks have, so all of them look right without the saved cells.
#[test_case("followed/right" => 0)]
#[test_case("followed/twice" => 1)]
#[test_case("llama-mlp/logs/right" => 0)]
#[test_case("llama-mlp/logs/no-reduce" => 0)]
#[test_case("llama-mlp/logs/first-half" => 0)]
#[test_case("decayed-sum/logs/right" => 0)]
#[test_case("decayed-sum/logs/no-reduce" => 0)]
fn the_examples(folder: &str) -> usize {
    let s = seen(&logs(folder), &nobody).unwrap();
    assert!(s.steps.iter().all(|r| r.len() > 3) && !s.unsaid.is_empty());
    s.found.len()
}
