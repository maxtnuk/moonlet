use super::*;
use test_case::test_case;

const HEAD: &str = "c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=false, config=none) group 0 [0,1]";
const MM: &str = "aten::mm(self=%0, mat2=%1) -> %2:float32[8,16]&2 @ f.py:3\n";

pub(super) fn run(texts: Vec<String>, saved: Saved) -> Seen {
    let n = texts.len();
    let logs: Vec<_> = texts.into_iter().enumerate().map(|(r, t)| (format!("rank{r}"), format!("moonlet recording 1\nrank {r} of {n}\n{t}"))).collect();
    seen(&logs, saved).unwrap()
}

pub(super) fn nobody(_: &str, _: usize, _: usize) -> Option<bool> {
    None
}

/// Both ranks do the same. Where FROM stands, rank 1 has the second half of what has 4 cells, which ends at `FROM+2`.
pub(super) fn both(text: &str) -> Vec<String> {
    let of = |r: usize| [("FROM", 2 * r), ("OTHER", 2 - 2 * r), ("PEER", 1 - r), ("RANK", r)];
    (0..2).map(|r| of(r).iter().fold(text.to_string(), |t, (name, n)| t.replace(&format!("{name}+2"), &(n + 2).to_string()).replace(name, &n.to_string()))).collect()
}

pub(super) fn found(s: &Seen) -> Vec<String> {
    s.found.iter().map(|f| f.to_string()).collect()
}

fn product(x: &str, w: &str, rest: &str) -> Vec<String> {
    both(&format!(r#"input x %0:float32[8,2]&0{x}
input W %1:float32[2,16]&1{w}
{MM}{rest}result %2 @ f.py:9
finished
"#))
}

fn reduce(work: usize, how: &str) -> String {
    format!("begin {work} {HEAD} reduce {how} @ f.py:{}\nbegan {work} -> [[%2], ?Work]\nwaited {work}\n", 4 + work)
}

const X: &str = " at [0,FROM]";
const W: &str = " at [FROM,0]";
const TWICE: &str = "f.py:5: `all_reduce` adds 2 copies of the same cells, so its result is 2 times what one rank gave (rank 0 1), if the pieces of `W` and `x` begin where the recording says";

const AGAIN: &str = "f.py:5: `all_reduce` adds 2 copies of the same cells, so its result is 2 times what one rank gave (rank 0 1), since all of them have the result of the `all_reduce` at f.py:4";

#[test_case(X, W, &reduce(0, "sum") => Vec::<String>::new(); "right")]
#[test_case(X, W, &(reduce(0, "sum") + &reduce(1, "sum")) => vec![TWICE.to_string()]; "added up twice")]
#[test_case(X, W, &(reduce(0, "sum") + &reduce(1, "avg")) => Vec::<String>::new(); "the mean of the same is the same")]
#[test_case("", "", &reduce(0, "sum") => Vec::<String>::new(); "nothing says which cells they have")]
#[test_case("", "", &(reduce(0, "sum") + &reduce(1, "sum")) => vec![AGAIN.to_string()]; "all have the result whatever they had")]
#[test_case("", "", &(reduce(0, "sum") + "aten::silu_(self=!%2) -> %2 @ f.py:8\n" + &reduce(1, "max")) => Vec::<String>::new(); "the largest of the same")]
#[test_case(X, "", &reduce(0, "sum") => Vec::<String>::new(); "one input is not said")]
#[test_case(" at [0,0]", " at [0,0]", &reduce(0, "sum") => vec!["f.py:4: `all_reduce` adds 2 copies of the same cells, so its result is 2 times what one rank gave (rank 0 1), if the pieces of `W` and `x` begin where the recording says".to_string()]; "both have the first half")]
#[test_case(X, W, "" => vec!["the results are the parts of one sum, and nothing adds them up (rank 0 1), if the pieces of `W` and `x` begin where the recording says".to_string()]; "not added up")]
#[test_case(" at [0,0]", " at [0,0]", "" => Vec::<String>::new(); "each has the whole result")]
#[test_case(" at [0,0] of [8,4]", " at [0,0] of [4,16]", "" => Vec::<String>::new(); "the same part of a sum twice")]
#[test_case(X, " at [OTHER,0]", &reduce(0, "sum") => Vec::<String>::new(); "cells that do not go together")]
fn a_product(x: &str, w: &str, rest: &str) -> Vec<String> {
    found(&run(product(x, w, rest), &nobody))
}

/// The saved cells of each input: the same on both ranks, others, or none.
#[test_case(Some(true), Some(true) => with |f: Vec<String>| assert!(f.len() == 1 && f[0].ends_with(", since the ranks saved the same cells of `W` and `x`"), "{f:?}"); "all the same")]
#[test_case(Some(true), Some(false) => Vec::<String>::new(); "another W")]
#[test_case(Some(true), None => Vec::<String>::new(); "W is not saved")]
fn saved_cells(x: Option<bool>, w: Option<bool>) -> Vec<String> {
    found(&run(product("", "", &reduce(0, "sum")), &|name, _, _| if name == "x" { x } else { w }))
}

#[test_case(" at [0,0]", Some(false) => 1; "others than the recording says")]
#[test_case(" at [0,0]", Some(true) => 0; "as the recording says")]
#[test_case(X, Some(false) => 0; "two pieces")]
fn a_place_that_is_wrong(at: &str, same: Option<bool>) -> usize {
    let s = run(both(&format!("input x %0:float32[8,2]&0{at}\nfinished\n")), &|_, _, _| same);
    s.found.iter().filter(|f| f.text.contains("the saved cells are not the same")).count()
}

#[test_case("" => "which cells of `x` rank 0 1 has: `rec.input(…, start=, whole=)` says it"; "no start")]
#[test_case(" at [FROM,0]" => "how large `x` is: taken for [4, 3], which all ranks have together"; "no whole")]
#[test_case(" at [PEER,0]" => "what the whole `x` is, of which the ranks have pieces of several sizes, or with cells between them"; "cells between")]
#[test_case(" at [FROM,0] of [4,3]" => ""; "all is said")]
fn what_is_left_open(at: &str) -> String {
    run(both(&format!("input x %0:float32[2,3]&0{at}\nfinished\n")), &nobody).unsaid.join("; ")
}

#[test]
fn many_inputs_without_a_start_are_one_sentence() {
    let inputs: String = (0..7).map(|k| format!("input w{k} %{k}:float32[2]&{k}\n")).collect();
    let said = run(both(&format!("{inputs}finished\n")), &nobody).unsaid;
    assert_eq!(said, ["which cells of `w0`, `w1`, `w2`, `w3`, `w4` and 2 more rank 0 1 has: `rec.input(…, start=, whole=)` says it"]);
}

const ASYNC: &str = "begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=true, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\n";

#[test_case("aten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\nwaited 0\n" => vec!["f.py:5: reads the result of the `all_reduce` at f.py:4 before it waits for it (rank 0 1)".to_string()]; "read too early")]
#[test_case("waited 0\naten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\n" => Vec::<String>::new(); "read after")]
#[test_case("asked 0 is_completed\naten::silu(self=%2) -> %3:float32[8,16]&3 @ f.py:5\nwaited 0\n" => Vec::<String>::new(); "asked in another way")]
#[test_case("aten::view(self=%2, size=[128]) -> %3:float32[128]&2 @ f.py:5\nwaited 0\n" => Vec::<String>::new(); "only another shape")]
#[test_case("aten::add_(self=!%2, other=1, alpha=1) -> %2 @ f.py:5\nwaited 0\n" => with |f: Vec<String>| assert!(f[0].contains("writes to a tensor of the `all_reduce` at f.py:4 before it waits for it"), "{f:?}"); "written too early")]
#[test_case("aten::zero_(self=!%2) -> %2 @ f.py:5\nwaited 0\n" => vec!["f.py:5: writes to a tensor of the `all_reduce` at f.py:4 before it waits for it (rank 0 1)".to_string()]; "written and not read")]
#[test_case("aten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:5\naten::zero_(self=!%3) -> %3 @ f.py:6\nwaited 0\n" => Vec::<String>::new(); "something else meanwhile")]
fn waiting(rest: &str) -> Vec<String> {
    found(&run(product(X, W, &format!("{ASYNC}{rest}")), &nobody))
}

fn gather(at: &str, group: &str) -> Vec<String> {
    both(&format!(r#"input x %0:float32[2,3]&0 at {at}
begin 0 c10d::_allgather_base_(output_tensor=%1:float32[4,3]&1, input_tensor=%0, async_op=false, config=none) group 0 {group} @ f.py:4
began 0 -> [%1, ?Work]
waited 0
result %1 @ f.py:9
finished
"#))
}

#[test_case("[FROM,0]", "[0,1]" => Vec::<String>::new(); "in order")]
#[test_case("[PEER,0]", "[0,1]" => Vec::<String>::new(); "cells that no piece begins at")]
#[test_case("[FROM,0]", "[1,0]" => vec!["f.py:4: `all_gather` joins the pieces in the order [1, 0], which is not that of their cells (rank 0 1), if the pieces of `x` begin where the recording says".to_string()]; "in another order")]
#[test_case("[0,0]", "[0,1]" => vec!["f.py:4: `all_gather` joins 2 copies of the same cells (rank 0 1), if the pieces of `x` begin where the recording says".to_string()]; "the same cells")]
fn a_gather(at: &str, group: &str) -> Vec<String> {
    found(&run(gather(at, group), &nobody))
}

#[test]
fn calls_that_do_not_fit() {
    let mut texts = product(X, W, &reduce(0, "sum"));
    assert!(found(&run(texts.clone(), &nobody)).is_empty());
    texts[1] = texts[1].replace("reduce sum", "reduce max");
    assert_eq!(found(&run(texts.clone(), &nobody)), ["calls that do not fit meet: rank 0 has `all_reduce` at f.py:4 (`sum`), rank 1 has `all_reduce` at f.py:4 (`max`) (rank 0 1)"]);
    texts[1] = product(X, W, "").remove(1);
    assert!(found(&run(texts, &nobody)).contains(&"f.py:4: `all_reduce` waits for rank 1, which never comes (rank 0)".to_string()));
}

/// What `%9` is on both ranks: the same value, and where its cells are.
pub(super) fn cells(lines: &str) -> Vec<String> {
    let s = run(both(&format!(r#"input x %0:float32[2,4]&0 at [FROM,0]
input y %1:float32[4,4]&1 at [0,0]
{lines}result %9 @ f.py:9
finished
"#)), &nobody);
    let all: Vec<Result<Cells, String>> = s.steps.iter().map(|r| r.last().unwrap().makes[0].cells.clone()).collect();
    let same = matches!(&all[..], [Ok(a), Ok(b)] if a.value == b.value);
    let show = |c: &Result<Cells, String>| match c {
        Err(e) => e.clone(),
        Ok(c) => c.along.as_ref().filter(|_| c.unplaced.is_none()).map_or("?".into(), |all| all.iter().map(|a| format!("{}/{}", a.start, a.of)).collect::<Vec<_>>().join(" ")) + &c.at.iter().map(|a| format!(" at {}/{}", a.start, a.of)).collect::<String>() + if c.is_part { " part" } else { "" },
    };
    all.iter().map(show).chain([if same { "one value".into() } else { "two values".into() }]).collect()
}

#[test_case("aten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "cell by cell")]
#[test_case("aten::mm(self=%0, mat2=%1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "rows of a product")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "a product with itself")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%0, mat2=%2) -> %9:float32[2,2]&9 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "one value", "{c:?}"); "rows by rows")]
#[test_case("aten::softmax(self=%0, dim=-1, dtype=none) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a softmax of whole rows")]
#[test_case("aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:1\n" => ["0/4 part", "0/4 part", "one value"]; "a sum over what is divided")]
#[test_case("aten::slice(self=%1, dim=0, start=FROM, end=FROM+2, step=1) -> %9:float32[2,4]&1 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "its piece of a whole")]
#[test_case("aten::slice(self=%1, dim=0, start=RANK, end=RANK+2, step=1) -> %9:float32[2,4]&1 @ f.py:1\n" => ["0/4 0/4", "0/2 0/4", "two values"]; "rows that are no piece")]
#[test_case("aten::rand(size=[4]) -> %9:float32[4]&9 @ f.py:1\n" => ["`aten::rand` is not known here", "`aten::rand` is not known here", "two values"]; "random numbers")]
#[test_case("aten::dropout(input=%0, p=0.5, train=true) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "two values"); "dropout")]
#[test_case("aten::select(self=%0, dim=0, index=0) -> %9:float32[4]&0 @ f.py:1\n" => ["0/4 at 0/4", "0/4 at 2/4", "one value"]; "one row, which is another one on each rank")]
#[test_case("aten::slice(self=%1, dim=0, start=FROM, end=FROM+2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "rows with the same rows")]
#[test_case("aten::slice(self=%1, dim=0, start=OTHER, end=OTHER+2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4 at 1/2", "2/4 0/4 at 0/2", "one value"]; "each half with the other half of y")]
#[test_case("input z %5:float32[2,4]&5\naten::add(self=%0, other=%5, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "with rows of which nothing says where they are")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %3:float32[4,4]&3 @ f.py:1\naten::neg(self=%3) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "the negative of a part of a sum")]
#[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %3:float32[4,4]&3 @ f.py:1\naten::silu(self=%3) -> %9:float32[4,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "a silu of a part of a sum")]
#[test_case("torch::numpy(self=%0) -> none @ f.py:1\naten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert!(c[0].contains("another library"), "{c:?}"); "memory that numpy has too")]
#[test_case("begin 0 c10d::allreduce_(tensors=[%1], sparse_indices=none, config=none) group 0 [0,1] reduce sum strides %1=[1,4] @ f.py:1\nbegan 0 -> [[%1], ?Work]\nwaited 0\naten::silu(self=%1) -> %9:float32[4,4]&9 @ f.py:1\n"
    => with |c: Vec<String>| assert!(c[0].contains("not contiguous"), "{c:?}"); "a collective of cells in another order")]
#[test_case("aten::silu(self=%0, generator=?Generator) -> %9:float32[2,4]&9 @ f.py:1\n" => ["`aten::silu` is not known here", "`aten::silu` is not known here", "two values"]; "something that the recording does not show")]
#[test_case("aten::_to_copy(self=%0, dtype=?dtype, memory_format=none) -> %9:float64[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a type that the result shows")]
#[test_case("aten::empty(size=[4]) -> %9:float32[4]&9 @ f.py:1\n" => with |c: Vec<String>| assert!(c[0].contains("nothing was written")); "empty memory")]
#[test_case("aten::empty(size=[4]) -> %9:float32[4]&9 @ f.py:1\naten::zero_(self=!%9) -> %9 @ f.py:1\n" => ["0/4", "0/4", "one value"]; "empty memory with zeros")]
#[test_case("begin 0 c10d::recv_(tensors=[%1], process_group=?ProcessGroup, src=PEER, tag=0) group 0 [0,1] @ f.py:1\nbegan 0 -> ?Work\nwaited 0\naten::silu(self=%1) -> %9:float32[4,4]&9 @ f.py:1\n"
    => with |c: Vec<String>| assert_eq!(c[2], "two values", "{c:?}"); "received")]
#[test_case("aten::softmax(self=%0, dim=0, dtype=none) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "a softmax of each piece")]
#[test_case("input b %5:float32[4]&5 at [0]\naten::addmm(self=%5, mat1=%0, mat2=%1, beta=1, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => ["0/4 0/4", "2/4 0/4", "one value"]; "rows of a product with a bias")]
#[test_case("input w %5:float32[4,2]&5 at [0,FROM]\ninput b %6:float32[2]&6 at [FROM]\naten::addmm(self=%6, mat1=%1, mat2=%5, beta=1, alpha=1) -> %9:float32[4,2]&9 @ f.py:1\n" => ["0/4 0/4", "0/4 2/4", "one value"]; "columns with their own bias")]
#[test_case("input w %5:float32[4,2]&5 at [0,FROM]\ninput b %6:float32[2]&6 at [OTHER]\naten::addmm(self=%6, mat1=%1, mat2=%5, beta=1, alpha=1) -> %9:float32[4,2]&9 @ f.py:1\n" => with |c: Vec<String>| assert_ne!(c[0], "0/4 0/4", "{c:?}"); "columns with the bias of others")]
#[test_case("input b %5:float32[4]&5 at [0]\naten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::addmm(self=%5, mat1=%2, mat2=%0, beta=1, alpha=1) -> %9:float32[4,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "a part of a sum with the whole bias")]
#[test_case("input b %5:float32[4]&5 at [0]\naten::addmm(self=%5, mat1=%0, mat2=%1, beta=RANK, alpha=1) -> %9:float32[2,4]&9 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "two values", "{c:?}"); "another scale on each rank")]
#[test_case("aten::slice(self=%0, dim=1, start=0, end=2, step=1) -> %2:float32[2,2]&0 @ f.py:1\naten::sum(self=%2, dim=[1], keepdim=false, dtype=none) -> %3:float32[2]&3 @ f.py:1\naten::silu(self=%3) -> %9:float32[2]&9 @ f.py:1\n" => ["0/4 at 0/2", "2/4 at 0/2", "one value"]; "a sum over columns that the program chose")]
#[test_case("aten::zeros_like(self=%1) -> %2:float32[4,4]&2 @ f.py:1\naten::t(self=%0) -> %3:float32[4,2]&0 @ f.py:1\naten::mm(self=%3, mat2=%0) -> %4:float32[4,4]&4 @ f.py:1\ninput i %5:int64[4]&5 at [0]\naten::index_add(self=%2, dim=0, index=%5, source=%4, alpha=1) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "parts added to zeros")]
#[test_case("aten::ones_like(self=%1) -> %2:float32[4,4]&2 @ f.py:1\naten::t(self=%0) -> %3:float32[4,2]&0 @ f.py:1\naten::mm(self=%3, mat2=%0) -> %4:float32[4,4]&4 @ f.py:1\ninput i %5:int64[4]&5 at [0]\naten::index_add(self=%2, dim=0, index=%5, source=%4, alpha=1) -> %9:float32[4,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "parts added to ones")]
#[test_case("aten::t(self=%0) -> %3:float32[4,2]&0 @ f.py:1\naten::mm(self=%3, mat2=%0) -> %4:float32[4,4]&4 @ f.py:1\ninput i %5:int64[4]&5 at [0]\naten::index(self=%4, indices=[%5]) -> %9:float32[4,4]&9 @ f.py:1\n" => ["0/4 0/4 part", "0/4 0/4 part", "one value"]; "rows of a part of a sum")]
#[test_case(&format!("aten::select(self=%0, dim=1, index=2) -> %2:float32[2]&0 @ f.py:1\n{}result %42 @ f.py:3\naten::silu(self=%42) -> %9:float32[2]&9 @ f.py:4\n", (2..42).map(|k| format!("aten::add(self=%{k}, other=%{k}, alpha=2) -> %{}:float32[2]&{} @ f.py:2\n", k + 1, k + 1)).collect::<String>()) => ["0/4 at 2/4", "2/4 at 2/4", "one value"]; "40 layers of the same column")]
#[test_case("aten::t(self=%0) -> %3:float32[4,2]&0 @ f.py:1\naten::mm(self=%3, mat2=%0) -> %4:float32[4,4]&4 @ f.py:1\ninput w %6:float32[4,2]&6 at [0,FROM]\naten::t(self=%6) -> %7:float32[2,4]&6 @ f.py:1\naten::mm(self=%6, mat2=%7) -> %8:float32[4,4]&8 @ f.py:1
input i %5:int64[4]&5 at [0]\naten::index_add(self=%4, dim=0, index=%5, source=%8, alpha=1) -> %9:float32[4,4]&9 @ f.py:1\n" => ["?", "?", "two values"]; "parts of two sums")]
fn where_the_cells_are(lines: &str) -> Vec<String> {
    cells(lines)
}

/// A write to one tensor, and what another one with the same memory is then.
#[test_case("aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%1, other=2) -> %1 @ f.py:2\n" => (true, true); "the first tensor")]
#[test_case("aten::detach(self=%1) -> %2:float32[4,4]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (true, true); "a detached one")]
#[test_case("aten::slice(self=%1, dim=0, start=0, end=2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (true, true); "some rows")]
#[test_case("aten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::t(self=%1) -> %2:float32[4,4]&1 @ f.py:1\naten::mul_(self=!%2, other=2) -> %2 @ f.py:2\n" => (true, true); "one of the same shape with its rows as columns")]
#[test_case("aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\naten::normal_(self=!%1) -> %1 @ f.py:2\n" => (false, true); "random numbers")]
fn a_write(lines: &str) -> (bool, bool) {
    let before = "aten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:1\n";
    let of = |lines: &str| run(both(&format!("input y %1:float32[4,4]&1 at [0,0]\n{lines}result %9 @ f.py:9\nfinished\n")), &nobody).steps[0].last().unwrap().makes[0].cells.clone();
    (of(lines).is_ok(), of(lines) != of(before))
}

fn logs(folder: &str) -> Vec<(String, String)> {
    let at = |r: usize| format!("{}/../../../examples/{folder}/rank{r}.rec", env!("CARGO_MANIFEST_DIR"));
    [0, 1].map(|r| (at(r), std::fs::read_to_string(at(r)).unwrap())).into()
}

/// The runs in the repository. Those of `llama-mlp` do not say which cells the ranks have, so all of them look right without the saved cells.
#[test_case("followed/right" => 0)]
#[test_case("followed/twice" => 1)]
#[test_case("llama-mlp/run/right" => 0)]
#[test_case("llama-mlp/run/no-reduce" => 0)]
#[test_case("llama-mlp/run/first-half" => 0)]
#[test_case("decayed-sum/run/right" => 0)]
#[test_case("decayed-sum/run/no-reduce" => 0)]
fn the_examples(folder: &str) -> usize {
    let s = seen(&logs(folder), &nobody).unwrap();
    assert!(s.steps.iter().all(|r| r.len() > 3) && !s.unsaid.is_empty());
    s.found.len()
}

/// Each step of a rank with what it reads: `silu(3.0)` reads the first result of step 3. `~` stands for a view.
fn steps(rest: &str) -> String {
    let s = run(product(X, W, rest), &nobody);
    let show = |s: &Step| {
        let reads: Vec<String> = s.reads.iter().map(|(k, j)| format!("{k}.{j}")).collect();
        let makes: String = s.makes.iter().map(|h| if h.is_view { '~' } else { '.' }).collect();
        format!("{}({}){makes}", s.what.rsplit(':').next().unwrap(), reads.join(" "))
    };
    s.steps[0].iter().map(show).collect::<Vec<_>>().join(" ")
}

const SUM: &str = "begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=false, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\nwaited 0\n";

#[test_case("" => "input x(). input W(). mm(0.0 1.0). result(2.0)~"; "a product")]
#[test_case(SUM => "input x(). input W(). mm(0.0 1.0). allreduce_(2.0). result(3.0)~"; "in place, from the sum on")]
#[test_case("aten::t(self=%2) -> %3:float32[16,8]&2 @ f.py:5\naten::zero_(self=!%2) -> %2 @ f.py:6\naten::silu(self=%3) -> %4:float32[16,8]&4 @ f.py:7\n" => "input x(). input W(). mm(0.0 1.0). t(2.0)~ zero_().~ silu(4.1). result(4.0)~"; "a view of what is overwritten")]
#[test_case("aten::t(self=%2) -> %3:float32[16,8]&2 @ f.py:5\naten::silu(self=%3) -> %4:float32[16,8]&4 @ f.py:7\n" => "input x(). input W(). mm(0.0 1.0). t(2.0)~ silu(3.0). result(2.0)~"; "a view that stays")]
#[test_case("aten::silu(self=%7:float32[2]&7) -> %8:float32[2]&8 @ f.py:5\n" => "input x(). input W(). mm(0.0 1.0). silu(4.0). (). result(2.0)~"; "a tensor from nowhere")]
fn what_each_step_reads(rest: &str) -> String {
    steps(rest)
}

/// The meeting of the collective on both ranks, and how many steps they had begun when they had waited for it.
#[test_case(SUM => vec![(Some(1), Some(4)); 2]; "waited for at once")]
#[test_case("begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=true, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\naten::silu(self=%0) -> %3:float32[8,2]&3 @ f.py:5\nwaited 0\n" => vec![(Some(1), Some(5)); 2]; "after another step")]
#[test_case("begin 0 c10d::allreduce_(tensors=[%2], sparse_indices=none, async_op=true, config=none) group 0 [0,1] reduce sum @ f.py:4\nbegan 0 -> [[%2], ?Work]\n" => vec![(Some(1), None); 2]; "never")]
fn who_meets(rest: &str) -> Vec<(Option<usize>, Option<usize>)> {
    let s = run(product(X, W, rest), &nobody);
    s.steps.iter().flat_map(|r| r.iter().filter_map(|s| s.shared.as_ref())).map(|s| (s.meeting, s.done)).collect()
}

#[test]
fn calls_that_do_not_fit_are_no_meeting() {
    let mut texts = product(X, W, SUM);
    texts[1] = texts[1].replace("reduce sum", "reduce max");
    let s = run(texts, &nobody);
    let shared: Vec<_> = s.steps.iter().flat_map(|r| r.iter().filter_map(|s| s.shared.clone())).map(|s| (s.name, s.meeting)).collect();
    assert_eq!(shared, [("all_reduce sum".to_string(), None), ("all_reduce max".to_string(), None)]);
}

#[test]
fn which_part_of_a_sum() {
    let s = run(product(X, W, ""), &nobody);
    let part = |r: usize| s.steps[r][2].makes[0].cells.as_ref().unwrap().part;
    assert_eq!([part(0), part(1)], [Some((0, 2)), Some((1, 2))]);
}

/// The sum of a tensor that is cut in two along both axes: each rank has another one of 4 parts.
#[test]
fn which_part_of_a_sum_over_two_axes() {
    let log = |r: usize| format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2,2]&0 at [{},{}] of [4,4]
aten::sum(self=%0, dtype=none) -> %1:float32[]&1 @ f.py:1
finished
"#, r / 2 * 2, r % 2 * 2);
    let s = seen(&(0..4).map(|r| (format!("rank{r}.rec"), log(r))).collect::<Vec<_>>(), &nobody).unwrap();
    let mut parts: Vec<_> = s.steps.iter().map(|r| r[1].makes[0].cells.as_ref().unwrap().part).collect();
    parts.sort();
    assert_eq!(parts, [0, 1, 2, 3].map(|k| Some((k, 4))));
}

/// The step of what is found, on both ranks: the line of a page that is marked.
#[test_case(X, W, &(reduce(0, "sum") + &reduce(1, "sum")), None => ["c10d::allreduce_ f.py:5"; 2]; "a collective")]
#[test_case(X, W, "", None => ["result f.py:9"; 2]; "the results")]
#[test_case(" at [0,0]", " at [0,0]", "", Some(false) => ["input W ", "input W ", "input x ", "input x "]; "inputs")]
fn where_it_is(x: &str, w: &str, rest: &str, same: Option<bool>) -> Vec<String> {
    let s = run(product(x, w, rest), &|_, _, _| same);
    let mut all: Vec<_> = s.found.iter().flat_map(|f| &f.steps).map(|(r, k)| &s.steps[*r][*k]).map(|s| format!("{} {}", s.what, s.place)).collect();
    all.sort();
    all
}

#[test_case(&[] => None; "none")]
#[test_case(&["a"] => Some("a".to_string()); "one")]
#[test_case(&["a", "b", "c"] => Some("a, b and c".to_string()); "three")]
#[test_case(&["a", "b", "c", "d", "e", "f", "g"] => Some("a, b, c, d, e and 2 more".to_string()); "many")]
fn names_in_a_sentence(names: &[&str]) -> Option<String> {
    meet::listed(&names.iter().map(|n| n.to_string()).collect::<Vec<_>>())
}

/// Attention over 4 heads, of which each rank has two: 2 cells for each in the queries and keys, and 4 in the values. Where FROM stands, rank `r` has
/// `4 * r`, and `8 * r` for WIDE. OTHER and OPPOSITE are those of the other rank.
const HEADS: &str = "input x %0:float32[6,8]&0 at [0,0] of [6,8] axes tok,hidden
input q %1:float32[8,4]&1 at [0,FROM] of [8,8] axes hidden,hp
input k %2:float32[8,4]&2 at [0,FROM] of [8,8] axes hidden,hp
input v %3:float32[8,8]&3 at [0,WIDE] of [8,16] axes hidden,out
input o %4:float32[8,8]&4 at [WIDE,0] of [16,8] axes out,hidden
aten::mm(self=%0, mat2=%1) -> %5:float32[6,4]&5 @ f.py:1
aten::view(self=%5, size=[6, 2, 2]) -> %6:float32[6,2,2]&5 @ f.py:2
aten::transpose(self=%6, dim0=0, dim1=1) -> %7:float32[2,6,2]&5 @ f.py:3
aten::mm(self=%0, mat2=%2) -> %8:float32[6,4]&8 @ f.py:4
aten::view(self=%8, size=[6, 2, 2]) -> %9:float32[6,2,2]&8 @ f.py:5
aten::permute(self=%9, dims=[1, 2, 0]) -> %10:float32[2,2,6]&8 @ f.py:6
aten::mm(self=%0, mat2=%3) -> %11:float32[6,8]&11 @ f.py:7
aten::view(self=%11, size=[6, 2, 4]) -> %12:float32[6,2,4]&11 @ f.py:8
aten::transpose(self=%12, dim0=0, dim1=1) -> %13:float32[2,6,4]&11 @ f.py:9
aten::bmm(self=%7, mat2=%10) -> %14:float32[2,6,6]&14 @ f.py:10
aten::_softmax(self=%14, dim=-1, half_to_float=false) -> %15:float32[2,6,6]&15 @ f.py:11
aten::bmm(self=%15, mat2=%13) -> %16:float32[2,6,4]&16 @ f.py:12
aten::transpose(self=%16, dim0=0, dim1=1) -> %17:float32[6,2,4]&16 @ f.py:13
aten::reshape(self=%17, shape=[6, 8]) -> %18:float32[6,8]&18 @ f.py:14
aten::mm(self=%18, mat2=%4) -> %19:float32[6,8]&19 @ f.py:15
result %19 @ f.py:16
finished
";

/// What rank 1 has at a line of `HEADS`, such as `hp by 2 2..4 of 4`.
fn at_line(s: &Seen, line: usize) -> Vec<String> {
    let step = s.steps[1].iter().find(|s| s.place == format!("f.py:{line}")).unwrap();
    let c = step.makes[0].cells.as_ref().unwrap();
    assert!(c.unplaced.is_none() && c.at.is_empty(), "{c:?}");
    c.along.as_ref().unwrap().iter().zip(&step.makes[0].shape).map(|(a, n)| format!("{} by {} {}..{} of {}", a.axes.join("·"), a.step, a.start, a.start + n, a.of)).collect()
}

fn heads(change: impl Fn(&str) -> String) -> Seen {
    let text = change(HEADS);
    run([0, 1].map(|r| text.replace("FROM", &(4 * r).to_string()).replace("OTHER", &(4 - 4 * r).to_string()).replace("WIDE", &(8 * r).to_string()).replace("OPPOSITE", &(8 - 8 * r).to_string())).into(), &nobody)
}

#[test_case(2 => ["tok by 1 0..6 of 6", "hp by 2 2..4 of 4", "hp by 1 0..2 of 2"]; "an axis in two")]
#[test_case(12 => ["hp by 2 2..4 of 4", "tok by 1 0..6 of 6", "out by 1 0..4 of 4"]; "the heads of one with what is below those of another")]
#[test_case(14 => ["tok by 1 0..6 of 6", "hp·out by 1 8..16 of 16"]; "both as one dimension")]
#[test_case(15 => ["tok by 1 0..6 of 6", "hidden by 1 0..8 of 8"]; "all heads are summed")]
fn cells_of_heads(line: usize) -> Vec<String> {
    at_line(&heads(str::to_string), line)
}

/// The value that each rank returns, and which part of it.
fn returned(s: &Seen) -> [(usize, Option<(usize, usize)>); 2] {
    [0, 1].map(|r| s.steps[r].last().unwrap().makes[0].cells.as_ref().map(|c| (c.value, c.part)).unwrap())
}

#[test]
fn heads_of_two_ranks_are_parts_of_one_sum() {
    let [a, b] = returned(&heads(str::to_string));
    assert_eq!((a.0, a.1, b.1), (b.0, Some((0, 2)), Some((1, 2))));
}

/// If a rank has `k`, `v` or `o` for the heads of the other rank, nothing may say that its result is a part of that sum.
#[test_case("input k %2:float32[8,4]&2 at [0,FROM]"; "of the keys")]
#[test_case("input v %3:float32[8,8]&3 at [0,WIDE]"; "of the values")]
#[test_case("input o %4:float32[8,8]&4 at [WIDE,0]"; "of the output")]
fn other_heads_are_no_parts(line: &str) {
    let [a, b] = returned(&heads(|t| t.replace(line, &line.replace("FROM", "OTHER").replace("WIDE", "OPPOSITE"))));
    assert!(a.1.is_none() && b.1.is_none(), "{a:?} {b:?}");
}

/// Cells 0, 1, 4, 5, … are in no row.
#[test]
fn a_piece_of_the_last_axis_in_one_dimension() {
    let s = run(both("input x %0:float32[8,2]&0 at [0,FROM] of [8,4]\naten::reshape(self=%0, shape=[16]) -> %1:float32[16]&1 @ f.py:1\nfinished\n"), &nobody);
    assert_eq!([0, 1].map(|r| s.steps[r][1].makes[0].cells.as_ref().unwrap().along.clone()), [None, None]);
}

/// Of each head, rank 0 takes the first cell and rank 1 the second: the heads alone would look the same.
#[test]
fn one_cell_of_each_head() {
    let s = run(both(r#"input x %0:float32[6,4]&0 at [0,0] of [6,4]
aten::view(self=%0, size=[6, 2, 2]) -> %1:float32[6,2,2]&0 @ f.py:1
aten::select(self=%1, dim=2, index=RANK) -> %2:float32[6,2]&0 @ f.py:2
finished
"#), &nobody);
    let [a, b] = [0, 1].map(|r| s.steps[r][2].makes[0].cells.clone().unwrap());
    assert_eq!((a.value, a.along, a.at[0].start), (b.value, b.along, 0));
    assert_eq!(b.at.iter().map(|a| (a.start, a.of, a.step)).collect::<Vec<_>>(), [(1, 2, 1)]);
}

/// Why it is not known where `%9` is in the whole.
#[test_case("input x %9:float32[2,4]&0\n" => "no input says it: `rec.input(\"x\", …, start=, whole=)`"; "an input without a start")]
#[test_case("input x %0:float32[2,4]&0\naten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:1\n" => "no input says it: `rec.input(\"x\", …, start=, whole=)`"; "computed from such an input")]
#[test_case("input x %9:float32[2,4]&0 at [PEER,0]\n" => "the recording does not make clear which cells of `x` the ranks have"; "a start that is no piece")]
#[test_case("input x %0:float32[2,4]&0 at [FROM,0]\naten::tril(self=%0, diagonal=0) -> %1:float32[2,4]&1 @ f.py:1\naten::silu(self=%1) -> %9:float32[2,4]&9 @ f.py:2\n" => "its place in the whole is not known after `aten::tril` at f.py:1"; "an operation that is not followed for pieces")]
#[test_case("input x %0:float32[2,4]&0 at [FROM,0]\nbegin 0 c10d::allreduce_(tensors=[%0], sparse_indices=none, async_op=false, config=none) group 0 [0,1] reduce sum @ f.py:3\nbegan 0 -> [[%0], ?Work]\nwaited 0\naten::silu(self=%0) -> %9:float32[2,4]&9 @ f.py:4\n" => "its place in the whole is not known after `all_reduce` at f.py:3"; "pieces that are added up")]
#[test_case("input x %9:float32[2,4]&0 at [FROM,0]\n" => ""; "known")]
fn why_the_place_is_not_known(lines: &str) -> String {
    let s = run(both(&format!("{lines}result %9 @ f.py:9\nfinished\n")), &nobody);
    s.steps[1].last().unwrap().makes[0].cells.clone().unwrap().unplaced.unwrap_or_default()
}
