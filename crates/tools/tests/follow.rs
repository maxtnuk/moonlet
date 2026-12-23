//! `moonlet follow`: what it prints, and its exit code. What it finds is tested in `moonlet-follow`.

mod common;

use common::*;
use moonlet_runtime::{npy, Format, Tensor};
use std::path::Path;
use test_case::test_case;

const SYSTEM: &str = "examples/matmul-2-chips.system.moonlet";

fn example(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(name).display().to_string()
}

#[test_case(SYSTEM, "examples/followed/right", 0, "matches, if ", ""; "matches")]
#[test_case(SYSTEM, "examples/followed/twice", 1, "different\n", "rank 0 1, matmul.py:27: all_reduce of y, which every rank has whole"; "different")]
#[test_case("examples/matmul-4-cores.system.moonlet", "examples/followed/right", 1, "unclear\n", "4 devices, and there are logs of 2 ranks"; "another number of devices")]
#[test_case("examples/matmul-2-chips-broken.system.moonlet", "examples/followed/right", 1, "unclear\n", "2 violations, so its types say nothing"; "violations")]
#[test_case(SYSTEM, "examples/followed", 2, "", "ends in .log. A program writes one for each rank"; "no logs")]
#[test_case(SYSTEM, "examples/nothing", 2, "", "examples/nothing"; "no such folder")]
fn answers(system: &str, logs: &str, code: i32, first: &str, says: &str) {
    let (c, out, err) = moonlet(&["follow", &example(system), &example(logs)]);
    assert!(c == code && out.starts_with(first) && (out.clone() + &err).contains(says), "{c} {out} {err}");
}

/// The right run, whose result goes through operations that no rule knows: `relu(y) - relu(-y)` is `y`.
#[test_case("follow-equal", "sub", true, "looks equal, for a few random inputs, which is no proof: a very small eps would not show\n", ""; "the same numbers")]
#[test_case("follow-equal-unsaid", "sub", false, "looks equal, for a few random inputs", "  note: the run does not say which cells of W each rank has"; "the same numbers, if it has the cells of the system")]
#[test_case("follow-other", "add", true, "different\n", ""; "other numbers")]
fn a_result_that_is_not_understood(name: &str, last: &str, said: bool, first: &str, note: &str) {
    let to = folder(name);
    for rank in 0..2 {
        let log = std::fs::read_to_string(example(&format!("examples/followed/right/rank{rank}.log"))).unwrap();
        let line = |l: &str| if !said && l.starts_with("input W ") { l.split(" at ").next().unwrap().to_string() } else { l.to_string() };
        let log = log.lines().map(line).collect::<Vec<_>>().join("\n") + "\n";
        let (before, result) = log.split_once("\nresult ").unwrap();
        let (y, rest) = result.split_once(' ').unwrap();
        let ty = before.split_once(&format!("{y}:")).unwrap().1.split_once('&').unwrap().0;
        let ops = format!("aten::neg(self={y}) -> %91:{ty}&91 @ f.py:1\naten::relu(self=%91) -> %92:{ty}&92 @ f.py:1\naten::relu(self={y}) -> %93:{ty}&93 @ f.py:1\naten::{last}(self=%93, other=%92, alpha=1) -> %94:{ty}&94 @ f.py:1");
        std::fs::write(to.join(format!("rank{rank}.log")), format!("{before}\n{ops}\nresult %94 {rest}")).unwrap();
    }
    let (code, out, err) = moonlet(&["follow", &example(SYSTEM), &to.display().to_string()]);
    assert!(code == 1 && out.starts_with(first) && out.contains(note) && said != out.contains("note: "), "{code} {out} {err}");
}

/// The logs of the right run, with the cells of every rank from the whole inputs, of which one is changed.
fn with_cells(name: &str, change: Option<(&str, usize)>) -> String {
    with_logs(name, change, |log| log)
}

fn with_logs(name: &str, change: Option<(&str, usize)>, of: impl Fn(String) -> String) -> String {
    let to = folder(name);
    let (x, w) = (whole("x", &[8, 4]), whole("W", &[4, 16]));
    for rank in 0..2 {
        let log = std::fs::read_to_string(example(&format!("examples/followed/right/rank{rank}.log"))).unwrap();
        std::fs::write(to.join(format!("rank{rank}.log")), of(log)).unwrap();
        let mine = 2 * rank..2 * rank + 2;
        for (input, piece) in [("x", x.block(&[0..8, mine.clone()])), ("W", w.block(&[mine.clone(), 0..16]))] {
            let (mut piece, file) = (piece, format!("rank{rank}.{input}.npy"));
            if let Some((_, cell)) = change.filter(|(f, _)| *f == file) {
                piece.data_mut()[cell] = 0.5;
            }
            npy::write(&to.join(file), &piece, &Format::standard("f64")).unwrap();
        }
    }
    to.display().to_string()
}

fn whole(name: &str, shape: &[usize]) -> Tensor {
    npy::read(&Path::new(&example("examples/matmul-2-chips.inputs")).join(format!("{name}.npy")), shape, &Format::standard("f64")).unwrap()
}

#[test_case("follow-cells", None, 0, "matches\n"; "the cells of the files")]
#[test_case("follow-one-cell", Some(("rank1.W.npy", 19)), 1, "different\n  rank 1: 1 of 32 cells of W are not those of "; "another cell")]
fn cells(name: &str, change: Option<(&str, usize)>, code: i32, first: &str) {
    let (c, out, err) = moonlet(&["follow", &example(SYSTEM), &with_cells(name, change), "--inputs", &example("examples/matmul-2-chips.inputs")]);
    assert!(c == code && out.starts_with(first) && (code == 0 || out.contains("at [hidden 3, ffn 3] 0.5 and not ")), "{c} {out} {err}");
}

#[test]
fn cells_that_were_not_written() {
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &example("examples/followed/right"), "--inputs", &example("examples/matmul-2-chips.inputs")]);
    assert!(code == 1 && out.starts_with("unclear\n  rank 0: did not write the cells of x. Log(folder, cells=True) does that\n"), "{out}");
}

/// Nobody says which cells `W` has, so that is a condition of the answer until the cells are compared.
#[test]
fn a_piece_that_is_not_said() {
    let unsaid = |log: String| log.lines().map(|l| if l.starts_with("input W ") { l.split(" at ").next().unwrap() } else { l }.to_string() + "\n").collect();
    let inputs = example("examples/matmul-2-chips.inputs");
    let right = with_logs("follow-unsaid", None, unsaid);
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &right]);
    let taken = "matches, if the inputs have the cells that the system says\n  note: the run does not say which cells of W each rank has, and they are taken for those of the system. --inputs compares them\n";
    assert_eq!((code, &out[..]), (0, taken));
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &right, "--inputs", &inputs]);
    assert_eq!((code, &out[..]), (0, "matches\n"));
    let wrong = with_logs("follow-unsaid-wrong", Some(("rank1.W.npy", 19)), unsaid);
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &wrong, "--inputs", &inputs]);
    assert!(code == 1 && out.starts_with("different\n  rank 1: 1 of 32 cells of W are not those of "), "{out}");
}
