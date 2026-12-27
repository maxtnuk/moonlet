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

#[test_case(SYSTEM, "examples/followed/right", 1, "matches, if the inputs have the cells that the run says\n", "\n  note: the cells of the inputs were not compared. --inputs does that"; "matches with a condition")]
#[test_case(SYSTEM, "examples/followed/twice", 1, "different\n", "rank 0 1, matmul.py:27: all_reduce of y, which every rank has whole"; "different")]
#[test_case("examples/matmul-4-cores.system.moonlet", "examples/followed/right", 1, "unclear\n", "4 devices, and the recording is of 2 ranks"; "another number of devices")]
#[test_case("examples/matmul-2-chips-broken.system.moonlet", "examples/followed/right", 1, "unclear\n", "2 violations, so its types say nothing"; "violations")]
#[test_case(SYSTEM, "examples/followed", 2, "", "ends in .rec\n  help: there are recordings in "; "no recording")]
#[test_case(SYSTEM, "examples/nothing", 2, "", "examples/nothing\n  help: run the PyTorch program first"; "no such folder")]
fn answers(system: &str, logs: &str, code: i32, first: &str, says: &str) {
    let (c, out, err) = moonlet(&["follow", &example(system), &example(logs)]);
    assert!(c == code && out.starts_with(first) && (out.clone() + &err).contains(says), "{c} {out} {err}");
}

/// Another folder that is called a recording, and one of an older version.
#[test_case("device0/recording.txt", "", "is a recording of moonlet run, and not of a PyTorch program\n  help: give it to moonlet run --device <number> --replay"; "of moonlet run")]
#[test_case("rank0.log", "moonlet log 1\nrank 0 of 2\n", "in an older format, which began with `moonlet log 1`\n  help: record the program again"; "an older one")]
fn no_recording_of_now(file: &str, text: &str, says: &str) {
    let to = folder(&format!("follow-no-recording-{}", text.len()));
    std::fs::create_dir_all(to.join(file).parent().unwrap()).unwrap();
    std::fs::write(to.join(file), text).unwrap();
    let folder = to.display().to_string();
    for args in [vec!["follow", &example(SYSTEM), &folder], vec!["show", &folder, "--html", "x.html"]] {
        let (code, out, err) = moonlet(&args);
        assert!(code == 2 && out.is_empty() && err.contains(says), "{args:?}: {code} {out} {err}");
    }
}

/// The right run, whose result goes through operations that no rule knows: `relu(y) - relu(-y)` is `y`.
#[test_case("follow-equal", "sub", true, "looks equal, for a few random inputs, which is no proof: a very small eps would not show\n", &["the cells of the inputs were not compared. --inputs does that"]; "the same numbers")]
#[test_case("follow-equal-unsaid", "sub", false, "looks equal, for a few random inputs", &["the run does not say which cells of W each rank has, and they are taken for those of the plan. --inputs compares them"]; "the same numbers, if it has the cells of the system")]
#[test_case("follow-other", "add", true, "different\n", &[]; "other numbers")]
fn a_result_that_is_not_understood(name: &str, last: &str, said: bool, first: &str, notes: &[&str]) {
    let to = folder(name);
    for rank in 0..2 {
        let log = std::fs::read_to_string(example(&format!("examples/followed/right/rank{rank}.rec"))).unwrap();
        let line = |l: &str| if !said && l.starts_with("input W ") { l.split(" at ").next().unwrap().to_string() } else { l.to_string() };
        let log = log.lines().map(line).collect::<Vec<_>>().join("\n") + "\n";
        let (before, result) = log.split_once("\nresult ").unwrap();
        let (y, rest) = result.split_once(' ').unwrap();
        let ty = before.split_once(&format!("{y}:")).unwrap().1.split_once('&').unwrap().0;
        let ops = format!("aten::neg(self={y}) -> %91:{ty}&91 @ f.py:1\naten::relu(self=%91) -> %92:{ty}&92 @ f.py:1\naten::relu(self={y}) -> %93:{ty}&93 @ f.py:1\naten::{last}(self=%93, other=%92, alpha=1) -> %94:{ty}&94 @ f.py:1");
        std::fs::write(to.join(format!("rank{rank}.rec")), format!("{before}\n{ops}\nresult %94 {rest}")).unwrap();
    }
    let (code, out, err) = moonlet(&["follow", &example(SYSTEM), &to.display().to_string()]);
    let found: Vec<&str> = out.lines().filter_map(|l| l.strip_prefix("  note: ")).collect();
    assert!(code == 1 && out.starts_with(first) && found == notes, "{code} {out} {err}");
}

/// The times of a run are for the page, and say nothing of what it computes.
#[test]
fn a_trace_next_to_the_logs_is_not_read() {
    let to = folder("follow-trace");
    for rank in 0..2 {
        std::fs::copy(example(&format!("examples/followed/right/rank{rank}.rec")), to.join(format!("rank{rank}.rec"))).unwrap();
        std::fs::write(to.join(format!("rank{rank}.trace.json")), "no trace").unwrap();
    }
    let answer = |logs: &str| moonlet(&["follow", &example(SYSTEM), logs]);
    assert_eq!(answer(&to.display().to_string()), answer(&example("examples/followed/right")));
}

/// A folder with the right recording and the cells of every rank, which are cut from the whole inputs. `change` is a file and the cell to change in it.
fn with_cells(name: &str, change: Option<(&str, usize)>) -> String {
    with_logs(name, change, |log| log)
}

fn with_logs(name: &str, change: Option<(&str, usize)>, of: impl Fn(String) -> String) -> String {
    let to = folder(name);
    let (x, w) = (whole("x", &[8, 4]), whole("W", &[4, 16]));
    for rank in 0..2 {
        let log = std::fs::read_to_string(example(&format!("examples/followed/right/rank{rank}.rec"))).unwrap();
        std::fs::write(to.join(format!("rank{rank}.rec")), of(log)).unwrap();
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
    assert!(code == 1 && out.starts_with("unclear\n  rank 0: did not write the cells of x. Recorder(folder, cells=True) does that\n"), "{out}");
}

/// The run does not say which cells `W` has, so that is a condition of the answer until the cells are compared.
#[test]
fn a_piece_that_is_not_said() {
    let unsaid = |log: String| log.lines().map(|l| if l.starts_with("input W ") { l.split(" at ").next().unwrap() } else { l }.to_string() + "\n").collect();
    let inputs = example("examples/matmul-2-chips.inputs");
    let right = with_logs("follow-unsaid", None, unsaid);
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &right]);
    let taken = "matches, if the inputs have the cells that the plan says\n  note: the run does not say which cells of W each rank has, and they are taken for those of the plan. --inputs compares them\n";
    assert_eq!((code, &out[..]), (1, taken));
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &right, "--inputs", &inputs]);
    assert_eq!((code, &out[..]), (0, "matches\n"));
    let wrong = with_logs("follow-unsaid-wrong", Some(("rank1.W.npy", 19)), unsaid);
    let (code, out, _) = moonlet(&["follow", &example(SYSTEM), &wrong, "--inputs", &inputs]);
    assert!(code == 1 && out.starts_with("different\n  rank 1: 1 of 32 cells of W are not those of "), "{out}");
}

/// A function stands for an instruction. That is a condition of the answer, also if the cells of the inputs are compared.
#[test]
fn a_function_that_is_not_compared() {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nop rule q{*, tok} → {*, tok}\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:4} f32 ^\n  chip:e1: rule x[tok] tok=tok → y : {tok:4} f32 ^  after(chip:ld1)\n  return y\n";
    let log = "moonlet recording 1\nrank 0 of 1\nop rule f g.py:1\ninput x %0:float32[4]&0 at [0]\ncall 0 op::rule(q=%0, n=3) @ f.py:1\naten::exp(self=%0) -> %1:float32[4]&1 @ g.py:1\ncalled 0 -> %1\nresult %1\nfinished\n";
    let (f32s, logs, inputs) = (Format::standard("f32"), dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    std::fs::write(logs.join("rank0.rec"), log).unwrap();
    let x = Tensor::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    [logs.join("rank0.x.npy"), inputs.join("x.npy")].iter().for_each(|f| npy::write(f, &x, &f32s).unwrap());
    let (code, out, _) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs)]);
    assert!(code == 1 && out.starts_with("matches, if the inputs have the cells that the run says, and rule is what f computes\n"), "{out}");
    let (code, out, _) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    let note = "  note: the inside of f (g.py:1) was not compared. It was called with q[tok], n=3, and gave [tok]\n";
    assert_eq!((code, out), (1, format!("matches, if rule is what f computes\n{note}")));
}

/// A run that takes row 3 as an int. `named`: its recording has the input `ids` too. `row` is the number in the files of `ids`, and `at` says where these are.
#[test_case(true, "both", 3 => "unclear"; "the same row")]
#[test_case(true, "both", 2 => "different"; "another row")]
#[test_case(true, "logs", 3 => "unclear"; "the same row in the cells of the recording")]
#[test_case(true, "logs", 2 => "different"; "another row in the cells of the recording")]
#[test_case(true, "", 2 => "unclear"; "no cells")]
#[test_case(false, "both", 3 => "unclear"; "the same row without the input")]
#[test_case(false, "both", 2 => "different"; "another row without the input")]
#[test_case(false, "", 2 => "unclear"; "nothing is known of the input")]
fn a_row_as_an_int(named: bool, at: &str, row: usize) -> String {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load ids ← ext → ids : {tok:1} i32 ^\n  chip:ld2: load t ← ext → t : {v:5, h:4} f32 ^\n  chip:e1: lookup t[v, h], ids[tok] axis=v → y : {tok:1, h:4} f32 ^  after(chip:ld1, chip:ld2)\n  return y\n";
    let ids = if named { "input ids %1:int64[1]&1 at [0]\naten::ge(self=%1, other=0) -> %2:bool[1]&2 @ f.py:1\n" } else { "" };
    let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput t %0:float32[5,4]&0 at [0,0]\n{ids}aten::slice(self=%0, dim=0, start=3, end=4, step=1) -> %3:float32[1,4]&0 @ f.py:1\nresult %3 @ f.py:2\nfinished\n");
    let (logs, inputs) = (dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    std::fs::write(logs.join("rank0.rec"), log).unwrap();
    let t = Tensor::new(vec![5, 4], (0..20).map(|k| k as f64).collect());
    let ids = Tensor::new(vec![1], vec![row as f64]);
    for (to, before) in [(&logs, "rank0."), (&inputs, "")].into_iter().take(if at.is_empty() { 0 } else { 2 }) {
        npy::write(&to.join(format!("{before}t.npy")), &t, &Format::standard("f32")).unwrap();
        npy::write(&to.join(format!("{before}ids.npy")), &ids, &Format::standard("i32")).unwrap();
    }
    let plan = dir.join("s.system.moonlet");
    let given = ["follow", s(&plan), s(&logs), "--inputs", s(&inputs)];
    let (_, out, err) = moonlet(if at == "both" { &given } else { &given[..3] });
    assert_eq!(err, "");
    out.lines().next().unwrap().into()
}

/// The ranks have 3 rows of 5, and the second one a row of padding after them.
#[test_case(5, None => (0, "matches\n".into()); "a file without padding")]
#[test_case(6, None => (0, "matches\n".into()); "a file with padding")]
#[test_case(5, Some(0) => (1, "different\n  rank 1: 1 of 12 cells of x are not those of FILE: at [tok 3, h 0] 0.5 and not 13\n".into()); "another cell")]
#[test_case(5, Some(8) => (1, "different\n  rank 1: 1 of 12 cells of x are not those of FILE: at [tok 5, h 0] 0.5 and not 0\n".into()); "padding that is not 0")]
fn ranks_with_padding(rows: usize, changed: Option<usize>) -> (i32, String) {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:5, h:4} f32 ^\n  chip:pd1: pad x axis=tok 5→6 → x.s : {tok:5▹6/chip, h:4} f32  after(chip:ld1)\n  chip:e1: scale x.s[tok/chip, h] by=0.5 → y : {tok:5▹6/chip, h:4} f32  after(chip:pd1)\n  return y\n";
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    let (f32s, logs, inputs) = (Format::standard("f32"), dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let cell = |k: usize| if k < 20 { k as f64 + 1.0 } else { 0.0 };
    for rank in [0, 1] {
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\ninput x %0:float32[3,4]&0\naten::mul(self=%0, other=0.5) -> %1:float32[3,4]&1 @ f.py:1\nresult %1 @ f.py:2\nfinished\n");
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
        let mut had = Tensor::new(vec![3, 4], (0..12).map(|k| cell(12 * rank + k)).collect());
        changed.iter().filter(|_| rank == 1).for_each(|k| had.data_mut()[*k] = 0.5);
        npy::write(&logs.join(format!("rank{rank}.x.npy")), &had, &f32s).unwrap();
    }
    npy::write(&inputs.join("x.npy"), &Tensor::new(vec![rows, 4], (0..4 * rows).map(cell).collect()), &f32s).unwrap();
    let (code, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    assert_eq!(err, "");
    (code, out.replace(s(&inputs.join("x.npy")), "FILE"))
}

/// Rank 0 hands out all of an input that the system divides. What rank 0 had is compared with the file, also the cells that it does not keep.
#[test_case(true, None => (0, "matches".into()); "the cells of the file")]
#[test_case(true, Some(7) => (1, "different".into()); "another cell in the piece of rank 1")]
#[test_case(false, None => (1, "unclear".into()); "no cells")]
fn an_input_that_rank_0_hands_out(cells: bool, changed: Option<usize>) -> (i32, String) {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:4/chip, h:2} f32\n  chip:e1: scale x[tok/chip, h] by=0.5 → y : {tok:4/chip, h:2} f32  after(chip:ld1)\n  return y\n";
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    let (f32s, logs, inputs) = (Format::standard("f32"), dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let mut x = Tensor::new(vec![4, 2], (1..=8).map(f64::from).collect());
    npy::write(&inputs.join("x.npy"), &x, &f32s).unwrap();
    for rank in [0, 1] {
        let has = if rank == 0 { "input x %0:float32[4,2]&0 at [0,0]" } else { "aten::zeros(size=[4, 2], dtype=none) -> %0:float32[4,2]&0 @ f.py:1" };
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\n{has}\nbegin 0 c10d::broadcast_(tensors=[%0], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:2\nwaited 0\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %1:float32[2,2]&0 @ f.py:3\naten::mul(self=%1, other=0.5) -> %2:float32[2,2]&2 @ f.py:4\nresult %2 @ f.py:5\nfinished\n", 2 * rank, 2 * rank + 2);
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
    }
    changed.iter().for_each(|k| x.data_mut()[*k] = 0.5);
    if cells {
        npy::write(&logs.join("rank0.x.npy"), &x, &f32s).unwrap();
    }
    let (code, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    assert_eq!(err, "");
    (code, out.lines().next().unwrap().into())
}

/// Every rank reads all of an input and cuts its piece. All that each of them read is compared.
#[test_case(None => (0, "matches".into()); "the cells of the file")]
#[test_case(Some(6) => (1, "different".into()); "another cell in the piece of rank 1")]
#[test_case(Some(0) => (1, "different".into()); "another cell that rank 1 does not keep")]
fn an_input_that_every_rank_reads(changed: Option<usize>) -> (i32, String) {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:4/chip, h:2} f32\n  chip:e1: scale x[tok/chip, h] by=0.5 → y : {tok:4/chip, h:2} f32  after(chip:ld1)\n  return y\n";
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    let (f32s, logs, inputs) = (Format::standard("f32"), dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let mut x = Tensor::new(vec![4, 2], (1..=8).map(f64::from).collect());
    npy::write(&inputs.join("x.npy"), &x, &f32s).unwrap();
    for rank in [0, 1] {
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\ninput x %0:float32[4,2]&0 at [0,0]\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %1:float32[2,2]&0 @ f.py:1\naten::mul(self=%1, other=0.5) -> %2:float32[2,2]&2 @ f.py:2\nresult %2 @ f.py:3\nfinished\n", 2 * rank, 2 * rank + 2);
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
        changed.iter().filter(|_| rank == 1).for_each(|k| x.data_mut()[*k] = 0.5);
        npy::write(&logs.join(format!("rank{rank}.x.npy")), &x, &f32s).unwrap();
    }
    let (code, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    assert_eq!(err, "");
    (code, out.lines().next().unwrap().into())
}

/// The file of an input can have the padding of a result, as for `moonlet run`. The ranks have the cells without it.
#[test_case(&[5, 4], None, None => (0, "matches\n".into()); "without padding")]
#[test_case(&[6, 4], None, None => (0, "matches\n".into()); "with padding")]
#[test_case(&[6, 4], None, Some(7) => (1, "different\n  rank 1: 1 of 20 cells of x are not those of FILE: at [tok 1, h 3] 0.5 and not 8\n".into()); "another cell of a rank")]
#[test_case(&[6, 4], Some(23), None => (2, "FILE: axis 0 has 6 cells, and those after the first 5 are padding, which must be 0, but one is 9".into()); "padding that is not 0")]
#[test_case(&[8, 4], None, None => (2, "FILE: the shape is [8, 4], the program needs [5, 4]".into()); "more than the system adds")]
#[test_case(&[5, 5], None, None => (2, "FILE: the shape is [5, 5], the program needs [5, 4]".into()); "another axis")]
fn a_file_with_padding(shape: &[usize], filled: Option<usize>, changed: Option<usize>) -> (i32, String) {
    let dir = folder(&this_test());
    let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:5, h:4} f32 ^\n  chip:pd1: pad x axis=tok 5→6 → x.s : {tok:5▹6/chip, h:4} f32  after(chip:ld1)\n  chip:s1: softmax x.s[tok/chip, h] over=h → y : {tok:5▹6/chip, h:4} f32  after(chip:pd1)\n  return y\n";
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    let (f32s, logs, inputs) = (Format::standard("f32"), dir.join("logs"), dir.join("in"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let x = Tensor::new(vec![5, 4], (1..=20).map(f64::from).collect());
    for (rank, start, end, rows) in [(0, 0, 3, 3), (1, 3, 6, 2)] {
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\ninput x %0:float32[5,4]&0 at [0,0]\naten::slice(self=%0, dim=0, start={start}, end={end}, step=1) -> %1:float32[{rows},4]&0 @ f.py:1\naten::_softmax(self=%1, dim=-1, half_to_float=false) -> %2:float32[{rows},4]&1 @ f.py:2\nresult %2 @ f.py:3\nfinished\n");
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
        let mut had = x.clone();
        changed.iter().filter(|_| rank == 1).for_each(|k| had.data_mut()[*k] = 0.5);
        npy::write(&logs.join(format!("rank{rank}.x.npy")), &had, &f32s).unwrap();
    }
    let mut file = Tensor::full(shape.to_vec(), 0.0);
    if shape[1] == 4 {
        file.put(&[0, 0], &x);
    }
    filled.iter().for_each(|k| file.data_mut()[*k] = 9.0);
    npy::write(&inputs.join("x.npy"), &file, &f32s).unwrap();
    let (code, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    let said = if code == 2 { err.trim_end().trim_start_matches("moonlet: ").to_string() } else { out };
    (code, said.replace(s(&inputs.join("x.npy")), "FILE"))
}
