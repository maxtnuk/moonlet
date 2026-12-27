//! Lines that each read one entry of an input, such as one layer of the weights of all: `load w[layer:4=0, h] ← ext → w@0`.

mod common;

use common::*;
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, Parts, Start};
use moonlet_runtime::{npy, Format, Tensor};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use test_case::test_case;

const TOP: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n";

/// `x = silu(x · w)`, two on each node, of which layer `l` reads `loads[l]`.
fn layers(loads: [&str; 4]) -> String {
    let mut text = format!("{TOP}  chip:ld9: load x ← ext → x : {{h:8/chip}} f64 @node:0\n");
    let (mut x, mut by) = ("x".to_string(), "chip:ld9".to_string());
    for (l, load) in loads.iter().enumerate() {
        let ty = format!("{{h:8/chip}} f64 @node:{}", l / 2);
        if l == 2 {
            text += &format!("  ib:sd1: send {x} group=node from=0 to=1 → x.in : {ty}  after({by})\n");
            (x, by) = ("x.in".to_string(), "ib:sd1".to_string());
        }
        text += &format!("  chip:ld{l}: load {load} ← ext → w@{l} : {ty}\n  chip:m{l}: mul {x}[h/chip], w@{l}[h/chip] → t@{l} : {ty}  after({by}, chip:ld{l})\n  chip:s{l}: silu t@{l}[h/chip] → y@{l} : {ty}  after(chip:m{l})\n");
        (x, by) = (format!("y@{l}"), format!("chip:s{l}"));
    }
    text + "  return y@3\n"
}

const ROWS: [&str; 4] = ["w[layer:4=0, h]", "w[layer:4=1, h]", "w[layer:4=2, h]", "w[layer:4=3, h]"];
/// Entries of the last axis, of two axes, and of an input that no other line reads.
const OTHERS: [&str; 4] = ["v[h, part:3=2]", "u[side:2=1, h, part:3=0]", "v[h, part:3=0]", "w[layer:4=3, h]"];

/// Random cells, which are others for each input.
fn numbers(name: &str, shape: &[usize]) -> Tensor {
    let mut random = Random(name.bytes().map(u64::from).sum());
    Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| random.number()).collect())
}

fn shape(input: &str) -> Vec<usize> {
    match input {
        "x" => vec![8],
        "w" => vec![4, 8],
        "v" => vec![8, 3],
        _ => vec![2, 8, 3],
    }
}

/// The input of a layer, and which of its cells is multiplied with cell `h`.
type Reads = fn(usize) -> (&'static str, Vec<usize>);

/// `of` finds the 8 cells of a layer in its input.
fn expected(of: &[Reads]) -> Vec<f64> {
    let mut x = numbers("x", &[8]).data().to_vec();
    for layer in of {
        for (h, x) in x.iter_mut().enumerate() {
            let (name, at) = layer(h);
            let y = *x * numbers(name, &shape(name)).block(&at.iter().map(|k| *k..k + 1).collect::<Vec<_>>()).data()[0];
            *x = y / (1.0 + (-y).exp());
        }
    }
    x
}

/// Writes these inputs to a new folder. The input `other` gets another shape.
fn given(dir: &Path, names: &[&str], other: Option<(&str, &[usize])>) -> PathBuf {
    let to = dir.join(other.map_or("in".to_string(), |(_, shape)| format!("in-{shape:?}")));
    std::fs::create_dir(&to).unwrap();
    for name in names {
        let shape = other.filter(|o| o.0 == *name).map_or_else(|| shape(name), |o| o.1.to_vec());
        npy::write(&to.join(format!("{name}.npy")), &numbers(name, &shape), &Format::f64()).unwrap();
    }
    to
}

fn near(x: &[f64], y: &[f64]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-14)
}

#[test_case(ROWS, [|h| ("w", vec![0, h]), |h| ("w", vec![1, h]), |h| ("w", vec![2, h]), |h| ("w", vec![3, h])]; "a layer each")]
#[test_case(OTHERS, [|h| ("v", vec![h, 2]), |h| ("u", vec![1, h, 0]), |h| ("v", vec![h, 0]), |h| ("w", vec![3, h])]; "other axes")]
fn every_line_reads_its_entry(loads: [&str; 4], of: [Reads; 4]) {
    let dir = folder(&this_test());
    let (parts, inputs) = (split(&dir, &layers(loads)), given(&dir, &["x", "u", "v", "w"], None));
    let built = dir.join("built");
    let (code, _, err) = moonlet(&["build", s(&parts), "-o", s(&built)]);
    assert_eq!((code, err.as_str()), (0, ""));
    for more in [&[][..], &["--built", s(&built)]] {
        let out = dir.join(format!("out{}", more.len()));
        let (code, _, err) = moonlet(&[&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&out), "--timeout", PATIENCE], more].concat());
        assert_eq!(code, 0, "{err}");
        let found = npy::read(&out.join("y@3.npy"), &[8], &Format::f64()).unwrap();
        assert!(near(found.data(), &expected(&of)), "{found:?}");
    }
}

/// Every device looks at the shape of the whole file, also one that would find its own entries, and everyone who reads it says the same.
#[test]
fn a_file_of_another_shape() {
    let dir = folder("entries-shape");
    let parts = split(&dir, &layers(ROWS));
    let (system, built) = (dir.join("s.system.moonlet"), dir.join("built"));
    std::fs::write(&system, layers(ROWS)).unwrap();
    assert_eq!(moonlet(&["build", s(&parts), "-o", s(&built)]).0, 0);
    for shape in [&[5, 8][..], &[3, 8], &[4, 9], &[8], &[8, 4]] {
        let inputs = given(&dir, &["x", "w"], Some(("w", shape)));
        let why = format!("{}: the shape is {shape:?}, the program needs [4, 8]", inputs.join("w.npy").display());
        let out = dir.join("out");
        let run = ["run", s(&parts), "--inputs", s(&inputs), "--results", s(&out)];
        // device 0 reads only layers 0 and 1, and nobody listens at this address
        for more in [&[][..], &["--built", s(&built)], &["--device", "0", "--replay", s(&dir)], &["--device", "3", "--join", "127.0.0.1:1"]] {
            let (code, _, err) = moonlet(&[&run, more].concat());
            // said once, though two lines of a device read the file
            assert!(code == 1 && err.contains(&why) && err.contains(": 1 input cannot be used"), "{more:?}: {code} {err}");
        }
        // an executable that somebody starts alone
        let (code, _, err) = output(std::process::Command::new(built.join("p0")).args(&run[2..]).args(["--device", "0", "--join", "127.0.0.1:1"]));
        assert!(code == 1 && err.contains(&why) && err.contains(": 1 input cannot be used"), "{code} {err}");
        let (code, said, _) = moonlet(&["same", s(&system), s(&system), "--inputs", s(&inputs)]);
        assert!(code == 1 && said.contains(&why), "{code} {said}");
    }
}

/// The result of an earlier run can have padding, so the whole input can have it too.
#[test_case(&[2, 7] => None; "without padding")]
#[test_case(&[2, 8] => None; "with padding")]
#[test_case(&[4, 7] => Some("the shape is [4, 7], the program needs [2, 7]".to_string()); "padding of the axis of the entry")]
fn a_padded_input(file: &[usize]) -> Option<String> {
    let dir = folder(&this_test());
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load w[layer:2=1, h] ← ext → w@1 : {h:7} f64 ^\n  chip:pd1: pad w@1 axis=h 7→8 → w@1.pd : {h:7▹8/chip} f64  after(chip:ld1)\n  chip:e1: add w@1.pd[h/chip], w@1.pd[h/chip] → y : {h:7▹8/chip} f64  after(chip:pd1)\n  return y\n";
    let (parts, inputs) = (split(&dir, text), dir.join("in"));
    std::fs::create_dir(&inputs).unwrap();
    let (mut whole, w) = (Tensor::full(file.to_vec(), 0.0), numbers("w", &[2, 7]));
    whole.put(&[0, 0], &w);
    npy::write(&inputs.join("w.npy"), &whole, &Format::f64()).unwrap();
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join("out"))]);
    if code != 0 {
        return Some(err.lines().find_map(|l| l.split_once("w.npy: ")).unwrap().1.to_string());
    }
    let y = npy::read(&dir.join("out/y.npy"), &[8], &Format::f64()).unwrap();
    assert!((0..8).all(|h| y.data()[h] == if h < 7 { 2.0 * w.data()[7 + h] } else { 0.0 }), "{y:?}");
    None
}

/// One line reads all of its entry, and another one only the piece of the device, with the padding in the `load`.
#[test_case(&[2, 7] => true; "without padding")]
#[test_case(&[2, 8] => false; "with padding, which the first line does not have")]
fn an_input_that_is_read_whole_and_in_pieces(file: &[usize]) -> bool {
    let dir = folder(&this_test());
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load w[layer:2=0, h] ← ext → w@0 : {h:7} f64 ^\n  chip:ld2: load w[layer:2=1, h] ← ext → w@1 : {h:7▹8/chip} f64\n  chip:e1: sum w@0[h] over=h → s : {} f64 ^  after(chip:ld1)\n  chip:e2: mul w@1[h/chip], s[] → y : {h:7▹8/chip} f64  after(chip:ld2, chip:e1)\n  return y\n";
    let (parts, inputs) = (split(&dir, text), dir.join("in"));
    std::fs::create_dir(&inputs).unwrap();
    let (mut whole, w) = (Tensor::full(file.to_vec(), 0.0), numbers("w", &[2, 7]));
    whole.put(&[0, 0], &w);
    npy::write(&inputs.join("w.npy"), &whole, &Format::f64()).unwrap();
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join("out"))]);
    if code != 0 {
        assert!(err.contains("the program needs [2, 7]"), "{err}");
        return false;
    }
    let y = npy::read(&dir.join("out/y.npy"), &[8], &Format::f64()).unwrap();
    let sum: f64 = w.data()[..7].iter().sum();
    let want: Vec<f64> = w.data()[7..].iter().map(|x| x * sum).chain([0.0]).collect();
    near(y.data(), &want)
}

/// A loop whose rounds make pieces is not written out, and each round reads its own entry.
#[test]
fn a_loop_that_stays() {
    let dir = folder("entries-loop");
    let text = format!("{}  chip:ld1: load x ← ext → x : {{t:3, h:8}} f64 ^\n  chip:lp1: loop l:3 → y : {{t:3, h:8}} f64 ^  after(chip:ld1)\n    chip:ld2: load v[h, layer:3=l] ← ext → w : {{h:8}} f64 ^\n    chip:e1: mul x[t/l, h], w[h] → y.l : {{t:3/l, h:8}} f64 ^  after(chip:ld2)\n    yield y.l\n  return y\n", TOP.replace("  level pod = node × 2  ib bw=50\n", ""));
    let (parts, inputs) = (split(&dir, &text), given(&dir, &["v"], None));
    assert!(std::fs::read_to_string(parts.join("p0.prog")).unwrap().contains("load v[h, layer:3=l]"));
    let (x, v) = (numbers("x", &[3, 8]), numbers("v", &[8, 3]));
    npy::write(&inputs.join("x.npy"), &x, &Format::f64()).unwrap();
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join("out"))]);
    assert_eq!(code, 0, "{err}");
    let y = npy::read(&dir.join("out/y.npy"), &[3, 8], &Format::f64()).unwrap();
    assert!((0..24).all(|k| y.data()[k] == x.data()[k] * v.data()[k % 8 * 3 + k / 8]), "{y:?}");
}

fn tensors(names: &[&str]) -> BTreeMap<String, Tensor> {
    names.iter().map(|n| (n.to_string(), numbers(n, &shape(n)))).collect()
}

fn read(dir: &Path, text: &str) -> (String, Parts) {
    let folder = s(&split(dir, text)).to_string();
    let parts = Parts::read(&folder, &read_folder(&folder).unwrap()).unwrap();
    (folder, parts)
}

/// The weights are given once. Each device keeps the pieces of its layers, and all together are the whole input.
#[test]
fn weights_that_stay() {
    let dir = folder("entries-stay");
    let (folder, parts) = read(&dir, &layers(ROWS));
    let mut all = parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), tensors(&["w"]), vec![], Duration::from_secs(60)).unwrap();
    let want = expected(&[|h| ("w", vec![0, h]), |h| ("w", vec![1, h]), |h| ("w", vec![2, h]), |h| ("w", vec![3, h])]);
    for _ in 0..2 {
        assert!(near(all.run(&tensors(&["x"])).unwrap()[0].data(), &want));
        assert!(all.read("w").unwrap().same_bits(&numbers("w", &[4, 8])));
    }
}

/// No line of the program puts all entries into one value again, as the next input would need.
#[test]
fn a_result_is_no_entry() {
    let dir = folder("entries-carry");
    let text = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load w[layer:2=0, h] ← ext → w@0 : {h:4} f64 ^\n  chip:ld2: load v ← ext → v : {layer:2, h:4} f64 ^\n  chip:e1: mul v[layer, h], w@0[h] → w.new : {layer:2, h:4} f64 ^  after(chip:ld1, chip:ld2)\n  return w.new\n";
    let (folder, parts) = read(&dir, text);
    assert!(parts.carried().is_empty(), "it is not taken for the next w");
    let carry = moonlet_runtime::Carry { input: "w".into(), result: "w.new".into() };
    let w = BTreeMap::from([("w".to_string(), numbers("w", &[2, 4]))]);
    let e = parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), w, vec![carry], Duration::from_secs(60)).err().unwrap().to_string();
    assert!(e.contains("the lines read single entries of `w`, so the result `w.new` cannot take its place. Give `w` to every run"), "{e}");
}

const FOLLOWED: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld9: load x ← ext → x : {h:4/chip} f32\n  chip:ld0: load w[layer:2=0, h] ← ext → w@0 : {h:4/chip} f32\n  chip:m0: mul x[h/chip], w@0[h/chip] → t@0 : {h:4/chip} f32  after(chip:ld9, chip:ld0)\n  chip:s0: silu t@0[h/chip] → y@0 : {h:4/chip} f32  after(chip:m0)\n  chip:ld1: load w[layer:2=1, h] ← ext → w@1 : {h:4/chip} f32\n  chip:m1: mul y@0[h/chip], w@1[h/chip] → t@1 : {h:4/chip} f32  after(chip:s0, chip:ld1)\n  return t@1\n";
/// `%1` is the whole weight of the rank, `%2` and `%3` its entries.
const WHOLE: &str = "input w %1:float32[2,2]&1 at [0,AT]\naten::select(self=%1, dim=0, index=0) -> %2:float32[2]&1 @ f.py:1\naten::select(self=%1, dim=0, index=1) -> %3:float32[2]&1 @ f.py:1\n";
const EACH: &str = "input w@0 %2:float32[2]&1 at [AT]\ninput w@1 %3:float32[2]&2 at [AT]\n";

/// A run can have the weights of all layers in one tensor, or in one for each.
#[test_case(WHOLE, "%2 %3", &[] => "matches"; "one tensor")]
#[test_case(EACH, "%2 %3", &[] => "matches"; "a tensor for each layer")]
#[test_case(WHOLE, "%3 %2", &[] => "different"; "one tensor and the wrong layer")]
#[test_case(EACH, "%3 %2", &[] => "different"; "the tensor of another layer")]
#[test_case(&WHOLE.replace("[0,AT]", "[0,1]"), "%2 %3", &[] => "different"; "one tensor with other cells")]
#[test_case(WHOLE, "%2 %3", &[("rank1.w.npy", &[2, 2], 3)] => "different: 1 of 4 cells of w are not those of w.npy: at [layer 1, h 3]"; "another cell")]
#[test_case(EACH, "%2 %3", &[("rank1.w@1.npy", &[2], 0)] => "different: 1 of 2 cells of w@1 are not those of w.npy: at [h 2]"; "another cell of a layer")]
#[test_case("input w@0 %2:float32[2]&1 at [AT]\n", "%2 %3:float32[2]&9", &[] => "unclear: the recording does not say which tensor is the input w@1, or the run does not read it"; "a layer that is not named")]
#[test_case("input w %1:float32[1,2]&1 at [0,AT]\naten::select(self=%1, dim=0, index=0) -> %2:float32[2]&1 @ f.py:1\ninput q %3:float32[2]&2\n", "%2 %3", &[] => "unclear"; "only some layers in one tensor")]
fn a_run(weights: &str, order: &str, changed: &[(&str, &[usize], usize)]) -> String {
    let dir = folder(&this_test());
    let (logs, inputs, f32s) = (dir.join("logs"), dir.join("in"), Format::standard("f32"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    std::fs::write(dir.join("s.system.moonlet"), FOLLOWED).unwrap();
    let (first, second) = order.split_once(' ').unwrap();
    let small = |n: usize, shape: &[usize]| Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|k| (n + k) as f64 / 4.0).collect());
    let (x, w) = (small(1, &[4]), small(9, &[2, 4]));
    npy::write(&inputs.join("x.npy"), &x, &f32s).unwrap();
    npy::write(&inputs.join("w.npy"), &w, &f32s).unwrap();
    for rank in 0..2 {
        let (at, cells) = (2 * rank, 2 * rank..2 * rank + 2);
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\ninput x %0:float32[2]&0 at [{at}]\n{}aten::mul(self=%0, other={first}) -> %4:float32[2]&4 @ f.py:2\naten::silu(self=%4) -> %5:float32[2]&5 @ f.py:3\naten::mul(self=%5, other={second}) -> %6:float32[2]&6 @ f.py:4\nresult %6 @ f.py:5\nfinished\n", weights.replace("AT", &at.to_string()));
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
        let entry = |l: usize| w.block(&[l..l + 1, cells.clone()]).reshaped(vec![2]);
        for (name, x) in [("x", x.block(std::slice::from_ref(&cells))), ("w", w.block(&[0..2, cells.clone()])), ("w@0", entry(0)), ("w@1", entry(1))] {
            let (mut x, file) = (x, format!("rank{rank}.{name}.npy"));
            changed.iter().filter(|c| c.0 == file).for_each(|c| {
                assert_eq!(x.shape(), c.1);
                x.data_mut()[c.2] = 0.0;
            });
            npy::write(&logs.join(file), &x, &f32s).unwrap();
        }
    }
    let (_, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    assert_eq!(err, "");
    let out = out.replace(&format!("{}/", inputs.display()), "");
    let (answer, rest) = out.split_once('\n').unwrap();
    // what is said of an input; the rest is about lines
    let why = rest.lines().find(|l| l.contains("cells of") || l.contains("which tensor is the input") && !l.contains("the run reads"));
    match why.and_then(|l| l.split_once(": ")) {
        Some((_, why)) => format!("{answer}: {}", why.split(']').next().map_or(why.to_string(), |w| if why.contains(']') { format!("{w}]") } else { w.to_string() })),
        None => answer.to_string(),
    }
}

/// The ranks have pieces with padding, which the file does not have: of all layers, or of one.
#[test_case("input w %1:float32[2,2]&1 at [0,AT]\naten::select(self=%1, dim=0, index=1) -> %2:float32[2]&1 @ f.py:1\n", "w", &[2, 2], None => "matches\n"; "all layers")]
#[test_case("input w@1 %2:float32[2]&1 at [AT]\n", "w@1", &[2], None => "matches\n"; "one layer")]
#[test_case("input w %1:float32[2,2]&1 at [0,AT]\naten::select(self=%1, dim=0, index=0) -> %2:float32[2]&1 @ f.py:1\n", "w", &[2, 2], None => "different\n"; "all layers and the wrong one")]
#[test_case("input w %1:float32[2,2]&1 at [0,AT]\naten::select(self=%1, dim=0, index=1) -> %2:float32[2]&1 @ f.py:1\n", "w", &[2, 2], Some(3) => "different\n"; "a padding of all layers that is not 0")]
#[test_case("input w@1 %2:float32[2]&1 at [AT]\n", "w@1", &[2], Some(1) => "different\n"; "a padding of one layer that is not 0")]
fn a_run_with_padding(weights: &str, name: &str, shape: &[usize], filled: Option<usize>) -> String {
    let dir = folder(&this_test());
    let (logs, inputs, f32s) = (dir.join("logs"), dir.join("in"), Format::standard("f32"));
    [&logs, &inputs].iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load w[layer:2=1, h] ← ext → w@1 : {h:3} f32 ^\n  chip:pd1: pad w@1 axis=h 3→4 → w@1.pd : {h:3▹4/chip} f32  after(chip:ld1)\n  chip:e1: silu w@1.pd[h/chip] → y : {h:3▹4/chip} f32  after(chip:pd1)\n  return y\n";
    std::fs::write(dir.join("s.system.moonlet"), system).unwrap();
    let w = Tensor::new(vec![2, 3], (1..=6).map(f64::from).collect());
    npy::write(&inputs.join("w.npy"), &w, &f32s).unwrap();
    let mut all = Tensor::full(vec![2, 4], 0.0);
    all.put(&[0, 0], &w);
    for rank in 0..2 {
        let log = format!("moonlet recording 1\ntorch 2.16.0+cu132\nrank {rank} of 2\n{}aten::silu(self=%2) -> %3:float32[2]&3 @ f.py:2\nresult %3 @ f.py:3\nfinished\n", weights.replace("AT", &(2 * rank).to_string()));
        std::fs::write(logs.join(format!("rank{rank}.rec")), log).unwrap();
        let first = 2 - shape.iter().product::<usize>() / 2;
        let mut x = all.block(&[first..2, 2 * rank..2 * rank + 2]).reshaped(shape.to_vec());
        filled.iter().filter(|_| rank == 1).for_each(|k| x.data_mut()[*k] = 9.0);
        npy::write(&logs.join(format!("rank{rank}.{name}.npy")), &x, &f32s).unwrap();
    }
    let (_, out, err) = moonlet(&["follow", s(&dir.join("s.system.moonlet")), s(&logs), "--inputs", s(&inputs)]);
    assert_eq!(err, "");
    out.split_inclusive('\n').next().unwrap().to_string()
}

/// What the compiler writes: an input that the function gets directly is one file with all layers, however the layers are written and wherever they are. The
/// file can have more layers than the model repeats.
#[test_case("over layer (x, w)", "", "load w[layer:4=0, h] ← ext → w@0 : {h:8} f64 ^", 4; "on every device")]
#[test_case("over layer (x, w)", "  node: layer\n  chip: h\n", "load w[layer:4=3, h] ← ext → w@3 : {h:8/chip} f64 @node:1", 4; "layers on two nodes")]
#[test_case("over layer[0..2] (x, w)", "  chip: h\n", "load w[layer:4=2, h] ← ext → w_l2 : {h:8/chip} f64", 3; "some of the layers")]
#[test_case("over layer (x, w)", "  chip: h\n", "→ w@3 : {h:8▹9/chip} f64", 4; "with padding")]
fn what_the_compiler_writes(repeat: &str, lines: &str, has: &str, layers: usize) {
    let dir = folder(&this_test());
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("f.logical.moonlet", &format!("one(x, w):\n  return silu(x * w)\n\nf(x : {{h:8}} f64, w : {{layer:4, h}} f64):\n  return repeat one {repeat}\n"));
    write("f.topo.moonlet", &format!("level chip device\nlevel node = chip × {}  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n", if has.contains("▹") { 3 } else { 2 }));
    write("f.place.moonlet", &format!("place f on G:\n{lines}"));
    let inputs = given(&dir, &["x", "w"], None);
    let want = expected(&[|h| ("w", vec![0, h]), |h| ("w", vec![1, h]), |h| ("w", vec![2, h]), |h| ("w", vec![3, h])][..layers]);
    for (k, options) in [&[][..], &["--loops"]].into_iter().enumerate() {
        let (system, out) = (dir.join(format!("{k}.system.moonlet")), dir.join(format!("out{k}")));
        let (code, _, err) = compiles(&dir.join("f.place.moonlet"), &[&["-o", s(&system)], options].concat());
        assert_eq!(code, 0, "{err}");
        let text = std::fs::read_to_string(&system).unwrap();
        // some of the layers are never a loop
        let looped = k == 1 && layers == 4;
        assert!(text.contains(": loop ") == looped && text.contains("load w[layer:4=l, h] ← ext → w@l") == looped && (looped || text.contains(has)), "{text}");
        let (code, _, err) = moonlet(&["run", s(&system), "--inputs", s(&inputs), "--results", s(&out)]);
        assert_eq!(code, 0, "{err}");
        assert!(near(npy::read(&out.join("f.npy"), &[8], &Format::f64()).unwrap().data(), &want), "{options:?}");
    }
}
