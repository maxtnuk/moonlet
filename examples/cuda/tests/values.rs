//! Every instruction that has a kernel, next to the CPU backend.
//!
//! Without a GPU, or without the files that `kernels/build.py` makes, these tests say why and check nothing. With `CUDA_DEVICE_REQUIRED`
//! set they fail then.

use cuda::Cuda;
use moonlet::Op;
use moonlet_runtime::{check_rules, npy, prepare, random, Call, Device, Format, Outcome, Reason, Tensor, Transport};
use moonlet_split::DeviceProgram;
use std::path::Path;
use test_case::test_case;

fn device_with(limit: usize) -> Option<Cuda> {
    match Cuda::new(&Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/compiled"), limit) {
        Ok(d) => Some(d),
        Err(e) if std::env::var_os("CUDA_DEVICE_REQUIRED").is_none() => {
            eprintln!("nothing is checked: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn device() -> Option<Cuda> {
    device_with(1 << 30)
}

struct Nobody;

impl Transport for Nobody {
    fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
        unreachable!()
    }
    fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
        unreachable!()
    }
    fn stop(&mut self, _: &str) {}
}

/// A program for one device: loads `a`, `b`, … of these types, and then these lines. The result is `y`.
fn program(types: &[&str], lines: &str) -> DeviceProgram {
    let (ops, lines) = lines.rsplit_once("\n\n").map_or((String::new(), lines), |(ops, lines)| (format!("{ops}\n"), lines));
    let loads: String = ["a", "b", "c", "d"].iter().zip(types).map(|(n, t)| format!("  chip:l{n}: load {n} ← ext → {n} : {t} ^\n")).collect();
    let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\n{ops}\nprogram\n{loads}{lines}  return y\n");
    DeviceProgram::parse("test", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn shape(ty: &str) -> Vec<usize> {
    let ty: moonlet::Type = format!("{ty} ^").parse().unwrap();
    ty.axes.iter().map(|a| if let moonlet::Size::Exact(n) = a.size { n } else { panic!("no padding") }).collect()
}

/// The result on the GPU and that on the CPU.
fn both(device: &Cuda, name: &str, types: &[&str], lines: &str) -> Result<(Tensor, Tensor), Reason> {
    Ok((on(device, name, types, lines)?, on(&moonlet_cpu::kernels(), &format!("{name} cpu"), types, lines)?))
}

fn on(device: &dyn Device, name: &str, types: &[&str], lines: &str) -> Result<Tensor, Reason> {
    with(device, name, types, lines, &[])
}

/// Like `on`, with values of one's own for some inputs.
fn with(device: &dyn Device, name: &str, types: &[&str], lines: &str, own: &[(&str, Tensor)]) -> Result<Tensor, Reason> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name.replace(' ', "-"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let p = program(types, lines);
    for (k, (n, ty)) in ["a", "b", "c", "d"].iter().zip(types).enumerate() {
        // numbers that every one of the types has
        let x = random(&shape(ty), k as u64);
        let x = Tensor::new(x.shape().to_vec(), x.data().iter().map(|v| (v * 64.0).round() / 32.0).collect());
        let x = own.iter().find(|(o, _)| o == n).map_or(x, |(_, x)| x.clone());
        npy::write(&dir.join(format!("{n}.npy")), &x, &Format::f64())?;
    }
    Ok(prepare(&p, 0, device, &dir)?.run(&mut Nobody)?.ok_or("no result")?)
}

/// The kernels compute in `f32` and round once. So a cell of `bf16` can be one last digit off, and where a sum cancels, a little of its parts.
fn same(own: &Tensor, cpu: &Tensor, digits: i32) {
    assert_eq!(own.shape(), cpu.shape());
    let largest = cpu.data().iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(largest > 0.0, "a result of zeros says nothing");
    for (k, (a, b)) in own.data().iter().zip(cpu.data()).enumerate() {
        let allowed = b.abs() * 2f64.powi(1 - digits).max(1e-5) + largest * 1e-5;
        assert!((a - b).abs() <= allowed, "cell {k}: {a}, and {b} on the CPU");
    }
}

const PRODUCT: &str = "matmul a[tok, hidden], b[hidden, ffn] contract=hidden";
const SCORES: &str = "matmul a[tok, heads, d], b[past, heads, d] contract=d";
const VALUES: &str = "matmul a[tok, heads, past], b[past, heads, d] contract=past";

#[test_case(PRODUCT, &["{tok:256, hidden:512}", "{hidden:512, ffn:384}"], "{tok:256, ffn:384}"; "blocks that fit")]
#[test_case(PRODUCT, &["{tok:100, hidden:130}", "{hidden:130, ffn:77}"], "{tok:100, ffn:77}"; "sizes that fit nothing")]
#[test_case(PRODUCT, &["{tok:1, hidden:7}", "{hidden:7, ffn:3}"], "{tok:1, ffn:3}"; "one row")]
#[test_case(PRODUCT, &["{tok:3, hidden:1}", "{hidden:1, ffn:5}"], "{tok:3, ffn:5}"; "one cell to sum")]
#[test_case(PRODUCT, &["{tok:33, hidden:64}", "{hidden:64, ffn:50}"], "{tok:33, ffn:50}"; "a result that is not a multiple of 16")]
#[test_case("matmul a[hidden, tok], b[ffn, hidden] contract=hidden", &["{hidden:48, tok:20}", "{ffn:32, hidden:48}"], "{tok:20, ffn:32}"; "both operands the other way round")]
#[test_case("matmul a[tok, hidden], b[hidden, heads, d] contract=hidden", &["{tok:30, hidden:64}", "{hidden:64, heads:4, d:16}"], "{tok:30, heads:4, d:16}"; "two axes that are one")]
#[test_case("matmul a[tok, heads, d], b[heads, d, hidden] contract=heads,d", &["{tok:30, heads:4, d:16}", "{heads:4, d:16, hidden:48}"], "{tok:30, hidden:48}"; "two axes to sum")]
#[test_case("matmul a[tok, heads, d], b[d, heads, hidden] contract=heads,d", &["{tok:30, heads:4, d:16}", "{d:16, heads:4, hidden:48}"], "{tok:30, hidden:48}"; "summed in another order")]
#[test_case(SCORES, &["{tok:50, heads:3, d:64}", "{past:70, heads:3, d:64}"], "{tok:50, heads:3, past:70}"; "scores")]
#[test_case(SCORES, &["{tok:9, heads:3, d:6}", "{past:7, heads:3, d:6}"], "{tok:9, heads:3, past:7}"; "small scores")]
#[test_case(VALUES, &["{tok:50, heads:3, past:80}", "{past:80, heads:3, d:64}"], "{tok:50, heads:3, d:64}"; "values")]
#[test_case(VALUES, &["{tok:50, heads:3, past:70}", "{past:70, heads:3, d:9}"], "{tok:50, heads:3, d:9}"; "values of odd sizes")]
#[test_case("mul a[tok, heads, d], b[tok, d]", &["{tok:37, heads:3, d:20}", "{tok:37, d:20}"], "{tok:37, heads:3, d:20}"; "an axis that one lacks")]
#[test_case("add a[tok, hidden], b[hidden]", &["{tok:37, hidden:1300}", "{hidden:1300}"], "{tok:37, hidden:1300}"; "a row for all")]
#[test_case("mul a[tok, heads, d], b[tok, d]", &["{tok:70000, heads:2, d:3}", "{tok:70000, d:3}"], "{tok:70000, heads:2, d:3}"; "more rows than the GPU starts at once")]
#[test_case("add a[t, u, v, w], b[w, v, u, t]", &["{t:2, u:3, v:4, w:5}", "{w:5, v:4, u:3, t:2}"], "{t:2, u:3, v:4, w:5}"; "more axes than loops")]
#[test_case("silu a[tok, hidden]", &["{tok:37, hidden:300}"], "{tok:37, hidden:300}"; "silu")]
#[test_case("softmax a[tok, past, heads] over=past", &["{tok:5, past:700, heads:3}"], "{tok:5, past:700, heads:3}"; "softmax in the middle")]
#[test_case("rmsnorm a[tok, hidden] over=hidden eps=1e-5", &["{tok:37, hidden:1300}"], "{tok:37, hidden:1300}"; "rmsnorm")]
#[test_case("rotate_half a[tok, heads, d] axis=d", &["{tok:37, heads:3, d:22}"], "{tok:37, heads:3, d:22}"; "rotate_half")]
// these fit the kernels for multiples of 16
#[test_case("matmul a[tok, hidden], b[ffn, hidden] contract=hidden", &["{tok:37, hidden:64}", "{ffn:48, hidden:64}"], "{tok:37, ffn:48}"; "lines of both operands")]
#[test_case(SCORES, &["{tok:50, heads:3, d:64}", "{past:80, heads:3, d:64}"], "{tok:50, heads:3, past:80}"; "scores in multiples of 16")]
#[test_case("mul a[tok, heads, d], b[tok, d]", &["{tok:5, heads:32, d:80}", "{tok:5, d:80}"], "{tok:5, heads:32, d:80}"; "short lines")]
#[test_case("add a[tok, heads, d], b[tok, d]", &["{tok:37, heads:3, d:1040}", "{tok:37, d:1040}"], "{tok:37, heads:3, d:1040}"; "long lines")]
#[test_case("silu a[tok, hidden]", &["{tok:37, hidden:304}"], "{tok:37, hidden:304}"; "silu of a multiple of 16")]
#[test_case("softmax a[tok, past] over=past", &["{tok:5, past:720}"], "{tok:5, past:720}"; "softmax of a multiple of 16")]
#[test_case("rmsnorm a[tok, hidden] over=hidden eps=1e-5", &["{tok:37, hidden:1312}"], "{tok:37, hidden:1312}"; "rmsnorm of a multiple of 16")]
#[test_case("rotate_half a[tok, heads, d] axis=d", &["{tok:37, heads:3, d:32}"], "{tok:37, heads:3, d:32}"; "rotate_half of a multiple of 16")]
#[test_case("rotate_half a[d, tok] axis=d", &["{d:22, tok:37}"], "{d:22, tok:37}"; "rotate_half of the first axis")]
fn as_on_the_cpu(op: &str, types: &[&str], y: &str) {
    let Some(device) = device() else { return };
    for (dtype, digits) in [("bf16", 8), ("f16", 11), ("f32", 24)] {
        let types: Vec<String> = types.iter().map(|t| format!("{t} {dtype}")).collect();
        let name = format!("{dtype} {}", op.replace(['[', ']', ','], " ") + y);
        let (own, cpu) = both(&device, &name, &types.iter().map(|t| &**t).collect::<Vec<_>>(), &format!("  chip:e1: {op} → y : {y} {dtype} ^  after(chip:la)\n")).unwrap_or_else(|e| panic!("{dtype}: {e}"));
        same(&own, &cpu, digits);
        assert_eq!(device.allocated(), 0, "memory is left");
    }
}

/// Three operands, and no crate knows the instruction: only its `op` line and `kernels.json`. The device takes the same loops for it.
#[test_case("tok:37", "heads:3", "d:22"; "small")]
#[test_case("tok:5", "heads:7", "d:1500"; "long lines")]
#[test_case("tok:5", "heads:7", "d:64"; "a multiple of 16")]
fn an_instruction_from_outside(tok: &str, heads: &str, d: &str) {
    let Some(device) = device() else { return };
    let (all, row) = (format!("{{{tok}, {heads}, {d}}} f32"), format!("{{{tok}, {d}}} f32"));
    let op = "op turn x{*, axis}, cos{*, axis}, sin{*, axis} → {*, axis} whole axis\n\n";
    let one = format!("{op}  chip:e1: turn a[tok, heads, d], b[tok, d], c[tok, d] axis=d → y : {all} ^  after(chip:la)\n");
    let parts = [
        "mul a[tok, heads, d], b[tok, d] → p",
        "rotate_half a[tok, heads, d] axis=d → r",
        "mul r[tok, heads, d], c[tok, d] → q",
        "add p[tok, heads, d], q[tok, heads, d] → y",
    ];
    let four: String = parts.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} : {all} ^  after(chip:la)\n")).collect();
    let types = [&*all, &row, &row];
    let own = on(&device, &format!("turn {tok} {d}"), &types, &one).unwrap();
    same(&own, &on(&moonlet_cpu::kernels(), &format!("turn parts {tok} {d}"), &types, &four).unwrap(), 24);
}

/// `softmax(q·k + mask)·v` in one kernel, next to the lines that it stands for. Scores that are not there cannot be compared, only the result.
#[test_case(130, 130; "more than one block")]
#[test_case(5, 5; "less than a block")]
#[test_case(64, 200; "more to see than there are rows")]
#[test_case(200, 64; "more rows than there is to see")]
fn attention_in_one_kernel(tok: usize, past: usize) {
    let Some(device) = device() else { return };
    for (dtype, digits) in [("bf16", 8), ("f16", 11)] {
        let rows = |n: &str, size: usize| format!("{{{n}:{size}, heads:3, d:64}} {dtype}");
        let (q, k, scores) = (rows("tok", tok), rows("past", past), format!("{{tok:{tok}, heads:3, past:{past}}} f32"));
        let op = "op causal_attention q{*, tok, d}, k{*, past, d}, v{*, past, d} → {*, tok, d} whole tok, whole past, whole d\n\n";
        let one = format!("{op}  chip:e1: causal_attention a[tok, heads, d], b[past, heads, d], c[past, heads, d] tok=tok d=d past=past → y : {q} ^  after(chip:la)\n");
        let own = on(&device, &format!("attention {dtype} {tok}"), &[&q, &k, &k], &one).unwrap();
        // in f32, without rounding between the lines
        let wide = |t: &str| t.replace(dtype, "f32");
        let parts = [
            format!("matmul a[tok, heads, d], b[past, heads, d] contract=d → s : {scores}"),
            format!("add s[tok, heads, past], d[tok, past] → t : {scores}"),
            format!("softmax t[tok, heads, past] over=past → p : {scores}"),
            format!("matmul p[tok, heads, past], c[past, heads, d] contract=past → y : {}", wide(&q)),
        ];
        let lines: String = parts.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} ^  after(chip:la)\n")).collect();
        let mask = (0..tok * past).map(|i| if i % past > i / past { -1e9 } else { 0.0 }).collect();
        let mask = Tensor::new(vec![tok, past], mask);
        let types = [wide(&q), wide(&k), wide(&k), format!("{{tok:{tok}, past:{past}}} f32")];
        let cpu = with(&moonlet_cpu::kernels(), &format!("attention parts {dtype} {tok}"), &types.each_ref().map(|t| &**t), &lines, &[("d", mask)]).unwrap();
        // the weights are rounded before they are multiplied
        let error = own.data().iter().zip(cpu.data()).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
        let largest = cpu.data().iter().fold(0f64, |m, b| m.max(b.abs()));
        assert!(error <= largest * 2f64.powi(2 - digits), "{dtype}: {error} of {largest}");
        assert_eq!(device.allocated(), 0, "memory is left");
    }
}

/// A line of 32 cells: there is a kernel only for 64, and that is found before the run.
#[test]
fn a_size_that_was_a_constant() {
    let Some(device) = device() else { return };
    let ty = "{tok:4, heads:3, d:32} bf16";
    let op = "op causal_attention q{*, tok, d}, k{*, past, d}, v{*, past, d} → {*, tok, d} whole tok, whole past, whole d\n\n";
    let past = ty.replace("tok", "past");
    let line = format!("{op}  chip:e1: causal_attention a[tok, heads, d], b[past, heads, d], c[past, heads, d] tok=tok d=d past=past → y : {ty} ^  after(chip:la)\n");
    let e = on(&device, "constant", &[ty, &past, &past], &line).unwrap_err().to_string();
    assert!(e.contains("takes values of these sizes: see `multiple` and `needs` in kernels.json"), "{e}");
}

/// Over all numbers of devices and with padding, so with pieces, and with parts of values whose cells are not next to each other.
#[test_case(PRODUCT, &["{tok:3, hidden:20}", "{hidden:20, ffn:5}"]; "matmul")]
#[test_case(SCORES, &["{tok:3, heads:4, d:6}", "{past:5, heads:4, d:6}"]; "scores")]
#[test_case("mul a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6}", "{hidden:6, z:2, tok:4}"]; "mul with axes in another order")]
#[test_case("add a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "add")]
#[test_case("silu a[tok, hidden]", &["{tok:4, hidden:6}"]; "silu")]
#[test_case("softmax a[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2}"]; "softmax")]
#[test_case("rmsnorm a[tok, hidden] over=hidden eps=1e-5", &["{tok:4, hidden:6}"]; "rmsnorm")]
#[test_case("rotate_half a[tok, hidden] axis=hidden", &["{tok:4, hidden:6}"]; "rotate_half")]
fn every_split(op: &str, types: &[&str]) {
    let Some(device) = device() else { return };
    let op: Op = op.parse().unwrap();
    for dtype in ["bf16", "f32"] {
        let input = |(k, ty): (usize, &&str)| (format!("{ty} {dtype}").parse().unwrap(), random(&shape(&format!("{ty} {dtype}")), k as u64));
        let tried = check_rules(&op, &types.iter().enumerate().map(input).collect::<Vec<_>>(), &device).unwrap();
        assert!(tried.iter().any(|t| t.outcome == Outcome::Same && t.padded.is_some()), "{tried:?}");
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

const FULL: &str = "a value needs 4194304 bytes, but 4194304 of the 6291456 bytes that this device may use are taken: split the value over more devices, or allow more";

/// The operand is needed again at the end, so both have to be there at once.
#[test_case(6 << 20, FULL; "no room")]
#[test_case(8 << 20, ""; "just enough")]
fn a_limit(limit: usize, why: &str) {
    let Some(device) = device_with(limit) else { return };
    let ty = "{t:1024, h:1024} f32";
    let lines = format!("  chip:e1: silu a[t, h] → z : {ty} ^  after(chip:la)\n  chip:e2: add z[t, h], a[t, h] → y : {ty} ^  after(chip:e1)\n");
    let made = both(&device, &format!("limit {limit}"), &[ty], &lines).map(drop).map_or_else(|e| e.to_string(), |()| String::new());
    assert!(made.ends_with(why) && made.is_empty() == why.is_empty(), "{made}");
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Memory is used again: with the cells of others still in it, also behind the 7 cells of a line, where the kernel needs zeros.
#[test]
fn zeros_where_other_values_were() {
    let Some(device) = device() else { return };
    let types = ["{t:8, k:7} bf16", "{k:7, n:5} bf16", "{t:4, h:500} bf16", "{t:4, h:500} bf16"];
    let line = |k: usize, l: &str| format!("  chip:e{k}: {l} ^  after(chip:la)\n");
    let lines = [
        line(1, "rotate_half c[t, h] axis=h → p : {t:4, h:500} bf16"),
        line(2, "rotate_half d[t, h] axis=h → q : {t:4, h:500} bf16"),
        line(3, "matmul a[t, k], b[k, n] contract=k → y : {t:8, n:5} bf16"),
    ];
    let (own, cpu) = both(&device, "used again", &types, &lines.concat()).unwrap();
    same(&own, &cpu, 8);
}

/// Each `rotate_half` of the first axis needs its operand, its result, and a copy of both: 4 MiB. Then a value of 4 MiB has room only if the
/// small places are given back to the GPU.
#[test]
fn memory_is_given_back_during_a_run() {
    let Some(device) = device_with(6 << 20) else { return };
    let line = |k: usize, from: &str, to: &str| format!("  chip:e{k}: rotate_half {from}[t, h] axis=t → {to} : {{t:256, h:1024}} f32 ^  after(chip:la)\n");
    let turns = [line(1, "a", "p"), line(2, "p", "q"), line(3, "q", "r"), line(4, "r", "s")].concat();
    let lines = format!("{turns}  chip:e5: mul s[t, h], b[u] → y : {{t:256, h:1024, u:4}} f32 ^  after(chip:e4)\n");
    let (own, cpu) = both(&device, "given back", &["{t:256, h:1024} f32", "{u:4} f32"], &lines).unwrap();
    same(&own, &cpu, 24);
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// The description of a kernel says one argument less than the compiled file has. That would be garbage in the memory of the GPU.
#[test]
fn a_description_that_is_not_that_of_the_file() {
    if device().is_none() {
        return;
    }
    let (from, dir) = (Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/compiled"), Path::new(env!("CARGO_TARGET_TMPDIR")).join("wrong-kernels"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut all: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(from.join("kernels.json")).unwrap()).unwrap();
    let kernels = all["kernels"].as_array_mut().unwrap();
    kernels.retain(|k| k["name"] == "silu f32");
    kernels[0]["args"].as_array_mut().unwrap().pop();
    std::fs::write(dir.join("kernels.json"), all.to_string()).unwrap();
    std::fs::copy(from.join("silu_f32.cubin"), dir.join("silu_f32.cubin")).unwrap();
    let device = Cuda::new(&dir, 1 << 20).unwrap();
    let e = on(&device, "wrong description", &["{t:4} f32"], "  chip:e1: silu a[t] → y : {t:4} f32 ^  after(chip:la)\n").unwrap_err().to_string();
    assert!(e.contains("has arguments of [8, 8, 4, 4, 4, 4, 4, 4, 8, 8] bytes (or more of them), and its description says [8, 8, 4, 4, 4, 4, 4, 4, 8]"), "{e}");
}

/// Before anything runs, and with the names of those that there are.
#[test]
fn an_instruction_without_a_kernel() {
    let Some(device) = device() else { return };
    let e = both(&device, "refused", &["{t:4} f32"], "  chip:e1: convert a[t] → y : {t:4} bf16 ^  after(chip:la)\n").unwrap_err().to_string();
    assert!(e.contains("no kernel for 'convert' of f32, bf16; there are: matmul bf16"), "{e}");
}
