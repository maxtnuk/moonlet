//! Every instruction that has a kernel, next to the CPU backend.
//!
//! Without a GPU, or without the files that `kernels/build.py` makes, these tests say why and check nothing. With `CUDA_DEVICE_REQUIRED`
//! set they fail then.

use cuda::Cuda;
use moonlet::Op;
use moonlet_runtime::{check_rules, npy, Call, Device, Format, Ready, Reason, Tensor, Transport};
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

/// Loads `a`, `b`, … of these types, and then these lines. The result is `y`.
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

fn both(device: &Cuda, name: &str, types: &[&str], lines: &str) -> Result<(Tensor, Tensor), Reason> {
    Ok((on(device, name, types, lines)?, on(&moonlet_cpu::kernels(), &format!("{name} cpu"), types, lines)?))
}

fn on(device: &dyn Device, name: &str, types: &[&str], lines: &str) -> Result<Tensor, Reason> {
    with(device, name, types, lines, &[])
}

/// `own` has the values for some of the inputs.
fn with(device: &dyn Device, name: &str, types: &[&str], lines: &str, own: &[(&str, Tensor)]) -> Result<Tensor, Reason> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name.replace(' ', "-"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let p = program(types, lines);
    for (k, (n, ty)) in ["a", "b", "c", "d"].iter().zip(types).enumerate() {
        // numbers that every one of the types has
        let x = Tensor::random(&shape(ty), k as u64);
        let x = Tensor::new(x.shape().to_vec(), x.data().iter().map(|v| (v * 64.0).round() / 32.0).collect());
        let x = own.iter().find(|(o, _)| o == n).map_or(x, |(_, x)| x.clone());
        npy::write(&dir.join(format!("{n}.npy")), &x, &Format::f64())?;
    }
    Ok(Ready::new(&p, 0, device, &dir)?.run(&mut Nobody)?.pop().ok_or("no result")?)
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
#[test_case("mul a[tok, heads], b[tok, d]", &["{tok:37, heads:3}", "{tok:37, d:20}"], "{tok:37, heads:3, d:20}"; "an axis that each lacks")]
#[test_case("mul a[heads, tok], b[tok, d]", &["{heads:3, tok:37}", "{tok:37, d:16}"], "{heads:3, tok:37, d:16}"; "an axis that each lacks, and the common one in the middle")]
#[test_case("add a[tok, hidden], b[hidden]", &["{tok:37, hidden:1300}", "{hidden:1300}"], "{tok:37, hidden:1300}"; "a row for all")]
#[test_case("mul a[tok, heads, d], b[tok, d]", &["{tok:70000, heads:2, d:3}", "{tok:70000, d:3}"], "{tok:70000, heads:2, d:3}"; "more rows than the GPU starts at once")]
#[test_case("add a[t, u, v, w], b[w, v, u, t]", &["{t:2, u:3, v:4, w:5}", "{w:5, v:4, u:3, t:2}"], "{t:2, u:3, v:4, w:5}"; "more axes than loops")]
#[test_case("silu a[tok, hidden]", &["{tok:37, hidden:300}"], "{tok:37, hidden:300}"; "silu")]
#[test_case("sub a[tok, heads, d], b[tok, d]", &["{tok:37, heads:3, d:20}", "{tok:37, d:20}"], "{tok:37, heads:3, d:20}"; "sub")]
#[test_case("sub a[tok, hidden], b[tok, hidden]", &["{tok:37, hidden:304}", "{tok:37, hidden:304}"], "{tok:37, hidden:304}"; "sub of a multiple of 16")]
#[test_case("exp a[tok, hidden]", &["{tok:37, hidden:300}"], "{tok:37, hidden:300}"; "exp")]
#[test_case("cos a[tok, hidden]", &["{tok:37, hidden:300}"], "{tok:37, hidden:300}"; "cos")]
#[test_case("sin a[tok, hidden]", &["{tok:37, hidden:304}"], "{tok:37, hidden:304}"; "sin of a multiple of 16")]
#[test_case("scale a[tok, hidden] by=-0.3", &["{tok:37, hidden:300}"], "{tok:37, hidden:300}"; "scale")]
#[test_case("offset a[tok, hidden] by=0.7", &["{tok:37, hidden:304}"], "{tok:37, hidden:304}"; "offset of a multiple of 16")]
#[test_case("softmax a[tok, past, heads] over=past", &["{tok:5, past:700, heads:3}"], "{tok:5, past:700, heads:3}"; "softmax in the middle")]
#[test_case("rmsnorm a[tok, hidden] over=hidden eps=1e-5", &["{tok:37, hidden:1300}"], "{tok:37, hidden:1300}"; "rmsnorm")]
#[test_case("sumsq a[tok, hidden] over=hidden", &["{tok:37, hidden:1300}"], "{tok:37}"; "sumsq")]
#[test_case("sumsq a[tok, hidden, heads] over=hidden", &["{tok:5, hidden:48, heads:3}"], "{tok:5, heads:3}"; "sumsq in the middle")]
#[test_case("sumsq a[hidden] over=hidden", &["{hidden:1312}"], "{}"; "sumsq of one line")]
#[test_case("amax a[tok, hidden] over=hidden", &["{tok:37, hidden:1300}"], "{tok:37}"; "amax")]
#[test_case("amax a[hidden] over=hidden", &["{hidden:1312}"], "{}"; "amax of one line")]
#[test_case("sum a[tok, hidden] over=hidden", &["{tok:37, hidden:1300}"], "{tok:37}"; "sum")]
#[test_case("sum a[tok, hidden] over=tok", &["{tok:37, hidden:20}"], "{hidden:20}"; "sum of the first axis")]
#[test_case("sum a[tok, hidden, heads] over=hidden", &["{tok:5, hidden:48, heads:3}"], "{tok:5, heads:3}"; "sum in the middle")]
#[test_case("sum a[hidden] over=hidden", &["{hidden:1312}"], "{}"; "sum of one line")]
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

/// The bits of both are the same. All NaN count as one.
fn same_bits(own: &Tensor, cpu: &Tensor) {
    assert_eq!(own.shape(), cpu.shape());
    for (k, (a, b)) in own.data().iter().zip(cpu.data()).enumerate() {
        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "cell {k}: {a:?}, and {b:?} on the CPU");
    }
}

/// NaN stays, −0 is below 0, nothing is rounded but the result, and numbers that are nearly 0 do not become 0.
#[test_case("maximum a[t, n], b[t, n]"; "maximum")]
#[test_case("minimum a[t, n], b[t, n]"; "minimum")]
#[test_case("maximum a[t, n], a[t, n]"; "a value and itself")]
#[test_case("clamp_min a[t, n] by=0"; "clamp_min")]
#[test_case("clamp_max a[t, n] by=0"; "clamp_max")]
#[test_case("clamp_max a[t, n] by=0.3"; "a number that no type has")]
#[test_case("sqrt a[t, n]"; "sqrt")]
#[test_case("clamp_min a[t, n] by=-inf"; "clamp_min that changes nothing")]
#[test_case("clamp_min a[t, n] by=inf"; "clamp_min to infinity")]
#[test_case("clamp_max a[t, n] by=inf"; "clamp_max that changes nothing")]
#[test_case("clamp_max a[t, n] by=-inf"; "clamp_max to minus infinity")]
#[test_case("offset a[t, n] by=inf"; "offset by infinity")]
#[test_case("offset a[t, n] by=-inf"; "offset by minus infinity")]
fn to_the_last_bit(op: &str) {
    let Some(device) = device() else { return };
    // the kernels for long lines, for short ones, and for all others
    for (t, n) in [(3, 1040), (40, 48), (13, 169)] {
        for dtype in ["bf16", "f16", "f32"] {
            let ty = format!("{{t:{t}, n:{n}}} {dtype}");
            let some = Tensor::random(&[t, n], 5);
            let small = if dtype == "f16" { 2f64.powi(-24) } else { 2f64.powi(-130) };
            let odd = [f64::NAN, 0.0, -0.0, 1.0, -1.0, 2.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, small, -small, 3.0, 4096.0];
            // every odd one next to every other one, and then ordinary numbers
            let cell = |k: usize, at: usize, sign: f64| if k < 400 { odd[at % 13] } else { (some.data()[k] * 64.0).round() / 32.0 * sign };
            let cells = |at: &dyn Fn(usize) -> usize, sign: f64| Tensor::new(vec![t, n], (0..t * n).map(|k| cell(k, at(k), sign)).collect());
            let own = [("a", cells(&|k| k, 1.0)), ("b", cells(&|k| k / 13, -1.0))];
            let line = format!("  chip:e1: {op} → y : {ty} ^  after(chip:la)\n");
            let run = |d: &dyn Device, on: &str| with(d, &format!("bits {} {t} {dtype} {on}", op.replace(['[', ']', ','], " ")), &[&ty, &ty], &line, &own).unwrap();
            same_bits(&run(&device, "gpu"), &run(&moonlet_cpu::kernels(), "cpu"));
        }
    }
}

/// 0 and −0 give −∞, numbers below 0 NaN, and the smallest numbers of a type are not 0. Near 1 the result is small, and has all its digits.
#[test_case(3, 1040; "a multiple of 16")]
#[test_case(13, 169; "any size")]
fn logarithms(t: usize, n: usize) {
    let Some(device) = device() else { return };
    for (dtype, digits, least) in [("bf16", 8, -133), ("f16", 11, -24), ("f32", 24, -149)] {
        let ty = format!("{{t:{t}, n:{n}}} {dtype}");
        let (small, one) = (2f64.powi(least), 2f64.powi(1 - digits));
        let mut odd = vec![0.0, -0.0, 1.0, -1.0, -small, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        odd.extend((0..-least).flat_map(|k| [small * 2f64.powi(k), small * 2f64.powi(k) * 3.0]));
        odd.extend((1..40).flat_map(|k| [1.0 + k as f64 * one, 1.0 - k as f64 * one / 2.0]));
        let a = Tensor::new(vec![t, n], (0..t * n).map(|k| odd[k % odd.len()]).collect());
        let line = format!("  chip:e1: log a[t, n] → y : {ty} ^  after(chip:la)\n");
        let run = |d: &dyn Device, on: &str| with(d, &format!("log {n} {dtype} {on}"), &[&ty], &line, &[("a", a.clone())]).unwrap();
        let (own, cpu) = (run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
        for (k, (a, b)) in own.data().iter().zip(cpu.data()).enumerate() {
            let near = (a - b).abs() <= b.abs() * 2f64.powi(2 - digits);
            assert!(near || a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{dtype}: log of {:e} is {a:?}, and {b:?} on the CPU", odd[k % odd.len()]);
        }
        assert!([f64::INFINITY, f64::NEG_INFINITY].iter().all(|x| cpu.data().contains(x)) && cpu.data().iter().any(|x| x.is_nan()));
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Every line can write over what it reads, and infinite numbers go on to the next one.
#[test]
fn logarithms_among_others() {
    let Some(device) = device() else { return };
    for (dtype, digits) in [("bf16", 8), ("f16", 11), ("f32", 24)] {
        let ty = format!("{{t:13, n:1040}} {dtype}");
        let lines: String = ["exp a[t, n]", "offset v0[t, n] by=-1", "log v1[t, n]", "clamp_max v2[t, n] by=inf", "clamp_min v3[t, n] by=-inf", "exp v4[t, n]"].iter().enumerate()
            .map(|(k, op)| format!("  chip:e{k}: {op} → {} : {ty} ^  after(chip:{})\n", if k == 5 { "y".into() } else { format!("v{k}") }, if k == 0 { "la".into() } else { format!("e{}", k - 1) })).collect();
        // exp(log(exp(a) − 1)), where 0 comes back by way of −∞, and what is below 0 is NaN
        let a = Tensor::new(vec![13, 1040], (0..13 * 1040).map(|k| (k % 9) as f64 / 2.0 - 1.0).collect());
        let run = |d: &dyn Device, on: &str| with(d, &format!("among {dtype} {on}"), &[&ty], &lines, &[("a", a.clone())]).unwrap();
        let (own, cpu) = (run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
        let known = |x: &Tensor| Tensor::new(x.shape().to_vec(), x.data().iter().map(|v| if v.is_nan() { -1.0 } else { *v }).collect());
        same(&known(&own), &known(&cpu), digits - 2);
        assert_eq!((own.data()[0].is_nan(), own.data()[2]), (true, 0.0));
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Lines with one odd cell at any place among smaller ones: the first, the last, and those next to where the kernel starts another round.
#[test_case("{t:12, n:NN}", "amax a[t, n] over=n"; "the last axis")]
#[test_case("{n:NN, t:12}", "amax a[n, t] over=n"; "the first axis")]
#[test_case("{t:3, n:NN, u:4}", "amax a[t, n, u] over=n"; "in the middle")]
fn the_largest_of_a_line(ty: &str, op: &str) {
    let Some(device) = device() else { return };
    let odd = [f64::NAN, f64::INFINITY, 0.0, -0.5];
    for (n, places) in [(1, [0, 0, 0]), (700, [0, 511, 512]), (1040, [1023, 1024, 1039])] {
        for dtype in ["bf16", "f16", "f32"] {
            // the numbers before the line, in it, and behind it
            let ty = format!("{} {dtype}", ty.replace("NN", &n.to_string()));
            let sizes = shape(&ty);
            let at = ty.split(',').position(|a| a.contains("n:")).unwrap();
            let behind: usize = sizes[at + 1..].iter().product();
            let lines = 12;
            for rest in [f64::NEG_INFINITY, -0.0, -3.0] {
                let cell = |k: usize| {
                    let (line, j) = (k / (behind * n) * behind + k % behind, k / behind % n);
                    if j == places[line % 3] { odd[line / 3] } else { rest }
                };
                let a = Tensor::new(sizes.clone(), (0..lines * n).map(cell).collect());
                let axes = match at { 2 => unreachable!(), 1 if sizes.len() == 3 => "{t:3, u:4}", _ => "{t:12}" };
                let line = format!("  chip:e1: {op} → y : {axes} {dtype} ^  after(chip:la)\n");
                let run = |d: &dyn Device, on: &str| with(d, &format!("largest {at} {} {n} {dtype} {rest} {on}", sizes.len()), &[&ty], &line, &[("a", a.clone())]).unwrap();
                let own = run(&device, "gpu");
                same_bits(&own, &run(&moonlet_cpu::kernels(), "cpu"));
                assert_eq!(own.data().iter().filter(|x| x.is_nan()).count(), 3);
            }
        }
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Both results of `topk`, next to the CPU. Lines of `n` cells, some of which are the same: along the axis, and from one line to the next one.
/// 512 cells are the most that stay in registers.
#[test_case("{t:12, n:NN}", "a[t, n]", "{t:12, k:KK}"; "the last axis")]
#[test_case("{n:NN, t:12}", "a[n, t]", "{k:KK, t:12}"; "the first axis")]
#[test_case("{t:3, n:NN, u:4}", "a[t, n, u]", "{t:3, k:KK, u:4}"; "in the middle")]
#[test_case("{n:NN}", "a[n]", "{k:KK}"; "one line")]
#[test_case("{t:2, u:2, n:NN, v:3}", "a[t, u, n, v]", "{t:2, u:2, k:KK, v:3}"; "between others")]
fn the_largest_cells_and_their_numbers(ty: &str, x: &str, y: &str) {
    let Some(device) = device() else { return };
    for (n, k) in [(1, 1), (8, 2), (8, 8), (64, 4), (250, 8), (512, 5), (513, 3), (1040, 40), (600, 600)] {
        for dtype in ["bf16", "f16", "f32", "i32", "i64"] {
            let ty = format!("{} {dtype}", ty.replace("NN", &n.to_string()));
            let whole = dtype.starts_with('i');
            let small = match dtype { "bf16" => 2f64.powi(-133), "f16" => 2f64.powi(-24), _ => 2f64.powi(-149) };
            // numbers that an `f32` does not have, or those that are no usual ones
            let odd = match dtype {
                "i32" => [2147483647.0, -2147483648.0, 16777217.0, 16777216.0, -16777217.0, 0.0, 1.0],
                "i64" => [9007199254740991.0, -9007199254740991.0, 4294967296.0, 4294967297.0, -4294967296.0, 0.0, 1.0],
                _ => [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, small, -small],
            };
            let sizes = shape(&ty);
            let behind: usize = sizes[ty.split(',').position(|a| a.contains("n:")).unwrap() + 1..].iter().product();
            let cells = |kind: usize| (0..sizes.iter().product()).map(|i: usize| match kind {
                0 => odd[i * 5 % 11 % 7],
                1 if i % 97 == 3 => odd[i / 97 % 7],
                1 => ((i * 7919 % 251) as f64 - 125.0) / if whole { 1.0 } else { 8.0 },
                2 => odd[1], // all the same, so only the numbers say which is which
                _ => if i / behind % n == n - 1 { 5.0 } else { (i % 4) as f64 }, // the last one is the largest
            }).collect();
            let made = y.replace("KK", &k.to_string());
            for kind in 0..4 {
                let own = [("a", Tensor::new(sizes.clone(), cells(kind)))];
                let run = |d: &dyn Device, on: &str, line: &str| with(d, &format!("topk {x} {n} {k} {dtype} {kind} {on}").replace(['[', ']', ','], " "), &[&ty], line, &own).unwrap();
                for (a, b, on) in [("y", "z", "cells"), ("z", "y", "numbers")] {
                    let line = format!("  chip:e1: topk {x} over=n k=k:{k} → {a} : {made} {dtype} ^, {b} : {made} i32 ^  after(chip:la)\n");
                    let gpu = run(&device, &format!("{on} gpu"), &line);
                    same_bits(&gpu, &run(&moonlet_cpu::kernels(), &format!("{on} cpu"), &line));
                }
            }
        }
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// The two results have different steps: `y` is written into the whole value that the loop makes, and `n` is not.
#[test]
fn results_that_lie_apart() {
    let Some(device) = device() else { return };
    let line = "  chip:lp: loop i:2 → y : {k:3, t:6} f32 ^, w : {k:3, t:6} i32 ^  after(chip:la)
    chip:e1: topk a[n, t/i] over=n k=k:3 → p : {k:3, t:6/i} f32 ^, n : {k:3, t:6/i} i32 ^
    chip:e2: clamp_max n[k, t/i] by=1e3 → q : {k:3, t:6/i} i32 ^  after(chip:e1)
    yield p, q\n";
    for lines in [line.to_string(), line.replace("→ y :", "→ v :").replace(", w :", ", y :")] {
        let (gpu, cpu) = both(&device, "topk apart", &["{n:40, t:6} f32"], &lines).unwrap();
        same_bits(&gpu, &cpu);
    }
}

/// All NaN are the same, whatever their bits are: a negated one has another sign.
#[test]
fn every_nan_is_the_largest() {
    let Some(device) = device() else { return };
    let a = Tensor::new(vec![6], vec![f64::NAN, 1.0, f64::INFINITY, 2.0, f64::NAN, 3.0]);
    for dtype in ["bf16", "f16", "f32"] {
        // −2, NaN, −3, NaN, 1, ∞
        let line = format!("  chip:e1: rotate_half a[n] axis=n → r : {{n:6}} {dtype} ^  after(chip:la)\n  chip:e2: topk r[n] over=n k=k:5 → v : {{k:5}} {dtype} ^, y : {{k:5}} i32 ^  after(chip:e1)\n");
        assert_eq!(with(&device, &format!("nan {dtype}"), &[&format!("{{n:6}} {dtype}")], &line, &[("a", a.clone())]).unwrap().data(), [1.0, 3.0, 5.0, 4.0, 0.0]);
    }
}

/// The first cell that `topk` gives is the one that `amax` gives.
#[test]
fn the_largest_one_is_that_of_amax() {
    let Some(device) = device() else { return };
    let odd = [f64::NAN, -0.0, 0.0, -1.0, f64::NEG_INFINITY, 3.0];
    let a = Tensor::new(vec![6, 700], (0..4200).map(|i| odd[(i / 700 + (i % 700).min(5)).min(5)]).collect());
    for dtype in ["bf16", "f16", "f32"] {
        let run = |op: &str, more: &str| {
            let line = format!("  chip:e1: {op} → y : {{t:6{}}} {dtype} ^{more}  after(chip:la)\n", if more.is_empty() { "" } else { ", k:1" });
            with(&device, &format!("amax and topk {dtype} {}", more.len()), &[&format!("{{t:6, n:700}} {dtype}")], &line, &[("a", a.clone())]).unwrap()
        };
        let [first, top] = [run("topk a[t, n] over=n k=k:1", ", z : {t:6, k:1} i32 ^"), run("amax a[t, n] over=n", "")];
        same_bits(&first.reshaped(vec![6]), &top);
    }
}

/// −∞ stands for no cells, and whole numbers do not have it. The least one is a cell like others.
#[test]
fn the_largest_of_nothing() {
    let Some(device) = device() else { return };
    let run = |d: &dyn Device, on: &str, dtype: &str, n: usize, x: f64| {
        let line = format!("  chip:e1: amax a[t, n] over=n → y : {{t:3}} {dtype} ^  after(chip:la)\n");
        with(d, &format!("nothing {dtype} {n} {on}"), &[&format!("{{t:3, n:{n}}} {dtype}")], &line, &[("a", Tensor::full(vec![3, n], x))])
    };
    for dtype in ["bf16", "f16", "f32"] {
        for n in [0, 5] {
            let own = run(&device, "gpu", dtype, n, f64::NEG_INFINITY).unwrap();
            assert_eq!(own.data(), [f64::NEG_INFINITY; 3]);
            same_bits(&own, &run(&moonlet_cpu::kernels(), "cpu", dtype, n, f64::NEG_INFINITY).unwrap());
        }
    }
    for (dtype, least) in [("i32", -2147483648.0), ("i64", -9007199254740991.0)] {
        assert_eq!(run(&device, "gpu", dtype, 5, least).unwrap().data(), [least; 3]);
        run(&moonlet_cpu::kernels(), "cpu", dtype, 0, 0.0).unwrap_err();
        let e = run(&device, "gpu", dtype, 0, 0.0).unwrap_err().to_string();
        assert!(e.contains(&format!("`{dtype}` does not have a result of `amax a[t, n] over=n`: it is too large, or that of no cells")), "{e}");
    }
}

/// There is no kernel for these: the cells are where they were, or are copied. Every type has numbers here that only it has.
#[test_case("cut a[t, h] h→p:700 from=5", "{t:6, p:700}"; "cut of every line")]
#[test_case("cut a[t, h] t→p:2 from=3", "{p:2, h:1040}"; "cut of some lines")]
#[test_case("select a[t, h] axis=h index=1039", "{t:6}"; "select the last of every line")]
#[test_case("select a[t, h] axis=t index=3", "{h:1040}"; "select a line")]
#[test_case("join a[t, h], b[k, t] h,k→at", "{t:6, at:1047}"; "join along the lines")]
#[test_case("join b[k, t], a[t, h] k,h→at", "{at:1047, t:6}"; "join of columns")]
#[test_case("join a[t, h], c[t, h], a[t, h], c[t, h], a[t, h] t,t,t,t,t→at", "{at:30, h:1040}"; "join of five")]
fn cells_that_only_move(op: &str, y: &str) {
    let Some(device) = device() else { return };
    for (dtype, cell) in [("bf16", 2f64.powi(-133)), ("f16", 2f64.powi(-24)), ("f32", 2f64.powi(-149)), ("i32", -2147483647.0), ("i64", 9007199254740991.0)] {
        let types = [format!("{{t:6, h:1040}} {dtype}"), format!("{{k:7, t:6}} {dtype}"), format!("{{t:6, h:1040}} {dtype}")];
        let types: Vec<&str> = types.iter().map(|t| &**t).collect();
        let own: Vec<(&str, Tensor)> = ["a", "b", "c"].iter().zip(&types).enumerate().map(|(k, (name, ty))| {
            let shape = shape(ty);
            let cells = (0..shape.iter().product()).map(|i: usize| match i % 5 {
                0 => cell,
                1 if !dtype.starts_with('i') => [f64::NAN, -0.0, f64::INFINITY][i / 5 % 3],
                _ => ((i * 31 + k * 7) % 113) as f64,
            }).collect();
            (*name, Tensor::new(shape, cells))
        }).collect();
        let after = if op.contains("c[") { "chip:la, chip:lc" } else if op.contains("b[") { "chip:la, chip:lb" } else { "chip:la" };
        // and then an instruction with a kernel reads them
        let sign = if dtype.starts_with('i') { "clamp_max x[AXES] by=100" } else { "scale x[AXES] by=-1" };
        let axes: Vec<&str> = y.trim_matches(['{', '}']).split(", ").map(|a| a.split(':').next().unwrap()).collect();
        let next = sign.replace("AXES", &axes.join(", "));
        for (what, lines) in [
            ("alone", format!("  chip:e1: {op} → y : {y} {dtype} ^  after({after})\n")),
            ("read", format!("  chip:e1: {op} → x : {y} {dtype} ^  after({after})\n  chip:e2: {next} → y : {y} {dtype} ^  after(chip:e1)\n")),
        ] {
            let name = |on: &str| format!("moved {} {dtype} {what} {on}", op.replace(['[', ']', ',', '→'], " "));
            let own = &own[..];
            same_bits(&with(&device, &name("gpu"), &types, &lines, own).unwrap(), &with(&moonlet_cpu::kernels(), &name("cpu"), &types, &lines, own).unwrap());
        }
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Numbers that an `f32` does not have: it would lose the last digit of them.
#[test_case("maximum a[t, n], b[t, n]", "{t:3, n:NN}"; "maximum")]
#[test_case("minimum a[t, n], b[t, n]", "{t:3, n:NN}"; "minimum")]
#[test_case("clamp_min a[t, n] by=16777217", "{t:3, n:NN}"; "clamp_min")]
#[test_case("clamp_max a[t, n] by=-16777217", "{t:3, n:NN}"; "clamp_max")]
#[test_case("sum a[t, n] over=n", "{t:3}"; "sum")]
#[test_case("amax a[t, n] over=n", "{t:3}"; "amax")]
#[test_case("amax a[t, n] over=t", "{n:NN}"; "amax of the first axis")]
#[test_case("sum a[t, n] over=t", "{n:NN}"; "sum of the first axis")]
fn whole_numbers_to_the_last_one(op: &str, y: &str) {
    let Some(device) = device() else { return };
    for (dtype, base) in [("i32", 16777216.0), ("i64", 1099511627776.0)] {
        for n in [5, 1040] {
            let ty = format!("{{t:3, n:{n}}} {dtype}");
            let cells = |by: usize| Tensor::new(vec![3, n], (0..3 * n).map(|k| if (k + by).is_multiple_of(3) { -2.0 * base } else { base } + (k * by % 7) as f64).collect());
            let line = format!("  chip:e1: {op} → y : {} {dtype} ^  after(chip:la)\n", y.replace("NN", &n.to_string()));
            let run = |d: &dyn Device, on: &str| with(d, &format!("whole {} {n} {dtype} {on}", op.replace(['[', ']', ','], " ")), &[&ty, &ty], &line, &[("a", cells(1)), ("b", cells(2))]).unwrap();
            same_bits(&run(&device, "gpu"), &run(&moonlet_cpu::kernels(), "cpu"));
            assert!(cells(1).data().iter().any(|x| *x as f32 as f64 != *x), "an f32 would do");
        }
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// A sum on the way can be too large, but not the last one.
#[test_case("i32", &[2147483647.0, 1.0, -1.0], Some(2147483647.0); "the largest i32")]
#[test_case("i32", &[-2147483647.0, -1.0], Some(-2147483648.0); "the smallest i32")]
#[test_case("i32", &[2147483647.0, 1.0], None; "one more than an i32 has")]
#[test_case("i32", &[-2147483648.0, -1.0], None; "one less than an i32 has")]
#[test_case("i32", &[2147483647.0, 2147483647.0, 2.0], None; "a multiple of 2^32, which looks like 0")]
#[test_case("i64", &[9007199254740991.0, 1.0, -1.0], Some(9007199254740991.0); "the largest i64 that the runtime holds")]
#[test_case("i64", &[9007199254740991.0, 1.0], None; "one more than that")]
#[test_case("i64", &[-9007199254740991.0, -2.0], None; "less than that")]
fn a_sum_that_is_too_large(dtype: &str, cells: &[f64], want: Option<f64>) {
    let Some(device) = device() else { return };
    let ty = format!("{{n:{}}} {dtype}", cells.len());
    let a = Tensor::new(vec![cells.len()], cells.to_vec());
    // a later value is right, and only that one leaves the device
    let lines = format!("  chip:e1: sum a[n] over=n → s : {{}} {dtype} ^  after(chip:la)\n  chip:e2: clamp_max s[] by=5 → y : {{}} {dtype} ^  after(chip:e1)\n");
    let run = |d: &dyn Device, on: &str| with(d, &format!("large {cells:?} {on}"), &[&ty], &lines, &[("a", a.clone())]);
    let (own, cpu) = (run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
    match want {
        Some(sum) => {
            assert_eq!((own.unwrap().data(), cpu.unwrap().data()), (&[sum.min(5.0)][..], &[sum.min(5.0)][..]));
        }
        None => {
            let (e, _) = (own.unwrap_err().to_string(), cpu.unwrap_err());
            assert!(e.contains(&format!("`{dtype}` does not have a result of `sum a[n] over=n`")), "{e}");
        }
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// 2^63 is reached by 1025 cells, and 2^64 by 2049: the sum would be small again.
#[test]
fn a_sum_that_is_too_large_for_64_bits() {
    let Some(device) = device() else { return };
    for n in [1025, 2049, 3000] {
        let a = Tensor::full(vec![n], 9007199254740991.0);
        let e = with(&device, &format!("64 bits {n}"), &[&format!("{{n:{n}}} i64")], "  chip:e1: sum a[n] over=n → y : {} i64 ^  after(chip:la)\n", &[("a", a)]).unwrap_err().to_string();
        assert!(e.contains("`i64` does not have a result of `sum a[n] over=n`"), "{n}: {e}");
    }
}

/// The number is refused before anything runs.
#[test_case("i32", "0.5"; "a fraction")]
#[test_case("i32", "3e9"; "more than the type has")]
#[test_case("i32", "inf"; "infinity")]
#[test_case("i32", "-inf"; "minus infinity")]
fn a_limit_that_the_type_does_not_have(dtype: &str, by: &str) {
    let Some(device) = device() else { return };
    let line = format!("  chip:e1: clamp_min a[t] by={by} → y : {{t:4}} {dtype} ^  after(chip:la)\n");
    let e = both(&device, &format!("limit {by}"), &[&format!("{{t:4}} {dtype}")], &line).unwrap_err().to_string();
    assert!(e.contains(&format!("is {}, but the values are of i32, so it has to be a whole number that this type has", by.parse::<f64>().unwrap())), "{e}");
}

/// Also a divisor of 0: an infinity with the sign of the other operand, and NaN for 0 / 0.
#[test_case(300; "any size")]
#[test_case(304; "a multiple of 16")]
fn quotients(n: usize) {
    let Some(device) = device() else { return };
    for (dtype, digits) in [("bf16", 8), ("f16", 11), ("f32", 24)] {
        let ty = format!("{{t:3, n:{n}}} {dtype}");
        let b = Tensor::new(vec![3, n], (0..3 * n).map(|k| if k % 7 == 0 { 0.0 } else { (k % 13) as f64 - 6.25 }).collect());
        let a = Tensor::new(vec![3, n], (0..3 * n).map(|k| (k % 5) as f64 - 2.0).collect());
        let line = format!("  chip:e1: div a[t, n], b[t, n] → y : {ty} ^  after(chip:la)\n");
        let run = |d: &dyn Device, name: &str| with(d, &format!("div {dtype} {n} {name}"), &[&ty, &ty], &line, &[("a", a.clone()), ("b", b.clone())]).unwrap();
        let (own, cpu) = (run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
        let finite = |x: &Tensor| Tensor::new(x.shape().to_vec(), x.data().iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect());
        same(&finite(&own), &finite(&cpu), digits);
        let others = |x: &Tensor| x.data().iter().filter(|v| !v.is_finite()).map(f64::to_string).collect::<Vec<_>>();
        assert_eq!(others(&own), others(&cpu));
        assert!(["inf", "-inf", "NaN"].iter().all(|v| others(&cpu).iter().any(|o| o == v)));
    }
}

fn whole_numbers(shape: &[usize], of: impl Fn(usize) -> usize) -> Tensor {
    Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|k| of(k) as f64).collect())
}

/// The numbers of both axes are read, so the t need not be in order.
#[test_case("tok:37, heads:3, t:50", "tok:37", "t:50"; "any size")]
#[test_case("tok:32, heads:3, t:1040", "tok:32", "t:1040"; "a multiple of 16")]
#[test_case("t:9, tok:20", "tok:20", "t:9"; "the axis that sees is the last one")]
#[test_case("b:2, tok:5, heads:3, t:6", "b:2, tok:5", "b:2, t:6"; "numbers of their own for each b")]
fn cells_that_are_left_out(s: &str, pos: &str, t: &str) {
    let Some(device) = device() else { return };
    let names = |ty: &str| ty.split(", ").map(|a| a.split(':').next().unwrap()).collect::<Vec<_>>().join(", ");
    for (dtype, digits) in [("bf16", 8), ("f16", 11), ("f32", 24)] {
        for (op, outside) in [("causal_inf", f64::NEG_INFINITY), ("causal_zero", 0.0)] {
            let types = [format!("{{{s}}} {dtype}"), format!("{{{pos}}} i32"), format!("{{{t}}} i32")];
            let own = [("b", whole_numbers(&shape(&types[1]), |k| k * 7 % 41)), ("c", whole_numbers(&shape(&types[2]), |k| k * 5 % 41))];
            let line = format!("  chip:e1: {op} a[{}], b[{}], c[{}] → y : {} ^  after(chip:la)\n", names(s), names(pos), names(t), types[0]);
            let run = |d: &dyn Device, name: &str| with(d, &format!("{op} {dtype} {} {name}", s.replace([':', ',', ' '], "")), &types.each_ref().map(|t| &**t), &line, &own).unwrap();
            let (gpu, cpu) = (run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
            let out = |x: &Tensor| x.data().iter().map(|v| *v == outside).collect::<Vec<_>>();
            assert_eq!(out(&gpu), out(&cpu));
            assert!(out(&cpu).contains(&true) && out(&cpu).contains(&false));
            let seen = |x: &Tensor| Tensor::new(x.shape().to_vec(), x.data().iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect());
            same(&seen(&gpu), &seen(&cpu), digits);
        }
    }
}

/// The sums of squares are given, and positive. `count` is the size of the axis.
#[test_case("rmsnorm_apply a[tok, h], b[tok] over=h eps=1e-5", &["{tok:37, h:300}", "{tok:37}"]; "any size")]
#[test_case("rmsnorm_apply a[tok, h], b[tok] over=h eps=1e-5", &["{tok:37, h:1040}", "{tok:37}"]; "a multiple of 16")]
#[test_case("rmsnorm_apply a[h, tok], b[tok] over=h eps=0.5", &["{h:30, tok:37}", "{tok:37}"]; "the first axis")]
#[test_case("rmsnorm_apply a[h], b[] over=h eps=1e-5", &["{h:30}", "{}"]; "one line")]
fn the_second_half_of_rmsnorm(op: &str, types: &[&str]) {
    let Some(device) = device() else { return };
    for (dtype, digits) in [("bf16", 8), ("f16", 11), ("f32", 24)] {
        let types = [format!("{} {dtype}", types[0]), format!("{} {dtype}", types[1])];
        let line = format!("  chip:e1: {op} → y : {} ^  after(chip:la)\n", types[0]);
        let run = |d: &dyn Device, name: &str| with(d, &format!("apply {dtype} {name} {}", types[0]), &types.each_ref().map(|t| &**t), &line, &[("b", whole_numbers(&shape(&types[1]), |k| k + 1))]).unwrap();
        same(&run(&device, "gpu"), &run(&moonlet_cpu::kernels(), "cpu"), digits);
    }
}

/// Every cell is rounded once, to the nearest, and to the even one of two. So nothing may differ, also at the ends of a type.
#[test_case("f32", "bf16"; "to bf16")]
#[test_case("bf16", "f32"; "from bf16")]
#[test_case("f32", "f16"; "to f16")]
#[test_case("f16", "f32"; "from f16")]
#[test_case("i32", "f32"; "from i32")]
fn converted_to_the_last_bit(from: &str, to: &str) {
    let Some(device) = device() else { return };
    for n in [300, 304] {
        let some = [0.0, 1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0, 65504.0, 65519.0, 65520.0, 3e38, 3.4e38, 1e-7, 16777217.0, 16777219.0, 2147483647.0];
        let cell = |k: usize| {
            let v = some.get(k % 19).copied().unwrap_or(k as f64 * 1.2345) * if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            if from == "i32" { v.round().clamp(-2147483648.0, 2147483647.0) } else { v }
        };
        let x = Tensor::new(vec![3, n], (0..3 * n).map(cell).collect());
        // the numbers as the first type has them
        let x = Format::standard(from).round(x).unwrap();
        let line = format!("  chip:e1: convert a[t, n] → y : {{t:3, n:{n}}} {to} ^  after(chip:la)\n");
        let run = |d: &dyn Device, name: &str| with(d, &format!("convert {from} {to} {n} {name}"), &[&format!("{{t:3, n:{n}}} {from}")], &line, &[("a", x.clone())]).unwrap();
        assert_eq!(run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"), "{n}");
    }
}

#[test]
fn whole_numbers_that_are_left_out() {
    let Some(device) = device() else { return };
    let types = ["{tok:5, t:40} i32", "{tok:5} i32", "{t:40} i32"];
    let own = [("a", whole_numbers(&[5, 40], |k| k + 16777217)), ("b", whole_numbers(&[5], |k| k * 9)), ("c", whole_numbers(&[40], |k| k))];
    let line = format!("  chip:e1: causal_zero a[tok, t], b[tok], c[t] → y : {} ^  after(chip:la)\n", types[0]);
    let run = |d: &dyn Device, name: &str| with(d, &format!("causal i32 {name}"), &types, &line, &own).unwrap();
    assert_eq!(run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"));
}

/// Angles as a model writes them: the numbers of the cells, as `f32`, times a frequency.
#[test]
fn angles_from_positions() {
    let Some(device) = device() else { return };
    let line = |k: usize, l: &str| format!("  chip:e{k}: {l} ^  after(chip:la)\n");
    let lines = [
        line(1, "position axis=tok → p : {tok:3000} i32"),
        line(2, "convert p[tok] → f : {tok:3000} f32"),
        line(3, "scale f[tok] by=0.01 → g : {tok:3000} f32"),
        line(4, "mul g[tok], a[hd] → h : {tok:3000, hd:6} f32"),
        line(5, "sin h[tok, hd] → y : {tok:3000, hd:6} f32"),
    ];
    let (own, cpu) = both(&device, "angles", &["{hd:6} f32"], &lines.concat()).unwrap();
    same(&own, &cpu, 20);
}

const ROWS: &str = "update a[row, h], b[tok], c[tok, h] axis=row";

#[test_case(ROWS, &["{row:9, h:50}", "{tok:4}", "{tok:4, h:50}"], 9; "rows of any size")]
#[test_case(ROWS, &["{row:9, h:2064}", "{tok:4}", "{tok:4, h:2064}"], 9; "rows of a multiple of 16")]
#[test_case(ROWS, &["{row:9, h:50}", "{tok:1}", "{tok:1, h:50}"], 9; "one row")]
#[test_case("update a[h, row], b[tok], c[tok, h] axis=row", &["{h:50, row:9}", "{tok:4}", "{tok:4, h:50}"], 9; "columns")]
#[test_case("update a[heads, row, h], b[tok], c[tok, heads, h] axis=row", &["{heads:3, row:9, h:32}", "{tok:4}", "{tok:4, heads:3, h:32}"], 9; "rows in the middle")]
#[test_case("update a[b, row, h], b[b, tok], c[b, tok, h] axis=row", &["{b:3, row:9, h:5}", "{b:3, tok:4}", "{b:3, tok:4, h:5}"], 9; "numbers of their own for each b")]
#[test_case("update a[row, b], b[tok, b], c[tok, b] axis=row", &["{row:9, b:20}", "{tok:4, b:20}", "{tok:4, b:20}"], 9; "numbers of their own for each cell of a row")]
#[test_case("update a[row], b[tok], c[tok] axis=row", &["{row:30}", "{tok:4}", "{tok:4}"], 30; "a row is one cell")]
#[test_case("update a[row, h], b[u, v], c[v, u, h] axis=row", &["{row:9, h:5}", "{u:2, v:3}", "{v:3, u:2, h:5}"], 9; "numbers in another order than their rows")]
fn rows_that_are_written(op: &str, types: &[&str], rows: usize) {
    let Some(device) = device() else { return };
    for dtype in ["bf16", "f16", "f32", "i32"] {
        let types = [format!("{} {dtype}", types[0]), format!("{} i32", types[1]), format!("{} {dtype}", types[2])];
        let ids = shape(&types[1]);
        // 7 has no factor with 9 or 30, so the numbers along an axis are different
        let step = if ids.len() == 2 && op.contains("b[tok, b]") { ids[1] } else { 1 };
        let numbers = whole_numbers(&ids, |k| (k / step * 7 + 2) % rows);
        let given = |ty: &str, n: usize| whole_numbers(&shape(ty), |k| k % 97 + n);
        let own = [("a", given(&types[0], 1)), ("b", numbers), ("c", given(&types[2], 100))];
        let line = format!("  chip:e1: {op} → y : {} ^  after(chip:la)\n", types[0]);
        // once more with a table that is needed later, so that the result gets a place of its own
        let later = if dtype == "i32" { None } else { Some(format!("{}  chip:e2: sub z[{1}], a[{1}] → y : {2} ^  after(chip:e1)\n", line.replace("→ y", "→ z"), op.split(['[', ']']).nth(1).unwrap(), types[0])) };
        for (k, lines) in [Some(line), later].into_iter().flatten().enumerate() {
            let run = |d: &dyn Device, name: &str| with(d, &format!("{dtype} {k} {name} {}", op.replace(['[', ']', ','], " ") + &types.concat()), &types.each_ref().map(|t| &**t), &lines, &own).unwrap();
            assert_eq!(run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"), "{dtype} {k}");
            assert_eq!(device.allocated(), 0, "memory is left");
        }
    }
}

const READ: &str = "lookup a[row, h], b[tok] axis=row";

/// A row can be read more than once.
#[test_case(READ, &["{row:9, h:50}", "{tok:14}"], "{tok:14, h:50}"; "rows of any size")]
#[test_case(READ, &["{row:9, h:2064}", "{tok:14}"], "{tok:14, h:2064}"; "rows of a multiple of 16")]
#[test_case("lookup a[h, row], b[tok] axis=row", &["{h:50, row:9}", "{tok:14}"], "{tok:14, h:50}"; "columns")]
#[test_case("lookup a[heads, row, h], b[u, v] axis=row", &["{heads:3, row:9, h:32}", "{u:2, v:3}"], "{u:2, v:3, heads:3, h:32}"; "rows in the middle and numbers with two axes")]
#[test_case("lookup a[b, row, h], b[b, tok] axis=row", &["{b:3, row:9, h:5}", "{b:3, tok:4}"], "{b:3, tok:4, h:5}"; "numbers of their own for each b")]
#[test_case("lookup a[row, b], b[tok, b] axis=row", &["{row:9, b:20}", "{tok:4, b:20}"], "{tok:4, b:20}"; "numbers of their own for each cell of a row")]
#[test_case("lookup a[row], b[tok] axis=row", &["{row:9}", "{tok:14}"], "{tok:14}"; "a row is one cell")]
#[test_case("lookup a[row, h], b[tok] axis=row", &["{row:1, h:5}", "{tok:3}"], "{tok:3, h:5}"; "a table with one row")]
fn rows_that_are_read(op: &str, types: &[&str], y: &str) {
    let Some(device) = device() else { return };
    let rows = types[0].split("row:").nth(1).unwrap().split([',', '}']).next().unwrap().parse::<usize>().unwrap();
    for dtype in ["bf16", "f16", "f32", "i32"] {
        let types = [format!("{} {dtype}", types[0]), format!("{} i32", types[1])];
        let own = [("a", whole_numbers(&shape(&types[0]), |k| k % 97 + 1)), ("b", whole_numbers(&shape(&types[1]), |k| (k * 7 + 2) % rows))];
        let line = format!("  chip:e1: {op} → y : {y} {dtype} ^  after(chip:la)\n");
        let run = |d: &dyn Device, name: &str| with(d, &format!("{dtype} {name} {}", op.replace(['[', ']', ','], " ") + &types[0]), &types.each_ref().map(|t| &**t), &line, &own).unwrap();
        assert_eq!(run(&device, "gpu"), run(&moonlet_cpu::kernels(), "cpu"), "{dtype}");
        assert_eq!(device.allocated(), 0, "memory is left");
    }
}

/// The table has 4 MiB, so there is room for a second one only with the larger limit.
#[test_case(5 << 20, false, true; "in its place")]
#[test_case(5 << 20, true, false; "the old table is needed later")]
#[test_case(17 << 20, true, true; "two tables")]
fn a_table_is_not_copied(limit: usize, later: bool, fits: bool) {
    let Some(device) = device_with(limit) else { return };
    let ty = "{row:1024, h:1024} f32";
    let mut lines = format!("  chip:e1: {ROWS} → z : {ty} ^  after(chip:la)\n  chip:e2: scale z[row, h] by=2 → {} : {ty} ^  after(chip:e1)\n", if later { "w" } else { "y" });
    if later {
        lines += &format!("  chip:e3: add w[row, h], a[row, h] → y : {ty} ^  after(chip:e2)\n");
    }
    let types = [ty, "{tok:2} i32", "{tok:2, h:1024} f32"];
    let run = |d: &dyn Device, name: &str| with(d, &format!("in place {name} {limit} {later}"), &types, &lines, &[("b", whole_numbers(&[2], |k| 1023 - k * 1000))]);
    match run(&device, "gpu") {
        Ok(own) => same(&own, &run(&moonlet_cpu::kernels(), "cpu").unwrap(), 24),
        Err(e) => assert!(!fits && e.to_string().contains("a value needs 4194304 bytes"), "{e}"),
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// The error has the same words as on the CPU. A row can be read twice, but not written.
#[test_case(ROWS, &[1, 9], "the cell [1] of b is 9, but the table or cache whose entry it names has only the entries 0 to 8"; "no such row to write")]
#[test_case(ROWS, &[3, 3], "the cell [1] of b is 3, as is one before it, but each row can be written only once"; "a row twice")]
#[test_case(READ, &[1, 9], "the cell [1] of b is 9, but the table or cache whose entry it names has only the entries 0 to 8"; "no such row to read")]
fn wrong_numbers(op: &str, ids: &[usize], why: &str) {
    let Some(device) = device() else { return };
    let read = op == READ;
    let line = format!("  chip:e1: {op} → y : {{{}, h:5}} f32 ^  after(chip:la)\n", if read { "tok:2" } else { "row:9" });
    let types = ["{row:9, h:5} f32", "{tok:2} i32", "{tok:2, h:5} f32"];
    let types = if read { &types[..2] } else { &types[..] };
    for (name, d) in [("gpu", &device as &dyn Device), ("cpu", &moonlet_cpu::kernels())] {
        let e = with(d, &format!("wrong {name} {read} {}", ids[0]), types, &line, &[("b", whole_numbers(&[2], |k| ids[k]))]).unwrap_err().to_string();
        assert!(e.contains(why), "{name}: {e}");
    }
}

/// The numbers are looked at only when the result is read. Until then they must do no harm: these would be far outside of the memory.
#[test_case(ROWS, "{row:9, h:64}"; "written")]
#[test_case(READ, "{tok:3, h:64}"; "read")]
fn numbers_far_away(op: &str, y: &str) {
    let Some(device) = device() else { return };
    let types = ["{row:9, h:64} f32", "{tok:3} i32", "{tok:3, h:64} f32"];
    let names = if op == ROWS { "row, h" } else { "tok, h" };
    // the numbers get out of use, and another value takes their place, before anybody looks
    let lines = [
        format!("  chip:e1: {op} → z : {y} f32 ^  after(chip:la)\n"),
        "  chip:e2: position axis=tok → p : {tok:3} i32 ^  after(chip:e1)\n".to_string(),
        format!("  chip:e3: silu z[{names}] → y : {y} f32 ^  after(chip:e2)\n"),
    ];
    for far in [-1.0, -2147483648.0, 2147483647.0, 1e9] {
        let ids = Tensor::new(vec![3], vec![0.0, far, 2.0]);
        let types = if op == ROWS { &types[..] } else { &types[..2] };
        let e = with(&device, &format!("far {far} {names}"), types, &lines.concat(), &[("b", ids)]).unwrap_err().to_string();
        assert!(e.contains(&format!("the cell [1] of b is {far}, but the table or cache whose entry it names has only")), "{e}");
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

/// The instruction over all numbers of devices and with padding, so with pieces, and with parts of values whose cells are not next to each other.
#[test_case(PRODUCT, &["{tok:3, hidden:20}", "{hidden:20, ffn:5}"]; "matmul")]
#[test_case(SCORES, &["{tok:3, heads:4, d:6}", "{past:5, heads:4, d:6}"]; "scores")]
#[test_case("mul a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6}", "{hidden:6, z:2, tok:4}"]; "mul with axes in another order")]
#[test_case("add a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "add")]
#[test_case("silu a[tok, hidden]", &["{tok:4, hidden:6}"]; "silu")]
#[test_case("sub a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "sub")]
#[test_case("div a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "div")]
#[test_case("scale a[tok, hidden] by=0.3", &["{tok:4, hidden:6}"]; "scale")]
#[test_case("offset a[tok, hidden] by=0.3", &["{tok:4, hidden:6}"]; "offset")]
#[test_case("exp a[tok, hidden]", &["{tok:4, hidden:6}"]; "exp")]
#[test_case("log a[tok, hidden]", &["{tok:4, hidden:6}"]; "log")]
#[test_case("cos a[tok, hidden]", &["{tok:4, hidden:6}"]; "cos")]
#[test_case("sin a[tok, hidden]", &["{tok:4, hidden:6}"]; "sin")]
#[test_case("softmax a[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2}"]; "softmax")]
#[test_case("rmsnorm a[tok, hidden] over=hidden eps=1e-5", &["{tok:4, hidden:6}"]; "rmsnorm")]
#[test_case("rotate_half a[tok, hidden] axis=hidden", &["{tok:4, hidden:6}"]; "rotate_half")]
#[test_case("sumsq a[tok, hidden] over=hidden", &["{tok:4, hidden:6}"]; "sumsq")]
#[test_case("sum a[tok, hidden] over=hidden", &["{tok:4, hidden:6}"]; "sum")]
#[test_case("amax a[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2}"]; "amax")]
#[test_case("topk a[tok, hidden, z] over=hidden k=best:3", &["{tok:4, hidden:6, z:2}"]; "topk")]
#[test_case("maximum a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "maximum")]
#[test_case("minimum a[tok, hidden], b[hidden]", &["{tok:4, hidden:6}", "{hidden:6}"]; "minimum")]
#[test_case("clamp_min a[tok, hidden] by=0.3", &["{tok:4, hidden:6}"]; "clamp_min above 0")]
#[test_case("clamp_max a[tok, hidden] by=-0.3", &["{tok:4, hidden:6}"]; "clamp_max below 0")]
#[test_case("cut a[tok, hidden, z] hidden→h:3 from=2", &["{tok:4, hidden:6, z:2}"]; "cut")]
#[test_case("join a[tok, h, z], b[z, tok, k] h,k→at", &["{tok:4, h:3, z:2}", "{z:2, tok:4, k:2}"]; "join")]
fn every_split(op: &str, types: &[&str]) {
    let Some(device) = device() else { return };
    let op: Op = op.parse().unwrap();
    for dtype in ["bf16", "f32"] {
        let input = |(k, ty): (usize, &&str)| (format!("{ty} {dtype}").parse().unwrap(), Tensor::random(&shape(&format!("{ty} {dtype}")), k as u64));
        let tried = check_rules(&op, &types.iter().enumerate().map(input).collect::<Vec<_>>(), &device).unwrap();
        assert!(tried.iter().any(|t| t.refused.is_none() && t.padded.is_some()), "{tried:?}");
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// The sums of squares are positive. Each device has a piece of the lines, and has to divide by the size of all of them.
#[test]
fn every_split_of_the_second_half_of_rmsnorm() {
    let Some(device) = device() else { return };
    let op: Op = "rmsnorm_apply a[tok, h], b[tok] over=h eps=1e-5".parse().unwrap();
    for dtype in ["bf16", "f32"] {
        let x = [(format!("{{tok:4, h:6}} {dtype}").parse().unwrap(), Tensor::random(&[4, 6], 1)), (format!("{{tok:4}} {dtype}").parse().unwrap(), whole_numbers(&[4], |k| k + 1))];
        let tried = check_rules(&op, &x, &device).unwrap();
        assert!(tried.iter().any(|t| t.refused.is_none() && t.padded.is_some()), "{tried:?}");
    }
}

/// The operands with whole numbers: positions and rows, which count in the whole value also where a device has a piece of it.
#[test_case("causal_inf a[tok, t], b[tok], c[t]", &["{tok:4, t:6}", "{tok:4}", "{t:6}"]; "causal_inf")]
#[test_case("causal_zero a[tok, t], b[tok], c[t]", &["{tok:4, t:6}", "{tok:4}", "{t:6}"]; "causal_zero")]
#[test_case("update a[row, h], b[tok], c[tok, h] axis=row", &["{row:6, h:4}", "{tok:2}", "{tok:2, h:4}"]; "update")]
#[test_case("lookup a[row, h], b[tok] axis=row", &["{row:6, h:4}", "{tok:2}"]; "lookup")]
fn every_split_with_numbers(op: &str, types: &[&str]) {
    let Some(device) = device() else { return };
    let op: Op = op.parse().unwrap();
    let update = ["update", "lookup"].contains(&op.mnemonic());
    for dtype in ["bf16", "f32"] {
        let input = |(k, ty): (usize, &&str)| {
            let whole = if update { k == 1 } else { k > 0 };
            let ty = format!("{ty} {}", if whole { "i32" } else { dtype });
            let x = if whole { whole_numbers(&shape(&ty), |i| if update { 5 - 4 * i } else { i }) } else { Tensor::random(&shape(&ty), k as u64) };
            (ty.parse().unwrap(), x)
        };
        let tried = check_rules(&op, &types.iter().enumerate().map(input).collect::<Vec<_>>(), &device).unwrap();
        assert!(tried.iter().any(|t| t.refused.is_none() && t.padded.is_some()), "{tried:?}");
    }
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// `position` on every device of a program where the axis is split, and with padding.
#[test_case("tok:12/chip", &[&[0, 1, 2], &[3, 4, 5], &[6, 7, 8], &[9, 10, 11]]; "pieces")]
#[test_case("tok:10▹12/chip", &[&[0, 1, 2], &[3, 4, 5], &[6, 7, 8], &[9, 0, 0]]; "the last piece has padding")]
#[test_case("tok:5▹8/chip", &[&[0, 1], &[2, 3], &[4, 0], &[0, 0]]; "nothing but padding")]
fn positions_of_a_piece(axis: &str, want: &[&[usize]]) {
    let Some(device) = device() else { return };
    let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 4\n\nprogram\n  chip:e1: position axis=tok → y : {{{axis}}} i32\n  return y\n");
    let p = DeviceProgram::parse("test", &text).unwrap();
    for (k, want) in want.iter().enumerate() {
        let y = Ready::new(&p, k, &device, Path::new("")).unwrap().run(&mut Nobody).unwrap().remove(0);
        assert_eq!(y, whole_numbers(&[want.len()], |i| want[i]), "chip {k}");
    }
}

const FULL: &str = "a value needs 4194304 bytes, but 4194304 of the 6291456 bytes that this device may use are taken: split the value over more devices, or allow more";

/// The operand is needed again at the end, so the operand and the result have to be there at once.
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

/// The same program with a topology that gives this device a part of its memory. The smaller limit counts, and says what it is.
#[test_case(1 << 30, "size=12MiB", 2, "dram has no room: a value needs 4194304 bytes, and 4194304 of the 6291456 that each of 2 devices has are taken. The topology says: memory dram of node  dram size=12MiB"; "a half that is too small")]
#[test_case(1 << 30, "size=16MiB", 2, ""; "a half that is just enough")]
#[test_case(1 << 30, "size=6MiB", 2, "dram has no room: a value needs 4194304 bytes, and 0 of the 3145728 that each of 2 devices has are taken. The topology says: memory dram of node  dram size=6MiB"; "too small for one value")]
#[test_case(6 << 20, "size=16MiB", 1, FULL; "the limit of the device is smaller")]
fn a_memory_of_the_topology(limit: usize, size: &str, devices: usize, why: &str) {
    let Some(device) = device_with(limit) else { return };
    let ty = "{t:1024, h:1024} f32 ^";
    let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × {devices}\nmemory dram of node  dram {size}\n\nprogram\n  chip:la: load a ← ext → a : {ty}\n  chip:e1: silu a[t, h] → z : {ty}  after(chip:la)\n  chip:e2: add z[t, h], a[t, h] → y : {ty}  after(chip:e1)\n  return y\n");
    let p = DeviceProgram::parse("test", &text).unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("topology-{limit}-{size}-{devices}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    npy::write(&dir.join("a.npy"), &whole_numbers(&[1024, 1024], |k| k % 7), &Format::f64()).unwrap();
    let made = Ready::new(&p, 0, &device, &dir).and_then(|r| r.run(&mut Nobody));
    let said = made.map_or_else(|e| e.to_string(), |_| String::new());
    assert!(said.contains(why) && said.is_empty() == why.is_empty(), "{said}");
    assert_eq!(device.allocated(), 0, "memory is left");
}

/// Sizes are rounded up for the next owner, but not if a value has room only without that: two times 300 cells are 2400 bytes.
#[test]
fn the_last_bytes_of_a_memory() {
    let Some(device) = device_with(2400) else { return };
    let (own, cpu) = both(&device, "last bytes", &["{t:300} f32"], "  chip:e1: silu a[t] → z : {t:300} f32 ^  after(chip:la)\n  chip:e2: add z[t], a[t] → y : {t:300} f32 ^  after(chip:e1)\n").unwrap();
    same(&own, &cpu, 20);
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

/// The instruction is refused before anything runs, with the names of the kernels that there are.
#[test]
fn an_instruction_without_a_kernel() {
    let Some(device) = device() else { return };
    let e = both(&device, "refused", &["{t:4} f32"], "  chip:e1: convert a[t] → y : {t:4} i32 ^  after(chip:la)\n").unwrap_err().to_string();
    assert!(e.contains("no kernel for `convert` of `f32, i32`; there are: matmul bf16"), "{e}");
}
