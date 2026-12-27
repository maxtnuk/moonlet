//! What the instructions compute, against numbers worked out by hand and not by this crate; and that no padded cell gets into
//! a result.

use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_3, FRAC_PI_6};
use moonlet::ops::Kind;
use moonlet_cpu::{Cpu, PlanError};
use moonlet::OpDef;
use moonlet_runtime::{block, Backend, Compute, Kernels, Tensor, Unsupported};
use moonlet_split::DeviceProgram;
use std::collections::HashMap;
use test_case::test_case;

fn program(devices: usize, lines: &str) -> String {
    let text = format!("topology\n  level chip device\n  level node = chip × {devices}  nvswitch bw=900\n\nprogram\n{lines}");
    moonlet_split::split(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))["p0.prog"].clone()
}

/// Runs the lines on every device up to the first collective, and gives the pieces of what that reads, for example a partial sum. Without
/// one, gives the pieces of the returned value.
fn run(devices: usize, lines: &str, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>, String> {
    let p = DeviceProgram::parse("p0.prog", &program(devices, lines)).unwrap();
    let one = |d: usize| {
        let mut values: HashMap<String, Tensor> = HashMap::new();
        for s in &p.steps {
            let (op, out) = (&s.placed.instr.op, &s.placed.instr.out);
            let made = match op.kind() {
                Kind::Load { source, .. } => {
                    let whole = inputs.iter().find(|(n, _)| *n == source.to_string()).unwrap().1;
                    whole.block(&block(&p.machine, &out.ty, d).map_err(|e| e.to_string())?)
                }
                Kind::Collective(_) => return Ok(values.remove(&s.placed.instr.reads()[0].to_string()).unwrap()),
                _ => {
                    let c = Compute::new(&p, s, d).map_err(|e| e.to_string())?;
                    Cpu.supports(&c).map_err(|e| e.to_string())?;
                    Cpu.run(&c, &c.inputs.iter().map(|v| &values[&v.name.to_string()]).collect::<Vec<_>>()).map_err(|e| e.to_string())?
                }
            };
            assert_eq!(made.shape(), p.machine.local_shape(&out.ty).map_err(|e| e.to_string())?);
            values.insert(out.name.to_string(), made);
        }
        Ok(values.remove(&p.returns[0].to_string()).unwrap())
    };
    (0..devices).map(one).collect()
}

/// A backend made from the table of this one keeps values `in` a memory with all others, as this one does. A table of somebody else has to ask for it.
#[test_case(moonlet_cpu::kernels() => 0; "the table of this backend")]
#[test_case(Kernels::new("other") => 3; "another table")]
fn other_memories(mut backend: Kernels) -> usize {
    let def: OpDef = "twice x{*} → {*}".parse().unwrap();
    backend.add_fn(def, |_, _| unreachable!()).unwrap();
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  memory dram of chip  dram size=1GiB\n  memory l1 of chip  scratchpad size=1KiB  from dram bw=64\n\nop twice x{*} → {*}\n\nprogram\n  \
        chip:ld1: load x ← ext → x : {a:4} f64 ^\n  chip:cp1: copy x[a] → x.l1 : {a:4} f64 ^ in l1  after(chip:ld1)\n  chip:t1: twice x.l1[a] → y.l1 : {a:4} f64 ^ in l1  after(chip:cp1)\n  chip:cp2: copy y.l1[a] → y : {a:4} f64 ^  after(chip:t1)\n  return y\n";
    Unsupported::of(&DeviceProgram::parse("p0.prog", &moonlet_split::split(text).unwrap()["p0.prog"]).unwrap(), 0, &backend).len()
}

/// What this backend says about the lines that it cannot compute.
fn refused(p: &DeviceProgram) -> Vec<String> {
    Unsupported::of(p, 0, &Cpu).iter().map(|line| line.to_string()).collect()
}

/// One instruction on one device. `inputs` are names, types and cells.
fn alone(op: &str, inputs: &[(&str, &str, &[f64])], out: &str) -> Result<Vec<f64>, String> {
    let (mut lines, mut after, mut cells) = (String::new(), vec![], vec![]);
    for (k, (name, ty, x)) in inputs.iter().enumerate() {
        let shape = ty.parse::<moonlet::Type>().unwrap().axes.iter().map(|a| if let moonlet::Size::Exact(n) = a.size { n } else { panic!("no size") }).collect();
        lines += &format!("  chip:ld{}: load {name} ← ext → {name} : {ty} ^\n", k + 1);
        after.push(format!("chip:ld{}", k + 1));
        cells.push((*name, Tensor::new(shape, x.to_vec())));
    }
    lines += &format!("  chip:m1: {op} → y : {out} ^  after({})\n  return y\n", after.join(", "));
    Ok(run(1, &lines, &cells.iter().map(|(n, x)| (*n, x)).collect::<Vec<_>>())?.remove(0).data().to_vec())
}

#[track_caller]
fn near(got: &[f64], want: &[f64]) {
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-14), "{got:?} instead of {want:?}");
}

#[test]
fn matmul() {
    // two rows by two columns: [[1, 2], [3, 4]] · [[5, 6], [7, 8]]
    let (a, b) = (&[1.0, 2.0, 3.0, 4.0][..], &[5.0, 6.0, 7.0, 8.0][..]);
    assert_eq!(alone("matmul a[i, k], b[k, j] contract=k", &[("a", "{i:2, k:2} f64", a), ("b", "{k:2, j:2} f64", b)], "{i:2, j:2} f64").unwrap(), [19.0, 22.0, 43.0, 50.0]);
    // the summed axis is the first one of a and the last one of b
    assert_eq!(alone("matmul a[k, i], b[j, k] contract=k", &[("a", "{k:2, i:2} f64", a), ("b", "{j:2, k:2} f64", b)], "{i:2, j:2} f64").unwrap(), [23.0, 31.0, 34.0, 46.0]);
    // z is in both and stays: 1·5 + 2·7 and 3·6 + 4·8
    assert_eq!(alone("matmul a[z, k], b[k, z] contract=k", &[("a", "{z:2, k:2} f64", a), ("b", "{k:2, z:2} f64", b)], "{z:2} f64").unwrap(), [19.0, 50.0]);
    // both are summed: 1·5 + 2·7 + 3·6 + 4·8
    assert_eq!(alone("matmul a[k, g], b[g, k] contract=k,g", &[("a", "{k:2, g:2} f64", a), ("b", "{g:2, k:2} f64", b)], "{} f64").unwrap(), [69.0]);
    // nothing is summed along i and j: all products
    assert_eq!(alone("matmul a[i, k], b[k, j] contract=k", &[("a", "{i:2, k:1} f64", &a[..2]), ("b", "{k:1, j:2} f64", &b[..2])], "{i:2, j:2} f64").unwrap(), [5.0, 6.0, 10.0, 12.0]);
}

#[test]
fn mul_and_add() {
    let (x, w) = (("x", "{t:2, h:3} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]), ("w", "{h:3} f64", &[10.0, 20.0, 30.0][..]));
    assert_eq!(alone("mul x[t, h], w[h]", &[x, w], "{t:2, h:3} f64").unwrap(), [10.0, 40.0, 90.0, 40.0, 100.0, 180.0]);
    assert_eq!(alone("add x[t, h], w[h]", &[x, w], "{t:2, h:3} f64").unwrap(), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    // the axes are in another order, and the result has that of the first operand
    let v = ("v", "{h:3, t:2} f64", &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0][..]);
    assert_eq!(alone("add x[t, h], v[h, t]", &[x, v], "{t:2, h:3} f64").unwrap(), [11.0, 32.0, 53.0, 24.0, 45.0, 66.0]);
    // no axis in common
    let u = ("u", "{t:2} f64", &[1.0, 2.0][..]);
    assert_eq!(alone("mul u[t], w[h]", &[u, w], "{t:2, h:3} f64").unwrap(), [10.0, 20.0, 30.0, 20.0, 40.0, 60.0]);
    assert_eq!(alone("add w[h], w[h]", &[w], "{h:3} f64").unwrap(), [20.0, 40.0, 60.0]);
}

#[test]
fn differences_and_quotients() {
    let x = ("x", "{t:2, h:2} f64", &[1.0, 2.0, 3.0, 4.0][..]);
    let w = ("w", "{h:2} f64", &[4.0, 0.0][..]);
    assert_eq!(alone("sub x[t, h], w[h]", &[x, w], "{t:2, h:2} f64").unwrap(), [-3.0, 2.0, -1.0, 4.0]);
    assert_eq!(alone("sub w[h], x[t, h]", &[w, x], "{h:2, t:2} f64").unwrap(), [3.0, 1.0, -2.0, -4.0]);
    assert_eq!(alone("div w[h], x[t, h]", &[w, x], "{h:2, t:2} f64").unwrap(), [4.0, 4.0 / 3.0, 0.0, 0.0]);
    // a division by 0 does not stop the run
    assert_eq!(alone("div x[t, h], w[h]", &[x, w], "{t:2, h:2} f64").unwrap(), [0.25, f64::INFINITY, 0.75, f64::INFINITY]);
}

/// Entry `a` sees the entries up to `pos[a]`, and that one too.
#[test_case("causal_inf", f64::NEG_INFINITY; "with -∞")]
#[test_case("causal_zero", 0.0; "with 0")]
fn causal(name: &str, outside: f64) {
    let inputs: [(&str, &str, &[f64]); 3] = [("s", "{a:2, b:3} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ("pos", "{a:2} i32", &[1.0, 0.0]), ("n", "{b:3} i32", &[0.0, 1.0, 2.0])];
    let got = alone(&format!("{name} s[a, b], pos[a], n[b]"), &inputs, "{a:2, b:3} f64").unwrap();
    assert_eq!(got, [1.0, 2.0, outside, 4.0, outside, outside]);
}

/// Rows 0 1 2 3 and 4 5 6 7.
#[test_case("cut x[t, h] h→p:2 from=1", "{t:2, p:2} f64", &[1.0, 2.0, 5.0, 6.0]; "along the last axis")]
#[test_case("cut x[t, h] h→p:1 from=3", "{t:2, p:1} f64", &[3.0, 7.0]; "the last cell")]
#[test_case("cut x[t, h] t→p:1 from=1", "{p:1, h:4} f64", &[4.0, 5.0, 6.0, 7.0]; "along the first axis")]
fn cut(op: &str, ty: &str, want: &[f64]) {
    assert_eq!(alone(op, &[("x", "{t:2, h:4} f64", &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])], ty).unwrap(), want);
}

/// One after the other, in the order of the line. The second operand has its axes in another order.
#[test_case("join x[t, h], w[k, t] h,k→at", "{t:2, at:5} f64", &[1.0, 2.0, 5.0, 7.0, 9.0, 3.0, 4.0, 6.0, 8.0, 10.0]; "along the last axis")]
#[test_case("join w[k, t], x[t, h] k,h→at", "{at:5, t:2} f64", &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 3.0, 2.0, 4.0]; "along the first axis")]
#[test_case("join x[t, h], x[t, h], x[t, h], x[t, h] h,h,h,h→at", "{t:2, at:8} f64", &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]; "one value four times")]
fn join(op: &str, ty: &str, want: &[f64]) {
    let all = [("x", "{t:2, h:2} f64", &[1.0, 2.0, 3.0, 4.0][..]), ("w", "{k:3, t:2} f64", &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0][..])];
    let read = if op.contains('w') { 2 } else { 1 };
    assert_eq!(alone(op, &all[..read], ty).unwrap(), want);
}

/// `split` never writes such a line, so it is put there by hand.
#[test_case("at:5", "at:6" => "chip:m1: join: `at` has 6 cells, but the operands have 5 together"; "a cell that no operand has")]
#[test_case("at:5", "at:4" => "chip:m1: join: `at` has 4 entries here, so there is no 4, counted from 0"; "too few cells")]
fn a_join_has_all_cells(old: &str, new: &str) -> String {
    let text = program(1, "  chip:ld1: load x ← ext → x : {h:2} f64 ^\n  chip:ld2: load w ← ext → w : {k:3} f64 ^\n  chip:m1: join x[h], w[k] h,k→at → y : {at:5} f64 ^  after(chip:ld1, chip:ld2)\n  return y\n");
    refused(&DeviceProgram::parse("p0.prog", &text.replace(old, new)).unwrap()).join(", ")
}

/// The numbers count in the whole value. The last device has only padding, which is 0 and not 6 and 7.
#[test]
fn position() {
    let lines = "  chip:e1: position axis=t → p : {t:5▹8/chip} i32\n  nvswitch:ag1: all_gather p group=chip axis=t order=[0 1 2 3] → y : {t:5▹8} i32 ^  after(chip:e1)\n  return y\n";
    let got = run(4, lines, &[]).unwrap();
    let cells: Vec<Vec<f64>> = got.iter().map(|t| t.data().to_vec()).collect();
    assert_eq!(cells, [[0.0, 1.0], [2.0, 3.0], [4.0, 0.0], [0.0, 0.0]]);
}

#[test_case("scale x[t] by=-0.5", "f64", &[1.0, -3.0], &[-0.5, 1.5]; "scale")]
#[test_case("offset x[t] by=-0.5", "f64", &[1.0, -3.0], &[0.5, -3.5]; "offset")]
#[test_case("clamp_min x[t] by=-0.5", "f64", &[1.0, -3.0], &[1.0, -0.5]; "clamp_min")]
#[test_case("clamp_max x[t] by=0", "i32", &[1, -3].map(f64::from), &[0.0, -3.0]; "clamp_max of whole numbers")]
#[test_case("scale x[t] by=3", "i32", &[3.0, -1.0], &[9.0, -3.0]; "whole numbers")]
fn with_a_number(op: &str, elem: &str, x: &[f64], want: &[f64]) {
    let ty = format!("{{t:2}} {elem}");
    assert_eq!(alone(op, &[("x", &ty, x)], &ty).unwrap(), want);
}

/// At the end, one of the two is NaN.
#[test_case("maximum x[t], w[t]", [1.0, 7.0, 0.0]; "maximum")]
#[test_case("minimum x[t], w[t]", [-2.0, 3.0, -0.0]; "minimum")]
#[test_case("clamp_min x[t] by=2", [2.0, 3.0, 2.0]; "clamp_min")]
#[test_case("clamp_max x[t] by=2", [1.0, 2.0, 0.0]; "clamp_max")]
fn not_a_number_stays(op: &str, want: [f64; 3]) {
    let x = ("x", "{t:5} f64", &[1.0, 3.0, 0.0, 5.0, f64::NAN][..]);
    let w = ("w", "{t:5} f64", &[-2.0, 7.0, -0.0, f64::NAN, 5.0][..]);
    let two = op.contains('w');
    let y = alone(op, &[x, w][..if two { 2 } else { 1 }], "{t:5} f64").unwrap();
    assert_eq!(y[..3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.map(f64::to_bits), "{y:?}");
    assert!(y[3].is_nan() == two && y[4].is_nan(), "{y:?}");
}

#[test]
fn sqrt() {
    let y = alone("sqrt x[t]", &[("x", "{t:3} f64", &[2.25, 0.0, -1.0])], "{t:3} f64").unwrap();
    assert!(y[..2] == [1.5, 0.0] && y[2].is_nan(), "{y:?}");
}

#[test]
fn log() {
    let y = alone("log x[t]", &[("x", "{t:7} f64", &[1.0, E, 0.0, -0.0, f64::INFINITY, -1.0, f64::NAN])], "{t:7} f64").unwrap();
    assert!(y[..5] == [0.0, 1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY] && y[5].is_nan() && y[6].is_nan(), "{y:?}");
}

#[test]
fn reciprocal() {
    let y = alone("reciprocal x[t]", &[("x", "{t:7} f64", &[3.0, 0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, -4.0, f64::NAN])], "{t:7} f64").unwrap();
    assert_eq!(y[..6], [1.0 / 3.0, f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0, -0.25]);
    assert!(y[3].is_sign_positive() && y[4].is_sign_negative() && y[6].is_nan(), "{y:?}");
}

#[test]
fn erf() {
    let y = alone("erf x[t]", &[("x", "{t:6} f64", &[1.0, -2.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN])], "{t:6} f64").unwrap();
    near(&y[..5], &[0.8427007929497149, -0.9953222650189527, 0.0, 1.0, -1.0]);
    assert!(y[2].is_sign_negative() && y[5].is_nan(), "{y:?}");
}

#[test]
fn silu() {
    // 1 / (1 + e⁻¹) = 0.7310585786300049, −2 / (1 + e²) = −0.2384058440442351
    let y = alone("silu x[t]", &[("x", "{t:4} f64", &[0.0, 1.0, -2.0, -1000.0])], "{t:4} f64").unwrap();
    near(&y, &[0.0, 0.7310585786300049, -0.2384058440442351, 0.0]);
}

/// In radians. At π/6, π/3 and −π/2.
#[test_case("exp", [1.0, E, 0.0], [0.0, 1.0, -1000.0]; "exp")]
#[test_case("cos", [0.8660254037844386, 0.5, 0.0], [FRAC_PI_6, FRAC_PI_3, -FRAC_PI_2]; "cos")]
#[test_case("sin", [0.5, 0.8660254037844386, -1.0], [FRAC_PI_6, FRAC_PI_3, -FRAC_PI_2]; "sin")]
fn functions_of_a_cell(op: &str, want: [f64; 3], x: [f64; 3]) {
    near(&alone(&format!("{op} x[t]"), &[("x", "{t:3} f64", &x)], "{t:3} f64").unwrap(), &want);
}

#[test]
fn softmax() {
    // e⁻², e⁻¹ and 1, divided by their sum 1.5032147244080551
    let (a, b, c) = (0.09003057317038046, 0.24472847105479764, 0.6652409557748219);
    // along the first axis. 1000 would overflow without subtracting the largest value
    let x = [1.0, 1000.0, 2.0, 1001.0, 3.0, 1002.0];
    near(&alone("softmax x[t, z] over=t", &[("x", "{t:3, z:2} f64", &x)], "{t:3, z:2} f64").unwrap(), &[a, a, b, b, c, c]);
    near(&alone("softmax x[z, t] over=t", &[("x", "{z:2, t:3} f64", &[1.0, 2.0, 3.0, 5.0, 5.0, f64::NEG_INFINITY])], "{z:2, t:3} f64").unwrap(), &[a, b, c, 0.5, 0.5, 0.0]);
}

#[test]
fn rmsnorm() {
    // the mean of 9 and 16 is 12.5, and √12.50001 = 3.535535320146017…; √1.00001 = 1.0000049999875…
    let x = [3.0, 4.0, 1.0, -1.0, 0.0, 0.0];
    let want = [0.8485277980128057, 1.1313703973504076, 0.9999950000374997, -0.9999950000374997, 0.0, 0.0];
    near(&alone("rmsnorm x[t, h] over=h eps=1e-5", &[("x", "{t:3, h:2} f64", &x)], "{t:3, h:2} f64").unwrap(), &want);
    let turned = [3.0, 1.0, 0.0, 4.0, -1.0, 0.0];
    near(&alone("rmsnorm x[h, t] over=h eps=1e-5", &[("x", "{h:2, t:3} f64", &turned)], "{h:2, t:3} f64").unwrap(), &[want[0], want[2], 0.0, want[1], want[3], 0.0]);
    // the same from a sum of squares, 25, 2 and 0
    let s = ("s", "{t:3} f64", &[25.0, 2.0, 0.0][..]);
    near(&alone("rmsnorm_apply x[t, h], s[t] over=h eps=1e-5", &[("x", "{t:3, h:2} f64", &x), s], "{t:3, h:2} f64").unwrap(), &want);
    // 1, 2 and 3, divided by √(14/3 + 0.00001) = 2.160249214018…
    let (x, s) = (("x", "{h:3} f64", &[1.0, 2.0, 3.0][..]), ("s", "{} f64", &[14.0][..]));
    near(&alone("rmsnorm_apply x[h], s[] over=h eps=1e-5", &[x, s], "{h:3} f64").unwrap(), &[0.4629095539120194, 0.9258191078240388, 1.3887286617360581]);
    near(&alone("rmsnorm x[h] over=h eps=1e-5", &[x], "{h:3} f64").unwrap(), &[0.4629095539120194, 0.9258191078240388, 1.3887286617360581]);
}

/// The number of the line counts. The mean of the squares of 0, 0, 3 and 1 is 2.5.
#[test_case("3.75", 2.5; "√6.25")]
#[test_case("0", 1.5811388300841898; "√2.5")]
#[test_case("1e-6", 1.5811391463119242; "√2.500001")]
fn rmsnorm_adds_the_number_of_the_line(eps: &str, size: f64) {
    let (x, s) = (("x", "{h:4} f64", &[0.0, 0.0, 3.0, 1.0][..]), ("s", "{} f64", &[10.0][..]));
    let want = [0.0, 0.0, 3.0 / size, 1.0 / size];
    near(&alone(&format!("rmsnorm x[h] over=h eps={eps}"), &[x], "{h:4} f64").unwrap(), &want);
    near(&alone(&format!("rmsnorm_apply x[h], s[] over=h eps={eps}"), &[x, s], "{h:4} f64").unwrap(), &want);
}

/// Without a number, a line of zeros is divided by zero.
#[test]
fn rmsnorm_of_zeros() {
    let zeros = ("x", "{h:2} f64", &[0.0, 0.0][..]);
    assert_eq!(alone("rmsnorm x[h] over=h eps=1e-300", &[zeros], "{h:2} f64").unwrap(), [0.0, 0.0]);
    assert!(alone("rmsnorm x[h] over=h eps=0", &[zeros], "{h:2} f64").unwrap().iter().all(|y| y.is_nan()));
}

#[test]
fn rotate_half() {
    let y = alone("rotate_half x[t, z] axis=t", &[("x", "{t:4, z:2} f64", &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0])], "{t:4, z:2} f64").unwrap();
    assert_eq!(y, [-3.0, -30.0, -4.0, -40.0, 1.0, 10.0, 2.0, 20.0]);
    // PM3 forbids an odd size, so it is put into the program by hand
    let text = program(1, "  chip:ld1: load x ← ext → x : {t:4} f64 ^\n  chip:m1: rotate_half x[t] axis=t → y : {t:4} f64 ^  after(chip:ld1)\n  return y\n");
    let p = DeviceProgram::parse("p0.prog", &text.replace("t:4", "t:3")).unwrap();
    assert_eq!(refused(&p), ["chip:m1: rotate_half: `t` has 3 cells, which cannot be cut into two halves"]);
    let why = &Unsupported::of(&p, 0, &Cpu)[0].reason;
    assert!(matches!(why.downcast_ref(), Some(PlanError::Halves { cells: 3, .. })), "{why:?}");
}

#[test]
fn rename() {
    assert_eq!(alone("rename x[t, h] h→k", &[("x", "{t:2, h:2} f64", &[1.0, 2.0, 3.0, 4.0])], "{t:2, k:2} f64").unwrap(), [1.0, 2.0, 3.0, 4.0]);
    // split never writes a range condition into a program, so it is put there by hand
    let text = program(1, "  chip:ld1: load x ← ext → x : {t:2} f64 ^\n  chip:m1: rename x[t] t→k → y : {k:2} f64 ^  after(chip:ld1)\n  return y\n");
    let ranged = text.replace("rename x[t] t→k", "rename x[t] {t → k:t ≤ t}");
    assert_ne!(text, ranged);
    let p = DeviceProgram::parse("p0.prog", &ranged).unwrap();
    assert_eq!(refused(&p), ["chip:m1: rename: a range condition on the new axis is not implemented"]);
}

fn look(ids: &[f64]) -> Result<Vec<f64>, String> {
    let table = ("table", "{row:3, h:2} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]);
    alone("lookup table[row, h], ids[z, t] axis=row", &[table, ("ids", "{z:2, t:2} i32", ids)], "{z:2, t:2, h:2} f64")
}

#[test]
fn lookup() {
    assert_eq!(look(&[2.0, 0.0, 0.0, 1.0]).unwrap(), [5.0, 6.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0]);
}

// the first two cannot come from a file or a result, but from another program that uses this backend
#[test_case(0.5, "0.5, which is not an integer"; "a fraction")]
#[test_case(f64::NAN, "NaN, which is not an integer"; "not a number")]
#[test_case(3.0, "3, but the table or cache whose entry it names has only the entries 0 to 2\n  help: make that axis larger, or give a number from 0 to 2"; "after the last row")]
#[test_case(-1.0, "-1, but the table or cache whose entry it names has only the entries 0 to 2"; "a negative number")]
fn ids_that_are_no_rows(id: f64, why: &str) {
    let e = look(&[2.0, 0.0, id, 7.0]).unwrap_err();
    assert!(e.starts_with(&format!("the cell [1, 0] of ids is {why}")), "{e}");
}

/// Rows of another device are 0, and an id is counted in the whole table.
#[test]
fn a_table_that_is_split() {
    let lines = "  chip:ld1: load table ← ext → table : {row:3} f64 ^
  chip:pd1: pad table axis=row 3→4 → table.pd : {row:3▹4/chip} f64  after(chip:ld1)
  chip:ld2: load ids ← ext → ids : {t:4} i32 ^
  chip:e1: lookup table.pd[row/chip], ids[t] axis=row → y.p : {t:4} f64 +chip  after(chip:ld2, chip:pd1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:4} f64 ^  after(chip:e1)
  return y
";
    let table = Tensor::new(vec![3], vec![5.0, 6.0, 7.0]);
    let look = |ids: &[f64]| run(2, lines, &[("table", &table), ("ids", &Tensor::new(vec![4], ids.to_vec()))]);
    let y = look(&[2.0, 1.0, 0.0, 2.0]).unwrap();
    assert_eq!((y[0].data(), y[1].data()), (&[0.0, 6.0, 5.0, 0.0][..], &[7.0, 0.0, 0.0, 7.0][..]));
    // there is such a row on device 1, but it is padding
    assert!(look(&[2.0, 1.0, 0.0, 3.0]).unwrap_err().contains("the cell [3] of ids is 3, but the table or cache whose entry it names has only the entries 0 to 2"));
}

fn write(slots: &[f64]) -> Result<Vec<f64>, String> {
    let table = ("table", "{h:2, row:4} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0][..]);
    let new = ("new", "{t:2, h:2} f64", &[10.0, 20.0, 30.0, 40.0][..]);
    alone("update table[h, row], slots[t], new[t, h] axis=row", &[table, ("slots", "{t:2} i32", slots), new], "{h:2, row:4} f64")
}

/// The rows take new values, which are not added to the old ones, and all others stay.
#[test]
fn update() {
    assert_eq!(write(&[3.0, 1.0]).unwrap(), [1.0, 30.0, 3.0, 10.0, 5.0, 40.0, 7.0, 20.0]);
}

#[test_case([0.0, 4.0], "the cell [1] of slots is 4, but the table or cache whose entry it names has only the entries 0 to 3\n  help: make that axis larger, or give a number from 0 to 3"; "after the last row")]
#[test_case([2.0, 2.0], "the cell [1] of slots is 2, as is one before it, but each row can be written only once"; "a row twice")]
fn rows_that_cannot_be_written(slots: [f64; 2], why: &str) {
    assert_eq!(write(&slots).unwrap_err(), why);
}

/// Each entry of `b` writes rows of its own: a number can be there twice, but not for the same `b`.
#[test]
fn update_for_every_entry_of_an_axis() {
    let table = ("table", "{b:2, row:3} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]);
    let write = |slots: &[f64]| alone("update table[b, row], slots[b, t], new[b, t] axis=row", &[table, ("slots", "{b:2, t:2} i32", slots), ("new", "{b:2, t:2} f64", &[10.0, 20.0, 30.0, 40.0])], "{b:2, row:3} f64");
    assert_eq!(write(&[2.0, 0.0, 0.0, 1.0]).unwrap(), [20.0, 2.0, 10.0, 30.0, 40.0, 6.0]);
    assert!(write(&[2.0, 0.0, 1.0, 1.0]).unwrap_err().starts_with("the cell [1, 1] of slots is 1, as is one before it"));
}

/// Every device writes the rows that it has, and finds the mistakes in all numbers.
#[test]
fn an_update_of_a_table_that_is_split() {
    let lines = "  chip:ld1: load table ← ext → table : {row:3} f64 ^
  chip:pd1: pad table axis=row 3→4 → table.pd : {row:3▹4/chip} f64  after(chip:ld1)
  chip:ld2: load ids ← ext → ids : {t:2} i32 ^
  chip:ld3: load new ← ext → new : {t:2} f64 ^
  chip:e1: update table.pd[row/chip], ids[t], new[t] axis=row → y : {row:3▹4/chip} f64  after(chip:ld2, chip:ld3, chip:pd1)
  return y
";
    let (table, new) = (Tensor::new(vec![3], vec![5.0, 6.0, 7.0]), Tensor::new(vec![2], vec![10.0, 20.0]));
    let write = |ids: &[f64]| run(2, lines, &[("table", &table), ("ids", &Tensor::new(vec![2], ids.to_vec())), ("new", &new)]);
    let y = write(&[2.0, 0.0]).unwrap();
    assert_eq!((y[0].data(), y[1].data()), (&[20.0, 6.0][..], &[10.0, 0.0][..]));
    // there is such a row on device 1, but it is padding
    assert!(write(&[2.0, 3.0]).unwrap_err().contains("the cell [1] of ids is 3, but the table or cache whose entry it names has only the entries 0 to 2"));
}

/// Each device reads its own part of a value that it has whole, and an error names the cell of the whole value.
#[test]
fn operands_that_are_cut_when_they_are_read() {
    let lines = |op: &str| format!("  chip:ld1: load x ← ext → x : {{t:4}} f64 ^\n  chip:ld2: load b ← ext → b : {{t:4/chip}} f64\n  chip:e1: {op} → y : {{t:4/chip}} f64  after(chip:ld1, chip:ld2)\n  return y\n");
    let (x, b) = (Tensor::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]), Tensor::new(vec![4], vec![0.0, 1.0, 2.0, 9.0]));
    let y = run(2, &lines("add x[t/chip], b[t/chip]"), &[("x", &x), ("b", &b)]).unwrap();
    assert_eq!((y[0].data(), y[1].data()), (&[1.0, 3.0][..], &[5.0, 13.0][..]));
    let table = "  chip:ld1: load x ← ext → x : {row:4} f64 ^\n  chip:ld2: load b ← ext → b : {t:4/chip} i32\n  chip:e1: lookup x[row], b[t/chip] axis=row → y : {t:4/chip} f64  after(chip:ld1, chip:ld2)\n  return y\n";
    let e = run(2, table, &[("x", &x), ("b", &b)]).unwrap_err();
    assert!(e.starts_with("the cell [3] of b is 9, but the table or cache whose entry it names has only the entries 0 to 3"), "{e}");
}

/// Along the first axis and the last one, also of whole numbers.
#[test_case("sum x[t, h] over=h", "{t:2} f64", &[6.0, 15.0]; "the last axis")]
#[test_case("sum x[t, h] over=t", "{h:3} f64", &[5.0, 7.0, 9.0]; "the first axis")]
fn sum(op: &str, out: &str, want: &[f64]) {
    assert_eq!(alone(op, &[("x", "{t:2, h:3} f64", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])], out).unwrap(), want);
    assert_eq!(alone(op, &[("x", "{t:2, h:3} i32", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])], &out.replace("f64", "i32")).unwrap(), want);
}

/// The sign of a 0 and NaN count as for `maximum`.
#[test_case("amax x[t, h] over=h", "{t:4} f64", &[3.0, -1.0, 0.0, f64::NAN]; "the last axis")]
#[test_case("amax x[t, h] over=t", "{h:3} f64", &[3.0, 0.0, f64::NAN]; "the first axis")]
fn amax(op: &str, out: &str, want: &[f64]) {
    let x = [1.0, -5.0, 3.0, -1.0, -2.0, -4.0, -0.0, 0.0, -0.0, 3.0, f64::NEG_INFINITY, f64::NAN];
    let y = alone(op, &[("x", "{t:4, h:3} f64", &x)], out).unwrap();
    assert_eq!(y.iter().map(|v| if v.is_nan() { None } else { Some(v.to_bits()) }).collect::<Vec<_>>(), want.iter().map(|v| if v.is_nan() { None } else { Some(v.to_bits()) }).collect::<Vec<_>>(), "{y:?}");
}

#[test]
fn amax_of_nothing_and_of_whole_numbers() {
    assert_eq!(alone("amax x[t, h] over=h", &[("x", "{t:2, h:2} f64", &[f64::NEG_INFINITY; 4])], "{t:2} f64").unwrap(), [f64::NEG_INFINITY; 2]);
    assert_eq!(alone("amax x[t, h] over=h", &[("x", "{t:2, h:2} i32", &[-3.0, -2.0, 7.0, 5.0])], "{t:2} i32").unwrap(), [-2.0, 7.0]);
}

/// Both results of `topk` on the device that has a value alone.
fn topk(ty: &str, out: &str, over: &str, cells: &[f64]) -> [Vec<f64>; 2] {
    let axes = |t: &str| t[1..t.find('}').unwrap()].split(", ").map(|a| a.split(':').next().unwrap().to_string()).collect::<Vec<_>>().join(", ");
    let ints = format!("{}i32 ^", &out[..out.find('}').unwrap() + 2]);
    let lines = format!("  chip:ld1: load x ← ext → x : {ty}\n  chip:e1: topk x[{}] over={over} k=best:2 → v : {out}, i : {ints}  after(chip:ld1)\n  return v, i\n", axes(ty));
    let p = DeviceProgram::parse("p0.prog", &program(1, &lines)).unwrap();
    let c = Compute::new(&p, &p.steps[1], 0).unwrap();
    let shape = p.machine.local_shape(&c.inputs[0].ty).unwrap();
    let made: [Tensor; 2] = Cpu.run_multi_output(&c, &[&Tensor::new(shape, cells.to_vec())]).unwrap().try_into().unwrap();
    made.map(|x| {
        assert_eq!(x.shape(), p.machine.local_shape(c.out).unwrap());
        x.data().to_vec()
    })
}

/// Of equal cells the first ones.
#[test_case("{t:2, h:3} f64 ^", "{t:2, best:2} f64 ^", "h", &[1.0, 5.0, 3.0, 7.0, 7.0, 7.0] => [vec![5.0, 3.0, 7.0, 7.0], vec![1.0, 2.0, 0.0, 1.0]]; "the last axis")]
#[test_case("{h:3, t:2} f64 ^", "{best:2, t:2} f64 ^", "h", &[1.0, 7.0, 5.0, 7.0, 3.0, 8.0] => [vec![5.0, 8.0, 3.0, 7.0], vec![1.0, 2.0, 2.0, 0.0]]; "the first axis")]
fn the_largest_two(ty: &str, out: &str, over: &str, cells: &[f64]) -> [Vec<f64>; 2] {
    topk(ty, out, over, cells)
}

/// The squares of the pieces add up to those of the whole.
#[test]
fn sumsq() {
    let x = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let sum = |lines: &str, devices| run(devices, lines, &[("x", &x)]).unwrap();
    let y = sum("  chip:ld1: load x ← ext → x : {t:2, h:4/chip} f64\n  chip:e1: sumsq x[t, h/chip] over=h → y.p : {t:2} f64 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:2} f64 ^  after(chip:e1)\n  return y\n", 2);
    assert_eq!((y[0].data(), y[1].data()), (&[5.0, 61.0][..], &[25.0, 113.0][..]));
    // the first axis
    let y = sum("  chip:ld1: load x ← ext → x : {t:2/chip, h:4} f64\n  chip:e1: sumsq x[t/chip, h] over=t → y.p : {h:4} f64 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {h:4} f64 ^  after(chip:e1)\n  return y\n", 2);
    assert_eq!((y[0].data(), y[1].data()), (&[1.0, 4.0, 9.0, 16.0][..], &[25.0, 36.0, 49.0, 64.0][..]));
}

/// An instruction reads x of 5 cells that are padded to 8 and split over 4 devices. The first 5 cells of the result must be
/// those of the undivided computation, and the others 0.
#[test_case("add x.pd[t, h/chip], b[t]"; "add")] // would be b
#[test_case("mul x.pd[t, h/chip], b[t]"; "mul")]
#[test_case("sub x.pd[t, h/chip], b[t]"; "sub")]
#[test_case("div x.pd[t, h/chip], b[t]"; "div")]
#[test_case("scale x.pd[t, h/chip] by=3"; "scale")]
#[test_case("offset x.pd[t, h/chip] by=3"; "offset")] // would be 3
#[test_case("maximum x.pd[t, h/chip], b[t]"; "maximum")] // would be b if it is above 0
#[test_case("minimum x.pd[t, h/chip], b[t]"; "minimum")]
#[test_case("clamp_min x.pd[t, h/chip] by=1"; "clamp_min")] // would be 1
#[test_case("clamp_max x.pd[t, h/chip] by=-1"; "clamp_max")] // would be -1
#[test_case("sqrt x.pd[t, h/chip]"; "sqrt")]
#[test_case("softmax x.pd[t, h/chip] over=t"; "softmax")] // would be 1/2
#[test_case("silu x.pd[t, h/chip]"; "silu")]
#[test_case("exp x.pd[t, h/chip]"; "exp")] // would be 1
#[test_case("log x.pd[t, h/chip]"; "log")] // would be −∞
#[test_case("erf x.pd[t, h/chip]"; "erf")]
#[test_case("reciprocal x.pd[t, h/chip]"; "reciprocal")]
#[test_case("cos x.pd[t, h/chip]"; "cos")]
#[test_case("sin x.pd[t, h/chip]"; "sin")]
#[test_case("rmsnorm x.pd[t, h/chip] over=t eps=1e-5"; "rmsnorm")]
#[test_case("rotate_half x.pd[t, h/chip] axis=t"; "rotate_half")]
#[test_case("rmsnorm_apply x.pd[t, h/chip], b[t] over=h eps=1e-5"; "rmsnorm_apply")]
#[test_case("lookup b[t], x.pd[z, h/chip] axis=t"; "lookup")] // would be row 0
fn padded_cells_stay_0(op: &str) {
    let b = match op.split(' ').next().unwrap() {
        "rmsnorm_apply" => Tensor::new(vec![2], vec![4.0, 9.0]),
        "lookup" => Tensor::new(vec![2], vec![7.0, 8.0]),
        _ => Tensor::random(&[2], 2),
    };
    let ids = Tensor::new(vec![2, 5], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    let x = match op.split(' ').next().unwrap() {
        "lookup" => ids,
        "sqrt" | "log" => Tensor::new(vec![2, 5], Tensor::random(&[2, 5], 1).data().iter().map(|v| v.abs()).collect()),
        _ => Tensor::random(&[2, 5], 1),
    };
    let (z, f) = if op.starts_with("lookup") { ("z", "i32") } else { ("t", "f64") };
    let lines = |op: &str, pad: bool| {
        let load = format!("  chip:ld1: load b ← ext → b : {{t:2}} f64 ^\n  chip:ld2: load x ← ext → x : {{{z}:2, h:5}} {f} ^\n");
        let (h, last) = if pad { ("h:5▹8/chip", "pd1") } else { ("h:5", "ld2") };
        let padded = if pad { format!("  chip:pd1: pad x axis=h 5→8 → x.pd : {{{z}:2, {h}}} {f}  after(chip:ld2)\n") } else { String::new() };
        let same = if pad { "" } else { " ^" };
        format!("{load}{padded}  chip:e1: {op} → y : {{{z}:2, {h}}} f64{same}  after(chip:ld1, chip:{last})\n  return y\n")
    };
    let inputs = [("x", &x), ("b", &b)];
    let want = run(1, &lines(&op.replace(".pd", "").replace("/chip", ""), false), &inputs).unwrap().remove(0);
    for (d, y) in run(4, &lines(op, true), &inputs).unwrap().iter().enumerate() {
        let cells: Vec<f64> = (0..2).flat_map(|t| (2 * d..2 * d + 2).map(move |h| (t, h))).map(|(t, h)| if h < 5 { want.data()[t * 5 + h] } else { 0.0 }).collect();
        assert_eq!(y.data(), cells, "{op} on device {d}");
    }
}
