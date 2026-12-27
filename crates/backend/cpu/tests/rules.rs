//! The axis rules of the instructions of this backend, compared with what it computes; and that wrong rules are found.

use moonlet::{Op, OpDef};
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, Backend, Compute, Kernels, Reason, Tensor};
use test_case::test_case;

/// The axis, the number of devices, and whether the rules refused it.
fn tried(op: &str, inputs: &[&str], backend: &dyn Backend) -> Result<Vec<(String, usize, bool)>, String> {
    let op: Op = op.parse().unwrap();
    let inputs: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(k, ty)| {
            let ty: moonlet::Type = ty.parse().unwrap();
            let shape: Vec<usize> = ty.axes.iter().map(|a| if let moonlet::Size::Exact(n) = a.size { n } else { panic!("no padding") }).collect();
            let x = Tensor::random(&shape, k as u64);
            (ty, x)
        })
        .collect();
    Ok(check_rules(&op, &inputs, &backend).map_err(|e| e.to_string())?.into_iter().map(|t| (t.axis.to_string(), t.devices, t.refused.is_some())).collect())
}

/// The CPU backend, but with NaN in the padded cells of all operands, where a run has 0, so that a kernel that computes with one of them makes a
/// wrong result.
struct NanInPadding;

impl Backend for NanInPadding {
    fn name(&self) -> &str {
        Cpu.name()
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Cpu.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        Ok(self.run_multi_output(c, inputs)?.remove(0))
    }

    fn run_multi_output(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let with_nan = |(x, v): (&&Tensor, &moonlet::Value)| -> Result<Tensor, Reason> {
            let mut y = Tensor::full(x.shape().to_vec(), f64::NAN);
            let cells = c.actual(&v.ty)?;
            y.put(&cells.iter().map(|r| r.start).collect::<Vec<_>>(), &x.block(&cells));
            Ok(y)
        };
        let inputs = inputs.iter().zip(&c.inputs).map(|(x, v)| with_nan((x, v))).collect::<Result<Vec<_>, _>>()?;
        Cpu.run_multi_output(c, &inputs.iter().collect::<Vec<_>>())
    }
}

/// Every split that the rules allow must give the undivided result. `whole` are the axes that must not be split.
#[track_caller]
fn every_split(op: &str, inputs: &[&str], whole: &[&str]) {
    let all = tried(op, inputs, &Cpu).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(tried(op, inputs, &NanInPadding).unwrap_or_else(|e| panic!("NaN in the padding: {e}")), all);
    assert!(all.iter().any(|t| !t.2), "{op}: nothing was split");
    all.iter().for_each(|(axis, n, refused)| assert_eq!(*refused, whole.contains(&axis.as_str()), "{op}: {axis} over {n} devices"));
}

#[test]
fn matmul() {
    let all = tried("matmul x[tok, hidden], W[hidden, ffn] contract=hidden", &["{tok:4, hidden:6} f64", "{hidden:6, ffn:3} f64"], &Cpu).unwrap();
    // with padding if the size is not a multiple of the number of devices
    let want = [("tok", 2..=5), ("hidden", 2..=7), ("ffn", 2..=4)].into_iter().flat_map(|(axis, n)| n.map(move |n| (axis, n)));
    assert_eq!(all, want.map(|(axis, n)| (axis.to_string(), n, false)).collect::<Vec<_>>());
    // an axis that is in both and stays, two that are summed, and the axes in another order in each operand
    every_split("matmul a[kv, t, hd, q], b[hd, s, kv, t] contract=hd,t", &["{kv:2, t:4, hd:6, q:3} f64", "{hd:6, s:2, kv:2, t:4} f64"], &[]);
}

#[test_case("mul a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6} f64", "{hidden:6, z:2, tok:4} f64"]; "mul with axes in another order")]
#[test_case("mul b[hidden], a[tok, hidden]", &["{hidden:6} f64", "{tok:4, hidden:6} f64"]; "mul with an axis that one operand lacks")]
#[test_case("add a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6} f64", "{hidden:6, z:2, tok:4} f64"]; "add with axes in another order")]
#[test_case("add b[hidden], a[tok, hidden]", &["{hidden:6} f64", "{tok:4, hidden:6} f64"]; "add with an axis that one operand lacks")]
#[test_case("sub b[hidden], a[tok, hidden]", &["{hidden:6} f64", "{tok:4, hidden:6} f64"]; "sub with an axis that one operand lacks")]
#[test_case("div a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6} f64", "{hidden:6, z:2, tok:4} f64"]; "div with axes in another order")]
#[test_case("scale x[tok, hidden] by=-0.3", &["{tok:4, hidden:6} f64"]; "scale")]
#[test_case("offset x[tok, hidden] by=0.3", &["{tok:4, hidden:6} f64"]; "offset")]
#[test_case("maximum a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6} f64", "{hidden:6, z:2, tok:4} f64"]; "maximum with axes in another order")]
#[test_case("minimum b[hidden], a[tok, hidden]", &["{hidden:6} f64", "{tok:4, hidden:6} f64"]; "minimum with an axis that one operand lacks")]
#[test_case("clamp_min x[tok, hidden] by=0.3", &["{tok:4, hidden:6} f64"]; "clamp_min")]
#[test_case("clamp_max x[tok, hidden] by=-0.3", &["{tok:4, hidden:6} f64"]; "clamp_max")]
#[test_case("sqrt x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "sqrt")]
#[test_case("silu x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "silu")]
#[test_case("exp x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "exp")]
#[test_case("log x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "log")]
#[test_case("erf x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "erf")]
#[test_case("reciprocal x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "reciprocal")]
#[test_case("cos x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "cos")]
#[test_case("sin x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "sin")]
#[test_case("copy x[tok, hidden]", &["{tok:4, hidden:6} f64"]; "copy")]
#[test_case("rename x[tok, hidden] tok→t", &["{tok:4, hidden:6} f64"]; "rename")]
fn cells_by_themselves(op: &str, inputs: &[&str]) {
    every_split(op, inputs, &[]);
}

#[test_case("softmax x[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "softmax")]
#[test_case("rmsnorm x[tok, hidden, z] over=hidden eps=1e-5", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "rmsnorm")]
#[test_case("rotate_half x[tok, hidden, z] axis=hidden", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "rotate_half")]
#[test_case("rmsnorm_apply x[tok, hidden, z], s[tok, z] over=hidden eps=1e-5", &["{tok:4, hidden:6, z:2} f64", "{tok:4, z:2} f64"], &[]; "rmsnorm_apply can be split everywhere")]
#[test_case("amax x[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "amax")]
#[test_case("topk x[tok, hidden, z] over=hidden k=best:2", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "topk")]
#[test_case("sum x[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2} f64"], &[]; "sum")]
#[test_case("sumsq x[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2} f64"], &[]; "sumsq")]
#[test_case("cut x[tok, hidden, z] hidden→h:3 from=2", &["{tok:4, hidden:6, z:2} f64"], &["hidden"]; "cut")]
#[test_case("join x[tok, a, z], y[z, tok, b] a,b→h", &["{tok:4, a:3, z:2} f64", "{z:2, tok:4, b:2} f64"], &["a", "b"]; "join")]
fn lines_of_cells(op: &str, inputs: &[&str], whole: &[&str]) {
    every_split(op, inputs, whole);
}

#[test]
fn lookup() {
    let op: Op = "lookup table[z, row, hidden], ids[tok, q] axis=row".parse().unwrap();
    let ids = Tensor::new(vec![2, 3], vec![5.0, 0.0, 2.0, 2.0, 3.0, 1.0]);
    let inputs = [("{z:2, row:6, hidden:4} f64".parse().unwrap(), Tensor::random(&[2, 6, 4], 1)), ("{tok:2, q:3} i32".parse().unwrap(), ids)];
    let all = check_rules(&op, &inputs, &Cpu).unwrap();
    assert!(all.len() == 17 && all.iter().all(|t| t.refused.is_none()), "{all:?}");
}

/// Only the axis of the numbers must be whole: a device has to know all that is written into its rows.
#[test]
fn update() {
    let op: Op = "update table[z, row, hidden], ids[tok], x[tok, z, hidden] axis=row".parse().unwrap();
    let inputs = [("{z:2, row:6, hidden:4} f64", Tensor::random(&[2, 6, 4], 1)), ("{tok:3} i32", Tensor::new(vec![3], vec![5.0, 0.0, 2.0])), ("{tok:3, z:2, hidden:4} f64", Tensor::random(&[3, 2, 4], 2))];
    let all = check_rules(&op, &inputs.map(|(ty, x)| (ty.parse().unwrap(), x)), &Cpu).unwrap();
    assert!(all.iter().any(|t| t.axis.as_str() == "row"), "{all:?}");
    all.iter().for_each(|t| assert_eq!(t.refused.is_some(), t.axis.as_str() == "tok", "{t:?}"));
}

#[test_case("causal_inf"; "with -∞")]
#[test_case("causal_zero"; "with 0")]
fn causal(name: &str) {
    let op: Op = format!("{name} s[head, tok, t], pos[tok], n[t]").parse().unwrap();
    let count = |n: usize| Tensor::new(vec![n], (0..n).map(|k| k as f64).collect());
    let inputs = [("{head:2, tok:5, t:5} f64", Tensor::random(&[2, 5, 5], 1)), ("{tok:5} i32", count(5)), ("{t:5} i32", count(5))];
    let all = check_rules(&op, &inputs.map(|(ty, x)| (ty.parse().unwrap(), x)), &Cpu).unwrap();
    assert!(["head", "tok", "t"].iter().all(|a| all.iter().any(|t| t.axis.as_str() == *a)) && all.iter().all(|t| t.refused.is_none()), "{all:?}");
}

#[test]
fn pad() {
    let all = tried("pad x axis=hidden 6→8", &["{tok:4, hidden:6} f64"], &Cpu).unwrap();
    assert!(all.len() == 10 && all.iter().all(|(axis, _, refused)| *refused == (axis == "hidden")), "{all:?}");
}

/// Adds up the lines along the last axis.
fn total(_: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let (n, outer) = x[0].shape().split_last().unwrap();
    Ok(vec![Tensor::new(outer.to_vec(), x[0].data().chunks(*n).map(|l| l.iter().sum()).collect())])
}

/// Subtracts from every cell the first one of its line.
fn from_first(_: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let n = *x[0].shape().last().unwrap();
    Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().chunks(n).flat_map(|l| l.iter().map(|v| v - l[0])).collect())])
}

#[test]
fn wrong_rules_are_found() {
    let with = |def: &str, run: fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, Reason>| {
        let def: OpDef = def.parse().unwrap();
        moonlet::ops::register(def.clone()).unwrap();
        let mut backend = Kernels::new("test");
        backend.add_fn(def, run).unwrap();
        backend
    };
    let right = with("total x{*, over} → {*} sum over", total);
    assert_eq!(tried("total x[tok, hidden] over=hidden", &["{tok:2, hidden:6} f64"], &right).unwrap().len(), 8);

    let wrong = with("from_first x{*, over} → {*, over} keep over", from_first);
    let e = tried("from_first x[tok, hidden] over=hidden", &["{tok:2, hidden:6} f64"], &wrong).unwrap_err();
    assert!(e.starts_with("`hidden` split over 2 devices, `from_first x[tok, hidden/part] over=hidden`: the result `0` should be `{tok:2, hidden:6/part} f64`, but on device 1 cell 0"), "{e}");
}

/// `a · b + c`, for operands with the same axes.
fn plus_product(_: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let cells = x[0].data().iter().zip(x[1].data()).zip(x[2].data()).map(|((a, b), c)| a * b + c);
    Ok(vec![Tensor::new(x[0].shape().to_vec(), cells.collect())])
}

/// In a · b + c, a and c together can be a sum. c alone cannot, because the product would be added twice.
#[test_case("fused_right", "linear (a, c), linear (b, c)" => ""; "right")]
#[test_case("fused_alone", "linear c" => "z taken apart into a sum over 2 devices, `fused_alone x[t], y[t], z[t]`: the result `0` should be `{t:4} f64 +part`, but cell 0 is"; "one without the other")]
#[test_case("fused_all", "linear (a, b, c)" => "x and y and z taken apart into a sum over 2 devices, `fused_all x[t], y[t], z[t]`: the result `0` should be `{t:4} f64 +part`, but cell 0 is"; "two factors")]
fn what_is_said_to_be_linear(name: &str, clauses: &str) -> String {
    let def: OpDef = format!("{name} a{{*}}, b{{*}}, c{{*}} → {{*}} {clauses}").parse().unwrap();
    moonlet::ops::register(def.clone()).unwrap();
    let mut backend = Kernels::new("test");
    backend.add_fn(def, plus_product).unwrap();
    let found = tried(&format!("{name} x[t], y[t], z[t]"), &["{t:4} f64"; 3], &backend);
    found.err().map_or(String::new(), |e| e.split_inclusive("cell 0 is").next().unwrap().to_string())
}

/// The CPU backend, but it computes with padded cells as with all others.
struct ThroughPadding;

impl Backend for ThroughPadding {
    fn name(&self) -> &str {
        "through padding"
    }

    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }

    fn run(&self, c: &Compute, x: &[&Tensor]) -> Result<Tensor, Reason> {
        let (outer, n) = (x[0].shape()[0], x[0].shape()[1]);
        let cells = (0..outer * n).map(|k| {
            let (row, column) = (k / n, k % n);
            match c.op.mnemonic() {
                "add" => x[0].data()[k] + x[1].data()[row],
                "mul" => x[0].data()[k] * x[1].data()[row],
                _ => x[0].data()[k].exp() / (0..outer).map(|r| x[0].data()[r * n + column].exp()).sum::<f64>(),
            }
        });
        Ok(Tensor::new(vec![outer, n], cells.collect()))
    }
}

#[test]
fn a_backend_that_computes_with_padding_is_found() {
    let e = tried("add x[t, h], b[t]", &["{t:2, h:4} f64", "{t:2} f64"], &ThroughPadding).unwrap_err();
    // t comes first: there both operands are padded, and 0 + 0 is right
    assert!(e.starts_with("`h` padded to 6 and split over 3 devices, `add x[t, h/part], b[t]`: on device 2 cell 0 of the result `0` is padding, which must be 0, but it is "), "{e}");
    let e = tried("softmax x[t, h] over=t", &["{t:2, h:4} f64"], &ThroughPadding).unwrap_err();
    assert!(e.ends_with("on device 2 cell 0 of the result `0` is padding, which must be 0, but it is 0.5"), "{e}");
    // 0 times something is 0
    tried("mul x[t, h], b[t]", &["{t:2, h:4} f64", "{t:2} f64"], &ThroughPadding).unwrap();
}

/// Padding that the caller gives is looked at too, without any split.
#[test]
fn padded_inputs() {
    let op: Op = "softmax x[t, h] over=t".parse().unwrap();
    let mut x = Tensor::full(vec![2, 4], 0.0);
    x.put(&[0, 0], &Tensor::random(&[2, 3], 1));
    let inputs = [("{t:2, h:3▹4} f64".parse().unwrap(), x)];
    let all = check_rules(&op, &inputs, &Cpu).unwrap();
    assert!(all.iter().all(|t| t.axis.as_str() == "t" && t.refused.is_some()), "{all:?}");
    let e = check_rules(&op, &inputs, &ThroughPadding).unwrap_err();
    assert_eq!(e.to_string(), "on device 0 cell 3 of the result `0` is padding, which must be 0, but it is 0.5");
}

/// A sum along a padded axis must not count the padded cells, which matters if the 0 in them does not stay 0.
#[test]
fn sums_leave_padding_out() {
    let count: OpDef = "count x{*, over} → {*} sum over".parse().unwrap();
    moonlet::ops::register(count.clone()).unwrap();
    let backend = |actual: bool| {
        let mut all = Kernels::new("test");
        let run = move |c: &Compute, x: &[&Tensor]| {
            let n = if actual { c.actual(&c.inputs[0].ty)?[1].len() } else { x[0].shape()[1] };
            c.fill_padding(vec![Tensor::full(vec![x[0].shape()[0]], n as f64)])
        };
        all.add_fn(count.clone(), run).unwrap();
        all
    };
    let of = |b: &Kernels| tried("count x[tok, hidden] over=hidden", &["{tok:2, hidden:6} f64"], b);
    assert_eq!(of(&backend(true)).unwrap().len(), 8);
    let e = of(&backend(false)).unwrap_err();
    assert!(e.starts_with("`hidden` padded to 8 and split over 4 devices") && e.ends_with("cell 0 is 8, and 6 if nothing is split"), "{e}");
}

#[test]
fn what_is_missing_is_known_before_the_run() {
    let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op flip x{*, over} → {*, over} whole over
op hop x{*} → {*}

program
  chip:ld1: load x ← ext → x : {tok:8} f64 ^
  chip:f1: flip x[tok] over=tok → f : {tok:8} f64 ^  after(chip:ld1)
  chip:h1: hop f[tok] → y : {tok:8} f64 ^  after(chip:f1)
  return y
";
    let files = moonlet_split::split(text).unwrap();
    let program = moonlet_split::DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
    let missing = |backend: &dyn Backend| moonlet_runtime::Unsupported::of(&program, 0, &backend).iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n");
    let all = missing(&Cpu);
    assert!(all.contains("chip:f1: flip") && all.contains("chip:h1: hop") && all.contains("not implemented; there are matmul, mul, add,"), "{all}");

    let mut backend = moonlet_cpu::kernels();
    let same = |_: &Compute, x: &[&Tensor]| Ok(vec![x[0].clone()]);
    // written for another definition than that of the file
    backend.add_fn("flip x{*, over} → {*, over} keep over".parse::<OpDef>().unwrap(), same).unwrap();
    assert!(missing(&backend).contains("the program defines it as `flip x{*, over} → {*, over} whole over`, but implemented is `flip x{*, over} → {*, over} keep over`"));
    assert!(backend.add_fn("flip x{*} → {*}".parse::<OpDef>().unwrap(), same).is_err());
}
