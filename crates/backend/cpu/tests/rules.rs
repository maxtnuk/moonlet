//! The axis rules of the instructions of this backend, compared with what it computes; and that wrong rules are found.

use moonlet::{Op, OpDef};
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, random, Backend, Compute, Kernels, Outcome, Tensor};

/// What was tried: the axis, the number of devices, and whether the rules refused it.
fn tried(op: &str, inputs: &[&str], backend: &dyn Backend) -> Result<Vec<(String, usize, bool)>, String> {
    let op: Op = op.parse().unwrap();
    let inputs: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(k, ty)| {
            let ty: moonlet::Type = ty.parse().unwrap();
            let shape: Vec<usize> = ty.axes.iter().map(|a| if let moonlet::Size::Exact(n) = a.size { n } else { panic!("no padding") }).collect();
            let x = random(&shape, k as u64);
            (ty, x)
        })
        .collect();
    Ok(check_rules(&op, &inputs, backend)?.into_iter().map(|t| (t.axis.to_string(), t.devices, matches!(t.outcome, Outcome::Refused(_)))).collect())
}

/// Every split that the rules allow must give the undivided result. `whole` are the axes that must not be split.
#[track_caller]
fn every_split(op: &str, inputs: &[&str], whole: &[&str]) {
    let all = tried(op, inputs, &Cpu).unwrap_or_else(|e| panic!("{e}"));
    assert!(all.iter().any(|t| !t.2), "{op}: nothing was split");
    all.iter().for_each(|(axis, n, refused)| assert_eq!(*refused, whole.contains(&axis.as_str()), "{op}: {axis} over {n} devices"));
}

#[test]
fn matmul() {
    let all = tried("matmul x[tok, hidden], W[hidden, ffn] contract=hidden", &["{tok:4, hidden:6}", "{hidden:6, ffn:3}"], &Cpu).unwrap();
    let want = [("tok", 2), ("tok", 4), ("hidden", 2), ("hidden", 3), ("hidden", 6), ("ffn", 3)];
    assert_eq!(all, want.map(|(axis, n)| (axis.to_string(), n, false)));
    // an axis that is in both and stays, two that are summed, and the axes in another order in each operand
    every_split("matmul a[kv, t, hd, q], b[hd, s, kv, t] contract=hd,t", &["{kv:2, t:4, hd:6, q:3}", "{hd:6, s:2, kv:2, t:4}"], &[]);
}

#[test]
fn cells_by_themselves() {
    for op in ["mul", "add"] {
        every_split(&format!("{op} a[tok, hidden], b[hidden, z, tok]"), &["{tok:4, hidden:6}", "{hidden:6, z:2, tok:4}"], &[]);
        every_split(&format!("{op} b[hidden], a[tok, hidden]"), &["{hidden:6}", "{tok:4, hidden:6}"], &[]);
    }
    every_split("silu x[tok, hidden]", &["{tok:4, hidden:6}"], &[]);
    every_split("rename x[tok, hidden] tok→t", &["{tok:4, hidden:6}"], &[]);
}

#[test]
fn lines_of_cells() {
    for op in ["softmax x[tok, hidden, z] over=hidden", "rmsnorm x[tok, hidden, z] over=hidden", "rotate_half x[tok, hidden, z] axis=hidden"] {
        every_split(op, &["{tok:4, hidden:6, z:2}"], &["hidden"]);
    }
    every_split("rmsnorm_apply x[tok, hidden, z], s[tok, z] over=hidden n=6", &["{tok:4, hidden:6, z:2}", "{tok:4, z:2}"], &[]);
}

#[test]
fn lookup() {
    let op: Op = "lookup table[z, row, hidden], ids[tok, q] axis=row".parse().unwrap();
    let ids = Tensor::new(vec![2, 3], vec![5.0, 0.0, 2.0, 2.0, 3.0, 1.0]);
    let inputs = [("{z:2, row:6, hidden:4}".parse().unwrap(), random(&[2, 6, 4], 1)), ("{tok:2, q:3}".parse().unwrap(), ids)];
    let all = check_rules(&op, &inputs, &Cpu).unwrap();
    assert!(all.len() == 8 && all.iter().all(|t| t.outcome == Outcome::Same), "{all:?}");
}

#[test]
fn pad() {
    let all = tried("pad x axis=hidden 6→8 value=0", &["{tok:4, hidden:6}"], &Cpu).unwrap();
    assert_eq!(all.iter().map(|t| t.2).collect::<Vec<_>>(), [false, false, true, true, true]);
}

/// Adds up the lines along the last axis.
fn total(_: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    let (n, outer) = x[0].shape().split_last().unwrap();
    Ok(vec![Tensor::new(outer.to_vec(), x[0].data().chunks(*n).map(|l| l.iter().sum()).collect())])
}

/// Subtracts from every cell the first one of its line.
fn from_first(_: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    let n = *x[0].shape().last().unwrap();
    Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().chunks(n).flat_map(|l| l.iter().map(|v| v - l[0])).collect())])
}

#[test]
fn wrong_rules_are_found() {
    let with = |def: &str, run: fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, String>| {
        let def: OpDef = def.parse().unwrap();
        moonlet::ops::register(def.clone()).unwrap();
        let mut backend = Kernels::new("test");
        backend.add_fn(def, run).unwrap();
        backend
    };
    let right = with("total x{*, over} → {*} sum over", total);
    assert_eq!(tried("total x[tok, hidden] over=hidden", &["{tok:2, hidden:6}"], &right).unwrap().len(), 4);

    let wrong = with("from_first x{*, over} → {*, over} keep over", from_first);
    let e = tried("from_first x[tok, hidden] over=hidden", &["{tok:2, hidden:6}"], &wrong).unwrap_err();
    assert!(e.starts_with("hidden split over 2 devices, from_first x[tok, hidden/part] over=hidden: the result 0 should be {tok:2, hidden:6/part}, but on device 1 cell 0"), "{e}");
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
  chip:ld1: load x ← ext → x : {tok:8} ^
  chip:f1: flip x[tok] over=tok → f : {tok:8} ^  after(chip:ld1)
  chip:h1: hop f[tok] → y : {tok:8} ^  after(chip:f1)
  return y
";
    let files = moonlet_split::split(text).unwrap();
    let program = moonlet_split::DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
    let missing = |backend: &dyn Backend| moonlet_runtime::unsupported(&program, 0, backend).join("\n");
    let all = missing(&Cpu);
    assert!(all.contains("chip:f1: flip") && all.contains("chip:h1: hop") && all.contains("not implemented; there are matmul, mul, add,"), "{all}");

    let mut backend = moonlet_cpu::kernels();
    let same = |_: &Compute, x: &[&Tensor]| Ok(vec![x[0].clone()]);
    // written for another definition than that of the file
    backend.add_fn("flip x{*, over} → {*, over} keep over".parse::<OpDef>().unwrap(), same).unwrap();
    assert!(missing(&backend).contains("the program defines it as 'flip x{*, over} → {*, over} whole over', but implemented is 'flip x{*, over} → {*, over} keep over'"));
    assert!(backend.add_fn("flip x{*} → {*}".parse::<OpDef>().unwrap(), same).is_err());
}
