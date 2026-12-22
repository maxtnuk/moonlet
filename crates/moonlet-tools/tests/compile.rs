//! Compiled products, run with one process per device, have the values of the undivided ones.

mod common;

use common::*;
use std::path::Path;
use std::process::Command;

const MODEL: &str = "f(x : {t:7, h:5}, w : {h, o:6}, v : {o, k:4}):
  u = x *[h] w
  return u *[o] v
";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const PAIRS: &str = "level chip device\nlevel node = chip × 4  pcie bw=64\nedge chip[0] — chip[1]  nvlink bw=900\nedge chip[2] — chip[3]  nvlink bw=900\n";
const ALONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";

fn compile(place: &Path) -> String {
    let o = Command::new(MOONLET).args(["compile", s(place)]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

#[track_caller]
fn same(dir: &Path, whole: &str, divided: &str) {
    let (a, b) = (dir.join("a.ir"), dir.join("b.ir"));
    std::fs::write(&a, whole).unwrap();
    std::fs::write(&b, divided).unwrap();
    let o = Command::new(MOONLET).args(["compare", s(&a), s(&b), "--random", "1,2"]).output().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert!(o.status.success() && out.lines().last().unwrap().starts_with("{\"result\": \"same\""), "{out}{divided}");
}

/// Compiles for the devices of a topology and for one device. `has` is what the program must have, so that the case tests it.
#[track_caller]
fn check(name: &str, topology: &str, lines: &str, has: &[&str]) {
    let dir = folder(&format!("compile-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), MODEL).unwrap();
    let on = |file: &str, topology: &str, lines: &str| {
        std::fs::write(dir.join(format!("{file}.topo.moonlet")), topology).unwrap();
        let place = dir.join(format!("{file}.place.moonlet"));
        std::fs::write(&place, format!("use f.logical.moonlet\nuse {file}.topo.moonlet\nplace f on G:\n{lines}")).unwrap();
        compile(&place)
    };
    let divided = on("many", topology, lines);
    has.iter().for_each(|h| assert!(divided.contains(h), "no {h}: {divided}"));
    same(&dir, &on("one", ALONE, ""), &divided);
}

#[test]
fn an_axis_per_level() {
    check("levels", NODES, "  node: o\n  chip: k\n", &["group=node op=sum", "group=chip axis=k"]);
}

#[test]
fn an_axis_over_two_levels() {
    check("digits", NODES, "  node,chip: h\n", &["h:5▹8{0}/(node·chip)", "+node ^chip"]);
    check("back", NODES, "  node,chip: k\n  k → (chip·node)\n", &["k:4/(chip·node)"]);
}

#[test]
fn padding_of_the_result() {
    check("trim", NODES, "  node,chip: t\n", &["trim", "t:7▹8{0}/(node·chip)"]);
}

#[test]
fn stages_of_a_sum() {
    check("stages", PAIRS, "  chip: h\n", &["nvlink:ar1: all_reduce u.p group=chip[{0 1}{2 3}]", "pcie:ar2: all_reduce u.p1 group=chip[{0 2}{1 3}]"]);
}

/// Up to 18 devices.
#[test]
fn the_products_of_the_compiler() {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../moonlet-compile/tests");
    let dir = folder("compile-products");
    let model = std::fs::read_to_string(from.join("logical/product.logical.moonlet")).unwrap();
    std::fs::write(dir.join("product.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("one.topo.moonlet"), ALONE).unwrap();
    let place = dir.join("one.place.moonlet");
    std::fs::write(&place, "use product.logical.moonlet\nuse one.topo.moonlet\nplace product on G:\n").unwrap();
    let whole = compile(&place);
    for name in ["digits", "digits-back", "padded", "stages", "product-ffn", "product-hidden"] {
        same(&dir, &whole, &std::fs::read_to_string(from.join(format!("systems/{name}.ir"))).unwrap());
    }
}
