//! The rules of `unflatten`, `flatten` and `select`.

mod common;

use moonlet::dtype::Precision;
use moonlet::ops::Instructions;
use moonlet::verify::verify_system;
use moonlet::{DType, System};
use test_case::test_case;

/// Four neighbouring cells share a scale.
struct Four;

impl DType for Four {
    fn name(&self) -> &str {
        "four"
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells
    }
    fn block(&self) -> usize {
        4
    }
    fn adds(&self) -> bool {
        false
    }
    fn precision(&self) -> Precision {
        Precision::Digits(2)
    }
}

/// The rules that a line breaks which reads x. On 2 nodes of 4 chips. What it makes is returned, also if that is a partial sum (RT4).
fn broken(x: &str, op: &str, y: &str) -> String {
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Four).unwrap();
    let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {x}\n  chip:e1: {op} → y : {y}  after(chip:ld1)\n  return y\n");
    let s = System::parse_with("t", &text, &known).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(s.to_string(), text);
    let all = verify_system(&s).unwrap().violations;
    all.iter().filter(|v| !["LD2", "RT4"].contains(&v.rule.to_string().as_str())).map(|v| v.rule.to_string()).collect::<Vec<_>>().join(" ")
}

#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => ""; "the first axis")]
#[test_case("{h:8/(node·chip)} f64", "unflatten x[h/(node·chip)] h→a:2,b:4", "{a:2/node, b:4/chip} f64" => ""; "a level for each axis")]
#[test_case("{h:8} f64 ^", "unflatten x[h/chip] h→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => ""; "cut on this line")]
#[test_case("{h:7▹8{0}/chip} f64 ^node", "unflatten x[h/chip] h→a:7,b:1", "{a:7▹8{0}/chip, b:1} f64 ^node" => ""; "with padding")]
#[test_case("{h:8/node} f64 @chip:1", "unflatten x[h/node] h→a:4,b:2", "{a:4/node, b:2} f64 @chip:1" => ""; "with an owner")]
#[test_case("{h:8/node} f64 @chip:1", "unflatten x[h/node] h→a:4,b:2", "{a:4/node, b:2} f64 ^chip" => "O4"; "the owner is lost")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:3", "{a:4/chip, b:3} f64 ^node" => "UF1"; "another product")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] k→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => "UF1"; "no such axis")]
#[test_case("{h:8, a:4} f64 ^", "unflatten x[h, a] h→a:4,b:2", "{a:4, b:2} f64 ^" => "UF1"; "the new axis is there")]
#[test_case("{h:8} f64 ^", "unflatten x[h] h→a:8", "{a:8} f64 ^" => "UF1"; "one new axis")]
#[test_case("{h:9▹12{0}/chip} f64 ^node", "unflatten x[h/chip] h→a:3,b:3", "{a:3▹4{0}/chip, b:3} f64 ^node" => ""; "padding of a whole cell")]
#[test_case("{h:6▹8{0}/chip} f64 ^node", "unflatten x[h/chip] h→a:2,b:3", "{a:2▹4{0}/chip, b:3} f64 ^node" => "UF1"; "padding of a part of a cell")]
#[test_case("{h:8} f64 +chip ^node", "unflatten x[h] h→a:4,b:2", "{a:4, b:2} f64 +chip ^node" => "O3 UF2"; "a partial sum")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:2", "{a:4, b:2} f64 ^" => "UF2"; "the split is lost")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:2", "{b:2, a:4/chip} f64 ^node" => "UF2"; "another order")]
#[test_case("{h:16/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:4", "{a:4, b:4/chip} f64 ^node" => "L11"; "the wrong axis is split")]
#[test_case("{h:16/(node·chip)} f64", "unflatten x[h/(node·chip)] h→a:4,b:4", "{a:4/node, b:4/chip} f64" => "L11"; "the first axis is not used up")]
#[test_case("{h:16/(node·chip)} f64", "unflatten x[h/(node·chip)] h→a:4,b:4", "{a:4/chip, b:4/node} f64" => "UF2"; "the levels are exchanged")]
#[test_case("{h:8/chip} four(h) ^node", "unflatten x[h/chip] h→a:2,b:4", "{a:2, b:4} four(b) ^" => "DT3 UF2"; "every device needs whole groups")]
#[test_case("{h:8/node} four(h) ^chip", "unflatten x[h/node] h→a:2,b:4", "{a:2/node, b:4} four(b) ^chip" => ""; "groups stay together")]
#[test_case("{h:8/node} four(h) ^chip", "unflatten x[h/node] h→a:2,b:4", "{a:2/node, b:4} four(a) ^chip" => "DT5 DT3"; "groups along the wrong axis")]
#[test_case("{h:8/node} four(h) ^chip", "unflatten x[h/node] h→a:4,b:2", "{a:4/node, b:2} four(b) ^chip" => "DT3 DT3"; "groups are cut")]
fn unflatten(x: &str, op: &str, y: &str) -> String {
    broken(x, op, y)
}

#[test_case("{a:4/chip, b:2} f64 ^node", "flatten x[a/chip, b] a,b→h", "{h:8/chip} f64 ^node" => ""; "the first axis")]
#[test_case("{a:4/chip, t:3, b:2/node} f64", "flatten x[a/chip, t, b/node] a,b→h", "{h:8/(chip·node), t:3} f64" => ""; "both, and not neighbours")]
#[test_case("{a:3▹4{0}/chip, b:2} f64 ^node", "flatten x[a/chip, b] a,b→h", "{h:6▹8{0}/chip} f64 ^node" => ""; "padding stays at the end")]
#[test_case("{a:3▹4{1}/chip, b:2} f64 ^node", "flatten x[a/chip, b] a,b→h", "{h:6▹8{0}/chip} f64 ^node" => "N6"; "the padding value changes")]
#[test_case("{a:1, b:8/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:8/chip} f64 ^node" => ""; "an axis of one cell")]
#[test_case("{a:2, b:4/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:8/chip} f64 ^node" => "L11"; "only the inner axis")]
#[test_case("{a:4/node, b:4/chip} f64", "flatten x[a/node, b/chip] a,b→h", "{h:16/(node·chip)} f64" => "L11"; "the outer axis is not used up")]
#[test_case("{a:2, b:3▹4{0}/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:6▹8{0}/chip} f64 ^node" => "FL1"; "padding between cells")]
#[test_case("{a:4/chip, b:2} f64 ^node", "flatten x[a/chip, b] a,c→h", "{h:8/chip} f64 ^node" => "FL1"; "no such axis")]
#[test_case("{a:4, b:2} f64 ^", "flatten x[a, b] a,a→h", "{h:16, b:2} f64 ^" => "FL1"; "one axis twice")]
#[test_case("{a:4, b:2} f64 ^", "flatten x[a, b] a→h", "{h:4, b:2} f64 ^" => "FL1"; "one axis alone")]
#[test_case("{a:4, b:2, h:8} f64 ^", "flatten x[a, b, h] a,b→h", "{h:8} f64 ^" => "FL1"; "the new axis is there")]
#[test_case("{a:4/chip, b:2} f64 ^node", "flatten x[a/chip, b] b,a→h", "{h:8/chip} f64 ^node" => "L11"; "the other order")]
#[test_case("{a:4, b:2} f64 ^", "flatten x[a, b] a,b→h", "{h:9} f64 ^" => "FL2"; "another size")]
#[test_case("{a:4/node, b:4} four(b) ^chip", "flatten x[a/node, b] a,b→h", "{h:16/node} four(h) ^chip" => ""; "groups stay together")]
#[test_case("{a:4/node, b:2} four(a) ^chip", "flatten x[a/node, b] a,b→h", "{h:8/node} four(h) ^chip" => "DT3 DT3"; "groups are not neighbours any more")]
fn flatten(x: &str, op: &str, y: &str) -> String {
    broken(x, op, y)
}

#[test_case("{a:4/chip, b:2} f64 ^node", "select x[a/chip, b] axis=b index=1", "{a:4/chip} f64 ^node" => ""; "another axis is split")]
#[test_case("{a:4/chip, b:2} f64 ^node", "select x[a/chip, b] axis=a index=1", "{b:2} f64 ^" => "OP1"; "the axis is split")]
#[test_case("{a:3▹4{0}, b:2} f64 ^", "select x[a, b] axis=a index=3", "{b:2} f64 ^" => "OP1"; "the axis is padded")]
#[test_case("{a:4, b:2} f64 ^", "select x[a, b] axis=c index=0", "{a:4, b:2} f64 ^" => "OP1"; "no such axis")]
#[test_case("{a:3▹4{0}/chip, b:2} f64 ^node", "select x[a/chip, b] axis=b index=0", "{a:3▹4{0}/chip} f64 ^node" => ""; "another axis is padded")]
#[test_case("{a:4, b:2} f64 +chip ^node", "select x[a, b] axis=b index=0", "{a:4} f64 +chip ^node" => "O3 OP2"; "a partial sum")]
#[test_case("{a:4, b:4} four(b) ^", "select x[a, b] axis=a index=1", "{b:4} four(b) ^" => ""; "groups along another axis")]
fn select(x: &str, op: &str, y: &str) -> String {
    broken(x, op, y)
}

/// Padding that goes through both is still followed to a sum.
#[test]
fn padding_is_followed() {
    let text = "topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:14} f64 ^\n  chip:pd1: pad x axis=h 14→16 value=1 → x.pd : {h:14▹16{1}/chip} f64  after(chip:ld1)\n  chip:e1: unflatten x.pd[h/chip] h→a:7,b:2 → y : {a:7▹8{1}/chip, b:2} f64  after(chip:pd1)\n  chip:e2: flatten y[a/chip, b] a,b→k → z : {k:14▹16{1}/chip} f64  after(chip:e1)\n  chip:e3: sumsq z[k/chip] over=k → s.p : {} f64 +chip  after(chip:e2)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum → s : {} f64 ^  after(chip:e3)\n  return s\n";
    let all = verify_system(&System::parse("t", text).unwrap()).unwrap().violations;
    assert_eq!(all.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>(), ["PD4"]);
}
