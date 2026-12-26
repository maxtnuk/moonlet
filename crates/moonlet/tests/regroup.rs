//! The rules of `unflatten`, `flatten`, `select`, `cut` and `join`.

mod common;

use moonlet::dtype::Precision;
use moonlet::ops::Instructions;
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
    fn block_size(&self) -> usize {
        4
    }
    fn supports_addition(&self) -> bool {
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
    let all = s.verify().unwrap().violations;
    // x can have padding that no split needs
    all.iter().filter(|v| !["L3", "LD2", "RT4"].contains(&v.rule.to_string().as_str())).map(|v| v.rule.to_string()).collect::<Vec<_>>().join(" ")
}

#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => ""; "the first axis")]
#[test_case("{h:8/(node·chip)} f64", "unflatten x[h/(node·chip)] h→a:2,b:4", "{a:2/node, b:4/chip} f64" => ""; "a level for each axis")]
#[test_case("{h:8} f64 ^", "unflatten x[h/chip] h→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => ""; "cut on this line")]
#[test_case("{h:7▹8/chip} f64 ^node", "unflatten x[h/chip] h→a:7,b:1", "{a:7▹8/chip, b:1} f64 ^node" => ""; "with padding")]
#[test_case("{h:8/node} f64 @chip:1", "unflatten x[h/node] h→a:4,b:2", "{a:4/node, b:2} f64 @chip:1" => ""; "with an owner")]
#[test_case("{h:8/node} f64 @chip:1", "unflatten x[h/node] h→a:4,b:2", "{a:4/node, b:2} f64 ^chip" => "O4"; "the owner is lost")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] h→a:4,b:3", "{a:4/chip, b:3} f64 ^node" => "UF1"; "another product")]
#[test_case("{h:8/chip} f64 ^node", "unflatten x[h/chip] k→a:4,b:2", "{a:4/chip, b:2} f64 ^node" => "UF1"; "no such axis")]
#[test_case("{h:8, a:4} f64 ^", "unflatten x[h, a] h→a:4,b:2", "{a:4, b:2} f64 ^" => "UF1"; "the new axis is there")]
#[test_case("{h:8} f64 ^", "unflatten x[h] h→a:8", "{a:8} f64 ^" => "UF1"; "one new axis")]
#[test_case("{h:9▹12/chip} f64 ^node", "unflatten x[h/chip] h→a:3,b:3", "{a:3▹4/chip, b:3} f64 ^node" => ""; "padding of a whole cell")]
#[test_case("{h:6▹8/chip} f64 ^node", "unflatten x[h/chip] h→a:2,b:3", "{a:2▹4/chip, b:3} f64 ^node" => "UF1"; "padding of a part of a cell")]
#[test_case("{h:8} f64 ^node +chip", "unflatten x[h] h→a:4,b:2", "{a:4, b:2} f64 ^node +chip" => "O3 UF2"; "a partial sum")]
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
#[test_case("{a:3▹4/chip, b:2} f64 ^node", "flatten x[a/chip, b] a,b→h", "{h:6▹8/chip} f64 ^node" => ""; "padding stays at the end")]
#[test_case("{a:1, b:8/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:8/chip} f64 ^node" => ""; "an axis of one cell")]
#[test_case("{a:2, b:4/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:8/chip} f64 ^node" => "L11"; "only the inner axis")]
#[test_case("{a:4/node, b:4/chip} f64", "flatten x[a/node, b/chip] a,b→h", "{h:16/(node·chip)} f64" => "L11"; "the outer axis is not used up")]
#[test_case("{a:2, b:3▹4/chip} f64 ^node", "flatten x[a, b/chip] a,b→h", "{h:6▹8/chip} f64 ^node" => "FL1"; "padding between cells")]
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
#[test_case("{a:3▹4, b:2} f64 ^", "select x[a, b] axis=a index=3", "{b:2} f64 ^" => "OP1"; "the axis is padded")]
#[test_case("{a:4, b:2} f64 ^", "select x[a, b] axis=c index=0", "{a:4, b:2} f64 ^" => "OP1"; "no such axis")]
#[test_case("{a:3▹4/chip, b:2} f64 ^node", "select x[a/chip, b] axis=b index=0", "{a:3▹4/chip} f64 ^node" => ""; "another axis is padded")]
#[test_case("{a:4, b:2} f64 ^node +chip", "select x[a, b] axis=b index=0", "{a:4} f64 ^node +chip" => "O3 OP2"; "a partial sum")]
#[test_case("{a:4, b:4} four(b) ^", "select x[a, b] axis=a index=1", "{b:4} four(b) ^" => ""; "groups along another axis")]
fn select(x: &str, op: &str, y: &str) -> String {
    broken(x, op, y)
}

#[test_case("{a:4/chip, b:8} f64 ^node", "cut x[a/chip, b] b→c:3 from=5", "{a:4/chip, c:3} f64 ^node" => ""; "another axis is split")]
#[test_case("{a:3▹4/chip, b:8} f64 ^node", "cut x[a/chip, b] b→c:3 from=5", "{a:3▹4/chip, c:3} f64 ^node" => ""; "another axis is padded")]
#[test_case("{..6}", "cut x[a, b] b→c:3 from=0", "{a:..6, c:3} f64 ^" => ""; "another axis has only an upper bound")]
#[test_case("{a:4, b:8} f64 ^node @chip:1", "cut x[a, b] b→c:3 from=0", "{a:4, c:3} f64 ^" => "O4"; "the owner is lost")]
#[test_case("{b:8/chip} f64 ^node", "cut x[b/chip] b→c:4 from=0", "{c:4/chip} f64 ^node" => "CT1 CT2"; "the axis is split")]
#[test_case("{b:7▹8} f64 ^", "cut x[b] b→c:4 from=0", "{c:4} f64 ^" => "CT1"; "the axis is padded")]
#[test_case("{b:..8} f64 ^", "cut x[b] b→c:4 from=0", "{c:4} f64 ^" => "CT1"; "the axis has only an upper bound")]
#[test_case("{b:8} f64 ^", "cut x[b] a→c:4 from=0", "{c:4} f64 ^" => "CT1"; "no such axis")]
#[test_case("{a:4, b:8} f64 ^", "cut x[a, b] b→a:4 from=0", "{a:4} f64 ^" => "CT1"; "the new axis is there")]
#[test_case("{b:8} f64 ^node +chip", "cut x[b] b→c:4 from=0", "{c:4} f64 ^node +chip" => "O3 CT2"; "a partial sum")]
#[test_case("{a:4, b:8} f64 ^", "cut x[a, b] b→c:4 from=0", "{c:4, a:4} f64 ^" => "CT2"; "another order")]
#[test_case("{b:12} four(b) ^", "cut x[b] b→c:8 from=4", "{c:8} four(c) ^" => ""; "whole groups")]
#[test_case("{b:12} four(b) ^", "cut x[b] b→c:4 from=2", "{c:4} four(c) ^" => "DT3"; "it begins inside of a group")]
#[test_case("{b:12} four(b) ^", "cut x[b] b→c:6 from=4", "{c:6} four(c) ^" => "DT3"; "it ends inside of a group")]
#[test_case("{a:4, b:12} four(a) ^", "cut x[a, b] b→c:5 from=1", "{a:4, c:5} four(a) ^" => ""; "groups along another axis")]
fn cut(x: &str, op: &str, y: &str) -> String {
    broken(if x == "{..6}" { "{a:..6, b:8} f64 ^" } else { x }, op, y)
}

/// One value twice, which is enough for all that does not compare the two.
#[test_case("{a:4/chip, b:3} f64 ^node", "join x[a/chip, b], x[a/chip, b] b,b→c", "{a:4/chip, c:6} f64 ^node" => ""; "another axis is split")]
#[test_case("{a:4, b:3} f64 ^", "join x[a, b], x[a, b] b,b→a", "{a:4} f64 ^" => "JN1"; "the new axis is there")]
#[test_case("{b:4/chip} f64 ^node", "join x[b/chip], x[b/chip] b,b→c", "{c:8} f64 ^" => "JN1 JN1"; "the axis is split")]
#[test_case("{b:3▹4} f64 ^", "join x[b], x[b] b,b→c", "{c:8} f64 ^" => "JN1 JN1"; "padding would be between the cells")]
#[test_case("{b:..4} f64 ^", "join x[b], x[b] b,b→c", "{c:..8} f64 ^" => "JN1"; "the axis has only an upper bound")]
#[test_case("{b:4} f64 ^node +chip", "join x[b], x[b] b,b→c", "{c:8} f64 ^node +chip" => "O3 O3 JN2"; "partial sums")]
#[test_case("{a:3, b:4} f64 ^", "join x[a, b], x[a, b] a,b→c", "{c:7} f64 ^" => "JN1"; "two axes of one value")]
#[test_case("{b:4} four(b) ^", "join x[b], x[b] b,b→c", "{c:8} four(c) ^" => ""; "groups along the axis")]
#[test_case("{b:4} four(b) ^", "join x[b], x[b] b,b→c", "{c:8} f64 ^" => "DT5"; "another element type")]
fn join(x: &str, op: &str, y: &str) -> String {
    broken(x, op, y)
}
