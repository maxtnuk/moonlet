//! Models that take axes apart or put them together, and what a device has of the result.

mod common;
use common::*;
use moonlet_compile::{Context, Failure, Ir, Pipeline};
use test_case::test_case;

const TOPOLOGY: &str = "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const UNFLATTEN: &str = "f(x : {t:4, hidden:8}):\n  return unflatten(x, hidden -> head:4, hd)\n";
const PADDED: &str = "f(x : {t:4, hidden:14}):\n  return unflatten(x, hidden -> head:7, hd)\n";
const FIRST: &str = "f(x : {t:4, hidden:8}):\n  return unflatten(x, hidden -> one:1, hd)\n";
const HALVES: &str = "f(x : {t:4, hidden:8}):\n  return unflatten(x, hidden -> a:2, b:4)\n";
const FLATTEN: &str = "f(h : {head:4, t:4, hd:2}):\n  return flatten(h, head, hd -> hidden)\n";
const SEVEN: &str = "f(h : {t:4, head:7, hd:2}):\n  return flatten(h, head, hd -> hidden)\n";
const INNER: &str = "f(h : {t:4, head:2, hd:8}):\n  return flatten(h, head, hd -> hidden)\n";
const SECOND: &str = "f(x : {t:8, hidden:4}):\n  return unflatten(x, t -> j, r:2)[r=0]\n";
const CUT: &str = "f(x : {t:5, h:8}):\n  a, b = cut(x, h -> p:3, q)\n  return b\n";
const JOIN: &str = "f(x : {t:5, h:8}, y : {k:3, t}):\n  return join(x, y, h, k -> all)\n";
const BOTH: &str = "f(x : {t:4, hidden:8}, w : {head:4}):\n  return unflatten(x, hidden -> head, hd) * w\n";

/// The type on the first line with this instruction. The verifier, which looks at the text alone, must agree with the compiler.
#[test_case(UNFLATTEN, "chip: hidden", "unflatten" => "{t:4, head:4/chip, hd:2} f32 ^node"; "the first axis")]
#[test_case(UNFLATTEN, "node: hidden", "unflatten" => "{t:4, head:4/node, hd:2} f32 ^chip"; "the other level")]
#[test_case(UNFLATTEN, "node: t\n  chip: hidden", "unflatten" => "{t:4/node, head:4/chip, hd:2} f32"; "another axis is divided too")]
#[test_case(PADDED, "chip: hidden", "unflatten" => "{t:4, head:7▹8/chip, hd:2} f32 ^node"; "padding of whole heads")]
#[test_case(FIRST, "node,chip: hidden", "unflatten" => "{t:4, one:1, hd:8/(node·chip)} f32"; "an axis of one cell")]
#[test_case(HALVES, "node,chip: hidden", "unflatten" => "{t:4, a:2/node, b:4/chip} f32"; "each level has its own axis")]
#[test_case(FLATTEN, "chip: head", "flatten" => "{hidden:8/chip, t:4} f32 ^node"; "axes that are not neighbours")]
#[test_case(SEVEN, "chip: head", "flatten" => "{t:4, hidden:14▹16/chip} f32 ^node"; "padding stays at the end")]
#[test_case(INNER, "node: head\n  chip: hd", "flatten" => "{t:4, hidden:16/(node·chip)} f32"; "both axes are divided")]
#[test_case(BOTH, "chip: hidden", "mul" => "{t:4, head:4/chip, hd:2} f32 ^node"; "a whole operand is cut")]
#[test_case(BOTH, "chip: head", "mul" => "{t:4, head:4/chip, hd:2} f32 ^node"; "a whole result is cut")]
#[test_case(BOTH, "chip: x.hidden, w.head", "mul" => "{t:4, head:4/chip, hd:2} f32 ^node"; "both say the same")]
#[test_case(SECOND, "chip: hidden", "select" => "{j:4, hidden:4/chip} f32 ^node"; "an entry, with another axis divided")]
#[test_case(SECOND, "chip: t", "select" => "{j:4/chip, hidden:4} f32 ^node"; "every second entry of the divided axis")]
#[test_case(CUT, "chip: t", "cut" => "{t:5▹8/chip, q:5} f32 ^node"; "a part, with padding of another axis")]
#[test_case(CUT, "chip: h", "cut" => "{t:5, q:5} f32 ^"; "a part of an axis that is gathered")]
#[test_case(JOIN, "chip: t", "join" => "{t:5▹8/chip, all:11} f32 ^node"; "joined, with padding of another axis")]
#[test_case(JOIN, "node: t\n  chip: h\n  chip: k", "join" => "{t:5▹6/node, all:11} f32 ^chip"; "joined axes that are gathered, and not the other one")]
#[test_case(JOIN, "chip: x.t", "join" => "{t:5▹8/chip, all:11} f32 ^node"; "only the same piece of a whole value")]
fn what_a_device_has(model: &str, lines: &str, name: &str) -> String {
    let cx = Context::new(format!("place f on G:\n  {lines}\n").parse().unwrap(), topology(TOPOLOGY));
    let Ir::System(s) = Pipeline::standard().run(&cx, flat(model), None).unwrap_or_else(|e| panic!("{e}")).ir else { panic!() };
    let found = s.verify().unwrap().violations;
    assert!(found.is_empty(), "{found:?}\n{s}");
    let line = s.program.instrs.iter().find(|p| p.instr.op.mnemonic() == name).unwrap_or_else(|| panic!("no {name}\n{s}"));
    line.instr.out.ty.to_string()
}

/// A placement names axes of inputs. For an axis that is only made on the way, it is said what to write instead.
#[test_case(UNFLATTEN, "head" => "no input of `f` has the axis `head`; `head` is made from `hidden`, so divide `hidden`"; "a part")]
#[test_case(FLATTEN, "hidden" => "no input of `f` has the axis `hidden`; `hidden` is made from `head` or `hd`, so divide `head` or `hd`"; "the whole")]
#[test_case(CUT, "q" => "no input of `f` has the axis `q`; `q` is made from `h`, so divide `h`"; "a cut part")]
#[test_case(JOIN, "all" => "no input of `f` has the axis `all`; `all` is made from `h` or `k`, so divide `h` or `k`"; "joined axes")]
fn axes_that_only_results_have(model: &str, axis: &str) -> String {
    let cx = Context::new(format!("place f on G:\n  chip: {axis}\n").parse().unwrap(), topology(TOPOLOGY));
    let Err(Failure::Problems { problems, .. }) = Pipeline::standard().run(&cx, flat(model), None) else { panic!("it is compiled") };
    problems.iter().map(|p| format!("{}; {}", p.problem.message, p.problem.help.iter().map(|h| h.to_string()).collect::<Vec<_>>().join(", "))).collect()
}

/// The IR has a line for each part, and none for one that nothing reads.
#[test_case("return b", &["cut x[t, h] h→q:3 from=2 → f"]; "one part")]
#[test_case("return a *[t] a + c *[t] c", &["cut x[t, h] h→p:2 from=0 → a", "cut x[t, h] h→r:4 from=5 → c"]; "the first and the last")]
fn parts_that_are_read(last: &str, want: &[&str]) {
    let last = last.replace("a *[t] a + c *[t] c", "outer(sum(a, over=t), sum(c, over=t))");
    let model = format!("f(x : {{t:4, h:9}}):\n  a, b, c = cut(x, h -> p:2, q:3, r)\n  {last}\n");
    let cx = Context::new("place f on G:\n".parse().unwrap(), topology(TOPOLOGY));
    let Ir::System(s) = Pipeline::standard().run(&cx, flat(&model), None).unwrap_or_else(|e| panic!("{e}")).ir else { panic!() };
    let text = s.to_string();
    let found: Vec<&str> = text.lines().filter(|l| l.contains(": cut ")).map(|l| l.split_once(": ").unwrap().1.split_once(" : ").unwrap().0).collect();
    assert_eq!(found, want, "{text}");
}
