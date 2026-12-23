//! Models that take axes apart or put them together, and what a device has of the result.

mod common;
use common::*;
use moonlet::verify::verify_system;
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
const BOTH: &str = "f(x : {t:4, hidden:8}, w : {head:4}):\n  return unflatten(x, hidden -> head, hd) * w\n";

/// The type on the first line with this instruction. The verifier, which looks at the text alone, must agree with the compiler.
#[test_case(UNFLATTEN, "chip: hidden", "unflatten" => "{t:4, head:4/chip, hd:2} f64 ^node"; "the first axis")]
#[test_case(UNFLATTEN, "node: hidden", "unflatten" => "{t:4, head:4/node, hd:2} f64 ^chip"; "the other level")]
#[test_case(UNFLATTEN, "node: t\n  chip: hidden", "unflatten" => "{t:4/node, head:4/chip, hd:2} f64"; "another axis is divided too")]
#[test_case(PADDED, "chip: hidden", "unflatten" => "{t:4, head:7▹8{0}/chip, hd:2} f64 ^node"; "padding of whole heads")]
#[test_case(FIRST, "node,chip: hidden", "unflatten" => "{t:4, one:1, hd:8/(node·chip)} f64"; "an axis of one cell")]
#[test_case(HALVES, "node,chip: hidden", "unflatten" => "{t:4, a:2/node, b:4/chip} f64"; "each level has its own axis")]
#[test_case(FLATTEN, "chip: head", "flatten" => "{hidden:8/chip, t:4} f64 ^node"; "axes that are not neighbours")]
#[test_case(SEVEN, "chip: head", "flatten" => "{t:4, hidden:14▹16{0}/chip} f64 ^node"; "padding stays at the end")]
#[test_case(INNER, "node: head\n  chip: hd", "flatten" => "{t:4, hidden:16/(node·chip)} f64"; "both axes are divided")]
#[test_case(BOTH, "chip: hidden", "mul" => "{t:4, head:4/chip, hd:2} f64 ^node"; "a whole operand is cut")]
#[test_case(BOTH, "chip: head", "mul" => "{t:4, head:4/chip, hd:2} f64 ^node"; "a whole result is cut")]
#[test_case(BOTH, "chip: x.hidden, w.head", "mul" => "{t:4, head:4/chip, hd:2} f64 ^node"; "both say the same")]
#[test_case(SECOND, "chip: hidden", "select" => "{j:4, hidden:4/chip} f64 ^node"; "an entry, with another axis divided")]
#[test_case(SECOND, "chip: t", "select" => "{j:4/chip, hidden:4} f64 ^node"; "every second entry of the divided axis")]
fn what_a_device_has(model: &str, lines: &str, name: &str) -> String {
    let cx = Context::new(format!("place f on G:\n  {lines}\n").parse().unwrap(), topology(TOPOLOGY));
    let Ir::System(s) = Pipeline::standard().run(&cx, flat(model), None).unwrap_or_else(|e| panic!("{e}")).ir else { panic!() };
    let found = verify_system(&s).unwrap().violations;
    assert!(found.is_empty(), "{found:?}\n{s}");
    let line = s.program.instrs.iter().find(|p| p.instr.op.mnemonic() == name).unwrap_or_else(|| panic!("no {name}\n{s}"));
    line.instr.out.ty.to_string()
}

/// A placement names axes of inputs. For an axis that is only made on the way, it is said what to write instead.
#[test_case(UNFLATTEN, "head" => "no input of f has the axis head; head is made from hidden, so divide hidden"; "a part")]
#[test_case(FLATTEN, "hidden" => "no input of f has the axis hidden; hidden is made from head or hd, so divide head or hd"; "the whole")]
fn axes_that_only_results_have(model: &str, axis: &str) -> String {
    let cx = Context::new(format!("place f on G:\n  chip: {axis}\n").parse().unwrap(), topology(TOPOLOGY));
    let Err(Failure::Problems { problems, .. }) = Pipeline::standard().run(&cx, flat(model), None) else { panic!("it is compiled") };
    problems.iter().map(|p| format!("{}; {}", p.problem.message, p.problem.help.join(", "))).collect()
}
