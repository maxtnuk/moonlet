//! What is wrong can be matched, without a look at the text.

use moonlet::error::{DefinitionError, DTypeError, OpError, ParseReason, TopologyError};
use moonlet::ops::{AttrKind, Instructions};
use moonlet::{Instr, OpDef, System, Topology};
use std::error::Error;

const FILE: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {a:2} f64 ^\n  return x\n";

fn reason(from: &str, to: &str) -> ParseReason {
    let e = System::parse("f", &FILE.replace(from, to)).unwrap_err();
    // the reason is a part of the text, so it must not come again as the source
    assert!(e.to_string().ends_with(&e.reason.to_string()) && e.source().is_none(), "{e}");
    e.reason
}

#[test]
fn reasons_of_a_read_error() {
    assert!(matches!(reason("load x ← ext", "nothing x[a]"), ParseReason::Op(OpError::Unknown { name }) if name == "nothing"));
    assert!(matches!(reason("f64", "f23"), ParseReason::DType(DTypeError::Unknown { name, .. }) if name == "f23"));
    assert!(matches!(reason("node = chip", "node = chips"), ParseReason::Topology(TopologyError::Ungrouped { below, .. }) if below.as_str() == "chip"));
    assert!(matches!(reason("× 2  nv", "× 2 nv"), ParseReason::Spelling { want } if want == "level node = chip × 2  nvswitch"));
    assert!(matches!(reason("program\n", "program p on chip[0]\n"), ParseReason::NamedPrograms));
    assert!(matches!(reason("return x", "return"), ParseReason::Instead { .. }));
}

#[test]
fn errors_of_definitions_and_attributes() {
    let mut known = Instructions::standard();
    let silu: OpDef = "silu x{*, a} → {*, a}".parse().unwrap();
    assert!(matches!(known.add(silu), Err(DefinitionError::Other { name: "silu", .. })));
    let Err(ParseReason::NotDefinition { reason, .. }) = "s x{*} → {*} sum a".parse::<OpDef>() else { panic!() };
    assert!(matches!(*reason, ParseReason::Definition(DefinitionError::Contradiction { key, .. }) if key == "a"));

    let line: Instr = "n: rmsnorm x[a] over=a eps=1e-5 → y : {a:2} f64".parse().unwrap();
    assert!(matches!(line.op.number("over"), Err(OpError::Not { want: AttrKind::Number, .. })));
    assert!(matches!(line.op.axis("under"), Err(OpError::NoAttribute { key, .. }) if key == "under"));
}

#[test]
fn errors_of_topologies() {
    let t = Topology::parse("t", "level chip device\nlevel node = chip × 2  nvlink\nelement cpu[0] device\n").unwrap();
    let even = Topology::parse("t", "level chip device\nlevel node = chip × 2  nvlink\nedge chip[0] — chip[1]  nvlink  replace node\n").unwrap_err().reason;
    assert!(matches!(even, ParseReason::Topology(TopologyError::Uneven { line, .. }) if line.to_string() == "level node = chip × 2  nvlink  ring"));
    let g = t.graph().unwrap();
    let cpu = g.elements.iter().position(|(e, _)| e.base.as_str() == "cpu").unwrap();
    assert!(matches!(moonlet::topology::route::Net::new(&g).path(0, cpu), Err(TopologyError::NoPath { .. })));
}
