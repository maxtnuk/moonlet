//! What is wrong can be matched, without a look at the text.

use moonlet::error::{OpError, ParseReason};
use moonlet_split::{join, split, DeviceProgram, Error, Machine, MachineError, DEVICES};

const SYSTEM: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8/chip} f64\n  return x\n";

#[test]
fn errors_of_split_and_join() {
    assert!(matches!(split(&SYSTEM.replace("tok:8", "tok:9")), Err(Error::Violations { count: 1, first }) if first.rule.to_string() == "L2"));
    assert!(matches!(split(&SYSTEM.replace("load x ← ext", "nothing x[a]")), Err(Error::Parse(e)) if matches!(&e.reason, ParseReason::Op(OpError::Unknown { .. }))));

    let files = split(SYSTEM).unwrap();
    let mut some = files.clone();
    some.remove(DEVICES);
    assert!(matches!(join(&some), Err(Error::Missing { file: DEVICES })));
    some = files.clone();
    some.remove("p0.prog");
    assert!(matches!(join(&some), Err(Error::NeedsProgram { program }) if program.as_str() == "p0"));
    some = files.clone();
    some.extend(split(&SYSTEM.replace("tok", "t")).unwrap().remove("p0.prog").map(|p| ("p0.prog".to_string(), p)));
    assert!(matches!(join(&some), Err(Error::Mixed { file, .. }) if file == "p0.prog"));

    // an unknown instruction in a device program is the same error as in a system
    let e = DeviceProgram::parse("p0.prog", &files["p0.prog"].replace("load x ← ext", "nothing x[a]")).unwrap_err();
    assert!(matches!(e.reason, ParseReason::Op(OpError::Unknown { name }) if name == "nothing"));
}

/// Both programs have a line that the system has not. Several times, because the order of a hash map differs from one to the next.
#[test]
fn of_two_mistakes_always_the_same_one() {
    let mut files = split(&SYSTEM.replace("  chip:ld1: load x ← ext → x : {tok:8/chip} f64\n", "  chip:ld1: load x ← ext → x : {tok:8} f64 @chip:0\n  chip:ld2: load y ← ext → y : {tok:8} f64 @chip:1\n")).unwrap();
    for (file, line) in [("p0.prog", "chip:ld1"), ("p1.prog", "chip:ld2")] {
        let text = files.get_mut(file).unwrap();
        *text = text.replace(line, "chip:other");
    }
    for _ in 0..20 {
        assert!(matches!(join(&files), Err(Error::Program { file, .. }) if file == "p0.prog"));
    }
}

#[test]
fn errors_of_machines() {
    let level = |n| vec![("chip".parse::<moonlet::ValueName>().unwrap().base, n)];
    assert!(matches!(Machine::new(level(0), vec![]), Err(MachineError::Empty { .. })));
    let m = Machine::new(level(2), vec![]).unwrap();
    assert!(matches!(m.local_shape(&"{tok:9/chip} f64".parse().unwrap()), Err(MachineError::Pieces { pieces: 2, .. })));
    assert!(matches!(m.local_shape(&"{tok:9/node} f64".parse().unwrap()), Err(MachineError::Axis { reason, .. }) if matches!(*reason, MachineError::NoDigit { .. })));
}
