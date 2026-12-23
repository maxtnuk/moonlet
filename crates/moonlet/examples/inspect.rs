//! Reads a system IR file, checks it, and prints what each binary does.
//!
//! ```text
//! cargo run -p moonlet --example inspect -- examples/matmul-2-chips.system.moonlet
//! ```

use moonlet::System;
use moonlet::verify::verify_system;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect <system file>")?;
    let text = std::fs::read_to_string(&path)?;

    let system = System::parse(&path, &text)?;
    assert_eq!(System::parse(&path, &system.to_string())?, system); // what is printed reads back as the same

    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = verify_system(&system)?;
    for v in &report.violations {
        println!("violation {v}");
    }
    let returns: Vec<String> = system.returns.iter().map(|v| v.to_string()).collect();
    println!("returns {}, {} violations", returns.join(", "), report.violations.len());
    Ok(())
}
