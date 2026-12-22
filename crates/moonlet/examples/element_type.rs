//! An element type that this crate does not have: how it is added, and a split that it does not allow.

use moonlet::dtype::{self, DType, Precision};
use moonlet::{verify::verify_system, System};

/// 4-bit numbers. 8 neighbours share a scale of one byte.
struct Grouped4;

impl DType for Grouped4 {
    fn name(&self) -> &str {
        "grouped4"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / 8
    }

    fn block(&self) -> usize {
        8
    }

    fn adds(&self) -> bool {
        false
    }

    fn precision(&self) -> Precision {
        Precision::Digits(3)
    }
}

fn main() {
    dtype::register(Grouped4).unwrap();
    for hidden in [32, 24] {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load W ← ext → W : {{hidden:{hidden}/chip, ffn:8}} grouped4(hidden)\n  return W\n");
        let system = System::parse("W", &text).unwrap();
        println!("{}", system.program.instrs[0]);
        verify_system(&system).unwrap().violations.iter().for_each(|v| println!("  {v}"));
    }
}
