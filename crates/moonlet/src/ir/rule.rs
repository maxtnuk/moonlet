//! Rule numbers of `docs/spec.md` and `docs/spec/provisional.md`. Their meaning is written only there.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[rustfmt::skip]
pub enum Rule {
    // 3.1 names, dependencies, marks
    F1, F2, F3, F4, F5, F6, F7, F8,
    N1, N2, N3,
    // 3.2 operands
    O1, O2, O3, O4,
    // 3.3 compute instructions
    LD1, LD2, LD4, LD5,
    // those that the axis rules describe, standard or defined in a file, and what two of them ask for besides
    OP1, OP2, PM3, SL1,
    // those with a rule in code
    RN1, RN2, UF1, UF2, FL1, FL2, CT1, CT2, JN1, JN2, LK1, LK2, LK3, UD1, UD2, UD3, PO1, RA1, RA2, PD1, PD2, PD3, PD5, TR1, TR2,
    // 3.4 communication
    AR1, AR2, AR3, AR4, AR5, AR6, AG1, AG2, AG3, AG4, AG5, AA1, AA2, AA3, AA4, AA5, SD1, SD2, SD3,
    // 3.5 rules that need the topology
    L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12,
    // In no table: labels for the open questions SPEC-PROVISIONAL 6.3, 6.2 and 6.2
    LD3, RT1, RT2,
    // 3.7 element types
    DT1, DT2, DT3, DT4, DT5, DT6,
    // 3.6 the return line, and SPEC-PROVISIONAL 1 the split line
    RT3, RT4, SP1,
    // SPEC-PROVISIONAL 2 several programs in one file
    GR1, GR2, GR3, GR4, GR5, GR6, MV1, MV2, MV3, MV4, MV5,
    // SPEC-PROVISIONAL 4 loops
    LP1, LP2, LP3, LP4, LP5, LP6, LP7, LP8,
    // SPEC-PROVISIONAL 5 memory
    ME1, ME2, ME3, ME4, ME5,
    /// Outside the core form of section 1: SPEC defines no state rule for it.
    Outside,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Rule::Outside => f.pad("outside"),
            r => f.pad(&format!("{r:?}")),
        }
    }
}
