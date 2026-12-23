import Moonlet.Examples

/-!
# What the proofs rest on

Lean lists the axioms that a theorem uses. These three belong to Lean itself. A gap in a proof (`sorry`) would be listed as `sorryAx`.
`#guard_msgs` makes the build fail if the list changes.
-/

/-- info: 'Moonlet.load_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.load_sound

/-- info: 'Moonlet.cut_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.cut_sound

/-- info: 'Moonlet.op_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.op_sound

/-- info: 'Moonlet.allReduce_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.allReduce_sound

/-- info: 'Moonlet.allGather_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.allGather_sound

/-- info: 'Moonlet.assemble_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.assemble_eq

/-- info: 'Moonlet.program_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.program_sound

/-- info: 'Moonlet.cellwise_obeys' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.cellwise_obeys

/-- info: 'Moonlet.add_obeys' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.add_obeys

/-- info: 'Moonlet.mul_obeys' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.mul_obeys

/-- info: 'Moonlet.matmul_obeys' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.matmul_obeys

/-- info: 'Moonlet.softmax_obeys' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Moonlet.softmax_obeys

