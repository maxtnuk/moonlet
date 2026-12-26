from moonlet.model import Plan

PLAN = """
topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {tok:4, hidden:6} float32 ^
  chip:e1: silu x[tok, hidden] → y : {tok:4, hidden:6} f32 ^  after(chip:ld1)
  return y
"""
plan = Plan.of(PLAN.lstrip())
