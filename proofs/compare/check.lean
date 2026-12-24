import Moonlet.Program
import Moonlet.CoreOps
import Moonlet.Along
open Moonlet

/-!
Applies `check` to the programs of `programs.py`: numbers, one program on each line of the file. Prints the number of the first line that
breaks a rule, or `ok`.
-/

abbrev Read := StateT (List Nat) Option
def num : Read Nat := do match ← get with | n :: rest => set rest; pure n | [] => failure
/-- Every list has its length before it. -/
def many {α} (read : Read α) : Read (List α) := do (List.range (← num)).mapM fun _ => read
def axes : Read (List (Nat × List Nat)) := many do pure (← num, ← many num)

/-- An instruction from its `op` line. Those with a proof that they obey their rules are taken from there. The others compute nothing,
which `check` does not see. -/
def op : Read (Op Nat Int) := do
  let proved ← num
  let operands ← many do pure (← num, ← many num)       -- whether it has `*`, and its attributes
  let attrs ← many do pure (← num, ← many num, ← many num)       -- the rule, the axes, and for each result a number as in `becomes`
  let rest ← num
  let stars ← many num       -- whether each result has `*`
  let additive ← many (many num)
  let named := attrs.flatMap (·.2.1)
  let rule (k : Nat) (becomes : Nat → Option Nat) : AxisRule Nat := match k with | 0 => .keep | 1 => .sum | _ => .whole becomes
  -- a result has nothing in the place of `a` (0), the axis itself (1), or the axis n - 2
  let becomes (made : List Nat) (a r : Nat) : Option Nat := match made.getD r 0 with | 0 => none | 1 => some a | n + 2 => some n
  pure <| match proved with
    | 1 => add
    | 2 => mul
    | 3 => matmul named
    | 4 => cellwise id
    | 5 => softmax id id (fun _ => 0) (named.headD 0)
    | 6 => along (named.headD 0) stars.length (becomes ((attrs.headD (0, [], [])).2.2) (named.headD 0)) fun _ _ _ => 0
    | _ => {
      accepts := fun N => N.length = operands.length ∧ named.Nodup ∧ ∀ x ∈ N.zip operands,
        (∀ j ∈ List.range attrs.length, ∀ a ∈ (attrs.getD j (0, [], [])).2.1, a ∈ x.1 ↔ j ∈ x.2.2) ∧ (x.2.1 = 1 ∨ ∀ a ∈ x.1, a ∈ named)
      rule := fun a => match attrs.find? (a ∈ ·.2.1) with
        | some (k, _, made) => rule k (becomes made a)
        | none => rule rest (becomes stars a)
      results := stars.length
      additive := additive
      run := fun _ _ _ _ => 0 }

def line : Read (Line Nat Nat Nat Nat Int) := do
  let outs ← many do pure (← num, Ty.mk (← axes) (← many num))
  let instr ← match ← num with
    | 0 => pure (.load (← num))
    | 1 => pure (.allReduce (← num) (← num))
    | 2 => pure (.allGather (← num) (← num) (← num) (← many num))
    | _ => pure (.compute (← op) (← many do pure ⟨← num, ← axes⟩))
  pure ⟨outs, instr⟩

def program : Read (World Nat Nat Nat × List (Line Nat Nat Nat Nat Int)) := do
  let sizes ← many num
  let counts ← many num
  let levels ← many (many num)
  let world := {
    size := fun a => sizes.getD a 1
    count := fun d => counts.getD d 1
    digits := fun l => if (levels.getD l []).Nodup then levels.getD l [] else []
    digits_nodup := fun l => by split <;> simp_all }
  pure (world, ← many line)

def main (args : List String) : IO UInt32 := do
  for text in ← IO.FS.lines (args.headD "") do
    let some ((w, p), []) := program.run ((text.splitOn " ").filterMap String.toNat?) | IO.eprintln s!"not a program: {text}"; return 1
    IO.println <| match (List.range p.length).find? fun n => (check w (p.take (n + 1))).isNone with
      | some n => toString n
      | none => "ok"
  return 0
