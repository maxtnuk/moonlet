import Moonlet.Program
import Moonlet.CoreOps
import Moonlet.Along

/-!
# Examples, right and wrong

The wrong programs show that the rules are needed: `check` refuses each, and running it anyway gives another value than the undivided
program (for L2, a cell is missing). Lean computes all of this when the file is built (`decide`).

How to read a line: `⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩` is `load y ← ext → y : {ffn/node}`, and
`⟨[(part, ⟨[], [node]⟩)], .compute (matmul [ffn]) [⟨y, [(ffn, [node])]⟩, ⟨y, [(ffn, [node])]⟩]⟩` is
`matmul y[ffn/node], y[ffn/node] contract=ffn → part : {} +node`.
-/

namespace Moonlet.Examples

inductive V | x | up | down | wide | act | part | y | z
  deriving DecidableEq

inductive Axis | tok | hidden | ffn | three
  deriving DecidableEq

/-- `c3` and `c2` are the digits of `split chip = chip.a:3 × chip.b:2`; `node` is a level without a `split` line. -/
inductive Digit | node | c3 | c2
  deriving DecidableEq

inductive Level | node | chip
  deriving DecidableEq

open V Axis Digit

/-- 2 nodes of 6 chips. -/
def w : World Axis Digit Level where
  size | tok => 2 | hidden => 2 | ffn => 12 | three => 3
  count | node => 2 | c3 => 3 | c2 => 2
  digits | .node => [node] | .chip => [c3, c2]
  digits_nodup l := by cases l <;> decide

abbrev Program := List (Line V Axis Digit Level Int)

/-- The cells have different numbers, so that a cell in a wrong place shows. -/
def inputs : V → Val Axis Int
  | x => fun g => 1 + 2 * g tok + 5 * g hidden
  | up => fun g => 3 + g hidden + 7 * g ffn
  | down => fun g => 2 * g ffn - 4 * g hidden
  | y => fun g => 1 + g ffn
  | z => fun g => 1 + g tok + 10 * g hidden
  | _ => fun _ => 1

/-- Whether the last value of a program, put together as its type says, differs from the undivided one at the cell `(tok, hidden, ffn)`. -/
def differs (p : Program) (cell : Nat × Nat × Nat) : Bool :=
  let g : Cell Axis := fun | tok => cell.1 | hidden => cell.2.1 | ffn => cell.2.2 | three => 0
  match p.getLast? with
  | some ⟨[(out, type)], _⟩ => assemble w type (runPieces w inputs p out) (fun _ => 0) g ≠ runWhole w inputs p out g
  | _ => false

def accepted (p : Program) : Bool := (check w p).isSome

/-! ## Right programs -/

/-- An MLP over nodes, with another function in place of `silu`: `ffn` is split, so the second matmul makes a partial sum, and
all_reduce adds it up. -/
def mlp : Program := [
  ⟨[(x, ⟨[(tok, []), (hidden, [])], []⟩)], .load x⟩,
  ⟨[(up, ⟨[(hidden, []), (ffn, [node])], []⟩)], .load up⟩,
  ⟨[(down, ⟨[(ffn, [node]), (hidden, [])], []⟩)], .load down⟩,
  ⟨[(wide, ⟨[(tok, []), (ffn, [node])], []⟩)], .compute (matmul [hidden]) [⟨x, [(tok, []), (hidden, [])]⟩, ⟨up, [(hidden, []), (ffn, [node])]⟩]⟩,
  ⟨[(act, ⟨[(tok, []), (ffn, [node])], []⟩)], .compute (cellwise fun a => a * a) [⟨wide, [(tok, []), (ffn, [node])]⟩]⟩,
  ⟨[(part, ⟨[(tok, []), (hidden, [])], [node]⟩)], .compute (matmul [ffn]) [⟨act, [(tok, []), (ffn, [node])]⟩, ⟨down, [(ffn, [node]), (hidden, [])]⟩]⟩,
  ⟨[(y, ⟨[(tok, []), (hidden, [])], []⟩)], .allReduce part .node⟩]

example : accepted mlp = true := by decide
example : differs mlp (1, 1, 0) = false := by decide

/-- The example of SPEC 3.4: gathering `/(chip.b·chip.a)` with `split chip = chip.a:3 × chip.b:2` needs this order. -/
example : rightOrder w (⟨[(ffn, [node, c2, c3])], []⟩ : Ty Axis Digit) .chip ffn = [0, 2, 4, 1, 3, 5] := by decide

def gather (order : List Nat) : Program := [
  ⟨[(y, ⟨[(ffn, [node, c2, c3])], []⟩)], .load y⟩,
  ⟨[(z, ⟨[(ffn, [node])], []⟩)], .allGather y .chip ffn order⟩]

example : accepted (gather [0, 2, 4, 1, 3, 5]) = true := by decide

/-- A matmul of a partial sum and a whole value keeps the `+` (additive in one operand, SPEC-PROVISIONAL 6.4), and all_gather keeps it too (SPEC-PROVISIONAL 6.11). -/
def early : Program := [
  ⟨[(up, ⟨[(hidden, []), (ffn, [node])], []⟩)], .load up⟩,
  ⟨[(down, ⟨[(ffn, [node]), (tok, [])], []⟩)], .load y⟩,
  ⟨[(part, ⟨[(hidden, []), (tok, [])], [node]⟩)], .compute (matmul [ffn]) [⟨up, [(hidden, []), (ffn, [node])]⟩, ⟨down, [(ffn, [node]), (tok, [])]⟩]⟩,
  ⟨[(x, ⟨[(tok, [c2]), (hidden, [])], []⟩)], .load x⟩,
  ⟨[(act, ⟨[(tok, [c2])], [node]⟩)], .compute (matmul [hidden]) [⟨x, [(tok, [c2]), (hidden, [])]⟩, ⟨part, [(hidden, []), (tok, [c2])]⟩]⟩,
  ⟨[(z, ⟨[(tok, [])], [node]⟩)], .allGather act .chip tok [0, 1]⟩]

example : accepted early = true := by decide

/-- The two largest cells along `over`, and their numbers: two results, in which another axis takes the place of `over`.
`op top_k x{*, over} → {*, k}, {*, k} whole over, k ≤ over` -/
def top2 (over k : Axis) : Op Axis Int := along over 2 (fun _ => some k) fun r line n =>
  let best (from_ : List Nat) : Nat := from_.foldl (fun b j => if line.getD b 0 < line.getD j 0 then j else b) (from_.headD 0)
  let all := List.range line.length
  let i := if n = 0 then best all else best (all.erase (best all))
  if r = 0 then line.getD i 0 else i

theorem top2_obeys (over k : Axis) : (top2 over k).Obeys := along_obeys over 2 _ _

def twoResults : Program := [
  ⟨[(up, ⟨[(hidden, [node]), (ffn, [])], []⟩)], .load up⟩,
  ⟨[(x, ⟨[(hidden, [node]), (tok, [])], []⟩), (y, ⟨[(hidden, [node]), (tok, [])], []⟩)], .compute (top2 ffn tok) [⟨up, [(hidden, [node]), (ffn, [])]⟩]⟩,
  ⟨[(z, ⟨[(hidden, []), (tok, [])], []⟩)], .allGather y .node hidden [0, 1]⟩]

example : accepted twoResults = true ∧ differs twoResults (1, 1, 0) = false := by decide
example : runWhole w inputs twoResults z (fun _ => 1) = 10 := by decide

/-- Two parts of OP1 are not needed for right values: the new axis can be longer than `hidden`, as `three` is, or have its name. -/
def newAxis (k : Axis) : Program := [
  ⟨[(x, ⟨[(tok, [node]), (hidden, [])], []⟩)], .load x⟩,
  ⟨[(y, ⟨[(tok, [node]), (k, [])], []⟩), (z, ⟨[(tok, [node]), (k, [])], []⟩)], .compute (top2 hidden k) [⟨x, [(tok, [node]), (hidden, [])]⟩]⟩,
  ⟨[(up, ⟨[(tok, []), (k, [])], []⟩)], .allGather y .node tok [0, 1]⟩]

example : accepted (newAxis three) = true ∧ differs (newAxis three) (1, 0, 0) = false := by decide
example : accepted (newAxis hidden) = true ∧ differs (newAxis hidden) (1, 1, 0) = false := by decide

/-- softmax along an axis that is whole, with other functions in place of `exp` and `1/y`. The other axis can be split. -/
def soft (on : List Digit) : Program := [
  ⟨[(up, ⟨[(hidden, []), (ffn, on)], []⟩)], .load up⟩,
  ⟨[(z, ⟨[(hidden, []), (ffn, on)], []⟩)], .compute (softmax (fun a => a * a) (fun a => a + 1) (fun _ => 1) hidden) [⟨up, [(hidden, []), (ffn, on)]⟩]⟩]

example : accepted (soft [node, c3]) = true ∧ differs (soft [node, c3]) (0, 1, 11) = false := by decide

/-! ## Without a rule, the values are wrong -/

/-- The start of the next programs: `part` is a partial sum over the nodes. -/
def dot : Program := [
  ⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩,
  ⟨[(part, ⟨[], [node]⟩)], .compute (matmul [ffn]) [⟨y, [(ffn, [node])]⟩, ⟨y, [(ffn, [node])]⟩]⟩]

example : accepted dot = true := by decide

/-- O3: a product of two partial sums over the same digit. (a₀ + a₁)(b₀ + b₁) is not a₀b₀ + a₁b₁. -/
def partTimesPart : Program := dot ++ [⟨[(z, ⟨[], [node]⟩)], .compute (matmul []) [⟨part, []⟩, ⟨part, []⟩]⟩]
example : accepted partTimesPart = false ∧ differs partTimesPart (0, 0, 0) = true := by decide

/-- O3: adding a whole value to a partial sum counts it once for each node. -/
def partPlusWhole : Program := dot ++ [
  ⟨[(x, ⟨[], []⟩)], .allReduce part .node⟩,
  ⟨[(z, ⟨[], [node]⟩)], .compute add [⟨part, []⟩, ⟨x, []⟩]⟩]
example : accepted partPlusWhole = false ∧ differs partPlusWhole (0, 0, 0) = true := by decide

/-- O3: a function that is not linear, on a partial sum. -/
def squarePart : Program := dot ++ [⟨[(z, ⟨[], [node]⟩)], .compute (cellwise fun a => a * a) [⟨part, []⟩]⟩]
example : accepted squarePart = false ∧ differs squarePart (0, 0, 0) = true := by decide

/-- whole: softmax along an axis that is split. Each node would divide by the sum over its own cells. -/
def splitSoftmax : Program := [
  ⟨[(up, ⟨[(hidden, []), (ffn, [node])], []⟩)], .load up⟩,
  ⟨[(z, ⟨[(hidden, []), (ffn, [node])], []⟩)], .compute (softmax (fun a => a * a) (fun a => a + 1) (fun _ => 1) ffn) [⟨up, [(hidden, []), (ffn, [node])]⟩]⟩]
example : accepted splitSoftmax = false ∧ differs splitSoftmax (0, 0, 0) = true := by decide

/-- The rules of an instruction are a claim. Here the same function says `keep` for every axis. `check` believes it and accepts the
program, and the values are wrong. What is missing is the proof that it obeys, and there is none. -/
def lying : Op Axis Int := { softmax (fun a => a * a) (fun a => a + 1) (fun _ => 1) ffn with rule := fun _ => .keep }
def believed : Program := [
  ⟨[(up, ⟨[(hidden, []), (ffn, [node])], []⟩)], .load up⟩,
  ⟨[(z, ⟨[(hidden, []), (ffn, [node])], []⟩)], .compute lying [⟨up, [(hidden, []), (ffn, [node])]⟩]⟩]
example : accepted believed = true ∧ differs believed (0, 0, 0) = true := by decide

/-- sum: the forgotten `+`. The type says `^`, but each node has only its part. -/
def forgotten : Program := [
  ⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩,
  ⟨[(z, ⟨[], []⟩)], .compute (matmul [ffn]) [⟨y, [(ffn, [node])]⟩, ⟨y, [(ffn, [node])]⟩]⟩]
example : accepted forgotten = false ∧ differs forgotten (0, 0, 0) = true := by decide

/-- OP1: an axis twice in `contract`. -/
def contractTwice : Program := [
  ⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩,
  ⟨[(z, ⟨[], [node]⟩)], .compute (matmul [ffn, ffn]) [⟨y, [(ffn, [node])]⟩, ⟨y, [(ffn, [node])]⟩]⟩]
example : accepted contractTwice = false := by decide

/-- Operands: one is read whole, so its cells do not match those of the other. -/
def mismatch : Program := [
  ⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩,
  ⟨[(x, ⟨[(ffn, [])], []⟩)], .load y⟩,
  ⟨[(z, ⟨[], [node]⟩)], .compute (matmul [ffn]) [⟨y, [(ffn, [node])]⟩, ⟨x, [(ffn, [])]⟩]⟩]
example : accepted mismatch = false ∧ differs mismatch (0, 0, 0) = true := by decide

/-- AR2: all_reduce of a value that is not a partial sum, written as if it were one. -/
def reducedTwice : Program := dot ++ [
  ⟨[(x, ⟨[], []⟩)], .allReduce part .node⟩,
  ⟨[(z, ⟨[], [node]⟩)], .allReduce x .node⟩]
example : accepted reducedTwice = false ∧ differs reducedTwice (0, 0, 0) = true := by decide

/-- AG5: the pieces in the order of the devices, where the type has the digits in another order. -/
example : accepted (gather [0, 1, 2, 3, 4, 5]) = false ∧ differs (gather [0, 1, 2, 3, 4, 5]) (0, 0, 1) = true := by decide

/-- AG3: gathering the first digit of `/(node·chip.b)`. A node then has cells that are not next to each other. -/
def gatherFirst : Program := [
  ⟨[(y, ⟨[(ffn, [node, c2])], []⟩)], .load y⟩,
  ⟨[(z, ⟨[(ffn, [c2])], []⟩)], .allGather y .node ffn [0, 1]⟩]
example : accepted gatherFirst = false ∧ differs gatherFirst (0, 0, 3) = true := by decide

/-- N1: one digit splits two axes. No device has the cells of row 0 and column 1. -/
def diagonal : Program := [⟨[(z, ⟨[(tok, [node]), (hidden, [node])], []⟩)], .load z⟩]
example : accepted diagonal = false ∧ differs diagonal (0, 1, 0) = true := by decide

/-- N1: one digit splits different axes in the operands. N1 for the result refuses it. -/
def clash : Program := [
  ⟨[(x, ⟨[(tok, [node])], []⟩)], .load z⟩,
  ⟨[(up, ⟨[(hidden, [node])], []⟩)], .load up⟩,
  ⟨[(y, ⟨[(tok, [node]), (hidden, [node])], []⟩)], .compute (matmul []) [⟨x, [(tok, [node])]⟩, ⟨up, [(hidden, [node])]⟩]⟩]
example : accepted clash = false ∧ differs clash (0, 1, 0) = true := by decide

/-- N1 for an operand: a partial sum over the nodes is cut over the nodes where it is read. -/
def cutPart : Program := [
  ⟨[(up, ⟨[(hidden, []), (ffn, [node])], []⟩)], .load up⟩,
  ⟨[(y, ⟨[(ffn, [node])], []⟩)], .load y⟩,
  ⟨[(part, ⟨[(hidden, [])], [node]⟩)], .compute (matmul [ffn]) [⟨up, [(hidden, []), (ffn, [node])]⟩, ⟨y, [(ffn, [node])]⟩]⟩,
  ⟨[(x, ⟨[], []⟩)], .load act⟩,
  ⟨[(z, ⟨[(hidden, [node])], [node]⟩)], .compute (matmul []) [⟨part, [(hidden, [node])]⟩, ⟨x, []⟩]⟩]
example : accepted cutPart = false ∧ differs cutPart (0, 1, 0) = true := by decide

/-- L2: 3 cells over 2 nodes. Each node gets 3 / 2 = 1 cell, and no device holds the last one. -/
def uneven : Program := [⟨[(z, ⟨[(three, [node])], []⟩)], .load act⟩]
example : accepted uneven = false := by decide
example : w.cells three [node] = 1 ∧ ∀ n < 2, place w (fun _ => [node]) (fun _ => n) (fun _ => 0) three ≠ 2 := by decide

/-! ## What `^` must mean

SPEC 2 says that with `+a ^b`, devices that differ only in `b` hold the same part, and that a right sum over `a` for every `b` is not
enough. This shows why. Here `s : {} +node ^chip.b` and `t : {} ^node +chip.b` both stand for 1 in this weaker sense. -/

def s : Dev Digit → Int := fun δ => if δ node = δ c2 then 1 else 0
def t : Dev Digit → Int := fun δ => if δ node = δ c2 then 0 else 1

/-- In every group the sum is 1 … -/
example : ∀ c < 2, sumOver w.count [node] s (upd (fun _ => 0) c2 c) = 1 := by decide
example : ∀ n < 2, sumOver w.count [c2] t (upd (fun _ => 0) node n) = 1 := by decide
/-- … but the product, which SPEC-PROVISIONAL 6.4 calls right, gives 0 and not 1. `op_sound` proves it right with the meaning of SPEC. -/
example : sumOver w.count [node, c2] (fun δ => s δ * t δ) (fun _ => 0) = 0 := by decide
/-- L9 lets a stage take each part of `s` from any device that has it. From node 0 on chip 1 and node 1 on chip 0 the sum is 0. -/
example : s (upd (fun _ => 0) c2 1) + s (upd (fun _ => 0) node 1) = 0 := by decide

end Moonlet.Examples
