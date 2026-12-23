import Moonlet.Ops

/-!
# Programs

`check` applies the rules to a program, line by line. `runPieces` runs it on all devices, and `runWhole` runs the undivided program,
in which cutting an operand, `all_reduce` and `all_gather` do nothing. `program_sound` says that both give the same values.

No instruction that computes is named here: a program can have any `Op`, and the theorem asks only that each obeys its own rules.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

/-- A value name, and the axes with their splits as in the brackets. -/
structure Operand (X A D : Type) where
  value : X
  axes : List (A × List D)

inductive Instr (X A D L R : Type) where
  /-- `load x`: `x` is the name of the input. -/
  | load (x : X)
  /-- Any instruction that computes, with its operands. -/
  | compute (op : Op A R) (operands : List (Operand X A D))
  | allReduce (x : X) (group : L)
  | allGather (x : X) (group : L) (axis : A) (order : List Nat)

/-- A line `instruction → out : type, …`. The lines are in an order in which they can run; `after` is not modelled. -/
structure Line (X A D L R : Type) where
  outs : List (X × Ty A D)
  instr : Instr X A D L R

variable {X A D L R : Type} [DecidableEq X] [DecidableEq A] [DecidableEq D] [CommRing R] (w : World A D L)

/-! ## The rules -/

/-- The type of an operand after cutting: F7, O1, O2, and N1 and L2 for the splits in the brackets. -/
def readType (types : X → Option (Ty A D)) (x : Operand X A D) : Option (Ty A D) :=
  (types x.value).bind fun T => if Reads T x.axes ∧ (Ty.mk x.axes T.plus).Ok w then some ⟨x.axes, T.plus⟩ else none

/-- The types of all operands. -/
def readTypes (types : X → Option (Ty A D)) : List (Operand X A D) → Option (List (Ty A D))
  | [] => some []
  | x :: xs => (readType w types x).bind fun T => (readTypes types xs).map (T :: ·)

/-- The types that the results must have; `none` if a rule for the inputs is broken. -/
def resultTypes (types : X → Option (Ty A D)) (written : List (Ty A D)) : Instr X A D L R → Option (List (Ty A D))
  | .load _ => match written with
    | [T] => if T.plus = [] then some [T] else none                                                   -- LD1
    | _ => none
  | .compute op xs => (readTypes w types xs).bind fun Ts =>
      let results := (List.range op.results).map (opType op Ts)
      if OpRules op Ts ∧ ∀ T ∈ results, T.Ok w then some results else none                            -- keep, sum, whole, O3, N1
  | .allReduce x l => (types x).bind fun T => if ofLevel w l T.plus ≠ [] then some [allReduceType w T l] else none    -- AR1
  | .allGather x l a order => (types x).bind fun T =>
      if ofLevel w l (T.split a) ≠ []                                                                 -- AG1
        ∧ T.split a = notOfLevel w l (T.split a) ++ ofLevel w l (T.split a)                           -- AG3
        ∧ order = rightOrder w T l a then some [allGatherType w T l a] else none                      -- AG4, AG5, L6

/-- Gives the names in `outs` their values: result 0 to the first, and so on. -/
def bindAll {V : Type} (m : X → V) : List X → (Nat → V) → X → V
  | [], _ => m
  | x :: xs, f => upd (bindAll m xs fun r => f (r + 1)) x (f 0)

/-- A line keeps the rules if the written types are the ones of the rules (up to the order of the `+`), and N1 and L2 hold for them. -/
def checkLine (types : X → Option (Ty A D)) (line : Line X A D L R) : Option (X → Option (Ty A D)) :=
  (resultTypes w types (line.outs.map (·.2)) line.instr).bind fun Ts =>
    if Ts.length = line.outs.length ∧ ∀ r ∈ List.range Ts.length,
        (nth Ts r).axes = (nth (line.outs.map (·.2)) r).axes ∧ (nth Ts r).plus.Perm (nth (line.outs.map (·.2)) r).plus
          ∧ (nth (line.outs.map (·.2)) r).Ok w
    then some (bindAll types (line.outs.map (·.1)) fun r => some (nth (line.outs.map (·.2)) r)) else none

/-- Checks a program. The result says which type each value has. -/
def checkFrom (types : X → Option (Ty A D)) : List (Line X A D L R) → Option (X → Option (Ty A D))
  | [] => some types
  | line :: rest => (checkLine w types line).bind fun types => checkFrom types rest

def check (program : List (Line X A D L R)) : Option (X → Option (Ty A D)) := checkFrom w (fun _ => none) program

/-! ## Running -/

/-- The undivided program: the value of result `r`. -/
def wholeOf (inputs values : X → Val A R) : Instr X A D L R → Nat → Val A R
  | .load x, _ => inputs x
  | .compute op xs, r => op.run w.size (fun k => ((xs[k]?).map fun x => values x.value).getD fun _ => 0) r
  | .allReduce x _, _ => values x
  | .allGather x _ _ _, _ => values x

def runWholeFrom (inputs : X → Val A R) (values : X → Val A R) : List (Line X A D L R) → X → Val A R
  | [] => values
  | line :: rest => runWholeFrom inputs (bindAll values (line.outs.map (·.1)) (wholeOf w inputs values line.instr)) rest

def runWhole (inputs : X → Val A R) (program : List (Line X A D L R)) : X → Val A R := runWholeFrom w inputs (fun _ _ => 0) program

/-- The written type of a value. A name that no line has made gives a type without axes. -/
def typeOf (types : X → Option (Ty A D)) (x : X) : Ty A D := (types x).getD ⟨[], []⟩

/-- The pieces of an operand, after cutting. -/
def readPieces (types : X → Option (Ty A D)) (pieces : X → Pieces A D R) (x : Operand X A D) : Pieces A D R :=
  cutPieces w (typeOf types x.value) x.axes (pieces x.value)

/-- What all devices do for one line. This does not look at the rules: also a wrong program does something. -/
def piecesOf (inputs : X → Val A R) (types : X → Option (Ty A D)) (pieces : X → Pieces A D R) (written : List (Ty A D)) :
    Instr X A D L R → Nat → Pieces A D R
  | .load x, r => loadPieces w (nth written r) (inputs x)
  | .compute op xs, r =>
      opPieces w op (xs.map (·.axes)) (fun k => ((xs[k]?).map (readPieces w types pieces)).getD fun _ _ => 0) r
  | .allReduce x l, _ => allReducePieces w (typeOf types x) l (pieces x)
  | .allGather x l a order, _ => allGatherPieces w (typeOf types x) l a order (pieces x)

def runPiecesFrom (inputs : X → Val A R) (types : X → Option (Ty A D)) (pieces : X → Pieces A D R) :
    List (Line X A D L R) → X → Pieces A D R
  | [] => pieces
  | line :: rest =>
    let written := line.outs.map (·.2)
    runPiecesFrom inputs (bindAll types (line.outs.map (·.1)) fun r => some (nth written r))
      (bindAll pieces (line.outs.map (·.1)) (piecesOf w inputs types pieces written line.instr)) rest

def runPieces (inputs : X → Val A R) (program : List (Line X A D L R)) : X → Pieces A D R :=
  runPiecesFrom w inputs (fun _ => none) (fun _ _ _ => 0) program

/-! ## The theorem -/

/-- Every value that has a type is represented by its pieces. -/
def AllRepresent (types : X → Option (Ty A D)) (values : X → Val A R) (pieces : X → Pieces A D R) : Prop :=
  ∀ x T, types x = some T → T.Ok w ∧ Represents w T (values x) (pieces x)

/-- An input has no other axes than those that its `load` line says. -/
def InputsFit (inputs : X → Val A R) (program : List (Line X A D L R)) : Prop :=
  ∀ line ∈ program, ∀ x, line.instr = .load x → ∀ out ∈ line.outs, ∀ i j, (∀ a ∈ out.2.names, i a = j a) → inputs x i = inputs x j

/-- Every instruction that computes obeys its own rules. -/
def OpsObey (program : List (Line X A D L R)) : Prop := ∀ line ∈ program, ∀ op xs, line.instr = .compute op xs → op.Obeys

variable {w}

theorem read_sound {types : X → Option (Ty A D)} {values : X → Val A R} {pieces : X → Pieces A D R} (h : AllRepresent w types values pieces)
    {x : Operand X A D} {S : Ty A D} (hr : readType w types x = some S) :
    S = ⟨x.axes, S.plus⟩ ∧ S.Ok w ∧ Represents w S (values x.value) (readPieces w types pieces x) := by
  simp only [readType, Option.bind_eq_some_iff] at hr
  obtain ⟨T, hT, hr⟩ := hr
  split at hr
  · next hc =>
    cases hr
    have ⟨ok, rep⟩ := h _ _ hT
    rw [readPieces, show typeOf types x.value = T by simp [typeOf, hT]]
    exact ⟨rfl, hc.2, cut_sound ok hc.2 hc.1 rep⟩
  · cases hr

theorem reads_sound {types : X → Option (Ty A D)} {values : X → Val A R} {pieces : X → Pieces A D R} (h : AllRepresent w types values pieces) :
    ∀ {xs : List (Operand X A D)} {Ts : List (Ty A D)}, readTypes w types xs = some Ts →
    Ts.map (·.axes) = xs.map (·.axes) ∧ (∀ T ∈ Ts, T.Ok w) ∧
    ∀ k, Represents w (nth Ts k) (((xs[k]?).map fun x => values x.value).getD fun _ => 0)
      (((xs[k]?).map (readPieces w types pieces)).getD fun _ _ => 0)
  | [], Ts, hr => by
    cases hr
    exact ⟨rfl, by simp, fun k => ⟨fun _ _ _ => rfl, fun _ _ _ _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩⟩
  | x :: xs, Ts, hr => by
    simp only [readTypes, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hr
    obtain ⟨T, hT, Ts, hTs, rfl⟩ := hr
    have ⟨e, ok, rep⟩ := read_sound h hT
    have ⟨es, oks, reps⟩ := reads_sound h hTs
    refine ⟨by rw [List.map_cons, List.map_cons, es, e], by simpa using ⟨ok, oks⟩, fun k => ?_⟩
    cases k with
    | zero => simpa [nth] using rep
    | succ k => simpa [nth] using reps k

theorem instr_sound {inputs values : X → Val A R} {types : X → Option (Ty A D)} {pieces : X → Pieces A D R} {written Ts : List (Ty A D)}
    (h : AllRepresent w types values pieces) {ins : Instr X A D L R} (obey : ∀ op xs, ins = .compute op xs → op.Obeys)
    (fit : ∀ x, ins = .load x → ∀ T ∈ written, ∀ i j, (∀ a ∈ T.names, i a = j a) → inputs x i = inputs x j)
    (hr : resultTypes w types written ins = some Ts) {r : Nat} (hlt : r < Ts.length) :
    Represents w (nth Ts r) (wholeOf w inputs values ins r) (piecesOf w inputs types pieces written ins r) := by
  cases ins with
  | load x =>
    simp only [resultTypes] at hr
    split at hr
    · next T =>
      split at hr
      · next hp =>
        cases hr
        obtain rfl : r = 0 := by simpa using hlt
        exact load_sound hp (fit x rfl T (by simp))
      · cases hr
    · cases hr
  | compute op xs =>
    simp only [resultTypes, Option.bind_eq_some_iff] at hr
    obtain ⟨Ss, hS, hr⟩ := hr
    split at hr
    · next hc =>
      cases hr
      have ⟨e, ok, rep⟩ := reads_sound h hS
      have hlt' : r < op.results := by simpa using hlt
      have en : nth ((List.range op.results).map (opType op Ss)) r = opType op Ss r := by simp [nth, List.getD, hlt']
      have := op_sound (obey op xs rfl) hc.1 ok rep hlt' (hc.2 _ (List.mem_map_of_mem (List.mem_range.2 hlt')))
      rw [en]; simp only [wholeOf, piecesOf, ← e]; exact this
    · cases hr
  | allReduce x l =>
    simp only [resultTypes, Option.bind_eq_some_iff] at hr
    obtain ⟨S, hS, hr⟩ := hr
    split at hr
    · cases hr
      obtain rfl : r = 0 := by simpa using hlt
      simp only [piecesOf, show typeOf types x = S by simp [typeOf, hS]]
      exact allReduce_sound l (h _ _ hS).2
    · cases hr
  | allGather x l a order =>
    simp only [resultTypes, Option.bind_eq_some_iff] at hr
    obtain ⟨S, hS, hr⟩ := hr
    split at hr
    · next hc =>
      cases hr
      obtain rfl : r = 0 := by simpa using hlt
      simp only [piecesOf, show typeOf types x = S by simp [typeOf, hS], hc.2.2]
      refine allGather_sound (h _ _ hS).1 l a ?_ hc.2.1 (h _ _ hS).2
      refine Classical.byContradiction fun ha => hc.1 ?_
      rw [Ty.split_of_not_mem ha]; rfl
    · cases hr

theorem bind_sound {types : X → Option (Ty A D)} {values : X → Val A R} {pieces : X → Pieces A D R} (h : AllRepresent w types values pieces) :
    ∀ (outs : List X) (T : Nat → Ty A D) (v : Nat → Val A R) (t : Nat → Pieces A D R),
    (∀ r < outs.length, (T r).Ok w ∧ Represents w (T r) (v r) (t r)) →
    AllRepresent w (bindAll types outs fun r => some (T r)) (bindAll values outs v) (bindAll pieces outs t)
  | [], _, _, _, _ => h
  | o :: outs, T, v, t, hr => fun x S hx => by
    simp only [bindAll] at hx ⊢
    by_cases e : x = o
    · subst e
      simp only [upd_same] at hx ⊢
      cases hx; exact hr 0 (by simp)
    · simp only [upd_other _ _ e] at hx ⊢
      exact bind_sound h outs (fun r => T (r + 1)) (fun r => v (r + 1)) (fun r => t (r + 1)) (fun r hlt => hr (r + 1) (by simpa using hlt)) x S hx

theorem checkFrom_sound {inputs : X → Val A R} : ∀ {program : List (Line X A D L R)} {types types' : X → Option (Ty A D)}
    {values : X → Val A R} {pieces : X → Pieces A D R}, OpsObey program → InputsFit inputs program → AllRepresent w types values pieces →
    checkFrom w types program = some types' →
    AllRepresent w types' (runWholeFrom w inputs values program) (runPiecesFrom w inputs types pieces program)
  | [], types, types', values, pieces, _, _, h, hc => by cases hc; exact h
  | line :: rest, types, types', values, pieces, obey, fit, h, hc => by
    simp only [checkFrom, checkLine, Option.bind_eq_some_iff] at hc
    obtain ⟨types₁, ⟨Ts, hT, h1⟩, hc⟩ := hc
    split at h1
    · next hw =>
      cases h1
      refine checkFrom_sound (program := rest) (fun l hl => obey l (by simp [hl])) (fun l hl => fit l (by simp [hl])) ?_ hc
      refine bind_sound h _ _ _ _ fun r hr => ?_
      have hr : r < Ts.length := by rw [hw.1]; simpa using hr
      have ⟨ha, hp, ok⟩ := hw.2 r (List.mem_range.2 hr)
      refine ⟨ok, written_sound ha hp (instr_sound h (obey line (by simp)) (fun x e T hT' => ?_) hT hr)⟩
      obtain ⟨out, ho, e'⟩ := List.mem_map.1 hT'
      subst e'; exact fit line (by simp) x e out ho
    · cases h1

/-- **The theorem.** In a program that keeps the rules, putting the pieces of any value together as its type says gives, at every
cell and from every replica, the value that the undivided program computes. The instructions that compute can be any that obey the
rules of their axes. -/
theorem program_sound {inputs : X → Val A R} {program : List (Line X A D L R)} {types : X → Option (Ty A D)}
    (obey : OpsObey program) (fit : InputsFit inputs program) (hc : check w program = some types) {x : X} {T : Ty A D} (hx : types x = some T)
    {δ : Dev D} (hδ : w.IsDev δ) {g : Cell A} (hg : ∀ a ∈ T.names, g a < w.size a) :
    assemble w T (runPieces w inputs program x) δ g = runWhole w inputs program x g := by
  have ⟨ok, rep⟩ := checkFrom_sound (values := fun _ _ => 0) (pieces := fun _ _ _ => 0) obey fit (fun _ _ h => by cases h) hc x T hx
  exact assemble_eq ok rep hδ hg

end Moonlet
