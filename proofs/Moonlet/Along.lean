import Moonlet.Ops

/-!
# Adding an instruction: `softmax` and others that need a whole axis

This file came after the theorems, and none of them had to change. It adds all instructions that compute from one line of cells along
an axis `over`, which must be whole, and keep every other axis: `softmax`, `rmsnorm`, `select`, `sort`, `top_k`.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

variable {A R : Type} [DecidableEq A] [CommRing R]

/-- `op name x{*, over} → … whole over`: cell `k` of result `r` is `f r line k`, where `line` are the cells along `over`. In result `r`
the axis `over` becomes `becomes r`. -/
def along (over : A) (results : Nat) (becomes : Nat → Option A) (f : Nat → List R → Nat → R) : Op A R where
  accepts N := match N with
    | [n] => over ∈ n
    | _ => false
  rule a := if a = over then .whole becomes else .keep
  results := results
  additive := []
  run size args r i := f r ((List.range (size over)).map fun j => args 0 (upd i over j)) (((becomes r).map i).getD 0)

theorem along_obeys (over : A) (results : Nat) (becomes : Nat → Option A) (f : Nat → List R → Nat → R) : (along over results becomes f).Obeys := by
  intro N hN fresh
  obtain ⟨n, rfl, ho⟩ : ∃ n, N = [n] ∧ over ∈ n := by
    simp only [along] at hN; split at hN
    · next n => exact ⟨n, rfl, by simpa using hN⟩
    · simp at hN
  have kept : ∀ r, ∀ a ∈ n, a ≠ over → (along over results becomes f).Makes [n] r a := fun r a ha h =>
    ⟨n, by simp, a, ha, by simp [Op.made, along, h]⟩
  have new : ∀ r b, becomes r = some b → (along over results becomes f).Makes [n] r b := fun r b h =>
    ⟨n, by simp, over, ho, by simp [Op.made, along, h]⟩
  constructor
  case reads =>
    intro size args args' h r _ i hi
    simp only [along]
    congr 1
    refine List.map_congr_left fun j hj => h 0 _ fun a ha => ?_
    by_cases e : a = over
    · subst e; rw [upd_same]; exact List.mem_range.1 hj
    · rw [upd_other _ _ e]; exact hi a (kept r a ha e)
  case only =>
    intro size args fit r _ i j hij
    simp only [along]
    congr 1
    · refine List.map_congr_left fun x _ => fit 0 _ _ fun a ha => ?_
      by_cases e : a = over
      · subst e; rw [upd_same, upd_same]
      · rw [upd_other _ _ e, upd_other _ _ e]; exact hij a (kept r a ha e)
    · cases h : becomes r with
      | none => rfl
      | some b => exact hij b (new r b h)
  case keep =>
    intro m hm a ha hk size args _ c p _ _ _ r hr i _
    have e : a ≠ over := fun e => by simp [along, e] at hk
    simp only [along]
    rw [upd_other _ _ e.symm]
    congr 1
    · refine List.map_congr_left fun j _ => ?_
      simp only [shift]; rw [upd_other _ _ e, upd_comm _ _ _ e]
    · cases h : becomes r with
      | none => rfl
      | some b =>
        have hb : a ≠ b := by
          rintro rfl
          rcases fresh r (List.mem_range.2 hr) n (by simp) over ho a (by simp [Op.made, along, h]) with h | h
          · exact e h
          · exact h m hm ha
        simp [upd_other _ _ hb.symm]
  case sum =>
    intro _ _ a _ hs
    simp only [along] at hs; split at hs <;> simp at hs
  case additive => simp [along]
  case apart => simp [along]

/-- `op softmax x{*, over} → {*, over} whole over`: exp(x − m) / Σ exp(x − m), where m is the largest x. A ring has no `exp`, no `1/y` and
no largest element, so these can be any functions here. -/
def softmax (exp inv : R → R) (max : List R → R) (over : A) : Op A R :=
  along over 1 (fun _ => some over) fun _ line k =>
    exp (line.getD k 0 - max line) * inv ((line.map fun x => exp (x - max line)).foldr (· + ·) 0)

theorem softmax_obeys (exp inv : R → R) (max : List R → R) (over : A) : (softmax exp inv max over).Obeys :=
  along_obeys over 1 _ _

end Moonlet
