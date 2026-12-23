import Moonlet.Ops

/-!
# `silu`, `add`, `mul` and `matmul` obey their rules

All four are one kind of function: from the cells of the operands at one place, compute a number, and add these numbers over the axes
`contract`. `reduce_obeys` shows the rules for this kind.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

variable {A R : Type} [DecidableEq A] [CommRing R]

theorem mem_of_getD {N : List (List A)} {k : Nat} {a : A} (h : a ∈ N.getD k []) : ∃ n ∈ N, a ∈ n := by
  by_cases hk : k < N.length
  · exact ⟨N[k], List.getElem_mem hk, by simpa [List.getD, hk] using h⟩
  · simp [List.getD, Nat.le_of_not_lt hk] at h

/-- `op name x{*, contract...}, … → {*} sum contract`: `f` of the cells, added over the axes `contract`. All other axes are kept. -/
def reduce (operands : Nat) (contract : List A) (f : (Nat → R) → R) (additive : List (List Nat)) : Op A R where
  accepts N := N.length = operands ∧ contract.Nodup ∧ ∀ c ∈ contract, ∀ n ∈ N, c ∈ n
  rule a := if a ∈ contract then .sum else .keep
  results := 1
  additive := additive
  run size args _ := sumOver size contract fun j => f fun k => args k j

theorem reduce_obeys {operands : Nat} {contract : List A} {f : (Nat → R) → R} {additive : List (List Nat)}
    (hf : ∀ g ∈ additive, ∀ x y : Nat → R, f (fun k => if k ∈ g then x k + y k else x k) = f x + f fun k => if k ∈ g then y k else x k)
    (apart : additive.Pairwise fun g h => ∀ k ∈ g, k ∉ h) : (reduce operands contract f additive).Obeys := by
  intro N hN _
  have nodup : contract.Nodup := by simp only [reduce, decide_eq_true_eq] at hN; exact hN.2.1
  have makes : ∀ r, ∀ n ∈ N, ∀ a ∈ n, a ∉ contract → (reduce operands contract f additive).Makes N r a := fun r n hn a ha hc =>
    ⟨n, hn, a, ha, by simp [Op.made, reduce, hc]⟩
  constructor
  case reads =>
    intro size args args' h r _ i hi
    refine sumOver_congr fun j hj hb => congrArg f (funext fun k => h k j fun a ha => ?_)
    obtain ⟨n, hn, han⟩ := mem_of_getD ha
    by_cases hc : a ∈ contract
    · exact hb a hc
    · rw [hj a hc]; exact hi a (makes r n hn a han hc)
  case only =>
    intro size args fit r _ i j hij
    refine sumOver_rel (fun a => ∃ n ∈ N, a ∈ n) (fun a ⟨n, hn, ha⟩ hc => hij a (makes r n hn a ha hc)) fun p q hpq => ?_
    exact congrArg f (funext fun k => fit k p q fun a ha => hpq a (mem_of_getD ha))
  case keep =>
    intro _ _ a _ ha size args n c p _ _ _ r _ i _
    have hc : a ∉ contract := fun h => by simp [reduce, h] at ha
    simp only [reduce]
    rw [sumOver_bound (b' := size) fun b hb => upd_other _ _ fun e : b = a => hc (e ▸ hb)]
    exact sumOver_shift (f := fun j => f fun k => args k j) (fun q => upd q a (p * c + q a)) fun q b x hb => by
      have e : a ≠ b := fun e => hc (e ▸ hb)
      rw [upd_other _ _ e, upd_comm _ _ _ e.symm]
  case sum =>
    intro _ _ a _ ha size args n c hs _ r _ i _
    have hc : a ∈ contract := by simp only [reduce] at ha; split at ha <;> simp_all
    have perm := List.perm_cons_erase hc
    have hr : a ∉ contract.erase a := (List.nodup_cons.1 (perm.nodup_iff.1 nodup)).1
    simp only [reduce]
    rw [sumOver_perm perm]
    simp only [sumOver]
    rw [hs, ← sumTo_pieces]
    refine sumTo_congr fun p _ => ?_
    rw [sumOver_perm perm]
    simp only [sumOver, upd_same]
    refine sumTo_congr fun x _ => ?_
    rw [sumOver_bound (b' := size) fun b hb => upd_other _ _ (by rintro rfl; exact hr hb)]
    refine (sumOver_shift (f := fun j => f fun k => args k j) (fun q => upd q a (p * c + q a)) fun q b y hb => ?_).trans ?_
    · have e : a ≠ b := fun e => hr (e ▸ hb)
      rw [upd_other _ _ e, upd_comm _ _ _ e.symm]
    · congr 1; funext b; simp only [upd]; split <;> simp
  case additive =>
    intro g hg size args more r _ i _
    simp only [reduce]
    rw [← sumOver_add]
    refine sumOver_congr fun j _ _ => ?_
    rw [show (fun k => (if k ∈ g then more k else args k) j) = fun k => if k ∈ g then more k j else args k j from by
      funext k; split <;> rfl, ← hf g hg]
    congr 1; funext k; split <;> rfl
  case apart => exact apart

/-- `op silu x{*} → {*}`, or any other function of one cell. It is not additive. -/
def cellwise (f : R → R) : Op A R := reduce 1 [] (fun x => f (x 0)) []
/-- `op add a{*}, b{*} → {*}`. Additive in both operands together: (a + a') + (b + b') = (a + b) + (a' + b'). -/
def add : Op A R := reduce 2 [] (fun x => x 0 + x 1) [[0, 1]]
/-- `op mul a{*}, b{*} → {*}`. Additive in each operand alone: (a + a') · b = a · b + a' · b. -/
def mul : Op A R := reduce 2 [] (fun x => x 0 * x 1) [[0], [1]]
/-- `op matmul a{*, contract...}, b{*, contract...} → {*} sum contract`. Additive in each operand alone. -/
def matmul (contract : List A) : Op A R := reduce 2 contract (fun x => x 0 * x 1) [[0], [1]]

theorem cellwise_obeys (f : R → R) : (cellwise f : Op A R).Obeys := reduce_obeys (by simp) (by simp)
theorem add_obeys : (add : Op A R).Obeys := reduce_obeys (by intro g hg x y; simp at hg; subst hg; simp; grind) (by simp)
theorem matmul_obeys (contract : List A) : (matmul contract : Op A R).Obeys :=
  reduce_obeys (by intro g hg x y; simp at hg; rcases hg with rfl | rfl <;> simp <;> grind) (by simp)
theorem mul_obeys : (mul : Op A R).Obeys := matmul_obeys []

end Moonlet
