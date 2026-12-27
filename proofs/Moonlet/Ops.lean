import Moonlet.Rules

/-!
# Instructions that compute: keep, sum, whole (SPEC 3.3, and SPEC-PROVISIONAL 3 for those of a file)

What an instruction computes does not matter for the rules: the function of an `Op` can be anything. `Op.Obeys` says what its rules mean
for the function, and `op_sound` is proved from that alone. So a new instruction needs only a proof that it obeys its own rules.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

/-- What happens to an axis that is split. -/
inductive AxisRule (A : Type) where
  /-- Every piece is computed alone, and all results are split the same way. -/
  | keep
  /-- The axis is not in the results, and a digit that splits it becomes `+`. -/
  | sum
  /-- The axis must not be split. `becomes r` is what result `r` has in its place: for `over`, `some over` in `softmax`, `some k` in `topk`
  (`k ≤ over`), and `none` in `amax`. -/
  | whole (becomes : Nat → Option A)

/-- An instruction with its attributes filled in, such as `softmax` with `over=hidden`. Operands and results are numbered from 0. -/
structure Op (A R : Type) where
  /-- Whether the operands have the axes that they must have, such as `contract` in both of `matmul`. -/
  accepts : List (List A) → Bool
  rule : A → AxisRule A
  /-- How many results there are. -/
  results : Nat
  /-- The `linear` clauses: `[[0, 1]]` for `add`, `[[0], [1]]` for `mul`. -/
  additive : List (List Nat)
  /-- What it computes, from the sizes of the axes and the operands. A device runs the same function, with the sizes of its pieces. -/
  run : (A → Nat) → (Nat → Val A R) → Nat → Val A R

variable {A D L R : Type} [DecidableEq A] [DecidableEq D] [CommRing R] {w : World A D L}

namespace Op

def made (op : Op A R) (r : Nat) (a : A) : Option A :=
  match op.rule a with
  | .keep => some a
  | .sum => none
  | .whole becomes => becomes r

/-- `b` is an axis of result `r`, for operands with the axes `N`. -/
def Makes (op : Op A R) (N : List (List A)) (r : Nat) (b : A) : Prop := ∃ n ∈ N, ∃ a ∈ n, op.made r a = some b

end Op

/-- `v` from cell `k` of `a` on. With `c` cells in a piece, `shift a (p * c) v` begins with piece `p`. -/
def shift (a : A) (k : Nat) (v : Val A R) : Val A R := fun i => v (upd i a (k + i a))

/-- No operand depends on an axis that it does not have. -/
def Fit (N : List (List A)) (args : Nat → Val A R) : Prop := ∀ k i j, (∀ a ∈ N.getD k [], i a = j a) → args k i = args k j

/-- A new axis has a name that no operand has. The axis that it replaces is allowed here, and not in SPEC (OP1): `softmax` keeps `over`
in this way. -/
def Op.Fresh (op : Op A R) (N : List (List A)) : Prop :=
  ∀ r ∈ List.range op.results, ∀ n ∈ N, ∀ a ∈ n, ∀ b ∈ (op.made r a).toList, b = a ∨ ∀ m ∈ N, b ∉ m

instance (op : Op A R) (N : List (List A)) : Decidable (op.Fresh N) := inferInstanceAs (Decidable (∀ _ ∈ _, _))

/-- **keep**: from piece `p` of the operands, the function makes piece `p` of the results. The axis has `n` pieces of `c` cells.
`silu` keeps every axis. `softmax` does not keep `over`: it divides by a sum over all pieces. -/
def Op.KeepsAxis (op : Op A R) (N : List (List A)) (a : A) : Prop :=
  ∀ (size : A → Nat) (args : Nat → Val A R) n c p, size a = n * c → p < n → Fit N args →
    ∀ r < op.results, ∀ i, (∀ b, op.Makes N r b → i b < upd size a c b) →
    op.run (upd size a c) (fun k => shift a (p * c) (args k)) r i = op.run size args r (upd i a (p * c + i a))

/-- **sum**: the results from all pieces of the operands, added up, are the whole result, as for `contract` in `matmul`:
a₀b₀ + a₁b₁ on one device and a₂b₂ + a₃b₃ on another. -/
def Op.SumsAxis (op : Op A R) (N : List (List A)) (a : A) : Prop :=
  ∀ (size : A → Nat) (args : Nat → Val A R) n c, size a = n * c → Fit N args →
    ∀ r < op.results, ∀ i, (∀ b, op.Makes N r b → i b < size b) →
    sumTo n (fun p => op.run (upd size a c) (fun k => shift a (p * c) (args k)) r i) = op.run size args r i

/-- **additive** in the operands `g` together: adding two values to them adds the results, while the other operands stay the same.
A partial sum needs this. `mul` is additive in each operand alone, (a + a') · b = a · b + a' · b, and `add` only in both together. -/
def Op.AdditiveIn (op : Op A R) (N : List (List A)) (g : List Nat) : Prop :=
  ∀ (size : A → Nat) (args more : Nat → Val A R), ∀ r < op.results, ∀ i, (∀ b, op.Makes N r b → i b < size b) →
    op.run size (fun k => if k ∈ g then fun j => args k j + more k j else args k) r i
      = op.run size args r i + op.run size (fun k => if k ∈ g then more k else args k) r i

/-- **The function does what the rules of the axes say**, for operands with the axes `N`. An axis that is whole promises nothing. -/
structure Op.ObeysFor (op : Op A R) (N : List (List A)) : Prop where
  /-- It reads only cells that the operands have. -/
  reads : ∀ (size : A → Nat) (args args' : Nat → Val A R), (∀ k i, (∀ a ∈ N.getD k [], i a < size a) → args k i = args' k i) →
    ∀ r < op.results, ∀ i, (∀ b, op.Makes N r b → i b < size b) → op.run size args r i = op.run size args' r i
  /-- A result does not depend on an axis that it does not have. -/
  only : ∀ (size : A → Nat) (args : Nat → Val A R), Fit N args → ∀ r < op.results, ∀ i j, (∀ b, op.Makes N r b → i b = j b) →
    op.run size args r i = op.run size args r j
  keep : ∀ n ∈ N, ∀ a ∈ n, op.rule a = .keep → op.KeepsAxis N a
  sum : ∀ n ∈ N, ∀ a ∈ n, op.rule a = .sum → op.SumsAxis N a
  additive : ∀ g ∈ op.additive, op.AdditiveIn N g
  /-- An operand is in one group at most, which leaves out a · b + c: `c` belongs to `a` and to `b`. -/
  apart : op.additive.Pairwise fun g h => ∀ k ∈ g, k ∉ h

/-- The function obeys the rules for all operands that the instruction accepts. -/
def Op.Obeys (op : Op A R) : Prop := ∀ N, op.accepts N = true → op.Fresh N → op.ObeysFor N

/-! ## The rules for the types -/

/-- The axes of all operands, in the order that OP2 gives them in a result: `[a, b]` and `[c, b]` make `[a, b, c]`. -/
def joined : List (List (A × List D)) → List (A × List D)
  | [] => []
  | l :: rest => l ++ (joined rest).filter fun x => x.1 ∉ l.map (·.1)

/-- The type of operand `k`. It is without axes if there is none, so that no theorem has to ask. -/
def nth (Ts : List (Ty A D)) (k : Nat) : Ty A D := Ts.getD k ⟨[], []⟩

/-- How the operands together split an axis. -/
def splitOf (Ts : List (Ty A D)) : A → List D := splitIn (joined (Ts.map (·.axes)))

/-- The `+` digits of a group. Its first operand is enough, because all have the same (`OpRules.group`). -/
def plusOf (Ts : List (Ty A D)) (g : List Nat) : List D := (nth Ts (g.headD 0)).plus

/-- What the types of the operands must be. -/
structure OpRules (op : Op A R) (Ts : List (Ty A D)) : Prop where
  accepts : op.accepts (Ts.map (·.names)) = true
  fresh : op.Fresh (Ts.map (·.names))
  /-- An axis that several operands have is split the same way in all of them. -/
  same : ∀ T ∈ Ts, ∀ a ∈ T.names, T.split a = splitOf Ts a
  whole : ∀ T ∈ Ts, ∀ a ∈ T.names, (op.rule a matches .whole _) = true → splitOf Ts a = []
  /-- O3 is this and the next two. -/
  partials : ∀ k ∈ List.range Ts.length, (nth Ts k).plus = [] ∨ ∃ g ∈ op.additive, k ∈ g
  /-- Adding a whole value to a partial sum would count it once on every device. -/
  group : ∀ g ∈ op.additive, ∀ k ∈ g, (nth Ts k).plus.Perm (plusOf Ts g)
  /-- A product of two partial sums over one digit is wrong: (a₀ + a₁)(b₀ + b₁) is not a₀b₀ + a₁b₁. -/
  others : ∀ g ∈ op.additive, ∀ k ∈ List.range Ts.length, k ∉ g → ∀ d ∈ plusOf Ts g, d ∉ (nth Ts k).digits

instance (op : Op A R) (Ts : List (Ty A D)) : Decidable (OpRules op Ts) :=
  decidable_of_iff (op.accepts (Ts.map (·.names)) = true ∧ op.Fresh (Ts.map (·.names)) ∧ (∀ T ∈ Ts, ∀ a ∈ T.names, T.split a = splitOf Ts a) ∧
      (∀ T ∈ Ts, ∀ a ∈ T.names, (op.rule a matches .whole _) = true → splitOf Ts a = []) ∧
      (∀ k ∈ List.range Ts.length, (nth Ts k).plus = [] ∨ ∃ g ∈ op.additive, k ∈ g) ∧
      (∀ g ∈ op.additive, ∀ k ∈ g, (nth Ts k).plus.Perm (plusOf Ts g)) ∧
      ∀ g ∈ op.additive, ∀ k ∈ List.range Ts.length, k ∉ g → ∀ d ∈ plusOf Ts g, d ∉ (nth Ts k).digits)
    ⟨fun ⟨a, b, c, d, e, f, g⟩ => ⟨a, b, c, d, e, f, g⟩, fun ⟨a, b, c, d, e, f, g⟩ => ⟨a, b, c, d, e, f, g⟩⟩

def Op.isSum (op : Op A R) (a : A) : Bool := op.rule a matches .sum

/-- The type of result `r`. For `matmul x[tok, hidden/chip], w[hidden/chip, ffn] contract=hidden` it is `{tok, ffn} +chip`. -/
def opType (op : Op A R) (Ts : List (Ty A D)) (r : Nat) : Ty A D :=
  let all := joined (Ts.map (·.axes))
  ⟨all.filterMap fun x => (op.made r x.1).map (·, x.2),
    ((all.map (·.1)).filter op.isSum).flatMap (splitOf Ts) ++ op.additive.flatMap (plusOf Ts)⟩

/-- A device runs the same function as the undivided program, with the sizes of its pieces. -/
def opPieces (w : World A D L) (op : Op A R) (axes : List (List (A × List D))) (t : Nat → Pieces A D R) (r : Nat) : Pieces A D R :=
  fun δ i => op.run (fun a => w.cells a (splitIn (joined axes) a)) (fun k => t k δ) r i

/-! ## Proof: the axes of the operands together -/

theorem mem_joined {ls : List (List (A × List D))} {a : A} : a ∈ (joined ls).map (·.1) ↔ ∃ l ∈ ls, a ∈ l.map (·.1) := by
  induction ls with
  | nil => simp [joined]
  | cons l ls ih =>
    simp only [List.mem_cons, exists_eq_or_imp, ← ih, joined, List.map_append, List.mem_append]
    simp only [List.mem_map, List.mem_filter, decide_eq_true_eq]
    grind

theorem joined_nodup {ls : List (List (A × List D))} (h : ∀ l ∈ ls, (l.map (·.1)).Nodup) : ((joined ls).map (·.1)).Nodup := by
  induction ls with
  | nil => simp [joined]
  | cons l ls ih =>
    simp only [joined, List.map_append, List.nodup_append]
    refine ⟨h l (by simp), ((List.filter_sublist).map _).nodup (ih fun m hm => h m (by simp [hm])), ?_⟩
    intro a ha b hb e
    subst e
    obtain ⟨x, hx, e⟩ := List.mem_map.1 hb
    have := (List.mem_filter.1 hx).2
    simp only [decide_eq_true_eq] at this
    exact this (by rw [e]; exact ha)

theorem nth_cases (Ts : List (Ty A D)) (k : Nat) : (k < Ts.length ∧ nth Ts k ∈ Ts) ∨ nth Ts k = ⟨[], []⟩ := by
  by_cases h : k < Ts.length
  · left; refine ⟨h, ?_⟩; simp [nth, List.getD, h]
  · right; simp [nth, List.getD, Nat.le_of_not_lt h]

theorem names_getD (Ts : List (Ty A D)) (k : Nat) : (Ts.map (·.names)).getD k [] = (nth Ts k).names := by
  by_cases h : k < Ts.length
  · simp [nth, List.getD, h]
  · simp [nth, List.getD, Nat.le_of_not_lt h, Ty.names]

theorem Op.made_ne_sum {op : Op A R} {N : List (List A)} (hf : op.Fresh N) {r : Nat} (hr : r < op.results) {b : A} (hb : op.Makes N r b)
    {n : List A} (hn : n ∈ N) (hbn : b ∈ n) : op.rule b ≠ .sum := by
  obtain ⟨m, hm, a, ha, e⟩ := hb
  intro hs
  rcases hf r (List.mem_range.2 hr) m hm a ha b (by simp [e]) with h | h
  · subst h; simp [Op.made, hs] at e
  · exact h n hn hbn

/-! ## Proof: one split axis after the other -/

section Axes

variable (w) (op : Op A R) (s : A → List D)

/-- The sizes if only the axes `as` are split. -/
def sizesOf (as : List A) : A → Nat := fun a => if a ∈ as then w.cells a (s a) else w.size a

/-- The splits if only the axes `as` are split. -/
def splitsOf (as : List A) : A → List D := fun a => if a ∈ as then s a else []

/-- The splits of the axes `as` that the results have. -/
def keptOf (as : List A) : A → List D := fun a => if a ∈ as ∧ op.isSum a = false then s a else []

theorem cells_nil (a : A) : w.cells a [] = w.size a := by simp [World.cells, World.prod]

theorem place_step {as : List A} {a : A} (ha : a ∉ as) (δ : Dev D) (j : Cell A) :
    place w (splitsOf s (a :: as)) δ j = place w (splitsOf s as) δ (upd j a (w.piece (s a) δ * w.cells a (s a) + j a)) := by
  funext b
  by_cases e : b = a
  · subst e; simp [place, splitsOf, ha, upd_same, World.piece]
  · simp [place, splitsOf, e, upd_other _ _ e]

/-- keep and sum, for all axes of the operands: from the pieces of whole values. -/
theorem all_axes {N : List (List A)} (ob : op.ObeysFor N) (hf : op.Fresh N) {r : Nat} (hr : r < op.results) {v : Nat → Val A R} (fit : Fit N v) :
    ∀ (as : List A), as.Nodup → (∀ a ∈ as, ∃ n ∈ N, a ∈ n) → (∀ a ∈ as, op.rule a = .keep ∨ op.rule a = .sum ∨ s a = []) →
    (∀ a ∈ as, w.prod (s a) ∣ w.size a) → (∀ a ∈ as, op.isSum a = true → (s a).Nodup) →
    (∀ a ∈ as, op.isSum a = true → ∀ b ∈ as, b ≠ a → ∀ d ∈ s a, d ∉ s b) →
    ∀ (δ : Dev D), w.IsDev δ → ∀ i, (∀ b, op.Makes N r b → i b < sizesOf w s as b) →
    sumOver w.count ((as.filter op.isSum).flatMap s) (fun ε => op.run (sizesOf w s as) (fun k j => v k (place w (splitsOf s as) ε j)) r i) δ
      = op.run w.size v r (place w (keptOf op s as) δ i)
  | [], _, _, _, _, _, _, δ, _, i, _ => by
    have e1 : sizesOf w s [] = w.size := by funext a; simp [sizesOf]
    have e2 : ∀ j, place w (splitsOf s []) δ j = j := fun j => by funext a; simp [place, splitsOf, World.piece]
    have e3 : place w (keptOf op s []) δ i = i := by funext a; simp [place, keptOf, World.piece]
    simp only [List.filter_nil, List.flatMap_nil, sumOver, e1, e2, e3]
  | a :: as, hn, hN, hc, hd, hs, hx, δ, hδ, i, hi => by
    have ⟨ha, hn⟩ := List.nodup_cons.1 hn
    have ih := all_axes ob hf hr fit as hn (fun b h => hN b (by simp [h])) (fun b h => hc b (by simp [h])) (fun b h => hd b (by simp [h]))
      (fun b h => hs b (by simp [h])) (fun b h hb c hc => hx b (by simp [h]) hb c (by simp [hc]))
    have fit' : ∀ ε, Fit N fun k j => v k (place w (splitsOf s as) ε j) := fun ε k i j hij => fit k _ _ fun b hb => by
      simp only [place]; rw [hij b hb]
    have size_step : sizesOf w s (a :: as) = upd (sizesOf w s as) a (w.cells a (s a)) := by
      funext b; by_cases e : b = a
      · subst e; simp [sizesOf, upd_same]
      · simp [sizesOf, e, upd_other _ _ e]
    have size_a : sizesOf w s as a = w.prod (s a) * w.cells a (s a) := by
      simp only [sizesOf, ha, ite_false]; exact (Nat.mul_div_cancel' (hd a (by simp))).symm
    have ⟨n, hnN, han⟩ := hN a (by simp)
    by_cases h0 : s a = []
    · -- the axis is not split
      have e1 : sizesOf w s (a :: as) = sizesOf w s as := by
        funext b; by_cases e : b = a
        · subst e; simp [sizesOf, ha, h0, cells_nil]
        · simp [sizesOf, e]
      have e2 : splitsOf s (a :: as) = splitsOf s as := by
        funext b; by_cases e : b = a
        · subst e; simp [splitsOf, h0]
        · simp [splitsOf, e]
      have e3 : keptOf op s (a :: as) = keptOf op s as := by
        funext b; by_cases e : b = a
        · subst e; simp [keptOf, h0]
        · simp [keptOf, e]
      have e4 : ((a :: as).filter op.isSum).flatMap s = (as.filter op.isSum).flatMap s := by
        simp only [List.filter_cons]; split <;> simp [h0]
      rw [e1] at hi ⊢; rw [e2, e3, e4]; exact ih δ hδ i hi
    · rcases hc a (by simp) with hk | hk | hk
      · -- keep
        have ns : op.isSum a = false := by simp [Op.isSum, hk]
        have hp := w.piece_lt hδ (s a)
        have ed : ((a :: as).filter op.isSum).flatMap s = (as.filter op.isSum).flatMap s := by simp [ns]
        rw [ed, sumOver_congr (g := fun ε => op.run (sizesOf w s as) (fun k j => v k (place w (splitsOf s as) ε j)) r
          (upd i a (w.piece (s a) δ * w.cells a (s a) + i a)))]
        · rw [ih δ hδ _ ?_]
          · congr 1; funext b
            by_cases e : b = a
            · subst e; simp [place, keptOf, ha, ns, upd_same, World.piece]
            · simp [place, keptOf, e, upd_other _ _ e]
          · intro b hb
            by_cases e : b = a
            · subst e
              have h1 := hi b hb
              rw [size_step, upd_same] at h1
              rw [upd_same, size_a]
              calc _ < w.piece (s b) δ * w.cells b (s b) + w.cells b (s b) := Nat.add_lt_add_left h1 _
                _ = (w.piece (s b) δ + 1) * w.cells b (s b) := by rw [Nat.succ_mul]
                _ ≤ _ := Nat.mul_le_mul_right _ hp
            · have h1 := hi b hb
              rw [size_step, upd_other _ _ e] at h1
              rw [upd_other _ _ e]; exact h1
        · intro ε hε _
          have pe : w.piece (s a) ε = w.piece (s a) δ := w.piece_congr fun d hda => hε d fun hdm => by
            obtain ⟨b, hb, hdb⟩ := List.mem_flatMap.1 hdm
            have ⟨hb, hbs⟩ := List.mem_filter.1 hb
            exact hx b (by simp [hb]) hbs a (by simp) (fun e => ha (e ▸ hb)) d hdb hda
          have := ob.keep n hnN a han hk (sizesOf w s as) (fun k j => v k (place w (splitsOf s as) ε j)) _ _ _ size_a hp (fit' ε) r hr i
            (by rw [← size_step]; exact hi)
          rw [← this, ← size_step]
          simp only [place_step w s ha, pe]
          rfl
      · -- sum
        have ys : op.isSum a = true := by simp [Op.isSum, hk]
        have ed : ((a :: as).filter op.isSum).flatMap s = s a ++ (as.filter op.isSum).flatMap s := by simp [ys]
        have hi' : ∀ b, op.Makes N r b → i b < sizesOf w s as b := fun b hb => by
          have e : b ≠ a := fun e => Op.made_ne_sum hf hr hb hnN (e ▸ han) (e ▸ hk)
          have h1 := hi b hb
          rwa [size_step, upd_other _ _ e] at h1
        have e3 : keptOf op s (a :: as) = keptOf op s as := by
          funext b; by_cases e : b = a
          · subst e; simp [keptOf, ys]
          · simp [keptOf, e]
        rw [ed, sumOver_perm List.perm_append_comm, sumOver_append, e3, ← ih δ hδ i hi']
        refine sumOver_congr fun η _ _ => ?_
        rw [← ob.sum n hnN a han hk (sizesOf w s as) (fun k j => v k (place w (splitsOf s as) η j)) _ _ size_a (fit' η) r hr i hi',
          ← w.sum_pieces _ (hs a (by simp) ys) η]
        refine sumOver_congr fun ε hε _ => ?_
        rw [← size_step]
        congr 1; funext k j
        rw [place_step w s ha]
        simp only [shift]
        congr 1; funext b
        refine place_congr rfl fun d hdb => hε d fun hda => ?_
        simp only [splitsOf] at hdb
        split at hdb
        · next hb => exact hx a (by simp) ys b (by simp [hb]) (fun e => ha (e ▸ hb)) d hda hdb
        · simp at hdb
      · exact absurd hk h0

end Axes

/-! ## Proof: operands that are partial sums -/

theorem Op.AdditiveIn.zero {op : Op A R} {N : List (List A)} {g : List Nat} (h : op.AdditiveIn N g) (size : A → Nat) (base : Nat → Val A R)
    {r : Nat} (hr : r < op.results) {i : Cell A} (hi : ∀ b, op.Makes N r b → i b < size b) :
    op.run size (fun k => if k ∈ g then fun _ => 0 else base k) r i = 0 := by
  have := h size (fun k => if k ∈ g then fun _ => 0 else base k) (fun _ _ => 0) r hr i hi
  rw [show (fun k => if k ∈ g then fun j => (if k ∈ g then fun _ => (0 : R) else base k) j + 0 else if k ∈ g then fun _ => 0 else base k)
      = fun k => if k ∈ g then fun _ => 0 else base k from by funext k; by_cases hk : k ∈ g <;> simp only [hk, ite_true, ite_false]; funext j; grind,
    show (fun k => if k ∈ g then fun _ => (0 : R) else if k ∈ g then fun _ => 0 else base k)
      = fun k => if k ∈ g then fun _ => 0 else base k from by funext k; split <;> rfl] at this
  grind

theorem Op.AdditiveIn.add {op : Op A R} {N : List (List A)} {g : List Nat} (h : op.AdditiveIn N g) (size : A → Nat) (base x y : Nat → Val A R)
    {r : Nat} (hr : r < op.results) {i : Cell A} (hi : ∀ b, op.Makes N r b → i b < size b) :
    op.run size (fun k => if k ∈ g then fun j => x k j + y k j else base k) r i
      = op.run size (fun k => if k ∈ g then x k else base k) r i + op.run size (fun k => if k ∈ g then y k else base k) r i := by
  have := h size (fun k => if k ∈ g then x k else base k) y r hr i hi
  rw [show (fun k => if k ∈ g then fun j => (if k ∈ g then x k else base k) j + y k j else if k ∈ g then x k else base k)
      = fun k => if k ∈ g then fun j => x k j + y k j else base k from by funext k; split <;> rfl,
    show (fun k => if k ∈ g then y k else if k ∈ g then x k else base k)
      = fun k => if k ∈ g then y k else base k from by funext k; split <;> rfl] at this
  exact this

theorem Op.AdditiveIn.sumTo {op : Op A R} {N : List (List A)} {g : List Nat} (h : op.AdditiveIn N g) (size : A → Nat) (base : Nat → Val A R)
    (x : Nat → Nat → Val A R) {r : Nat} (hr : r < op.results) {i : Cell A} (hi : ∀ b, op.Makes N r b → i b < size b) : ∀ n,
    op.run size (fun k => if k ∈ g then fun j => Moonlet.sumTo n fun p => x p k j else base k) r i
      = Moonlet.sumTo n fun p => op.run size (fun k => if k ∈ g then x p k else base k) r i
  | 0 => h.zero size base hr hi
  | n + 1 => by
    simp only [Moonlet.sumTo]
    rw [h.add size base (fun k j => Moonlet.sumTo n fun p => x p k j) (x n) hr hi, h.sumTo size base x hr hi n]

/-- An additive function can be applied before or after adding over devices. -/
theorem Op.AdditiveIn.sumOver {op : Op A R} {N : List (List A)} {g : List Nat} (h : op.AdditiveIn N g) (size : A → Nat) (base : Nat → Val A R)
    (x : Dev D → Nat → Val A R) {r : Nat} (hr : r < op.results) {i : Cell A} (hi : ∀ b, op.Makes N r b → i b < size b) {count : D → Nat} :
    ∀ (ds : List D) (δ : Dev D),
    op.run size (fun k => if k ∈ g then fun j => Moonlet.sumOver count ds (fun ε => x ε k j) δ else base k) r i
      = Moonlet.sumOver count ds (fun ε => op.run size (fun k => if k ∈ g then x ε k else base k) r i) δ
  | [], δ => rfl
  | d :: ds, δ => by
    simp only [Moonlet.sumOver]
    rw [h.sumTo size base (fun p k j => Moonlet.sumOver count ds (fun ε => x ε k j) (upd δ d p)) hr hi]
    exact sumTo_congr fun p _ => h.sumOver size base x hr hi ds _

/-- Adding over the digits of the partial sums turns the pieces of the operands into pieces of their whole values, group by group.
`S` are the operands for which this is done. -/
theorem all_groups {op : Op A R} {Ts : List (Ty A D)} (ob : op.ObeysFor (Ts.map (·.names))) (hO : OpRules op Ts)
    (hT : ∀ k, (nth Ts k).Ok w) {v : Nat → Val A R} {t : Nat → Pieces A D R} (rep : ∀ k, Represents w (nth Ts k) (v k) (t k))
    {size : A → Nat} (hsize : ∀ k, ∀ a ∈ (nth Ts k).names, size a = w.cells a ((nth Ts k).split a))
    {r : Nat} (hr : r < op.results) {i : Cell A} (hi : ∀ b, op.Makes (Ts.map (·.names)) r b → i b < size b) :
    ∀ (gs : List (List Nat)), (∀ g ∈ gs, g ∈ op.additive) → gs.Pairwise (fun g h => ∀ k ∈ g, k ∉ h) →
    ∀ (S : Nat → Bool), (∀ g ∈ gs, ∀ k ∈ g, S k = false) → ∀ (δ : Dev D), w.IsDev δ →
    sumOver w.count (gs.flatMap (plusOf Ts)) (fun ε => op.run size (fun k => if S k then fun j => v k (place w (nth Ts k).split ε j) else t k ε) r i) δ
      = op.run size (fun k => if S k || gs.any (k ∈ ·) then fun j => v k (place w (nth Ts k).split δ j) else t k δ) r i
  | [], _, _, S, _, δ, _ => by simp [sumOver]
  | g :: gs, hg, hp, S, hS, δ, hδ => by
    have ⟨hp1, hp2⟩ := List.pairwise_cons.1 hp
    have ga := hg g (by simp)
    have away : ∀ k, k ∉ g → ∀ d ∈ plusOf Ts g, d ∉ (nth Ts k).digits := by
      intro k hk d hd
      rcases nth_cases Ts k with h | h
      · exact hO.others g ga k (List.mem_range.2 h.1) hk d hd
      · rw [h]; simp [Ty.digits]
    have notsplit : ∀ k, ∀ d ∈ plusOf Ts g, ∀ a, d ∉ (nth Ts k).split a := by
      intro k d hd a hda
      by_cases hk : k ∈ g
      · exact (hT k).not_plus hda ((hO.group g ga k hk).mem_iff.2 hd)
      · exact away k hk d hd (Ty.mem_digits_of_split hda)
    have ih := all_groups ob hO hT rep hsize hr hi gs (fun h hh => hg h (by simp [hh])) hp2 (fun k => S k || k ∈ g)
      (fun h hh k hk => by
        have hkg : k ∉ g := fun hkg => hp1 h hh k hkg hk
        simp [hS h (by simp [hh]) k hk, hkg]) δ hδ
    simp only [List.flatMap_cons]
    rw [sumOver_perm List.perm_append_comm, sumOver_append]
    refine Eq.trans (sumOver_congr_below hδ fun η hη _ => ?_) (ih.trans ?_)
    · -- one group, seen from the device `η`
      have inPiece : ∀ k (j : Cell A), (∀ a ∈ (Ts.map (·.names)).getD k [], j a < size a) → InPiece w (nth Ts k) j := by
        intro k j hj a ha
        rw [← hsize k a ha]; exact hj a (by rw [names_getD]; exact ha)
      rw [sumOver_congr_below hη (g := fun ε => op.run size
        (fun k => if k ∈ g then t k ε else if S k then fun j => v k (place w (nth Ts k).split η j) else t k η) r i)]
      · rw [← (ob.additive g ga).sumOver size _ (fun ε k => t k ε) hr hi]
        refine ob.reads size _ _ (fun k j hj => ?_) r hr i hi
        by_cases hk : k ∈ g
        · simp only [hk, ite_true, decide_true, Bool.or_true]
          rw [← (rep k).sum η hη j (inPiece k j hj)]
          exact (sumOver_perm (hO.group g ga k hk) η).symm
        · simp only [hk, ite_false, decide_false, Bool.or_false]
      · intro ε hε hεη
        refine ob.reads size _ _ (fun k j hj => ?_) r hr i hi
        by_cases hk : k ∈ g
        · simp [hk, hS g (by simp) k hk]
        · simp only [hk, ite_false]
          split
          · exact congrArg (v k) (funext fun a => place_congr rfl fun d hd => hεη d fun hdg => notsplit k d hdg a hd)
          · exact (rep k).same ε η hε hη (fun d hd => hεη d fun hdg => away k hk d hdg hd) j (inPiece k j hj)
    · congr 1; funext k
      simp only [List.any_cons, Bool.or_assoc]
      split <;> simp_all

/-! ## The theorem for every instruction that computes -/

theorem flatMap_disjoint {l : List A} {f : A → List D} (h : (l.flatMap f).Nodup) {a b : A} (ha : a ∈ l) (hb : b ∈ l) (hab : a ≠ b)
    {d : D} (hd : d ∈ f a) : d ∉ f b := by
  induction l with
  | nil => simp at ha
  | cons c l ih =>
    simp only [List.flatMap_cons, List.nodup_append] at h
    have mem : ∀ x ∈ l, d ∈ f x → d ∈ l.flatMap f := fun x hx hdx => List.mem_flatMap.2 ⟨x, hx, hdx⟩
    rcases List.mem_cons.1 ha with e | ha' <;> rcases List.mem_cons.1 hb with e' | hb'
    · exact absurd (e.trans e'.symm) hab
    · subst e; exact fun hdb => h.2.2 d hd d (mem b hb' hdb) rfl
    · subst e'; exact fun hdb => h.2.2 d hdb d (mem a ha' hd) rfl
    · exact ih h.2.1 ha' hb'

/-- **One theorem for all instructions that compute.** If the function obeys the rules of its axes, the operands represent their values,
and the types keep the rules, then every result represents what the undivided instruction computes. -/
theorem op_sound {op : Op A R} (law : op.Obeys) {Ts : List (Ty A D)} (hO : OpRules op Ts) (hTs : ∀ T ∈ Ts, T.Ok w)
    {v : Nat → Val A R} {t : Nat → Pieces A D R} (rep : ∀ k, Represents w (nth Ts k) (v k) (t k))
    {r : Nat} (hr : r < op.results) (hR : (opType op Ts r).Ok w) :
    Represents w (opType op Ts r) (op.run w.size v r) (opPieces w op (Ts.map (·.axes)) t r) := by
  have ob := law _ hO.accepts hO.fresh
  have hT : ∀ k, (nth Ts k).Ok w := fun k => by
    rcases nth_cases Ts k with h | h
    · exact hTs _ h.2
    · rw [h]; exact ⟨by simp [Ty.names], by simp [Ty.digits], by simp⟩
  let as := (joined (Ts.map (·.axes))).map (·.1)
  have mem_as : ∀ a, a ∈ as ↔ ∃ T ∈ Ts, a ∈ T.names := fun a => by
    refine mem_joined.trans ⟨?_, fun ⟨T, h, ha⟩ => ⟨_, List.mem_map_of_mem h, ha⟩⟩
    rintro ⟨l, hl, ha⟩
    obtain ⟨T, h, e⟩ := List.mem_map.1 hl
    subst e; exact ⟨T, h, ha⟩
  have as_nodup : as.Nodup := joined_nodup fun l hl => by
    obtain ⟨T, hT', e⟩ := List.mem_map.1 hl
    subst e; exact (hTs T hT').names
  have mem_N : ∀ a, a ∈ as ↔ ∃ n ∈ Ts.map (·.names), a ∈ n := fun a => by
    refine (mem_as a).trans ⟨fun ⟨T, h, ha⟩ => ⟨_, List.mem_map_of_mem h, ha⟩, ?_⟩
    rintro ⟨n, hn, ha⟩
    obtain ⟨T, h, e⟩ := List.mem_map.1 hn
    subst e; exact ⟨T, h, ha⟩
  have none_of : ∀ a, a ∉ as → splitOf Ts a = [] := fun a ha => splitIn_of_not_mem ha
  have same : ∀ k, ∀ a ∈ (nth Ts k).names, a ∈ as ∧ (nth Ts k).split a = splitOf Ts a := fun k a ha => by
    rcases nth_cases Ts k with h | h
    · exact ⟨(mem_as a).2 ⟨_, h.2, ha⟩, hO.same _ h.2 a ha⟩
    · rw [h] at ha; simp [Ty.names] at ha
  have whole : ∀ a ∈ as, op.rule a = .keep ∨ op.rule a = .sum ∨ splitOf Ts a = [] := fun a ha => by
    obtain ⟨T, hT', haT⟩ := (mem_as a).1 ha
    have := hO.whole T hT' a haT
    cases e : op.rule a with
    | keep => simp
    | sum => simp
    | whole f => right; right; exact this (by simp [e])
  -- the axes of the result, and their splits
  have names : ∀ b, b ∈ (opType op Ts r).names ↔ op.Makes (Ts.map (·.names)) r b := fun b => by
    constructor
    · intro hb
      obtain ⟨y, hy, e⟩ := List.mem_map.1 hb
      obtain ⟨x, hx, hm⟩ := List.mem_filterMap.1 hy
      obtain ⟨c, hc, e'⟩ := Option.map_eq_some_iff.1 hm
      obtain ⟨n, hn, han⟩ := (mem_N x.1).1 (List.mem_map_of_mem hx)
      subst e'; subst e
      exact ⟨n, hn, x.1, han, hc⟩
    · rintro ⟨n, hn, a, ha, e⟩
      have h := mem_of_mem_splitIn ((mem_N a).2 ⟨n, hn, ha⟩)
      exact List.mem_map.2 ⟨(b, _), List.mem_filterMap.2 ⟨_, h, by simp only [e]; rfl⟩, rfl⟩
  have split : ∀ b, op.Makes (Ts.map (·.names)) r b → (opType op Ts r).split b = splitOf Ts b := by
    rintro b ⟨n, hn, a, ha, e⟩
    have haa := (mem_N a).2 ⟨n, hn, ha⟩
    have h : (b, splitOf Ts a) ∈ (opType op Ts r).axes := List.mem_filterMap.2 ⟨_, mem_of_mem_splitIn haa, by simp only [e]; rfl⟩
    rw [show (opType op Ts r).split b = splitOf Ts a from splitIn_of_mem hR.names h]
    rcases hO.fresh r (List.mem_range.2 hr) n hn a ha b (by simp [e]) with h | h
    · rw [h]
    · rw [none_of b fun hb => by obtain ⟨m, hm, hbm⟩ := (mem_N b).1 hb; exact h m hm hbm]
      rcases whole a haa with hk | hk | hk
      · simp only [Op.made, hk, Option.some.injEq] at e
        exact absurd (e ▸ ha) (h n hn)
      · simp [Op.made, hk] at e
      · exact hk
  have inside : ∀ i, InPiece w (opType op Ts r) i → ∀ b, op.Makes (Ts.map (·.names)) r b → i b < w.cells b (splitOf Ts b) := by
    intro i hi b hb; rw [← split b hb]; exact hi b ((names b).2 hb)
  have local_size : ∀ k, ∀ a ∈ (nth Ts k).names, w.cells a (splitOf Ts a) = w.cells a ((nth Ts k).split a) := fun k a ha => by
    rw [(same k a ha).2]
  have sizes : sizesOf w (splitOf Ts) as = fun a => w.cells a (splitOf Ts a) := by
    funext a; simp only [sizesOf]; split
    · rfl
    · next h => rw [none_of a h, cells_nil]
  have fit : Fit (Ts.map (·.names)) v := fun k i j hij => (rep k).only i j fun a ha => hij a (by rw [names_getD]; exact ha)
  have sum_mem : ∀ a ∈ as, op.isSum a = true → a ∈ as.filter op.isSum := fun a ha hs => List.mem_filter.2 ⟨ha, hs⟩
  have to_rule : ∀ a, op.isSum a = true → op.rule a = .sum := fun a ha => by
    simp only [Op.isSum] at ha; split at ha <;> simp_all
  -- a digit that an operand depends on is also in the type of the result
  have digits : ∀ k, ∀ d ∈ (nth Ts k).digits, d ∈ (opType op Ts r).digits := fun k => (hT k).each_digit
    (fun a ha d hd => by
      have ⟨haa, e⟩ := same k a ha
      rw [e] at hd
      rcases whole a haa with hk | hk | hk
      · obtain ⟨n, hn, han⟩ := (mem_N a).1 haa
        exact Ty.mem_digits_of_split (a := a) (by rw [split a ⟨n, hn, a, han, by simp [Op.made, hk]⟩]; exact hd)
      · exact Ty.mem_digits_of_plus (List.mem_append_left _ (List.mem_flatMap.2 ⟨a, sum_mem a haa (by simp [Op.isSum, hk]), hd⟩))
      · rw [hk] at hd; simp at hd)
    (fun d hd => by
      rcases nth_cases Ts k with h | h
      · rcases hO.partials k (List.mem_range.2 h.1) with e | ⟨g, hg, hk⟩
        · rw [e] at hd; simp at hd
        · exact Ty.mem_digits_of_plus (List.mem_append_right _ (List.mem_flatMap.2 ⟨g, hg, (hO.group g hg k hk).mem_iff.1 hd⟩))
      · rw [h] at hd; simp at hd)
  constructor
  · intro i j hij; exact ob.only _ _ fit r hr i j fun b hb => hij b ((names b).2 hb)
  · intro δ ε hδ hε hd i hi
    refine ob.reads _ _ _ (fun k j hj => ?_) r hr i (inside i hi)
    exact (rep k).same δ ε hδ hε (fun d hdk => hd d (digits k d hdk)) j fun a ha => by
      rw [← local_size k a ha]; exact hj a (by rw [names_getD]; exact ha)
  · intro δ hδ i hi
    have plus : (opType op Ts r).plus = (as.filter op.isSum).flatMap (splitOf Ts) ++ op.additive.flatMap (plusOf Ts) := rfl
    have np := List.nodup_append.1 (plus ▸ hR.plus_nodup)
    rw [plus, sumOver_append, sumOver_congr_below hδ (g := fun η => op.run (sizesOf w (splitOf Ts) as)
      (fun k j => v k (place w (splitsOf (splitOf Ts) as) η j)) r i)]
    · rw [all_axes w op (splitOf Ts) ob hO.fresh hr fit as as_nodup (fun a ha => (mem_N a).1 ha) whole ?_ ?_ ?_ δ hδ i
        (by rw [sizes]; exact inside i hi)]
      · refine ob.only _ _ fit r hr _ _ fun b hb => place_congr ?_ fun _ _ => rfl
        rw [split b hb]; simp only [keptOf]
        by_cases hba : b ∈ as
        · obtain ⟨n, hn, hbn⟩ := (mem_N b).1 hba
          have : op.isSum b = false := by
            cases e : op.isSum b with
            | false => rfl
            | true => exact absurd (to_rule b e) (Op.made_ne_sum hO.fresh hr hb hn hbn)
          simp [hba, this]
        · simp [hba, none_of b hba]
      · intro a ha
        obtain ⟨T, hT', haT⟩ := (mem_as a).1 ha
        rw [← hO.same T hT' a haT]; exact (hTs T hT').dvd a
      · intro a ha _
        obtain ⟨T, hT', haT⟩ := (mem_as a).1 ha
        rw [← hO.same T hT' a haT]; exact (hTs T hT').split_nodup a
      · intro a ha hs b hb hba d hd hdb
        have hdp : d ∈ (as.filter op.isSum).flatMap (splitOf Ts) := List.mem_flatMap.2 ⟨a, sum_mem a ha hs, hd⟩
        rcases whole b hb with hk | hk | hk
        · obtain ⟨n, hn, hbn⟩ := (mem_N b).1 hb
          exact hR.not_plus (a := b) (by rw [split b ⟨n, hn, b, hbn, by simp [Op.made, hk]⟩]; exact hdb) (List.mem_append_left _ hdp)
        · exact flatMap_disjoint np.1 (sum_mem a ha hs) (sum_mem b hb (by simp [Op.isSum, hk])) (Ne.symm hba) hd hdb
        · rw [hk] at hdb; simp at hdb
    · intro η hη _
      have := all_groups ob hO hT rep (size := fun a => w.cells a (splitOf Ts a)) local_size hr (inside i hi) op.additive (fun _ h => h) ob.apart
        (fun _ => false) (fun _ _ _ _ => rfl) η hη
      simp only [Bool.false_eq_true, ite_false, Bool.false_or] at this
      refine Eq.trans this ?_
      rw [sizes]
      refine ob.reads _ _ _ (fun k j hj => ?_) r hr i (inside i hi)
      have hj' : InPiece w (nth Ts k) j := fun a ha => by rw [← local_size k a ha]; exact hj a (by rw [names_getD]; exact ha)
      have e : v k (place w (nth Ts k).split η j) = v k (place w (splitsOf (splitOf Ts) as) η j) :=
        (rep k).only _ _ fun a ha => place_congr (by simp [splitsOf, (same k a ha).1, (same k a ha).2]) fun _ _ => rfl
      split
      · exact e
      · next hk =>
        have h0 : (nth Ts k).plus = [] := by
          rcases nth_cases Ts k with h | h
          · rcases hO.partials k (List.mem_range.2 h.1) with h0 | ⟨g, hg, hkg⟩
            · exact h0
            · exact absurd (List.any_eq_true.2 ⟨g, hg, by simp [hkg]⟩) hk
          · rw [h]
        have := (rep k).sum η hη j hj'
        rw [h0] at this
        exact this.trans e

end Moonlet
