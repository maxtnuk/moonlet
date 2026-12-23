import Moonlet.Sum

/-!
# Types, and what they mean (SPEC 1.1, 2, 3.1)

The definitions of this file are the ones to compare with SPEC: `Ty`, `Ty.Ok`, `Represents` and `assemble`.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

/-- What the topology and the names say: `A` are the names of axes, `D` the digits, `L` the levels. -/
structure World (A D L : Type) where
  /-- How many cells an axis has. One size for each name: N2. -/
  size : A → Nat
  /-- How many numbers a digit has. -/
  count : D → Nat
  /-- The digits of a level, in the order of the `split` line. For a level without one, only the level itself. -/
  digits : L → List D
  /-- SP1: the names of digits do not repeat. -/
  digits_nodup : ∀ l, (digits l).Nodup

/-- A device is the number that it has on each digit. -/
abbrev Dev (D : Type) := D → Nat

/-- A cell is the number that it has along each axis. -/
abbrev Cell (A : Type) := A → Nat

/-- A whole value. -/
abbrev Val (A R : Type) := Cell A → R

/-- What the devices hold: for each device, its own piece, whose cells it counts from 0. -/
abbrev Pieces (A D R : Type) := Dev D → Val A R

/-- A type such as `{tok/node, ffn/(node·chip)} +pod`. A digit that is in no split and not in `plus` is replicated, `^`. -/
structure Ty (A D : Type) where
  /-- The axes, and the digits that split each, the most significant first. -/
  axes : List (A × List D)
  /-- The digits marked `+`. -/
  plus : List D

variable {A D L R : Type} [DecidableEq A] [DecidableEq D] [CommRing R]

/-- The digits that split the axis `a`; none if there is no such axis. -/
def splitIn : List (A × List D) → A → List D
  | [], _ => []
  | (b, ds) :: rest, a => if a = b then ds else splitIn rest a

namespace Ty

def names (T : Ty A D) : List A := T.axes.map (·.1)
def split (T : Ty A D) (a : A) : List D := splitIn T.axes a
/-- All digits that are not replicated. -/
def digits (T : Ty A D) : List D := T.axes.flatMap (·.2) ++ T.plus

end Ty

namespace World

variable (w : World A D L)

/-- The product of the counts. -/
def prod : List D → Nat
  | [] => 1
  | d :: ds => w.count d * prod ds

/-- The number of the piece that a device holds of an axis split over these digits: `n·C + c` for `/(node·chip)` (SPEC 2). -/
def piece : List D → Dev D → Nat
  | [], _ => 0
  | d :: ds, δ => δ d * w.prod ds + piece ds δ

/-- How many cells of the axis `a` one device holds. -/
def cells (a : A) (ds : List D) : Nat := w.size a / w.prod ds

/-- The device that is like `δ`, but holds piece `k` of what is split over these digits. -/
def holder : List D → Nat → Dev D → Dev D
  | [], _, δ => δ
  | d :: ds, k, δ => upd (holder ds (k % w.prod ds) δ) d (k / w.prod ds)

/-- `δ` is a device of this machine. -/
abbrev IsDev (δ : Dev D) : Prop := Below w.count δ

end World

/-- What the verifier asks of every type. -/
structure Ty.Ok (w : World A D L) (T : Ty A D) : Prop where
  /-- No axis twice (SPEC 6.13 leaves this open). -/
  names : T.names.Nodup
  /-- N1: no digit twice, in the splits and the partial sums together. -/
  digits : T.digits.Nodup
  /-- L2: the pieces are equally large. -/
  even : ∀ x ∈ T.axes, w.prod x.2 ∣ w.size x.1

instance (w : World A D L) (T : Ty A D) : Decidable (T.Ok w) :=
  decidable_of_iff (T.names.Nodup ∧ T.digits.Nodup ∧ ∀ x ∈ T.axes, w.prod x.2 ∣ w.size x.1)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩

/-- The place in the whole value of the cell that the device `δ` counts as `i`, if each axis is split as `split` says. -/
def place (w : World A D L) (split : A → List D) (δ : Dev D) (i : Cell A) : Cell A :=
  fun a => w.piece (split a) δ * w.cells a (split a) + i a

/-- `i` is a cell of the piece that each device holds. -/
def InPiece (w : World A D L) (T : Ty A D) (i : Cell A) : Prop := ∀ a ∈ T.names, i a < w.cells a (T.split a)

/-- **The pieces `t` represent the whole value `v` as the type `T` says** (SPEC 2). -/
structure Represents (w : World A D L) (T : Ty A D) (v : Val A R) (t : Pieces A D R) : Prop where
  /-- `v` has no other axes than those of `T`: it is the same everywhere along any other. -/
  only : ∀ i j, (∀ a ∈ T.names, i a = j a) → v i = v j
  /-- `^d`: devices that differ only in replicated digits hold the same. -/
  same : ∀ δ ε, w.IsDev δ → w.IsDev ε → (∀ d ∈ T.digits, δ d = ε d) → ∀ i, InPiece w T i → t δ i = t ε i
  /-- `+d` and `axis/d`: the sum over the digits marked `+` is the piece of `v` that belongs to the device. -/
  sum : ∀ δ, w.IsDev δ → ∀ i, InPiece w T i → sumOver w.count T.plus (fun ε => t ε i) δ = v (place w T.split δ i)

/-- The device like `δ` that holds the cell `g`. -/
def home (w : World A D L) : List (A × List D) → Cell A → Dev D → Dev D
  | [], _, δ => δ
  | (a, ds) :: rest, g, δ => w.holder ds (g a / w.cells a ds) (home w rest g δ)

/-- **Puts the pieces together as the type says**: for each cell, find a device that holds it (`δ` says which of the replicas),
and add up what the devices of its `+` group have there. -/
def assemble (w : World A D L) (T : Ty A D) (t : Pieces A D R) (δ : Dev D) : Val A R :=
  fun g => sumOver w.count T.plus (fun ε => t ε fun a => g a % w.cells a (T.split a)) (home w T.axes g δ)

/-! ## Lists of axes -/

theorem splitIn_of_not_mem {l : List (A × List D)} {a : A} (h : a ∉ l.map (·.1)) : splitIn l a = [] := by
  induction l with
  | nil => rfl
  | cons x l ih => obtain ⟨b, ds⟩ := x; simp only [List.map_cons, List.mem_cons, not_or] at h; simp [splitIn, h.1, ih h.2]

theorem splitIn_append (l r : List (A × List D)) (a : A) :
    splitIn (l ++ r) a = if a ∈ l.map (·.1) then splitIn l a else splitIn r a := by
  induction l with
  | nil => simp
  | cons x l ih => obtain ⟨b, ds⟩ := x; simp only [List.cons_append, splitIn, ih, List.map_cons, List.mem_cons]; grind

theorem splitIn_filter (l : List (A × List D)) (p : A → Bool) (a : A) :
    splitIn (l.filter fun x => p x.1) a = if p a then splitIn l a else [] := by
  induction l with
  | nil => simp [splitIn]
  | cons x l ih =>
    obtain ⟨b, ds⟩ := x
    simp only [List.filter_cons]
    by_cases e : a = b
    · subst e; by_cases hp : p a = true <;> simp [hp, splitIn, ih]
    · by_cases hb : p b = true <;> simp [hb, splitIn, ih, e]

theorem mem_of_mem_splitIn {l : List (A × List D)} {a : A} (h : a ∈ l.map (·.1)) : (a, splitIn l a) ∈ l := by
  induction l with
  | nil => simp at h
  | cons x l ih => obtain ⟨b, ds⟩ := x; simp only [splitIn]; grind

theorem mem_splits {l : List (A × List D)} {a : A} {d : D} (h : d ∈ splitIn l a) : d ∈ l.flatMap (·.2) := by
  by_cases ha : a ∈ l.map (·.1)
  · exact List.mem_flatMap.2 ⟨_, mem_of_mem_splitIn ha, h⟩
  · rw [splitIn_of_not_mem ha] at h; simp at h

theorem splitIn_nodup {l : List (A × List D)} (h : (l.flatMap (·.2)).Nodup) (a : A) : (splitIn l a).Nodup := by
  induction l with
  | nil => simp [splitIn]
  | cons x l ih =>
    obtain ⟨b, ds⟩ := x
    simp only [List.flatMap_cons, List.nodup_append] at h
    simp only [splitIn]; split
    · exact h.1
    · exact ih h.2.1

theorem splitIn_disjoint {l : List (A × List D)} (h : (l.flatMap (·.2)).Nodup) {a b : A} (hab : a ≠ b) {d : D}
    (ha : d ∈ splitIn l a) : d ∉ splitIn l b := by
  induction l with
  | nil => simp [splitIn]
  | cons x l ih =>
    obtain ⟨c, ds⟩ := x
    simp only [List.flatMap_cons, List.nodup_append] at h
    have hl := fun b (hb : d ∈ splitIn l b) => mem_splits hb
    simp only [splitIn] at ha ⊢
    by_cases h1 : a = c <;> by_cases h2 : b = c <;> simp only [h1, h2, ite_true, ite_false] at ha ⊢
    · exact absurd (h1.trans h2.symm) hab
    · exact fun hb => h.2.2 d ha d (hl b hb) rfl
    · exact fun hb => h.2.2 d hb d (hl a ha) rfl
    · exact ih h.2.1 ha

theorem splitIn_of_mem {l : List (A × List D)} (h : (l.map (·.1)).Nodup) {a : A} {ds : List D} (hm : (a, ds) ∈ l) : splitIn l a = ds := by
  induction l with
  | nil => simp at hm
  | cons x l ih => obtain ⟨b, es⟩ := x; simp only [splitIn]; grind

namespace Ty

variable {w : World A D L} {T : Ty A D}

theorem split_of_not_mem {a : A} (h : a ∉ T.names) : T.split a = [] := splitIn_of_not_mem h
theorem mem_digits_of_split {a : A} {d : D} (h : d ∈ T.split a) : d ∈ T.digits := List.mem_append_left _ (mem_splits h)
theorem mem_digits_of_plus {d : D} (h : d ∈ T.plus) : d ∈ T.digits := List.mem_append_right _ h
theorem Ok.split_nodup (h : T.Ok w) (a : A) : (T.split a).Nodup := splitIn_nodup (List.nodup_append.1 h.digits).1 a
theorem Ok.plus_nodup (h : T.Ok w) : T.plus.Nodup := (List.nodup_append.1 h.digits).2.1
theorem Ok.disjoint (h : T.Ok w) {a b : A} (hab : a ≠ b) {d : D} (ha : d ∈ T.split a) : d ∉ T.split b :=
  splitIn_disjoint (List.nodup_append.1 h.digits).1 hab ha
theorem Ok.not_plus (h : T.Ok w) {a : A} {d : D} (ha : d ∈ T.split a) : d ∉ T.plus :=
  fun hp => (List.nodup_append.1 h.digits).2.2 d (mem_splits ha) d hp rfl
/-- A digit that is not replicated splits an axis or is a partial sum. -/
theorem Ok.each_digit (h : T.Ok w) {P : D → Prop} (hs : ∀ a ∈ T.names, ∀ d ∈ T.split a, P d) (hp : ∀ d ∈ T.plus, P d) : ∀ d ∈ T.digits, P d := by
  intro d hd
  rcases List.mem_append.1 hd with hd | hd
  · obtain ⟨⟨a, ds⟩, hx, hd⟩ := List.mem_flatMap.1 hd
    exact hs a (List.mem_map_of_mem hx) d (by rw [show T.split a = ds from splitIn_of_mem h.names hx]; exact hd)
  · exact hp d hd
theorem Ok.dvd (h : T.Ok w) (a : A) : w.prod (T.split a) ∣ w.size a := by
  by_cases ha : a ∈ T.names
  · exact h.even _ (mem_of_mem_splitIn ha)
  · rw [split_of_not_mem ha]; exact Nat.one_dvd _

end Ty

/-! ## Numbers of pieces -/

namespace World

variable (w : World A D L)

theorem prod_append (xs ys : List D) : w.prod (xs ++ ys) = w.prod xs * w.prod ys := by
  induction xs with
  | nil => simp [prod]
  | cons d xs ih => simp only [List.cons_append, prod, ih, Nat.mul_assoc]

theorem piece_append (xs ys : List D) (δ : Dev D) : w.piece (xs ++ ys) δ = w.piece xs δ * w.prod ys + w.piece ys δ := by
  induction xs with
  | nil => simp [piece]
  | cons d xs ih => simp only [List.cons_append, piece, ih, prod_append, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

theorem piece_congr {ds : List D} {δ ε : Dev D} (h : ∀ d ∈ ds, δ d = ε d) : w.piece ds δ = w.piece ds ε := by
  induction ds with
  | nil => rfl
  | cons d ds ih => simp only [piece]; rw [h d (by simp), ih fun e he => h e (by simp [he])]

theorem piece_lt {δ : Dev D} (h : w.IsDev δ) : ∀ ds, w.piece ds δ < w.prod ds
  | [] => by simp [piece, prod]
  | d :: ds => by
    simp only [piece, prod]
    calc δ d * w.prod ds + w.piece ds δ < δ d * w.prod ds + w.prod ds := Nat.add_lt_add_left (piece_lt h ds) _
      _ = (δ d + 1) * w.prod ds := by rw [Nat.succ_mul]
      _ ≤ _ := Nat.mul_le_mul_right _ (h d)

theorem holder_other {ds : List D} {d : D} (h : d ∉ ds) (k : Nat) (δ : Dev D) : w.holder ds k δ d = δ d := by
  induction ds generalizing k with
  | nil => rfl
  | cons e ds ih => simp only [holder]; rw [upd_other _ _ (by grind), ih (by grind)]

/-- Which digits piece `k` has does not depend on the device that asks. -/
theorem holder_start {ds : List D} {d : D} (h : d ∈ ds) (k : Nat) (δ ε : Dev D) : w.holder ds k δ d = w.holder ds k ε d := by
  induction ds generalizing k with
  | nil => simp at h
  | cons e ds ih =>
    simp only [holder, upd]; split
    · rfl
    · exact ih (by grind) _

theorem piece_holder {ds : List D} (hn : ds.Nodup) {k : Nat} (hk : k < w.prod ds) (δ : Dev D) : w.piece ds (w.holder ds k δ) = k := by
  induction ds generalizing k with
  | nil => simp only [prod] at hk; simp only [piece]; omega
  | cons d ds ih =>
    have ⟨hd, hn⟩ := List.nodup_cons.1 hn
    have hp : 0 < w.prod ds := Nat.pos_of_ne_zero fun h => by simp [prod, h] at hk
    simp only [piece, holder, upd_same]
    rw [w.piece_congr fun e he => upd_other _ _ (by grind), ih hn (Nat.mod_lt _ hp), Nat.mul_comm]
    exact Nat.div_add_mod _ _

theorem holder_piece {ds : List D} (hn : ds.Nodup) {ε : Dev D} (hε : w.IsDev ε) (δ : Dev D) {d : D} (hd : d ∈ ds) :
    w.holder ds (w.piece ds ε) δ d = ε d := by
  induction ds with
  | nil => simp at hd
  | cons e ds ih =>
    have ⟨he, hn⟩ := List.nodup_cons.1 hn
    have hlt := w.piece_lt hε ds
    have hp : 0 < w.prod ds := by omega
    simp only [piece, holder, upd]; split
    · next h => rw [h, Nat.mul_comm, Nat.mul_add_div hp, Nat.div_eq_of_lt hlt, Nat.add_zero]
    · next h => rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]; exact ih hn (by grind)

theorem holder_isDev {ds : List D} {k : Nat} (hk : k < w.prod ds) {δ : Dev D} (h : w.IsDev δ) : w.IsDev (w.holder ds k δ) := by
  induction ds generalizing k with
  | nil => exact h
  | cons d ds ih =>
    have hp : 0 < w.prod ds := Nat.pos_of_ne_zero fun h => by simp [prod, h] at hk
    exact (ih (Nat.mod_lt _ hp)).upd (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk))

/-- Adding over the devices is adding over the numbers of their pieces. -/
theorem sum_pieces (F : Nat → R) {ds : List D} (hn : ds.Nodup) (δ : Dev D) :
    sumOver w.count ds (fun ε => F (w.piece ds ε)) δ = sumTo (w.prod ds) F := by
  induction ds generalizing δ F with
  | nil => simp only [sumOver, piece, prod, sumTo]; grind
  | cons d ds ih =>
    have ⟨hd, hn⟩ := List.nodup_cons.1 hn
    simp only [sumOver, prod]
    rw [← sumTo_pieces]
    refine sumTo_congr fun i _ => ?_
    rw [← ih (fun j => F (i * w.prod ds + j)) hn (upd δ d i)]
    refine sumOver_congr fun ε hε _ => ?_
    simp only [piece]; rw [hε d hd, upd_same]

end World

/-! ## The pieces determine the value -/

theorem home_isDev (w : World A D L) {l : List (A × List D)} {g : Cell A} {δ : Dev D} (hδ : w.IsDev δ)
    (h : ∀ x ∈ l, g x.1 / w.cells x.1 x.2 < w.prod x.2) : w.IsDev (home w l g δ) := by
  induction l with
  | nil => exact hδ
  | cons x l ih => exact w.holder_isDev (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem piece_home (w : World A D L) {l : List (A × List D)} {g : Cell A} {δ : Dev D} (hd : (l.flatMap (·.2)).Nodup)
    (h : ∀ x ∈ l, g x.1 / w.cells x.1 x.2 < w.prod x.2) {a : A} (ha : a ∈ l.map (·.1)) :
    w.piece (splitIn l a) (home w l g δ) = g a / w.cells a (splitIn l a) := by
  induction l with
  | nil => simp at ha
  | cons x l ih =>
    obtain ⟨b, ds⟩ := x
    have hd' := List.nodup_append.1 (by simpa only [List.flatMap_cons] using hd)
    simp only [splitIn, home]; split
    · next e => subst e; exact w.piece_holder hd'.1 (h (a, ds) (by simp)) _
    · next e =>
      rw [w.piece_congr fun d hdl => w.holder_other (fun hds => hd'.2.2 d hds d (mem_splits hdl) rfl) _ _]
      exact ih hd'.2.1 (fun y hy => h y (by simp [hy])) (by grind)

/-- **If the pieces represent `v`, putting them together gives `v`**, at every cell and from every replica. -/
theorem assemble_eq {w : World A D L} {T : Ty A D} {v : Val A R} {t : Pieces A D R} (hT : T.Ok w) (h : Represents w T v t)
    {δ : Dev D} (hδ : w.IsDev δ) {g : Cell A} (hg : ∀ a ∈ T.names, g a < w.size a) : assemble w T t δ g = v g := by
  have size : ∀ a, w.prod (T.split a) * w.cells a (T.split a) = w.size a := fun a => Nat.mul_div_cancel' (hT.dvd a)
  have pos : ∀ a ∈ T.names, 0 < w.cells a (T.split a) := fun a ha =>
    Nat.pos_of_ne_zero fun h0 => by have h1 := size a; have h2 := hg a ha; rw [h0, Nat.mul_zero] at h1; omega
  have lt : ∀ x ∈ T.axes, g x.1 / w.cells x.1 x.2 < w.prod x.2 := by
    intro x hx
    have hx1 : x.1 ∈ T.names := List.mem_map_of_mem hx
    have e : w.cells x.1 x.2 * w.prod x.2 = w.size x.1 := Nat.div_mul_cancel (hT.even x hx)
    exact Nat.div_lt_of_lt_mul (by rw [e]; exact hg _ hx1)
  unfold assemble
  rw [h.sum _ (home_isDev w hδ lt) _ fun a ha => Nat.mod_lt _ (pos a ha)]
  refine h.only _ _ fun a ha => ?_
  show w.piece (T.split a) _ * _ + _ = _
  rw [show T.split a = splitIn T.axes a from rfl, piece_home w (List.nodup_append.1 hT.digits).1 lt ha, Nat.mul_comm]
  exact Nat.div_add_mod _ _

end Moonlet
