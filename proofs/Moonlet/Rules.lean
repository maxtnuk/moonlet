import Moonlet.Types

/-!
# Loading, cutting and communication (SPEC 3.2, 3.4)

These only move cells or add up partial sums, so the undivided program does nothing for them. Each theorem says that the pieces represent
the same value as before.
-/

namespace Moonlet

open Lean.Grind (CommRing)

set_option linter.unusedSectionVars false

variable {A D L R : Type} [DecidableEq A] [DecidableEq D] [CommRing R] {w : World A D L}

theorem place_congr {s s' : A → List D} {δ ε : Dev D} {i : Cell A} {a : A} (hs : s a = s' a) (h : ∀ d ∈ s a, δ d = ε d) :
    place w s δ i a = place w s' ε i a := by
  simp only [place]; rw [← hs, w.piece_congr h]

/-! ## Load: every device reads its own piece (LD2) -/

def loadPieces (w : World A D L) (T : Ty A D) (v : Val A R) : Pieces A D R := fun δ i => v (place w T.split δ i)

/-- **load** -/
theorem load_sound {T : Ty A D} {v : Val A R} (hp : T.plus = []) (only : ∀ i j, (∀ a ∈ T.names, i a = j a) → v i = v j) :
    Represents w T v (loadPieces w T v) where
  only := only
  same δ ε _ _ h i _ := only _ _ fun _ _ => place_congr rfl fun d hd => h d (Ty.mem_digits_of_split hd)
  sum δ _ i _ := by rw [hp]; rfl

/-! ## Operands: O1 and O2 -/

/-- O1 and O2, for the axes `read` in the brackets. From `x : {tok, ffn/node}`, `x[tok/chip, ffn/node]` can be read, and `x[tok, ffn]`
cannot. -/
def Reads (T : Ty A D) (read : List (A × List D)) : Prop :=
  read.map (·.1) = T.names ∧ ∀ a ∈ T.names, T.split a = splitIn read a ∨ T.split a = []

instance (T : Ty A D) (read : List (A × List D)) : Decidable (Reads T read) := inferInstanceAs (Decidable (_ ∧ _))

/-- Cuts an operand without communication: every device has the whole axis, and takes its piece of it. -/
def cutPieces (w : World A D L) (T : Ty A D) (read : List (A × List D)) (t : Pieces A D R) : Pieces A D R :=
  fun δ i => t δ fun a => if T.split a = splitIn read a then i a else place w (splitIn read) δ i a

/-- **O2**: an operand that is cut where it is read still represents the same value. -/
theorem cut_sound {T : Ty A D} {read : List (A × List D)} {v : Val A R} {t : Pieces A D R} (hT : T.Ok w)
    (hO : (Ty.mk read T.plus).Ok w) (hr : Reads T read) (h : Represents w T v t) :
    Represents w ⟨read, T.plus⟩ v (cutPieces w T read t) := by
  have sub : ∀ d ∈ T.digits, d ∈ (Ty.mk read T.plus).digits := hT.each_digit
    (fun a ha d hd => Ty.mem_digits_of_split (a := a) (by rcases hr.2 a ha with e | e <;> simp_all [Ty.split]))
    (fun d hd => Ty.mem_digits_of_plus (T := ⟨read, T.plus⟩) hd)
  have inside : ∀ δ, w.IsDev δ → ∀ i, InPiece w ⟨read, T.plus⟩ i →
      InPiece w T fun a => if T.split a = splitIn read a then i a else place w (splitIn read) δ i a := by
    intro δ hδ i hi a ha
    have hi := hi a (by show a ∈ read.map (·.1); rw [hr.1]; exact ha)
    simp only [Ty.split] at hi
    dsimp only; split
    · next e => rw [e]; exact hi
    · next e =>
      rw [(hr.2 a ha).resolve_left e]
      have hd : w.prod (splitIn read a) * w.cells a (splitIn read a) = w.size a := Nat.mul_div_cancel' (hO.dvd a)
      calc w.piece (splitIn read a) δ * w.cells a (splitIn read a) + i a
          < (w.piece (splitIn read a) δ + 1) * w.cells a (splitIn read a) := by rw [Nat.succ_mul]; omega
        _ ≤ w.prod (splitIn read a) * w.cells a (splitIn read a) := Nat.mul_le_mul_right _ (w.piece_lt hδ _)
        _ = w.cells a [] := by rw [hd]; simp [World.cells, World.prod]
  constructor
  · intro i j hij; exact h.only i j fun a ha => hij a (by show a ∈ read.map (·.1); rw [hr.1]; exact ha)
  · intro δ ε hδ hε hd i hi
    simp only [cutPieces]
    rw [h.same δ ε hδ hε (fun d hdT => hd d (sub d hdT)) _ (inside δ hδ i hi)]
    congr 1; funext a; split
    · rfl
    · exact place_congr rfl fun d hda => hd d (Ty.mem_digits_of_split (T := ⟨read, T.plus⟩) hda)
  · intro δ hδ i hi
    rw [sumOver_congr (g := fun ε => t ε fun a => if T.split a = splitIn read a then i a else place w (splitIn read) δ i a)]
    · rw [h.sum δ hδ _ (inside δ hδ i hi)]
      refine h.only _ _ fun a ha => ?_
      show _ = place w (splitIn read) δ i a
      simp only [place]; split
      · next e => rw [e]
      · next e => rw [(hr.2 a ha).resolve_left e]; simp [World.piece]
    · intro ε hε _
      simp only [cutPieces]
      congr 1; funext a; split
      · rfl
      · exact place_congr rfl fun d hda => hε d (hO.not_plus (a := a) hda)

/-! ## all_reduce -/

def ofLevel (w : World A D L) (l : L) (ds : List D) : List D := ds.filter (· ∈ w.digits l)
def notOfLevel (w : World A D L) (l : L) (ds : List D) : List D := ds.filter (· ∉ w.digits l)

/-- AR2: `+chip +node` with `group=chip` becomes `+node`. -/
def allReduceType (w : World A D L) (T : Ty A D) (l : L) : Ty A D := ⟨T.axes, notOfLevel w l T.plus⟩

/-- The group of a device: those that differ from it only in the `+` digits of the level, so with `+chip.a ^chip.b` 3 of 6 chips. -/
def allReducePieces (w : World A D L) (T : Ty A D) (l : L) (t : Pieces A D R) : Pieces A D R :=
  fun δ i => sumOver w.count (ofLevel w l T.plus) (fun ε => t ε i) δ

theorem level_perm (l : L) (ds : List D) : ds.Perm (notOfLevel w l ds ++ ofLevel w l ds) := by
  induction ds with
  | nil => exact .nil
  | cons d ds ih =>
    simp only [notOfLevel, ofLevel, List.filter_cons, decide_not] at ih ⊢
    by_cases h : d ∈ w.digits l <;> simp only [h, decide_true, decide_false, Bool.not_true, Bool.not_false, ite_true, ite_eq_right, Bool.false_eq_true, not_false_eq_true]
    · exact (ih.cons d).trans List.perm_middle.symm
    · exact ih.cons d

/-- **all_reduce** (AR1, AR2, AR3), without stages. AR1 is not needed: with nothing to reduce, nothing would change. -/
theorem allReduce_sound {T : Ty A D} {v : Val A R} {t : Pieces A D R} (l : L) (h : Represents w T v t) :
    Represents w (allReduceType w T l) v (allReducePieces w T l t) where
  only := h.only
  same δ ε hδ hε hd i hi := by
    refine sumOver_start (fun d => d ∈ T.digits) hδ hε ?_ fun δ' ε' hδ' hε' hs => h.same δ' ε' hδ' hε' hs i hi
    intro d hdT hn
    rcases List.mem_append.1 hdT with hx | hx
    · exact hd d (List.mem_append_left _ hx)
    · refine hd d (List.mem_append_right _ ?_)
      simp only [ofLevel, notOfLevel, allReduceType, List.mem_filter, decide_eq_true_eq] at hn ⊢
      exact ⟨hx, fun hl => hn ⟨hx, hl⟩⟩
  sum δ hδ i hi := by
    have := h.sum δ hδ i hi
    rw [sumOver_perm (level_perm (w := w) l T.plus), sumOver_append] at this
    exact this

/-! ## all_gather -/

/-- AG2: `{ffn/(node·chip)} +pod` with `group=chip` becomes `{ffn/node} +pod`. -/
def allGatherType (w : World A D L) (T : Ty A D) (l : L) (a : A) : Ty A D :=
  ⟨T.axes.map fun x => if x.1 = a then (a, notOfLevel w l x.2) else x, T.plus⟩

/-- The digits that are gathered, in the order of the `split` line. They number the devices of the group (SPEC 3.4). -/
def groupDigits (w : World A D L) (T : Ty A D) (l : L) (a : A) : List D := (w.digits l).filter (· ∈ T.split a)

/-- AG4 and AG5: `order[k]` is the number in the group of the device that holds piece `k`. The type numbers the pieces and the `split`
line the devices, so for `/(chip.b·chip.a)` with `split chip = chip.a:3 × chip.b:2` it is `[0, 2, 4, 1, 3, 5]`. -/
def rightOrder (w : World A D L) (T : Ty A D) (l : L) (a : A) : List Nat :=
  let gathered := ofLevel w l (T.split a)
  (List.range (w.prod gathered)).map fun k => w.piece (groupDigits w T l a) (w.holder gathered k fun _ => 0)

/-- As piece `k`, a device takes what device `order[k]` of its group holds, also if `order` is wrong. -/
def allGatherPieces (w : World A D L) (T : Ty A D) (l : L) (a : A) (order : List Nat) (t : Pieces A D R) : Pieces A D R :=
  fun δ i =>
    let c := w.cells a (T.split a)
    t (w.holder (groupDigits w T l a) (order.getD (i a / c) 0) δ) (upd i a (i a % c))

theorem splitIn_gather (T : Ty A D) (l : L) (a b : A) :
    (allGatherType w T l a).split b = if b = a then notOfLevel w l (T.split a) else T.split b := by
  show splitIn (T.axes.map _) b = _
  simp only [Ty.split]
  induction T.axes with
  | nil => simp [splitIn, notOfLevel]
  | cons x r ih =>
    obtain ⟨c, ds⟩ := x
    simp only [List.map_cons]
    by_cases hc : c = a
    · subst hc; simp only [ite_true, splitIn, ih]; by_cases hb : b = c <;> simp [hb]
    · simp only [hc, ite_false, splitIn, ih]
      by_cases hb : b = c
      · subst hb; simp [hc]
      · by_cases hba : b = a <;> simp [hb, hba, Ne.symm hc]

/-- With the right order, the device that is asked for piece `k` is the one that holds it. -/
theorem holder_rightOrder {T : Ty A D} (l : L) (a : A) {k : Nat} (hk : k < w.prod (ofLevel w l (T.split a)))
    {δ : Dev D} (hδ : w.IsDev δ) :
    w.holder (groupDigits w T l a) ((rightOrder w T l a).getD k 0) δ = w.holder (ofLevel w l (T.split a)) k δ := by
  have zero : w.IsDev fun _ => 0 := fun d => Nat.lt_of_le_of_lt (Nat.zero_le _) (hδ d)
  have e : (rightOrder w T l a).getD k 0 = w.piece (groupDigits w T l a) (w.holder (ofLevel w l (T.split a)) k fun _ => 0) := by
    simp [rightOrder, List.getD, hk]
  have mem : ∀ d, d ∈ groupDigits w T l a ↔ d ∈ ofLevel w l (T.split a) := by
    intro d; simp only [groupDigits, ofLevel, List.mem_filter, decide_eq_true_eq]; exact And.comm
  rw [e]; funext d
  by_cases hd : d ∈ ofLevel w l (T.split a)
  · rw [w.holder_piece (ds := groupDigits w T l a) ((w.digits_nodup l).filter _) (w.holder_isDev hk zero) δ ((mem d).2 hd)]
    exact w.holder_start hd k _ _
  · rw [w.holder_other hd, w.holder_other fun h => hd ((mem d).1 h)]

/-- **all_gather** (AG1 – AG5). `last` is AG3: the digits that are gathered are the last ones. -/
theorem allGather_sound {T : Ty A D} {v : Val A R} {t : Pieces A D R} (hT : T.Ok w) (l : L) (a : A) (ha : a ∈ T.names)
    (last : T.split a = notOfLevel w l (T.split a) ++ ofLevel w l (T.split a)) (h : Represents w T v t) :
    Represents w (allGatherType w T l a) v (allGatherPieces w T l a (rightOrder w T l a) t) := by
  have names : (allGatherType w T l a).names = T.names := by
    simp only [allGatherType, Ty.names, List.map_map]
    refine List.map_congr_left fun x _ => ?_
    simp only [Function.comp]; split <;> simp_all
  have sa : (allGatherType w T l a).split a = notOfLevel w l (T.split a) := by rw [splitIn_gather, ite_eq_left rfl]
  have sb : ∀ b, b ≠ a → (allGatherType w T l a).split b = T.split b := fun b hb => by rw [splitIn_gather, ite_eq_right hb]
  -- a device of the result has as many cells as all pieces that it gathers
  have many : w.cells a (notOfLevel w l (T.split a)) = w.prod (ofLevel w l (T.split a)) * w.cells a (T.split a) := by
    obtain ⟨c, hc⟩ := hT.dvd a
    have hp := congrArg w.prod last
    rw [w.prod_append] at hp
    simp only [World.cells]
    rw [hc, hp]
    by_cases h1 : w.prod (notOfLevel w l (T.split a)) = 0
    · simp [h1]
    by_cases h2 : w.prod (ofLevel w l (T.split a)) = 0
    · simp [h2]
    rw [Nat.mul_div_cancel_left _ (Nat.mul_pos (Nat.pos_of_ne_zero h1) (Nat.pos_of_ne_zero h2)), Nat.mul_assoc,
      Nat.mul_div_cancel_left _ (Nat.pos_of_ne_zero h1)]
  have key : ∀ i, InPiece w (allGatherType w T l a) i →
      i a / w.cells a (T.split a) < w.prod (ofLevel w l (T.split a)) ∧ InPiece w T (upd i a (i a % w.cells a (T.split a))) := by
    intro i hi
    have hia := hi a (by rw [names]; exact ha)
    rw [sa, many] at hia
    have pos : 0 < w.cells a (T.split a) := Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.mul_zero] at hia; omega
    refine ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hia), fun b hb => ?_⟩
    by_cases e : b = a
    · subst e; rw [upd_same]; exact Nat.mod_lt _ pos
    · rw [upd_other _ _ e, ← sb b e]; exact hi b (by rw [names]; exact hb)
  have gone : ∀ d, d ∈ ofLevel w l (T.split a) → d ∈ T.split a := fun d hd => (List.mem_filter.1 hd).1
  constructor
  · intro i j hij; exact h.only i j fun b hb => hij b (by rw [names]; exact hb)
  · intro δ ε hδ hε hd i hi
    have ⟨hk, hj⟩ := key i hi
    simp only [allGatherPieces]
    rw [holder_rightOrder l a hk hδ, holder_rightOrder l a hk hε]
    refine h.same _ _ (w.holder_isDev hk hδ) (w.holder_isDev hk hε) ?_ _ hj
    intro d hdT
    by_cases hg : d ∈ ofLevel w l (T.split a)
    · exact w.holder_start hg _ _ _
    · rw [w.holder_other hg, w.holder_other hg]
      refine hT.each_digit (P := fun d => d ∉ ofLevel w l (T.split a) → δ d = ε d) ?_ ?_ d hdT hg
      · intro b _ e he hg
        refine hd e (Ty.mem_digits_of_split (a := b) ?_)
        by_cases hb : b = a
        · subst hb; rw [sa]; rw [last] at he; exact (List.mem_append.1 he).resolve_right hg
        · rw [sb b hb]; exact he
      · intro e he _; exact hd e (Ty.mem_digits_of_plus (T := allGatherType w T l a) he)
  · intro δ hδ i hi
    have ⟨hk, hj⟩ := key i hi
    rw [sumOver_congr_below hδ (g := fun ε => t (w.holder (ofLevel w l (T.split a)) (i a / w.cells a (T.split a)) ε) (upd i a (i a % w.cells a (T.split a))))
      fun ε hε _ => by simp only [allGatherPieces]; rw [holder_rightOrder l a hk hε]]
    rw [show (allGatherType w T l a).plus = T.plus from rfl,
      sumOver_shift (f := fun ε => t ε (upd i a (i a % w.cells a (T.split a)))) (w.holder (ofLevel w l (T.split a)) (i a / w.cells a (T.split a))),
      h.sum _ (w.holder_isDev hk hδ) _ hj]
    · refine h.only _ _ fun b hb => ?_
      simp only [place]
      by_cases e : b = a
      · subst e
        rw [sa, upd_same, many]
        have hn : (notOfLevel w l (T.split b) ++ ofLevel w l (T.split b)).Nodup := by rw [← last]; exact hT.split_nodup b
        have hp : w.piece (T.split b) (w.holder (ofLevel w l (T.split b)) (i b / w.cells b (T.split b)) δ)
            = w.piece (notOfLevel w l (T.split b)) δ * w.prod (ofLevel w l (T.split b)) + i b / w.cells b (T.split b) := by
          conv => lhs; arg 2; rw [last]
          rw [w.piece_append, w.piece_holder (List.nodup_append.1 hn).2.1 hk]
          congr 2
          exact w.piece_congr fun d hd => w.holder_other (fun hg => (List.nodup_append.1 hn).2.2 d hd d hg rfl) _ _
        rw [hp, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (i b / _), Nat.div_add_mod]
      · rw [upd_other _ _ e, sb b e, w.piece_congr fun d hd => w.holder_other (fun hg => hT.disjoint e hd (gone d hg)) _ _]
    · intro ε d x hd
      have hng : d ∉ ofLevel w l (T.split a) := fun hg => hT.not_plus (gone d hg) hd
      funext e
      by_cases he : e ∈ ofLevel w l (T.split a)
      · rw [upd_other _ _ (by grind)]; exact w.holder_start he _ _ _
      · rw [w.holder_other he]; simp only [upd]; split
        · rfl
        · rw [w.holder_other he]

/-! ## The type that the line says -/

/-- The written type of a result must be the one of the rules. The order of the `+` has no meaning. -/
theorem written_sound {T : Ty A D} {written : Ty A D} {v : Val A R} {t : Pieces A D R} (ha : T.axes = written.axes)
    (hp : T.plus.Perm written.plus) (h : Represents w T v t) : Represents w written v t := by
  obtain ⟨axes, plus⟩ := written
  subst ha
  exact ⟨h.only, fun δ ε hδ hε hd => h.same δ ε hδ hε fun d hx => hd d (by
      rcases List.mem_append.1 hx with hx | hx
      · exact List.mem_append_left _ hx
      · exact List.mem_append_right _ (hp.mem_iff.1 hx)),
    fun δ hδ i hi => by rw [← sumOver_perm hp]; exact h.sum δ hδ i hi⟩

end Moonlet
