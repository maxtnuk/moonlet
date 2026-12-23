/-!
# Sums over named numbers

A device is a tuple of digits, and a cell is a tuple of indices. Both are functions from names to numbers here, so one kind of sum
is enough: `sumOver n names f p` adds `f` over all ways to change the numbers of `names` in `p`, each below its bound `n`.
Nothing here knows about types or instructions.
-/

namespace Moonlet

open Lean.Grind (CommRing)

variable {N M R : Type} [DecidableEq N] [DecidableEq M] [CommRing R]

/-- `p` with the number of `n` changed to `i`. -/
def upd {V : Type} (p : N → V) (n : N) (i : V) : N → V := fun m => if m = n then i else p m

/-- f 0 + f 1 + … + f (n-1) -/
def sumTo : Nat → (Nat → R) → R
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- The sum of `f` over all numbers of `names`, each below its bound. The other numbers are those of `p`. -/
def sumOver (bound : N → Nat) : List N → ((N → Nat) → R) → (N → Nat) → R
  | [], f, p => f p
  | n :: ns, f, p => sumTo (bound n) fun i => sumOver bound ns f (upd p n i)

/-- Every number is below its bound. -/
def Below (bound : N → Nat) (p : N → Nat) : Prop := ∀ n, p n < bound n

/-! ## One number -/

theorem sumTo_congr {f g : Nat → R} : ∀ {n}, (∀ i, i < n → f i = g i) → sumTo n f = sumTo n g
  | 0, _ => rfl
  | n + 1, h => by
    simp only [sumTo]
    rw [sumTo_congr fun i hi => h i (by omega), h n (by omega)]

theorem sumTo_zero : ∀ n, sumTo n (fun _ => (0 : R)) = 0
  | 0 => rfl
  | n + 1 => by simp only [sumTo]; rw [sumTo_zero n]; grind

theorem sumTo_add (f g : Nat → R) : ∀ n, sumTo n (fun i => f i + g i) = sumTo n f + sumTo n g
  | 0 => by simp only [sumTo]; grind
  | n + 1 => by simp only [sumTo]; rw [sumTo_add f g n]; grind

theorem sumTo_mul_left (c : R) (f : Nat → R) : ∀ n, sumTo n (fun i => c * f i) = c * sumTo n f
  | 0 => by simp only [sumTo]; grind
  | n + 1 => by simp only [sumTo]; rw [sumTo_mul_left c f n]; grind

theorem sumTo_mul_right (c : R) (f : Nat → R) : ∀ n, sumTo n (fun i => f i * c) = sumTo n f * c
  | 0 => by simp only [sumTo]; grind
  | n + 1 => by simp only [sumTo]; rw [sumTo_mul_right c f n]; grind

theorem sumTo_comm (f : Nat → Nat → R) (m : Nat) :
    ∀ n, sumTo n (fun i => sumTo m fun j => f i j) = sumTo m fun j => sumTo n fun i => f i j
  | 0 => by simp only [sumTo]; rw [sumTo_zero]
  | n + 1 => by simp only [sumTo]; rw [sumTo_comm f m n, sumTo_add]

theorem sumTo_append (f : Nat → R) (m : Nat) : ∀ n, sumTo (m + n) f = sumTo m f + sumTo n fun i => f (m + i)
  | 0 => by simp only [sumTo, Nat.add_zero]; grind
  | n + 1 => by rw [← Nat.add_assoc]; simp only [sumTo]; rw [sumTo_append f m n]; grind

/-- Adding `m` pieces of `n` cells each is adding all `m * n` cells. -/
theorem sumTo_pieces (f : Nat → R) (n : Nat) : ∀ m, sumTo m (fun i => sumTo n fun j => f (i * n + j)) = sumTo (m * n) f
  | 0 => by simp only [sumTo, Nat.zero_mul]
  | m + 1 => by simp only [sumTo]; rw [sumTo_pieces f n m, Nat.succ_mul, sumTo_append]

/-! ## Several names -/

theorem upd_same {V : Type} (p : N → V) (n : N) (i : V) : upd p n i n = i := by simp [upd]

theorem upd_other {V : Type} (p : N → V) {n m : N} (i : V) (h : m ≠ n) : upd p n i m = p m := by simp [upd, h]

theorem upd_comm {V : Type} (p : N → V) {n m : N} (i j : V) (h : n ≠ m) : upd (upd p n i) m j = upd (upd p m j) n i := by
  funext k; simp only [upd]; grind

theorem Below.upd {bound p : N → Nat} (h : Below bound p) {n i} (hi : i < bound n) : Below bound (upd p n i) := by
  intro m; simp only [Moonlet.upd]; split <;> simp_all [h m]

/-- Only the points that the sum visits matter: they differ from `p` in `ns` only, and there they are below the bounds. -/
theorem sumOver_congr {bound : N → Nat} {f g : (N → Nat) → R} : ∀ {ns : List N} {p : N → Nat},
    (∀ q, (∀ n, n ∉ ns → q n = p n) → (∀ n, n ∈ ns → q n < bound n) → f q = g q) → sumOver bound ns f p = sumOver bound ns g p
  | [], p, h => h p (fun _ _ => rfl) (by simp)
  | n :: ns, p, h => by
    simp only [sumOver]
    refine sumTo_congr fun i hi => sumOver_congr fun q hq hb => h q ?_ ?_
    · intro m hm
      rw [hq m (by grind), upd_other _ _ (by grind)]
    · intro m hm
      by_cases hin : m ∈ ns
      · exact hb m hin
      · have : m = n := by grind
        subst this
        rw [hq m hin, upd_same]; exact hi

/-- The same, for a point that is itself below the bounds. -/
theorem sumOver_congr_below {bound : N → Nat} {f g : (N → Nat) → R} {ns : List N} {p : N → Nat} (hp : Below bound p)
    (h : ∀ q, Below bound q → (∀ n, n ∉ ns → q n = p n) → f q = g q) : sumOver bound ns f p = sumOver bound ns g p :=
  sumOver_congr fun q hq hb => h q (fun n => by by_cases hn : n ∈ ns; exact hb n hn; rw [hq n hn]; exact hp n) hq

/-- Two starting points give the same sum if `f` cannot tell apart what it sees from them. -/
theorem sumOver_start {bound : N → Nat} {f : (N → Nat) → R} (S : N → Prop) : ∀ {ns : List N} {p q : N → Nat},
    Below bound p → Below bound q → (∀ n, S n → n ∉ ns → p n = q n) →
    (∀ p' q', Below bound p' → Below bound q' → (∀ n, S n → p' n = q' n) → f p' = f q') →
    sumOver bound ns f p = sumOver bound ns f q
  | [], p, q, hp, hq, h, hf => hf p q hp hq fun n hn => h n hn (by simp)
  | m :: ns, p, q, hp, hq, h, hf => by
    simp only [sumOver]
    refine sumTo_congr fun i hi => sumOver_start S (hp.upd hi) (hq.upd hi) ?_ hf
    intro n hn hnot
    simp only [upd]
    split
    · rfl
    · exact h n hn (by grind)

/-- The same without bounds, for functions that cannot tell apart points that agree on `S`. -/
theorem sumOver_rel {bound : N → Nat} {f : (N → Nat) → R} (S : N → Prop) : ∀ {ns : List N} {p q : N → Nat},
    (∀ n, S n → n ∉ ns → p n = q n) → (∀ p' q', (∀ n, S n → p' n = q' n) → f p' = f q') → sumOver bound ns f p = sumOver bound ns f q
  | [], p, q, h, hf => hf p q fun n hn => h n hn (by simp)
  | m :: ns, p, q, h, hf => by
    simp only [sumOver]
    refine sumTo_congr fun i _ => sumOver_rel S (fun n hn hnot => ?_) hf
    simp only [upd]; split
    · rfl
    · exact h n hn (by grind)

theorem sumOver_bound {b b' : N → Nat} {f : (N → Nat) → R} : ∀ {ns : List N} {p}, (∀ n ∈ ns, b n = b' n) → sumOver b ns f p = sumOver b' ns f p
  | [], _, _ => rfl
  | n :: ns, p, h => by
    simp only [sumOver]; rw [h n (by simp)]
    exact sumTo_congr fun i _ => sumOver_bound fun m hm => h m (by simp [hm])

theorem sumOver_append {bound : N → Nat} {f : (N → Nat) → R} : ∀ {ns ms : List N} {p},
    sumOver bound (ns ++ ms) f p = sumOver bound ns (sumOver bound ms f) p
  | [], _, _ => rfl
  | n :: ns, ms, p => by
    simp only [List.cons_append, sumOver]
    exact sumTo_congr fun i _ => sumOver_append

theorem sumOver_add {bound : N → Nat} {f g : (N → Nat) → R} : ∀ {ns : List N} {p},
    sumOver bound ns (fun q => f q + g q) p = sumOver bound ns f p + sumOver bound ns g p
  | [], _ => rfl
  | n :: ns, p => by
    simp only [sumOver]
    rw [sumTo_congr fun i _ => sumOver_add, sumTo_add]

theorem sumOver_mul_left {bound : N → Nat} (c : R) {f : (N → Nat) → R} : ∀ {ns : List N} {p},
    sumOver bound ns (fun q => c * f q) p = c * sumOver bound ns f p
  | [], _ => rfl
  | n :: ns, p => by
    simp only [sumOver]
    rw [sumTo_congr fun i _ => sumOver_mul_left c, sumTo_mul_left]

theorem sumOver_mul_right {bound : N → Nat} (c : R) {f : (N → Nat) → R} : ∀ {ns : List N} {p},
    sumOver bound ns (fun q => f q * c) p = sumOver bound ns f p * c
  | [], _ => rfl
  | n :: ns, p => by
    simp only [sumOver]
    rw [sumTo_congr fun i _ => sumOver_mul_right c, sumTo_mul_right]

theorem sumTo_sumOver_comm {bound : N → Nat} (f : Nat → (N → Nat) → R) (n : Nat) : ∀ {ns : List N} {p},
    sumTo n (fun i => sumOver bound ns (f i) p) = sumOver bound ns (fun q => sumTo n fun i => f i q) p
  | [], _ => rfl
  | m :: ns, p => by
    simp only [sumOver]
    rw [sumTo_comm]
    exact sumTo_congr fun j _ => sumTo_sumOver_comm f n

/-- Sums over the devices and over the cells can be exchanged. -/
theorem sumOver_comm {b : N → Nat} {c : M → Nat} (f : (N → Nat) → (M → Nat) → R) {ms : List M} {q} : ∀ {ns : List N} {p},
    sumOver b ns (fun p' => sumOver c ms (f p') q) p = sumOver c ms (fun q' => sumOver b ns (fun p' => f p' q') p) q
  | [], _ => rfl
  | n :: ns, p => by
    simp only [sumOver]
    rw [sumTo_congr fun i _ => sumOver_comm f, sumTo_sumOver_comm]

/-- The order in which the names are summed does not matter. -/
theorem sumOver_perm {bound : N → Nat} {f : (N → Nat) → R} {ns ms : List N} (h : ns.Perm ms) :
    ∀ p, sumOver bound ns f p = sumOver bound ms f p := by
  induction h with
  | nil => intro p; rfl
  | cons n _ ih => intro p; simp only [sumOver]; exact sumTo_congr fun i _ => ih _
  | swap n m ns =>
    intro p
    by_cases e : n = m
    · subst e; rfl
    · simp only [sumOver]
      rw [sumTo_comm]
      exact sumTo_congr fun i _ => sumTo_congr fun j _ => by rw [upd_comm p _ _ (Ne.symm e)]
  | trans _ _ h1 h2 => intro p; rw [h1, h2]

/-- A change of the starting point that does not touch the names of the sum can be made before or after. -/
theorem sumOver_shift {bound : N → Nat} {f : (N → Nat) → R} (g : (N → Nat) → (N → Nat)) : ∀ {ns : List N} {p},
    (∀ q n i, n ∈ ns → g (upd q n i) = upd (g q) n i) →
    sumOver bound ns (fun q => f (g q)) p = sumOver bound ns f (g p)
  | [], _, _ => rfl
  | n :: ns, p, h => by
    simp only [sumOver]
    refine sumTo_congr fun i _ => ?_
    rw [sumOver_shift g fun q m j hm => h q m j (by grind), h p n i (by simp)]

end Moonlet
