module

@[expose] public section

namespace PeriodicMerge

/-- Periodic compare-exchange gate on column `u` with stride `s`. -/
structure PGate where
  u : Nat
  s : Nat
  deriving DecidableEq, Repr

def PGate.WellFormed (g : Nat) (gt : PGate) : Prop := gt.u < g ∧ 0 < gt.s
def PGate.delta (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) / g

/-- Instantiates one periodic gate across `R` rows of period `g`, omitting out-of-bounds wires. -/
def instantiateOne (g R : Nat) (gt : PGate) : List (Nat × Nat) :=
  (List.range R).filterMap fun k =>
    let a := gt.u + k * g; let b := a + gt.s
    if b < g * R then some (a, b) else none

/-- Instantiates a list of periodic gates across `R` rows of period `g`. -/
def instantiate (g R : Nat) (net : List PGate) : List (Nat × Nat) := net.flatMap (instantiateOne g R)

theorem div_mod_mul_add {g q r : Nat} (hg : 0 < g) (hr : r < g) :
    (q * g + r) / g = q ∧ (q * g + r) % g = r := by
  rw [Nat.mul_comm q g]
  exact ⟨by rw [Nat.mul_add_div hg, Nat.div_eq_of_lt hr, Nat.add_zero],
         by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr]⟩

theorem range_filterMap_band {α} (N lo hi : Nat) (P : Nat → Prop) [DecidablePred P]
    (f : Nat → α) (hlo : lo ≤ hi) (hhi : hi ≤ N) (hP : ∀ k, k < N → (P k ↔ lo ≤ k ∧ k < hi)) :
    (List.range N).filterMap (fun k => if P k then some (f k) else none) =
      (List.range (hi - lo)).map fun j => f (lo + j) := by
  induction N generalizing lo hi with
  | zero => simp [show hi - lo = 0 by omega]
  | succ m ih =>
    rw [List.range_succ, List.filterMap_append]; simp only [List.filterMap_cons, List.filterMap_nil]
    by_cases hm : hi ≤ m
    · simp [show ¬ P m by rw [hP m (by omega)]; omega, ih lo hi hlo hm fun k hk => hP k (by omega)]
    · have hmeq : hi = m + 1 := by omega
      subst hmeq
      by_cases hlm : lo ≤ m
      · rw [show m + 1 - lo = (m - lo) + 1 by omega, List.range_succ, List.map_append, List.map_cons,
            List.map_nil, show lo + (m - lo) = m by omega,
            ← ih lo m hlm (Nat.le_refl m) fun k hk => by rw [hP k (by omega)]; omega]
        simp [(hP m (by omega)).mpr ⟨hlm, by omega⟩]
      · simp [show m + 1 - lo = 0 by omega, show ¬ P m by rw [hP m (by omega)]; omega,
              ih m m (Nat.le_refl m) (Nat.le_refl m) fun k hk => by rw [hP k (by omega)]; omega]

theorem gate_lt_rows_iff (g R k : Nat) (hg : 0 < g) (gt : PGate) :
    gt.u + k * g + gt.s < g * R ↔ gt.delta g + k < R := by
  unfold PGate.delta
  rw [show gt.u + k * g + gt.s = gt.u + gt.s + k * g by omega,
      Nat.mul_comm g R, ← Nat.div_lt_iff_lt_mul hg, Nat.add_mul_div_right _ _ hg]

theorem instantiateOne_eq_map (g R : Nat) (hg : 0 < g) (gt : PGate) :
    instantiateOne g R gt = (List.range (R - gt.delta g)).map fun k => (gt.u + k * g, gt.u + k * g + gt.s) := by
  unfold instantiateOne
  simpa using range_filterMap_band R 0 (R - gt.delta g)
    (fun k => gt.u + k * g + gt.s < g * R) (fun k => (gt.u + k * g, gt.u + k * g + gt.s))
    (Nat.zero_le _) (Nat.sub_le R _) (fun k _ => by rw [gate_lt_rows_iff g R k hg gt]; omega)

/-- Compare-exchange `(a, b)` on a Boolean array. -/
def applyCE (a b : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w = a then (v a && v b) else if w = b then (v a || v b) else v w

/-- Applies a sequence of compare-exchanges to a Boolean array. -/
def applyCEs : List (Nat × Nat) → (Nat → Bool) → (Nat → Bool)
  | [], v => v
  | (a, b) :: rest, v => applyCEs rest (applyCE a b v)

theorem applyCEs_append (xs ys : List (Nat × Nat)) (v : Nat → Bool) :
    applyCEs (xs ++ ys) v = applyCEs ys (applyCEs xs v) := by
  induction xs generalizing v with | nil => rfl | cons x xs ih => exact ih (applyCE x.1 x.2 v)

def applyPNet (g R : Nat) (net : List PGate) (v : Nat → Bool) : Nat → Bool :=
  applyCEs (instantiate g R net) v

theorem applyCEs_congr (W : Nat) (cs : List (Nat × Nat)) (u1 u2 : Nat → Bool)
    (hb : ∀ p ∈ cs, p.1 < W ∧ p.2 < W) (heq : ∀ w, w < W → u1 w = u2 w) :
    ∀ w, w < W → applyCEs cs u1 w = applyCEs cs u2 w := by
  induction cs generalizing u1 u2 with
  | nil => exact heq
  | cons p rest ih =>
    have hp := hb p (List.mem_cons_self ..)
    refine ih _ _ (fun q hq => hb q (List.mem_cons_of_mem _ hq)) fun w hw => ?_
    unfold applyCE; rw [heq p.1 hp.1, heq p.2 hp.2, heq w hw]

/-- Column-major 0-1 array of period `g` whose column `c` has `z c` leading zeros. -/
def ProfileInit (g : Nat) (z : Nat → Nat) : Nat → Bool := fun w => decide (z (w % g) ≤ w / g)

/-- Column zero-counts `z` on `[0, g)` are non-increasing, bounded by `R`, with span at most `d`. -/
def IsMonotoneProfile (g d R : Nat) (z : Nat → Nat) : Prop :=
  (∀ c1 c2, c1 ≤ c2 → c2 < g → z c2 ≤ z c1) ∧ (0 < g → z 0 ≤ R) ∧ (0 < g → z 0 ≤ z (g - 1) + d)

/-- `v` on `[0, W)` equals `0^Z 1^(W - Z)`. -/
def IsSortedWithZeros (W Z : Nat) (v : Nat → Bool) : Prop :=
  Z ≤ W ∧ ∀ w, w < W → v w = decide (Z ≤ w)

def sumRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumRange f n + f n

/-- Number of `false` entries of `v` on `[0, N)`. -/
def countZeros1D (N : Nat) (v : Nat → Bool) : Nat :=
  sumRange (fun i => if v i = false then 1 else 0) N

/-- `net` sorts every period-`g` monotone profile of span at most `d` for every row count `R`. -/
def ValidPeriodic (g d : Nat) (net : List PGate) : Prop :=
  ∀ R z, IsMonotoneProfile g d R z → IsSortedWithZeros (g * R) (sumRange z g) (applyPNet g R net (ProfileInit g z))

theorem sumRange_congr {f1 f2 : Nat → Nat} {n : Nat}
    (h : ∀ i, i < n → f1 i = f2 i) : sumRange f1 n = sumRange f2 n := by
  induction n with | zero => rfl | succ m ih => simp only [sumRange, ih fun i hi => h i (by omega), h m (by omega)]

theorem sumRange_mono (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i ≤ g i) : sumRange f n ≤ sumRange g n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih => have := ih fun i hi => h i (by omega); have := h m (by omega); simp only [sumRange]; omega

theorem sumRange_add (f1 f2 : Nat → Nat) (n : Nat) :
    sumRange (fun i => f1 i + f2 i) n = sumRange f1 n + sumRange f2 n := by
  induction n with | zero => rfl | succ m ih => simp only [sumRange, ih]; omega

theorem sumRange_const (c n : Nat) : sumRange (fun _ => c) n = n * c := by
  induction n with | zero => simp [sumRange] | succ m ih => simp [sumRange, ih, Nat.succ_mul]

theorem countZeros1D_le (N : Nat) (v : Nat → Bool) : countZeros1D N v ≤ N := by
  unfold countZeros1D
  have h := sumRange_mono (fun i => if v i = false then 1 else 0) (fun _ => 1) N (fun _ _ => by split <;> omega)
  simpa [sumRange_const] using h

theorem sumRange_le_mul_of_mono (g d R : Nat) (hg : 0 < g) (z : Nat → Nat) (hz : IsMonotoneProfile g d R z) :
    sumRange z g ≤ g * R := by
  rw [← sumRange_const R g]
  exact sumRange_mono z _ g fun c hc => Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.1 hg)

/-- Pads `v` on `[0, N)` with `kTop` leading zeros and trailing ones. -/
def padVec (N kTop : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w < kTop then false else if w < kTop + N then v (w - kTop) else true

/-- Restricts and shifts a comparator network to wires in `[kTop, hi)`. -/
def pruneDoubleSided (kTop hi : Nat) (net : List (Nat × Nat)) : List (Nat × Nat) :=
  net.filterMap fun p => if kTop ≤ p.1 ∧ p.2 < hi then some (p.1 - kTop, p.2 - kTop) else none

theorem doubleSidedPad_comm (N kTop : Nat) (net : List (Nat × Nat))
    (hstd : ∀ p ∈ net, p.1 < p.2) (v : Nat → Bool) :
    applyCEs net (padVec N kTop v) = padVec N kTop (applyCEs (pruneDoubleSided kTop (kTop + N) net) v) := by
  induction net generalizing v with
  | nil => rfl
  | cons p rest ih =>
    have hp := hstd p (List.mem_cons_self ..); have hrest := fun q hq => hstd q (List.mem_cons_of_mem _ hq)
    simp only [applyCEs, pruneDoubleSided, List.filterMap_cons]
    by_cases hmid : kTop ≤ p.1 ∧ p.2 < kTop + N
    · simp only [hmid, and_self, ↓reduceIte, applyCEs]
      have hstep : applyCE p.1 p.2 (padVec N kTop v) = padVec N kTop (applyCE (p.1 - kTop) (p.2 - kTop) v) := by
        funext w; unfold applyCE padVec; grind
      rw [hstep]; exact ih hrest _
    · simp only [hmid, ↓reduceIte]
      have hstep : applyCE p.1 p.2 (padVec N kTop v) = padVec N kTop v := by
        funext w; unfold applyCE padVec; grind
      rw [hstep]; exact ih hrest v

end PeriodicMerge
