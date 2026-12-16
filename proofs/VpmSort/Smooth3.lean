module

public import PeriodicMerge
public import VerticalTransposeSort
public import VpmSort.Eval
public import VpmSort.Kernels
public import VpmSort.Merge
public import VpmSort.Smooth3Cert

@[expose] public section

namespace VpmSort

open PeriodicMerge
open VerticalTransposeSort

def step3 (s : Nat) (v : Nat → Bool) : Nat → Bool := fun i =>
  if i < s then let a := v i; let b := v (i + s); let c := v (i + 2 * s); (a && b) && ((a || b) && c)
  else if i < 2 * s then let j := i - s; let a := v j; let b := v (j + s); let c := v (j + 2 * s); (a && b) || ((a || b) && c)
  else if i < 3 * s then let j := i - 2 * s; let a := v j; let b := v (j + s); let c := v (j + 2 * s); (a || b) || c
  else v i

def clean3xPow2 (m : Nat) (v : Nat → Bool) : Nat → Bool :=
  let s := 2 ^ m; let u := step3 s v
  fun i => if i < s then bitonicClean m u i else if i < 2 * s then bitonicClean m (fun j => u (s + j)) (i - s)
           else if i < 3 * s then bitonicClean m (fun j => u (2 * s + j)) (i - 2 * s) else u i

private theorem mod_triple_perm (s r i : Nat) (hs : 0 < s) :
    let t := (i + r % s) % s; let a := (i + r) % (3 * s)
    let b := (i + s + r) % (3 * s); let c := (i + 2 * s + r) % (3 * s)
    (a = t ∧ b = t + s ∧ c = t + 2 * s) ∨ (a = t + s ∧ b = t + 2 * s ∧ c = t) ∨
    (a = t + 2 * s ∧ b = t ∧ c = t + s) := by
  have hm : (i + r) % (3 * s) < 3 * s := Nat.mod_lt _ (by omega)
  have hts : (i + r % s) % s = ((i + r) % (3 * s)) % s := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mod_mod_of_dvd _ ⟨3, Nat.mul_comm 3 s⟩]
  have hb : (i + s + r) % (3 * s) = if (i + r) % (3 * s) + s < 3 * s then (i + r) % (3 * s) + s else (i + r) % (3 * s) + s - 3 * s := by
    rw [show i + s + r = (i + r) + s by omega, Nat.add_mod, Nat.mod_eq_of_lt (show s < 3 * s by omega)]
    split
    · exact Nat.mod_eq_of_lt ‹_›
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  have hc : (i + 2 * s + r) % (3 * s) = if (i + r) % (3 * s) + 2 * s < 3 * s then (i + r) % (3 * s) + 2 * s else (i + r) % (3 * s) + 2 * s - 3 * s := by
    rw [show i + 2 * s + r = (i + r) + 2 * s by omega, Nat.add_mod, Nat.mod_eq_of_lt (show 2 * s < 3 * s by omega)]
    split
    · exact Nat.mod_eq_of_lt ‹_›
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  dsimp only; rw [hts, hb, hc]; generalize (i + r) % (3 * s) = x at hm ⊢
  by_cases h1 : x < s
  · left; rw [Nat.mod_eq_of_lt h1]; split <;> split <;> omega
  · by_cases h2 : x < 2 * s
    · right; left; rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; split <;> split <;> omega
    · right; right
      have hmod : x % s = x - 2 * s := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; omega
      rw [hmod]; split <;> split <;> omega

private theorem step3_cyclic (s r w j : Nat) (_hw : w ≤ 3 * s) (hj : j < s) :
    step3 s (cyclic01 (3 * s) r w) j = cyclic01 s (r % s) (w - 2 * s) j ∧
    step3 s (cyclic01 (3 * s) r w) (s + j) = cyclic01 s (r % s) (min (w - s) s) j ∧
    step3 s (cyclic01 (3 * s) r w) (2 * s + j) = cyclic01 s (r % s) (min w s) j := by
  have hperm := mod_triple_perm s r j (by omega)
  have ht : (j + r % s) % s < s := Nat.mod_lt _ (by omega)
  simp only [step3, hj, show ¬(s + j < s) by omega, show s + j < 2 * s by omega,
    show s + j - s = j by omega, show ¬(2 * s + j < s) by omega,
    show ¬(2 * s + j < 2 * s) by omega, show 2 * s + j < 3 * s by omega,
    show 2 * s + j - 2 * s = j by omega, ↓reduceIte, cyclic01]
  rcases hperm with ⟨ha, hb, hc⟩ | ⟨ha, hb, hc⟩ | ⟨ha, hb, hc⟩ <;>
    rw [ha, hb, hc] <;> refine ⟨?_, ?_, ?_⟩ <;> grind

theorem clean3xPow2_congr (m : Nat) (u v : Nat → Bool)
    (h : ∀ i, i < 3 * 2 ^ m → u i = v i) (i : Nat) (hi : i < 3 * 2 ^ m) :
    clean3xPow2 m u i = clean3xPow2 m v i := by
  have hs : ∀ k, k < 3 * 2 ^ m → step3 (2 ^ m) u k = step3 (2 ^ m) v k := fun k hk => by
    unfold step3
    by_cases h1 : k < 2 ^ m
    · simp only [h1, ↓reduceIte, h k (by omega), h (k + 2 ^ m) (by omega), h (k + 2 * 2 ^ m) (by omega)]
    · by_cases h2 : k < 2 * 2 ^ m
      · simp only [h1, h2, ↓reduceIte, h (k - 2 ^ m) (by omega), h (k - 2 ^ m + 2 ^ m) (by omega), h (k - 2 ^ m + 2 * 2 ^ m) (by omega)]
      · simp only [h1, h2, hk, ↓reduceIte, h (k - 2 * 2 ^ m) (by omega), h (k - 2 * 2 ^ m + 2 ^ m) (by omega), h (k - 2 * 2 ^ m + 2 * 2 ^ m) (by omega)]
  unfold clean3xPow2
  by_cases h1 : i < 2 ^ m
  · simp only [h1, ↓reduceIte]; exact bitonicClean_congr m _ _ (fun k hk => hs k (by omega)) i h1
  · by_cases h2 : i < 2 * 2 ^ m
    · simp only [h1, h2, ↓reduceIte]; exact bitonicClean_congr m _ _ (fun k hk => hs (2 ^ m + k) (by omega)) (i - 2 ^ m) (by omega)
    · simp only [h1, h2, hi, ↓reduceIte]
      exact bitonicClean_congr m _ _ (fun k hk => hs (2 * 2 ^ m + k) (by omega)) (i - 2 * 2 ^ m) (by omega)

/-- Exact `3 * 2^m` Cyclic-Bitonic Clean Theorem: `clean3xPow2 m` sorts every cyclic-interval 0-1 sequence of length `3 * 2^m`. -/
theorem clean3xPow2_sorts (m r w : Nat) (hw : w ≤ 3 * 2 ^ m) (i : Nat) (hi : i < 3 * 2 ^ m) :
    clean3xPow2 m (cyclic01 (3 * 2 ^ m) r w) i = sorted01 (3 * 2 ^ m) w i := by
  unfold clean3xPow2
  by_cases h1 : i < 2 ^ m
  · simp only [h1, ↓reduceIte]
    rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) (r % 2 ^ m) (w - 2 * 2 ^ m)) (fun j hj => (step3_cyclic (2 ^ m) r w j hw hj).1) i h1,
        bitonicClean_sorts m (r % 2 ^ m) (w - 2 * 2 ^ m) (by omega) i h1]
    simp only [sorted01, decide_eq_decide]; omega
  · by_cases h2 : i < 2 * 2 ^ m
    · simp only [h1, h2, ↓reduceIte]
      rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) (r % 2 ^ m) (min (w - 2 ^ m) (2 ^ m))) (fun j hj => (step3_cyclic (2 ^ m) r w j hw hj).2.1) (i - 2 ^ m) (by omega),
          bitonicClean_sorts m (r % 2 ^ m) (min (w - 2 ^ m) (2 ^ m)) (Nat.min_le_right _ _) (i - 2 ^ m) (by omega)]
      simp only [sorted01, decide_eq_decide]; omega
    · simp only [h1, h2, hi, ↓reduceIte]
      rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) (r % 2 ^ m) (min w (2 ^ m))) (fun j hj => (step3_cyclic (2 ^ m) r w j hw hj).2.2) (i - 2 * 2 ^ m) (by omega),
          bitonicClean_sorts m (r % 2 ^ m) (min w (2 ^ m)) (Nat.min_le_right _ _) (i - 2 * 2 ^ m) (by omega)]
      simp only [sorted01, decide_eq_decide]; omega

/-- Recursive smooth-3 bitonic cleaner on `2^w * (3 * 2^m)` elements: `w` half-clean stages then `clean3xPow2 m`. -/
def bitonicClean3 (m : Nat) : Nat → (Nat → Bool) → (Nat → Bool)
  | 0,     v => clean3xPow2 m v
  | w + 1, v =>
    let h := 2 ^ w * (3 * 2 ^ m); let u := halfClean h v
    fun i => if i < h then bitonicClean3 m w u i
             else if i < 2 * h then bitonicClean3 m w (fun j => u (h + j)) (i - h) else u i

private theorem pow2_mul_succ (w c : Nat) : 2 ^ (w + 1) * c = 2 * (2 ^ w * c) := by
  rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]

theorem bitonicClean3_congr (m w : Nat) (u v : Nat → Bool)
    (h : ∀ i, i < 2 ^ w * (3 * 2 ^ m) → u i = v i) (i : Nat) (hi : i < 2 ^ w * (3 * 2 ^ m)) :
    bitonicClean3 m w u i = bitonicClean3 m w v i := by
  induction w generalizing u v i with
  | zero => exact clean3xPow2_congr m u v (by simpa using h) i (by simpa using hi)
  | succ w ih =>
    have hpow := pow2_mul_succ w (3 * 2 ^ m)
    have hhc : ∀ k, k < 2 * (2 ^ w * (3 * 2 ^ m)) → halfClean (2 ^ w * (3 * 2 ^ m)) u k = halfClean (2 ^ w * (3 * 2 ^ m)) v k := fun k hk => by
      unfold halfClean; by_cases h1 : k < 2 ^ w * (3 * 2 ^ m)
      · simp only [h1, ↓reduceIte, h k (by omega), h (k + 2 ^ w * (3 * 2 ^ m)) (by omega)]
      · simp only [h1, hk, ↓reduceIte, h (k - 2 ^ w * (3 * 2 ^ m)) (by omega), h k (by omega)]
    unfold bitonicClean3; dsimp only
    by_cases h1 : i < 2 ^ w * (3 * 2 ^ m)
    · simp only [h1, ↓reduceIte]; exact ih _ _ (fun k hk => hhc k (by omega)) i h1
    · simp only [h1, show i < 2 * (2 ^ w * (3 * 2 ^ m)) by omega, ↓reduceIte]
      exact ih _ _ (fun k hk => hhc (2 ^ w * (3 * 2 ^ m) + k) (by omega)) (i - 2 ^ w * (3 * 2 ^ m)) (by omega)

private theorem halfClean_cyclic_any (h s k j : Nat) (_hk : k ≤ 2 * h) (hj : j < h) :
    halfClean h (cyclic01 (2 * h) s k) j = cyclic01 h (s % h) (if k ≤ h then 0 else k - h) j ∧
    halfClean h (cyclic01 (2 * h) s k) (h + j) = cyclic01 h (s % h) (min k h) j := by
  have hm : (j + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  have hih : (j + h + s) % (2 * h) = if (j + s) % (2 * h) < h then (j + s) % (2 * h) + h else (j + s) % (2 * h) - h := by
    rw [show j + h + s = (j + s) + h by omega, Nat.add_mod, Nat.mod_eq_of_lt (show h < 2 * h by omega)]
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; omega
  have hmodh : (j + s % h) % h = ((j + s) % (2 * h)) % h := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm 2 h⟩]
  simp only [halfClean, hj, show ¬(h + j < h) by omega, show h + j < 2 * h by omega,
    show h + j - h = j by omega, ↓reduceIte, cyclic01, show h + j + s = j + h + s by omega, hih, hmodh]
  generalize (j + s) % (2 * h) = r at hm ⊢
  by_cases hr : r < h
  · rw [Nat.mod_eq_of_lt hr]; simp only [hr, ↓reduceIte]; constructor <;> grind
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; simp only [hr, ↓reduceIte]; constructor <;> grind

/-- `bitonicClean3 m w` sorts every cyclic-interval 0-1 sequence of length `2^w * (3 * 2^m)`. -/
theorem bitonicClean3_sorts (m w s k : Nat) (hk : k ≤ 2 ^ w * (3 * 2 ^ m)) (i : Nat) (hi : i < 2 ^ w * (3 * 2 ^ m)) :
    bitonicClean3 m w (cyclic01 (2 ^ w * (3 * 2 ^ m)) s k) i = sorted01 (2 ^ w * (3 * 2 ^ m)) k i := by
  induction w generalizing s k i with
  | zero => simpa [bitonicClean3] using clean3xPow2_sorts m s k (by simpa using hk) i (by simpa using hi)
  | succ w ih =>
    have hpow := pow2_mul_succ w (3 * 2 ^ m)
    unfold bitonicClean3; dsimp only
    by_cases h1 : i < 2 ^ w * (3 * 2 ^ m)
    · simp only [h1, ↓reduceIte]
      rw [bitonicClean3_congr m w _ (cyclic01 (2 ^ w * (3 * 2 ^ m)) (s % (2 ^ w * (3 * 2 ^ m))) (if k ≤ 2 ^ w * (3 * 2 ^ m) then 0 else k - 2 ^ w * (3 * 2 ^ m)))
            (fun j hj => by rw [hpow]; exact (halfClean_cyclic_any (2 ^ w * (3 * 2 ^ m)) s k j (by omega) hj).1) i h1,
          ih (s % (2 ^ w * (3 * 2 ^ m))) _ (by split <;> omega) i h1]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · simp only [h1, show i < 2 * (2 ^ w * (3 * 2 ^ m)) by omega, ↓reduceIte]
      rw [bitonicClean3_congr m w _ (cyclic01 (2 ^ w * (3 * 2 ^ m)) (s % (2 ^ w * (3 * 2 ^ m))) (min k (2 ^ w * (3 * 2 ^ m))))
            (fun j hj => by rw [hpow]; exact (halfClean_cyclic_any (2 ^ w * (3 * 2 ^ m)) s k j (by omega) hj).2) (i - 2 ^ w * (3 * 2 ^ m)) (by omega),
          ih (s % (2 ^ w * (3 * 2 ^ m))) _ (Nat.min_le_right _ _) (i - 2 ^ w * (3 * 2 ^ m)) (by omega)]
      simp only [sorted01, decide_eq_decide]; omega

/-- Recursive vertical-transpose merger on `2^w` sorted columns of length `3 * 2^m`. -/
def vtMergeCols3 (m : Nat) (revHi : Bool := false) : Nat → (Nat → Nat → Bool) → (Nat → Bool)
  | 0,     cols => cols 0
  | w + 1, cols =>
    let len := 2 ^ w * (3 * 2 ^ m)
    let L := vtMergeCols3 m revHi w cols
    let R := vtMergeCols3 m revHi w (fun c => cols (2 ^ w + c))
    fun idx => if idx < len then bitonicClean3 m w (revPairLo len L R) idx
               else bitonicClean3 m w (if revHi then revPairHi len R L else revPairHi len L R) (idx - len)

private theorem sumWeights_le (M k : Nat) (ws : Nat → Nat) (h : ∀ c, c < k → ws c ≤ M) :
    sumWeights k ws ≤ k * M := by
  induction k with
  | zero => simp [sumWeights]
  | succ k ih =>
    have := ih (fun c hc => h c (by omega)); have := h k (by omega)
    simp only [sumWeights, Nat.succ_mul]; omega

private theorem sumWeights_add (a b : Nat) (ws : Nat → Nat) :
    sumWeights (a + b) ws = sumWeights a ws + sumWeights b (fun c => ws (a + c)) := by
  induction b with
  | zero => simp [sumWeights]
  | succ b ih => rw [Nat.add_succ, sumWeights, sumWeights, ih]; omega

/-- Smooth-3 Vertical Transpose Sort Theorem for all `w` and all `m` (`M = 3 * 2^m`). -/
theorem vtSort3_sorts (m w : Nat) (revHi : Bool) (cols : Nat → Nat → Bool) (ws : Nat → Nat)
    (hws : ∀ c, c < 2 ^ w → ws c ≤ 3 * 2 ^ m)
    (hcol : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ m → cols c i = sorted01 (3 * 2 ^ m) (ws c) i) :
    ∀ idx, idx < 2 ^ w * (3 * 2 ^ m) →
      vtMergeCols3 m revHi w cols idx = sorted01 (2 ^ w * (3 * 2 ^ m)) (sumWeights (2 ^ w) ws) idx := by
  induction w generalizing cols ws with
  | zero =>
    intro idx hidx; simp only [vtMergeCols3, Nat.pow_zero, Nat.one_mul, sumWeights, Nat.zero_add] at hidx ⊢
    exact hcol 0 idx (by omega) hidx
  | succ w ih =>
    have hpow : 2 ^ (w + 1) = 2 ^ w + 2 ^ w := by rw [Nat.pow_succ]; omega
    have htot := pow2_mul_succ w (3 * 2 ^ m)
    have hL := ih cols ws (fun c hc => hws c (by omega)) (fun c i hc hi => hcol c i (by omega) hi)
    have hR := ih (fun c => cols (2 ^ w + c)) (fun c => ws (2 ^ w + c))
      (fun c hc => hws (2 ^ w + c) (by omega)) (fun c i hc hi => hcol (2 ^ w + c) i (by omega) hi)
    have hwL : sumWeights (2 ^ w) ws ≤ 2 ^ w * (3 * 2 ^ m) := sumWeights_le _ _ _ (fun c hc => hws c (by omega))
    have hwR : sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) ≤ 2 ^ w * (3 * 2 ^ m) :=
      sumWeights_le _ _ _ (fun c hc => hws (2 ^ w + c) (by omega))
    have hsum : sumWeights (2 ^ (w + 1)) ws = sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) := by
      rw [hpow, sumWeights_add]
    intro idx hidx; unfold vtMergeCols3; dsimp only
    by_cases hs : idx < 2 ^ w * (3 * 2 ^ m)
    · simp only [hs, ↓reduceIte]
      rw [bitonicClean3_congr m w _ (cyclic01 (2 ^ w * (3 * 2 ^ m)) (sumWeights (2 ^ w) ws)
            (if sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) ≤ 2 ^ w * (3 * 2 ^ m) then 0
             else sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) - 2 ^ w * (3 * 2 ^ m)))
            (fun j hj => by
              unfold revPairLo; rw [hL j hj, hR (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]
              exact revPairLo_eq_cyclic01 (2 ^ w * (3 * 2 ^ m)) _ _ j hwL hwR hj) idx hs,
          bitonicClean3_sorts m w _ _ (by split <;> omega) idx hs, hsum, htot]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · simp only [hs, ↓reduceIte]
      cases revHi
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [bitonicClean3_congr m w _ (cyclic01 (2 ^ w * (3 * 2 ^ m)) (sumWeights (2 ^ w) ws)
              (min (sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c))) (2 ^ w * (3 * 2 ^ m))))
              (fun j hj => by
                unfold revPairHi; rw [hL j hj, hR (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]
                exact revPairHi_eq_cyclic01 (2 ^ w * (3 * 2 ^ m)) _ _ j hwL hwR hj) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega),
            bitonicClean3_sorts m w _ _ (Nat.min_le_right _ _) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega), hsum, htot]
        simp only [sorted01, decide_eq_decide]; omega
      · simp only [↓reduceIte]
        rw [bitonicClean3_congr m w _ (cyclic01 (2 ^ w * (3 * 2 ^ m)) (sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)))
              (min (sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) + sumWeights (2 ^ w) ws) (2 ^ w * (3 * 2 ^ m))))
              (fun j hj => by
                unfold revPairHi; rw [hR j hj, hL (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]
                exact revPairHi_eq_cyclic01 (2 ^ w * (3 * 2 ^ m)) _ _ j hwR hwL hj) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega),
            bitonicClean3_sorts m w _ _ (Nat.min_le_right _ _) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega), hsum, htot]
        simp only [sorted01, decide_eq_decide]; omega

private theorem countZeros1D_add (a b : Nat) (v : Nat → Bool) :
    countZeros1D (a + b) v = countZeros1D a v + countZeros1D b (fun i => v (a + i)) := by
  induction b with
  | zero => simp [countZeros1D, sumRange]
  | succ b ih =>
    unfold countZeros1D at ih ⊢
    rw [Nat.add_succ, sumRange, sumRange, ih]; dsimp only; omega

/-- 48-element vertical sorter matching `vpm_vsort_48`: `4 × vs12`, `4 × vm4_3` (stride 4), `f4_4_d4(12)`. -/
def vsort48 (v : Nat → Bool) : Nat → Bool :=
  let q (b : Nat) : Nat → Bool := applyCEs vs12_net (fun i => v (12 * b + i))
  let sub (t : Nat) : Nat → Bool := applyVm4_3 (fun k => q (k / 3) (4 * (k % 3) + t))
  applyPNet 4 12 f4_4_d4 (fun w => sub (w % 4) (w / 4))

theorem vsort48_sorts (v : Nat → Bool) :
    IsSortedWithZeros 48 (countZeros1D 48 v) (vsort48 v) := by
  let z (b : Nat) := countZeros1D 12 (fun i => v (12 * b + i))
  have hz : ∀ b, z b ≤ 12 := fun b => countZeros1D_le 12 _
  have hq : ∀ b i, i < 12 → applyCEs vs12_net (fun j => v (12 * b + j)) i = decide (z b ≤ i) :=
    fun b i hi => (vs12_sorts (fun j => v (12 * b + j))).2 i hi
  let zc (t : Nat) := strideZeroCount (z 0) t + strideZeroCount (z 1) t + strideZeroCount (z 2) t + strideZeroCount (z 3) t
  have hsub : ∀ t w, t < 4 → w < 12 →
      applyVm4_3 (fun k => applyCEs vs12_net (fun j => v (12 * (k / 3) + j)) (4 * (k % 3) + t)) w = decide (zc t ≤ w) := by
    intro t w ht hw
    have hcongr : ∀ k, k < 12 →
        applyCEs vs12_net (fun j => v (12 * (k / 3) + j)) (4 * (k % 3) + t) =
          fourTriples (strideZeroCount (z 0) t) (strideZeroCount (z 1) t) (strideZeroCount (z 2) t) (strideZeroCount (z 3) t) k := by
      intro k hk; rw [hq (k / 3) (4 * (k % 3) + t) (by omega)]; unfold fourTriples strideZeroCount
      have : k / 3 = 0 ∨ k / 3 = 1 ∨ k / 3 = 2 ∨ k / 3 = 3 := by omega
      rcases this with h | h | h | h <;> simp only [h, decide_eq_decide] <;> omega
    have hvm := vm4_3_sorts (strideZeroCount (z 0) t) (strideZeroCount (z 1) t) (strideZeroCount (z 2) t) (strideZeroCount (z 3) t)
      (by unfold strideZeroCount; have := hz 0; omega) (by unfold strideZeroCount; have := hz 1; omega)
      (by unfold strideZeroCount; have := hz 2; omega) (by unfold strideZeroCount; have := hz 3; omega)
    rw [applyVm4_3, applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds hcongr _ (vm4_3_perm_lt w hw)]
    exact hvm.2 w hw
  have hprof : IsMonotoneProfile 4 4 12 zc :=
    ⟨fun c1 c2 h12 hc2 => by dsimp [zc]; unfold strideZeroCount; omega,
     fun _ => by dsimp [zc]; unfold strideZeroCount; have := hz 0; have := hz 1; have := hz 2; have := hz 3; omega,
     fun _ => by show zc 0 ≤ zc 3 + 4; dsimp [zc]; unfold strideZeroCount; omega⟩
  have hf4 := f4_4_d4_valid 12 zc hprof
  have hsum48 : sumRange zc 4 = countZeros1D 48 v := by
    have h1 : ∀ a, strideZeroCount a 0 + strideZeroCount a 1 + strideZeroCount a 2 + strideZeroCount a 3 = a := fun _ => by
      unfold strideZeroCount; omega
    have h36 : countZeros1D 48 v = countZeros1D 36 v + z 3 := countZeros1D_add 36 12 v
    have h24 : countZeros1D 36 v = countZeros1D 24 v + z 2 := countZeros1D_add 24 12 v
    have h12 : countZeros1D 24 v = countZeros1D 12 v + z 1 := countZeros1D_add 12 12 v
    have hz0 : z 0 = countZeros1D 12 v := by simp [z]
    have h0' := h1 (z 0); have h1' := h1 (z 1); have h2' := h1 (z 2); have h3' := h1 (z 3)
    simp only [sumRange, zc]; omega
  rw [hsum48] at hf4; refine ⟨hf4.1, fun w hw => ?_⟩; unfold vsort48 applyPNet
  have hinst : ∀ p ∈ instantiate 4 12 f4_4_d4, p.1 < 48 ∧ p.2 < 48 := fun p hp => by
    rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
    rcases List.mem_filterMap.mp hmem with ⟨k, _, hsome⟩
    have := f4_4_d4_wf gt hgt; dsimp only at hsome; split at hsome
    · injection hsome with h; subst h; exact ⟨by omega, ‹_›⟩
    · cases hsome
  rw [applyCEs_congr 48 (instantiate 4 12 f4_4_d4) _ (ProfileInit 4 zc) hinst
    (fun u hu => hsub (u % 4) (u / 4) (Nat.mod_lt u (by omega)) (by omega)) w hw]
  exact hf4.2 w hw

/-- 96-element vertical sorter matching `tt32_vpm_finish_96` / `tt512_64_vpm_finish_96`. -/
def vsort96 (v : Nat → Bool) : Nat → Bool :=
  let L := vsort48 v; let R := vsort48 (fun i => v (48 + i))
  clean3xPow2 5 (fun i => if i < 48 then L (47 - i) else R (i - 48))

theorem vsort96_sorts (v : Nat → Bool) :
    IsSortedWithZeros 96 (countZeros1D 96 v) (vsort96 v) := by
  have hL := vsort48_sorts v; have hR := vsort48_sorts (fun i => v (48 + i))
  let zL := countZeros1D 48 v; let zR := countZeros1D 48 (fun i => v (48 + i))
  let wL := 48 - zL; let wR := 48 - zR
  have hcnt : countZeros1D 96 v = zL + zR := countZeros1D_add 48 48 v
  have hcyc : ∀ i, i < 96 →
      (if i < 48 then vsort48 v (47 - i) else vsort48 (fun j => v (48 + j)) (i - 48)) =
        cyclic01 96 wR (wL + wR) i := fun i hi => by
    by_cases h1 : i < 48
    · simp only [h1, ↓reduceIte, hL.2 (47 - i) (by omega), cyclic01]
      rw [Nat.mod_eq_of_lt (by have := hR.1; omega)]; exact decide_eq_decide.mpr (by have := hL.1; have := hR.1; omega)
    · simp only [h1, ↓reduceIte, hR.2 (i - 48) (by omega), cyclic01]
      by_cases h2 : i + wR < 96
      · rw [Nat.mod_eq_of_lt h2]; exact decide_eq_decide.mpr (by have := hL.1; have := hR.1; omega)
      · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by have := hR.1; omega)]
        exact decide_eq_decide.mpr (by have := hL.1; have := hR.1; omega)
  refine ⟨by have := hL.1; have := hR.1; omega, fun i hi => ?_⟩
  unfold vsort96
  rw [clean3xPow2_congr 5 _ (cyclic01 96 wR (wL + wR)) hcyc i hi,
      clean3xPow2_sorts 5 wR (wL + wR) (by omega) i hi]
  simp only [sorted01, decide_eq_decide]; have := hL.1; have := hR.1; omega

/-- Wavefront fusion dependency preservation for `vf4x4_wave_reg`: every wire read by Pass-2 step `s2` is finalized by Pass 1 at or before `s2`'s sub-step. -/
theorem vf4x4_wave_deps_preserved (s2 u : Nat) (hs2 : 1 ≤ s2)
    (hu : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 ∨ u = 5 ∨ u = 6 ∨ u = 9) :
    let w := 4 * s2 - 1 + u; let p1s := (w / 4 + 1) / 4; let p1t := w % 4
    let p2s := (s2 + 3) / 4; let p2t := (s2 + 3) % 4
    p1s < p2s ∨ (p1s = p2s ∧ p1t ≤ p2t) := by
  rcases hu with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega

end VpmSort
