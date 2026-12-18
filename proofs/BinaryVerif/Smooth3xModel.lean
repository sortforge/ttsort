module

public import VerticalTransposeSort

/-!
Functional model and 0-1 correctness proof for smooth `3 * 2^m` vertical-transpose
bitonic column merging (`r_st3` / `r_st6` + `bitonicClean`).
-/

@[expose] public section

namespace BinaryVerif

open VerticalTransposeSort

/-- 3-way compare-exchange `(a, c); (a, b); (b, c)` across thirds `[0, R), [R, 2R), [2R, 3R)`. -/
def sort3Layer (R : Nat) (v : Nat → Bool) : Nat → Bool := fun i =>
  if i < R then
    let a := v i; let b := v (R + i); let c := v (2 * R + i)
    (a && c) && b
  else if i < 2 * R then
    let j := i - R; let a := v j; let b := v (R + j); let c := v (2 * R + j)
    let a1 := a && c; let c1 := a || c
    (a1 || b) && c1
  else if i < 3 * R then
    let j := i - 2 * R; let a := v j; let b := v (R + j); let c := v (2 * R + j)
    let a1 := a && c; let c1 := a || c
    (a1 || b) || c1
  else v i

/-- Recursive bitonic cleaner for length `3 * 2^(k + r)` reducing to `sort3Layer (2^r)` + `bitonicClean r`. -/
def bitonicClean3x : Nat → Nat → (Nat → Bool) → (Nat → Bool)
  | 0, r, v =>
    let R := 2 ^ r; let u := sort3Layer R v
    fun i =>
      if i < R then bitonicClean r u i
      else if i < 2 * R then bitonicClean r (fun j => u (R + j)) (i - R)
      else if i < 3 * R then bitonicClean r (fun j => u (2 * R + j)) (i - 2 * R)
      else u i
  | k + 1, r, v =>
    let H := 3 * 2 ^ (k + r); let u := halfClean H v
    fun i =>
      if i < H then bitonicClean3x k r u i
      else if i < 2 * H then bitonicClean3x k r (fun j => u (H + j)) (i - H)
      else u i

private theorem mod_add_sub_gen {M a b : Nat} (ha : a < M) (hb : b ≤ M) :
    (a + b) % M = if a + b < M then a + b else a + b - M := by
  by_cases h : a + b < M
  · simp [h, Nat.mod_eq_of_lt h]
  · simp only [h, ↓reduceIte]
    rw [show a + b = (a + b - M) + M by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]; omega

private theorem halfClean_cyclic_step_gen (h s i : Nat) (hh : 0 < h) :
    let r := (i + s) % (2 * h)
    (i + h + s) % (2 * h) = (if r < h then r + h else r - h) ∧
    (i + s % h) % h = r % h := by
  have hm : (i + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  refine ⟨?_, ?_⟩
  · rw [show i + h + s = (i + s) + h by omega, Nat.add_mod,
        Nat.mod_eq_of_lt (show h < 2 * h by omega), mod_add_sub_gen hm (by omega)]
    split <;> split <;> omega
  · rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm 2 h⟩]

private theorem halfClean_cyclic_lo_gen (h s w i : Nat) (hi : i < h) :
    halfClean h (cyclic01 (2 * h) s w) i = cyclic01 h (s % h) (if w ≤ h then 0 else w - h) i := by
  have ⟨hih, hmodh⟩ := halfClean_cyclic_step_gen h s i (by omega)
  have hm : (i + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  simp only [halfClean, hi, ↓reduceIte, cyclic01, hih, hmodh]
  generalize (i + s) % (2 * h) = r at hm ⊢
  by_cases hr : r < h
  · rw [Nat.mod_eq_of_lt hr]; simp only [hr, ↓reduceIte]; split <;> grind
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; simp only [hr, ↓reduceIte]; split <;> grind

private theorem halfClean_cyclic_hi_gen (h s w j : Nat) (hj : j < h) :
    halfClean h (cyclic01 (2 * h) s w) (h + j) = cyclic01 h (s % h) (min w h) j := by
  have ⟨hih, hmodh⟩ := halfClean_cyclic_step_gen h s j (by omega)
  have hm : (j + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  simp only [halfClean, show ¬(h + j < h) by omega, show h + j < 2 * h by omega,
             show h + j - h = j by omega, ↓reduceIte, cyclic01,
             show h + j + s = j + h + s by omega, hih, hmodh]
  generalize (j + s) % (2 * h) = r at hm ⊢
  by_cases hr : r < h
  · rw [Nat.mod_eq_of_lt hr]; simp only [hr, ↓reduceIte]; grind
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; simp only [hr, ↓reduceIte]; grind

private theorem sort3_cyclic_step (R s i : Nat) (hR : 0 < R) :
    let q := (i + s) % (3 * R)
    (i + R + s) % (3 * R) = (if q < 2 * R then q + R else q - 2 * R) ∧
    (i + 2 * R + s) % (3 * R) = (if q < R then q + 2 * R else q - R) ∧
    (i + s % R) % R = q % R := by
  have hm : (i + s) % (3 * R) < 3 * R := Nat.mod_lt _ (by omega)
  refine ⟨?_, ?_, ?_⟩
  · rw [show i + R + s = (i + s) + R by omega, Nat.add_mod,
        Nat.mod_eq_of_lt (show R < 3 * R by omega), mod_add_sub_gen hm (by omega)]
    split <;> split <;> omega
  · rw [show i + 2 * R + s = (i + s) + 2 * R by omega, Nat.add_mod,
        Nat.mod_eq_of_lt (show 2 * R < 3 * R by omega), mod_add_sub_gen hm (by omega)]
    split <;> split <;> omega
  · rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mod_mod_of_dvd _ ⟨3, Nat.mul_comm 3 R⟩]

private theorem sort3_cyclic_thirds (R s w i : Nat) (hi : i < R) :
    sort3Layer R (cyclic01 (3 * R) s w) i = cyclic01 R (s % R) (if w ≤ 2 * R then 0 else w - 2 * R) i ∧
    sort3Layer R (cyclic01 (3 * R) s w) (R + i) = cyclic01 R (s % R) (min (if w ≤ R then 0 else w - R) R) i ∧
    sort3Layer R (cyclic01 (3 * R) s w) (2 * R + i) = cyclic01 R (s % R) (min w R) i := by
  have ⟨h1, h2, hmod⟩ := sort3_cyclic_step R s i (by omega)
  have hm : (i + s) % (3 * R) < 3 * R := Nat.mod_lt _ (by omega)
  have h1' : (R + i + s) % (3 * R) = (if (i + s) % (3 * R) < 2 * R then (i + s) % (3 * R) + R else (i + s) % (3 * R) - 2 * R) := by
    simpa [show R + i + s = i + R + s by omega] using h1
  have h2' : (2 * R + i + s) % (3 * R) = (if (i + s) % (3 * R) < R then (i + s) % (3 * R) + 2 * R else (i + s) % (3 * R) - R) := by
    simpa [show 2 * R + i + s = i + 2 * R + s by omega] using h2
  simp only [sort3Layer, hi, show ¬(R + i < R) by omega, show R + i < 2 * R by omega, show R + i - R = i by omega,
             show ¬(2 * R + i < R) by omega, show ¬(2 * R + i < 2 * R) by omega, show 2 * R + i < 3 * R by omega,
             show 2 * R + i - 2 * R = i by omega, ↓reduceIte, cyclic01, h1', h2', hmod]
  generalize (i + s) % (3 * R) = q at hm ⊢
  by_cases hq1 : q < R
  · rw [Nat.mod_eq_of_lt hq1]; simp only [hq1, show q < 2 * R by omega, ↓reduceIte]
    refine ⟨by split <;> grind, by split <;> grind, by grind⟩
  · by_cases hq2 : q < 2 * R
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      simp only [hq1, hq2, ↓reduceIte]
      refine ⟨by split <;> grind, by split <;> grind, by grind⟩
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      simp only [hq1, hq2, ↓reduceIte]
      refine ⟨by split <;> grind, by split <;> grind, by grind⟩

theorem bitonicClean3x_congr (k r : Nat) (u v : Nat → Bool)
    (h : ∀ i, i < 3 * 2 ^ (k + r) → u i = v i) (i : Nat) (hi : i < 3 * 2 ^ (k + r)) :
    bitonicClean3x k r u i = bitonicClean3x k r v i := by
  induction k generalizing u v i with
  | zero =>
    simp only [Nat.zero_add] at hi h
    have hs3 : ∀ t, t < 3 * 2 ^ r → sort3Layer (2 ^ r) u t = sort3Layer (2 ^ r) v t := fun t ht => by
      unfold sort3Layer
      by_cases c1 : t < 2 ^ r
      · simp only [c1, ↓reduceIte]; rw [h t (by omega), h (2 ^ r + t) (by omega), h (2 * 2 ^ r + t) (by omega)]
      · by_cases c2 : t < 2 * 2 ^ r
        · simp only [c1, c2, ↓reduceIte]; rw [h (t - 2 ^ r) (by omega), h (2 ^ r + (t - 2 ^ r)) (by omega), h (2 * 2 ^ r + (t - 2 ^ r)) (by omega)]
        · simp only [c1, c2, ht, ↓reduceIte]; rw [h (t - 2 * 2 ^ r) (by omega), h (2 ^ r + (t - 2 * 2 ^ r)) (by omega), h (2 * 2 ^ r + (t - 2 * 2 ^ r)) (by omega)]
    simp only [bitonicClean3x]
    by_cases h1 : i < 2 ^ r
    · simp only [h1, ↓reduceIte]; exact bitonicClean_congr r _ _ (fun j hj => hs3 j (by omega)) i h1
    · by_cases h2 : i < 2 * 2 ^ r
      · simp only [h1, h2, ↓reduceIte]; exact bitonicClean_congr r _ _ (fun j hj => hs3 (2 ^ r + j) (by omega)) (i - 2 ^ r) (by omega)
      · simp only [h1, h2, hi, ↓reduceIte]; exact bitonicClean_congr r _ _ (fun j hj => hs3 (2 * 2 ^ r + j) (by omega)) (i - 2 * 2 ^ r) (by omega)
  | succ k ih =>
    have hpow : 3 * 2 ^ (k + 1 + r) = 2 * (3 * 2 ^ (k + r)) := by
      rw [show k + 1 + r = (k + r) + 1 by omega, Nat.pow_succ]; omega
    have hhc : ∀ t, t < 2 * (3 * 2 ^ (k + r)) → halfClean (3 * 2 ^ (k + r)) u t = halfClean (3 * 2 ^ (k + r)) v t := fun t ht => by
      unfold halfClean
      by_cases c1 : t < 3 * 2 ^ (k + r)
      · simp only [c1, ↓reduceIte]; rw [h t (by omega), h (t + 3 * 2 ^ (k + r)) (by omega)]
      · simp only [c1, ht, ↓reduceIte]; rw [h (t - 3 * 2 ^ (k + r)) (by omega), h t (by omega)]
    simp only [bitonicClean3x]
    by_cases h1 : i < 3 * 2 ^ (k + r)
    · simp only [h1, ↓reduceIte]; exact ih _ _ (fun t ht => hhc t (by omega)) i h1
    · simp only [h1, show i < 2 * (3 * 2 ^ (k + r)) by omega, ↓reduceIte]
      exact ih _ _ (fun t ht => hhc (3 * 2 ^ (k + r) + t) (by omega)) (i - 3 * 2 ^ (k + r)) (by omega)

/-- `bitonicClean3x k r` sorts every cyclic-interval 0-1 sequence of length `3 * 2^(k + r)`. -/
theorem bitonicClean3x_sorts (k r s w : Nat) (hw : w ≤ 3 * 2 ^ (k + r)) (i : Nat) (hi : i < 3 * 2 ^ (k + r)) :
    bitonicClean3x k r (cyclic01 (3 * 2 ^ (k + r)) s w) i = sorted01 (3 * 2 ^ (k + r)) w i := by
  induction k generalizing s w i with
  | zero =>
    simp only [Nat.zero_add] at hw hi ⊢; simp only [bitonicClean3x]
    by_cases h1 : i < 2 ^ r
    · simp only [h1, ↓reduceIte]
      rw [bitonicClean_congr r _ _ (fun j hj => (sort3_cyclic_thirds (2 ^ r) s w j hj).1) i h1,
          bitonicClean_sorts r (s % 2 ^ r) _ (by split <;> omega) i h1]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · by_cases h2 : i < 2 * 2 ^ r
      · simp only [h1, h2, ↓reduceIte]
        rw [bitonicClean_congr r _ _ (fun j hj => (sort3_cyclic_thirds (2 ^ r) s w j hj).2.1) (i - 2 ^ r) (by omega),
            bitonicClean_sorts r (s % 2 ^ r) _ (Nat.min_le_right _ _) (i - 2 ^ r) (by omega)]
        simp only [sorted01, decide_eq_decide]; split <;> omega
      · simp only [h1, h2, hi, ↓reduceIte]
        rw [bitonicClean_congr r _ _ (fun j hj => (sort3_cyclic_thirds (2 ^ r) s w j hj).2.2) (i - 2 * 2 ^ r) (by omega),
            bitonicClean_sorts r (s % 2 ^ r) _ (Nat.min_le_right _ _) (i - 2 * 2 ^ r) (by omega)]
        simp only [sorted01, decide_eq_decide]; omega
  | succ k ih =>
    have hpow : 3 * 2 ^ (k + 1 + r) = 2 * (3 * 2 ^ (k + r)) := by
      rw [show k + 1 + r = (k + r) + 1 by omega, Nat.pow_succ]; omega
    simp only [bitonicClean3x]
    by_cases h1 : i < 3 * 2 ^ (k + r)
    · simp only [h1, ↓reduceIte]
      rw [bitonicClean3x_congr k r _ (cyclic01 (3 * 2 ^ (k + r)) (s % (3 * 2 ^ (k + r))) (if w ≤ 3 * 2 ^ (k + r) then 0 else w - 3 * 2 ^ (k + r)))
            (fun t ht => by rw [hpow]; exact halfClean_cyclic_lo_gen (3 * 2 ^ (k + r)) s w t ht) i h1,
          ih (s % (3 * 2 ^ (k + r))) _ (by split <;> omega) i h1]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · simp only [h1, show i < 2 * (3 * 2 ^ (k + r)) by omega, ↓reduceIte]
      rw [bitonicClean3x_congr k r _ (cyclic01 (3 * 2 ^ (k + r)) (s % (3 * 2 ^ (k + r))) (min w (3 * 2 ^ (k + r))))
            (fun t ht => by rw [hpow]; exact halfClean_cyclic_hi_gen (3 * 2 ^ (k + r)) s w t ht) (i - 3 * 2 ^ (k + r)) (by omega),
          ih (s % (3 * 2 ^ (k + r))) _ (Nat.min_le_right _ _) (i - 3 * 2 ^ (k + r)) (by omega)]
      simp only [sorted01, decide_eq_decide]; omega

/-- Recursive binary merge tree over `2^w` sorted columns of height `3 * 2^(k0 + r)`. -/
def vtMergeCols3x (k0 r : Nat) : (w : Nat) → (Nat → Nat → Bool) → (Nat → Bool)
  | 0, cols => cols 0
  | w + 1, cols =>
    let len := 3 * 2 ^ (w + k0 + r)
    let L := vtMergeCols3x k0 r w cols
    let R := vtMergeCols3x k0 r w (fun c => cols (2 ^ w + c))
    fun idx =>
      if idx < len then bitonicClean3x (w + k0) r (revPairLo len L R) idx
      else bitonicClean3x (w + k0) r (revPairHi len L R) (idx - len)

theorem vtSort3x_sorts (k0 r w : Nat) (cols : Nat → Nat → Bool) (ws : Nat → Nat)
    (hbound : ∀ c, c < 2 ^ w → ws c ≤ 3 * 2 ^ (k0 + r))
    (hcols : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ (k0 + r) → cols c i = sorted01 (3 * 2 ^ (k0 + r)) (ws c) i) :
    ∀ idx, idx < 2 ^ w * (3 * 2 ^ (k0 + r)) →
      vtMergeCols3x k0 r w cols idx = sorted01 (2 ^ w * (3 * 2 ^ (k0 + r))) (sumWeights (2 ^ w) ws) idx := by
  induction w generalizing cols ws with
  | zero => intro idx hidx; simpa [vtMergeCols3x, sumWeights] using hcols 0 idx (by omega) (by simpa using hidx)
  | succ w ih =>
    intro idx hidx
    have hlen : 2 ^ w * (3 * 2 ^ (k0 + r)) = 3 * 2 ^ (w + k0 + r) := by
      rw [show w + k0 + r = w + (k0 + r) by omega, Nat.pow_add 2 w (k0 + r), Nat.mul_left_comm]
    have hpow2 : 2 ^ (w + 1) * (3 * 2 ^ (k0 + r)) = 2 * (3 * 2 ^ (w + k0 + r)) := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]; rw [hlen]
    have hL := ih cols ws (fun c hc => hbound c (by rw [Nat.pow_succ]; omega))
      (fun c i hc hi => hcols c i (by rw [Nat.pow_succ]; omega) hi)
    have hR := ih (fun c => cols (2 ^ w + c)) (fun c => ws (2 ^ w + c))
      (fun c hc => hbound (2 ^ w + c) (by rw [Nat.pow_succ]; omega))
      (fun c i hc hi => hcols (2 ^ w + c) i (by rw [Nat.pow_succ]; omega) hi)
    have hsum_le : ∀ (f : Nat → Nat) (k B : Nat), (∀ c, c < k → f c ≤ B) → sumWeights k f ≤ k * B := by
      intro f k B hf; induction k with
      | zero => simp [sumWeights]
      | succ k ihk => have := ihk fun c hc => hf c (by omega); have := hf k (by omega); simp only [sumWeights, Nat.succ_mul]; omega
    have hwa : sumWeights (2 ^ w) ws ≤ 3 * 2 ^ (w + k0 + r) :=
      hlen ▸ hsum_le ws (2 ^ w) _ fun c hc => hbound c (by rw [Nat.pow_succ]; omega)
    have hwb : sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) ≤ 3 * 2 ^ (w + k0 + r) :=
      hlen ▸ hsum_le _ (2 ^ w) _ fun c hc => hbound (2 ^ w + c) (by rw [Nat.pow_succ]; omega)
    have hsw : sumWeights (2 ^ (w + 1)) ws = sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) := by
      have hadd : ∀ a b, sumWeights (a + b) ws = sumWeights a ws + sumWeights b (fun c => ws (a + c)) := by
        intro a b; induction b with
        | zero => simp [sumWeights]
        | succ b ihb => rw [show a + (b + 1) = (a + b) + 1 by omega, sumWeights, sumWeights, ihb, Nat.add_assoc]
      rw [show 2 ^ (w + 1) = 2 ^ w + 2 ^ w by rw [Nat.pow_succ]; omega, hadd]
    simp only [vtMergeCols3x]
    by_cases hlt : idx < 3 * 2 ^ (w + k0 + r)
    · simp only [hlt, ↓reduceIte]
      rw [bitonicClean3x_congr (w + k0) r _ (cyclic01 (3 * 2 ^ (w + k0 + r)) (sumWeights (2 ^ w) ws)
            (if sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) ≤ 3 * 2 ^ (w + k0 + r) then 0
             else sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) - 3 * 2 ^ (w + k0 + r)))
            (fun j hj => by
              unfold revPairLo; rw [hL j (by omega), hR (3 * 2 ^ (w + k0 + r) - 1 - j) (by omega), hlen]
              exact revPairLo_eq_cyclic01 _ _ _ j hwa hwb hj) idx hlt,
          bitonicClean3x_sorts (w + k0) r _ _ (by split <;> omega) idx hlt, hpow2, hsw]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · simp only [hlt, ↓reduceIte]
      rw [bitonicClean3x_congr (w + k0) r _ (cyclic01 (3 * 2 ^ (w + k0 + r)) (sumWeights (2 ^ w) ws)
            (min (sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c))) (3 * 2 ^ (w + k0 + r))))
            (fun j hj => by
              unfold revPairHi; rw [hL j (by omega), hR (3 * 2 ^ (w + k0 + r) - 1 - j) (by omega), hlen]
              exact revPairHi_eq_cyclic01 _ _ _ j hwa hwb hj) (idx - 3 * 2 ^ (w + k0 + r)) (by omega),
          bitonicClean3x_sorts (w + k0) r _ _ (Nat.min_le_right _ _) (idx - 3 * 2 ^ (w + k0 + r)) (by omega), hpow2, hsw]
      simp only [sorted01, decide_eq_decide]; omega

end BinaryVerif
