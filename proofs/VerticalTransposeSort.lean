module

@[expose] public section

namespace VerticalTransposeSort

/-- `v` is non-decreasing (`false` before `true`) on `[0, N)`. -/
def IsSorted (N : Nat) (v : Nat → Bool) : Prop :=
  ∀ i j, i ≤ j → j < N → v i = true → v j = true

/-- Indicator `0^(N - w) 1^w` on `[0, N)`. -/
def sorted01 (N w : Nat) : Nat → Bool := fun i => decide (N - w ≤ i)

/-- Cyclic interval of `w` ones on `ℤ/Nℤ` shifted by `s`. -/
def cyclic01 (N s w : Nat) : Nat → Bool := fun i => decide ((i + s) % N < w)

private theorem mod_add_sub {M a b : Nat} (ha : a < M) (hb : b ≤ M) :
    (a + b) % M = if a + b < M then a + b else a + b - M := by
  by_cases h : a + b < M
  · simp [h, Nat.mod_eq_of_lt h]
  · simp only [h, ↓reduceIte]
    rw [show a + b = (a + b - M) + M by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]; omega

theorem sorted01_isSorted (N w : Nat) : IsSorted N (sorted01 N w) := by
  intro i j hij _ hi; simp only [sorted01, decide_eq_true_eq] at hi ⊢; omega

theorem sorted01_eq_cyclic01 (N w : Nat) (hw : w ≤ N) (i : Nat) (hi : i < N) :
    sorted01 N w i = cyclic01 N w w i := by
  simp only [sorted01, cyclic01, mod_add_sub hi hw, decide_eq_decide]; split <;> omega

/-- Distance-`h` bitonic half-cleaner on `[0, 2 * h)`. -/
def halfClean (h : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun i => if i < h then (v i && v (i + h)) else if i < 2 * h then (v (i - h) || v i) else v i

/-- Recursive `m`-stage bitonic merger on `[0, 2^m)`. -/
def bitonicClean : Nat → (Nat → Bool) → (Nat → Bool)
  | 0, v => v
  | m + 1, v =>
    let h := 2 ^ m; let u := halfClean h v
    fun i => if i < h then bitonicClean m u i
             else if i < 2 * h then bitonicClean m (fun j => u (h + j)) (i - h)
             else u i

private theorem halfClean_cyclic_step (h s i : Nat) (hh : 0 < h) :
    let r := (i + s) % (2 * h)
    (i + h + s) % (2 * h) = (if r < h then r + h else r - h) ∧
    (i + s % h) % h = r % h := by
  have hm : (i + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  refine ⟨?_, ?_⟩
  · rw [show i + h + s = (i + s) + h by omega, Nat.add_mod,
        Nat.mod_eq_of_lt (show h < 2 * h by omega), mod_add_sub hm (by omega)]
    split <;> split <;> omega
  · rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm 2 h⟩]

private theorem halfClean_cyclic_lo (h s w i : Nat) (_hw : w ≤ 2 * h) (hi : i < h) :
    halfClean h (cyclic01 (2 * h) s w) i = cyclic01 h (s % h) (if w ≤ h then 0 else w - h) i := by
  have ⟨hih, hmodh⟩ := halfClean_cyclic_step h s i (by omega)
  have hm : (i + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  simp only [halfClean, hi, ↓reduceIte, cyclic01, hih, hmodh]
  generalize (i + s) % (2 * h) = r at hm ⊢
  by_cases hr : r < h
  · rw [Nat.mod_eq_of_lt hr]; simp only [hr, ↓reduceIte]; split <;> grind
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; simp only [hr, ↓reduceIte]; split <;> grind

private theorem halfClean_cyclic_hi (h s w j : Nat) (_hw : w ≤ 2 * h) (hj : j < h) :
    halfClean h (cyclic01 (2 * h) s w) (h + j) = cyclic01 h (s % h) (min w h) j := by
  have ⟨hih, hmodh⟩ := halfClean_cyclic_step h s j (by omega)
  have hm : (j + s) % (2 * h) < 2 * h := Nat.mod_lt _ (by omega)
  simp only [halfClean, show ¬(h + j < h) by omega, show h + j < 2 * h by omega,
             show h + j - h = j by omega, ↓reduceIte, cyclic01,
             show h + j + s = j + h + s by omega, hih, hmodh]
  generalize (j + s) % (2 * h) = r at hm ⊢
  by_cases hr : r < h
  · rw [Nat.mod_eq_of_lt hr]; simp only [hr, ↓reduceIte]; grind
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; simp only [hr, ↓reduceIte]; grind

theorem bitonicClean_congr (m : Nat) (u v : Nat → Bool)
    (h : ∀ i, i < 2 ^ m → u i = v i) (i : Nat) (hi : i < 2 ^ m) :
    bitonicClean m u i = bitonicClean m v i := by
  induction m generalizing u v i with
  | zero => exact h i hi
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    have hhc : ∀ k, k < 2 ^ (m + 1) → halfClean (2 ^ m) u k = halfClean (2 ^ m) v k := fun k hk => by
      unfold halfClean; split
      · rw [h k (by omega), h (k + 2 ^ m) (by omega)]
      · split
        · rw [h (k - 2 ^ m) (by omega), h k (by omega)]
        · omega
    simp only [bitonicClean]
    by_cases h1 : i < 2 ^ m
    · simp only [h1, ↓reduceIte]; exact ih _ _ (fun k hk => hhc k (by omega)) i h1
    · simp only [h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
      exact ih _ _ (fun k hk => hhc (2 ^ m + k) (by omega)) (i - 2 ^ m) (by omega)

/-- `bitonicClean m` sorts every cyclic-interval 0-1 sequence of length `2^m` and weight `w ≤ 2^m`. -/
theorem bitonicClean_sorts (m s w : Nat) (hw : w ≤ 2 ^ m) (i : Nat) (hi : i < 2 ^ m) :
    bitonicClean m (cyclic01 (2 ^ m) s w) i = sorted01 (2 ^ m) w i := by
  induction m generalizing s w i with
  | zero =>
    have hi0 : i = 0 := by omega
    subst hi0
    simp only [bitonicClean, cyclic01, sorted01, Nat.pow_zero, Nat.mod_one]
    rcases (show w = 0 ∨ w = 1 by omega) with rfl | rfl <;> decide
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    simp only [bitonicClean]
    by_cases h1 : i < 2 ^ m
    · simp only [h1, ↓reduceIte]
      rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) (s % 2 ^ m) (if w ≤ 2 ^ m then 0 else w - 2 ^ m))
            (fun k hk => by rw [hpow]; exact halfClean_cyclic_lo (2 ^ m) s w k (by omega) hk) i h1,
          ih (s % 2 ^ m) _ (by split <;> omega) i h1]
      simp only [sorted01, decide_eq_decide]; split <;> omega
    · simp only [h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
      rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) (s % 2 ^ m) (min w (2 ^ m)))
            (fun k hk => by rw [hpow]; exact halfClean_cyclic_hi (2 ^ m) s w k (by omega) hk) (i - 2 ^ m) (by omega),
          ih (s % 2 ^ m) _ (Nat.min_le_right _ _) (i - 2 ^ m) (by omega)]
      simp only [sorted01, decide_eq_decide]; omega

/-- Reversed-partner compare-exchange (`min` and `max`) between two length-`M` sequences. -/
def revPairLo (M : Nat) (a b : Nat → Bool) : Nat → Bool := fun k => a k && b (M - 1 - k)
def revPairHi (M : Nat) (a b : Nat → Bool) : Nat → Bool := fun k => a k || b (M - 1 - k)

theorem revPairLo_eq_cyclic01 (M wa wb k : Nat) (hwa : wa ≤ M) (hwb : wb ≤ M) (hk : k < M) :
    revPairLo M (sorted01 M wa) (sorted01 M wb) k =
      cyclic01 M wa (if wa + wb ≤ M then 0 else wa + wb - M) k := by
  simp only [revPairLo, sorted01, cyclic01, mod_add_sub hk hwa]; split <;> split <;> grind

theorem revPairHi_eq_cyclic01 (M wa wb k : Nat) (hwa : wa ≤ M) (hwb : wb ≤ M) (hk : k < M) :
    revPairHi M (sorted01 M wa) (sorted01 M wb) k = cyclic01 M wa (min (wa + wb) M) k := by
  simp only [revPairHi, sorted01, cyclic01, mod_add_sub hk hwa]; split <;> grind

/-- Reversed-partner pairing followed by `bitonicClean m` merges two sorted sequences of length `2^m`. -/
theorem colMerge_sorts (m wa wb : Nat) (hwa : wa ≤ 2 ^ m) (hwb : wb ≤ 2 ^ m) :
    let M := 2 ^ m
    let lo := bitonicClean m (revPairLo M (sorted01 M wa) (sorted01 M wb))
    let hi := bitonicClean m (revPairHi M (sorted01 M wa) (sorted01 M wb))
    (∀ i, i < M → lo i = sorted01 (2 * M) (wa + wb) i) ∧
    (∀ j, j < M → hi j = sorted01 (2 * M) (wa + wb) (M + j)) := by
  refine ⟨fun i hi => ?_, fun j hj => ?_⟩
  · rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) wa (if wa + wb ≤ 2 ^ m then 0 else wa + wb - 2 ^ m))
          (fun k hk => revPairLo_eq_cyclic01 (2 ^ m) wa wb k hwa hwb hk) i hi,
        bitonicClean_sorts m wa _ (by split <;> omega) i hi]
    simp only [sorted01, decide_eq_decide]; split <;> omega
  · rw [bitonicClean_congr m _ (cyclic01 (2 ^ m) wa (min (wa + wb) (2 ^ m)))
          (fun k hk => revPairHi_eq_cyclic01 (2 ^ m) wa wb k hwa hwb hk) j hj,
        bitonicClean_sorts m wa _ (Nat.min_le_right _ _) j hj]
    simp only [sorted01, decide_eq_decide]; omega

/-- Recursive binary merge tree over `2^w` sorted columns of height `2^m`. -/
def vtMergeCols (m : Nat) : (w : Nat) → (Nat → Nat → Bool) → (Nat → Bool)
  | 0, cols => cols 0
  | w + 1, cols =>
    let half := 2 ^ w; let M := 2 ^ m; let len := half * M
    let L := vtMergeCols m w cols
    let R := vtMergeCols m w (fun c => cols (half + c))
    fun idx => if idx < len then bitonicClean (w + m) (revPairLo len L R) idx
               else bitonicClean (w + m) (revPairHi len L R) (idx - len)

def sumWeights : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | k + 1, ws => sumWeights k ws + ws k

private theorem sumWeights_add (a b off : Nat) (ws : Nat → Nat) :
    sumWeights (a + b) (fun c => ws (off + c)) =
      sumWeights a (fun c => ws (off + c)) + sumWeights b (fun c => ws (off + a + c)) := by
  induction b with
  | zero => simp [sumWeights]
  | succ b ih =>
    rw [show a + (b + 1) = (a + b) + 1 by omega, sumWeights, sumWeights, ih,
        show off + (a + b) = off + a + b by omega, Nat.add_assoc]

private theorem sumWeights_le (k B : Nat) (ws : Nat → Nat) (h : ∀ c, c < k → ws c ≤ B) :
    sumWeights k ws ≤ k * B := by
  induction k with
  | zero => simp [sumWeights]
  | succ k ih =>
    have := ih fun c hc => h c (by omega); have := h k (by omega)
    simp only [sumWeights, Nat.succ_mul]; omega

/-- Merging `2^w` sorted columns of height `2^m` via `vtMergeCols` yields the sorted concatenation. -/
theorem vtSort_sorts (m w : Nat) (cols : Nat → Nat → Bool) (ws : Nat → Nat)
    (hbound : ∀ c, c < 2 ^ w → ws c ≤ 2 ^ m)
    (hcols : ∀ c i, c < 2 ^ w → i < 2 ^ m → cols c i = sorted01 (2 ^ m) (ws c) i) :
    ∀ idx, idx < 2 ^ w * 2 ^ m →
      vtMergeCols m w cols idx = sorted01 (2 ^ w * 2 ^ m) (sumWeights (2 ^ w) ws) idx := by
  induction w generalizing cols ws with
  | zero => intro idx hidx; simpa [vtMergeCols, sumWeights] using hcols 0 idx (by omega) (by simpa using hidx)
  | succ w ih =>
    intro idx hidx
    have hpow : 2 ^ (w + m) = 2 ^ w * 2 ^ m := Nat.pow_add 2 w m
    have hpow2 : 2 ^ (w + 1) * 2 ^ m = 2 * (2 ^ w * 2 ^ m) := by rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]
    have hL := ih cols ws (fun c hc => hbound c (by rw [Nat.pow_succ]; omega))
      (fun c i hc hi => hcols c i (by rw [Nat.pow_succ]; omega) hi)
    have hR := ih (fun c => cols (2 ^ w + c)) (fun c => ws (2 ^ w + c))
      (fun c hc => hbound (2 ^ w + c) (by rw [Nat.pow_succ]; omega))
      (fun c i hc hi => hcols (2 ^ w + c) i (by rw [Nat.pow_succ]; omega) hi)
    have hwa : sumWeights (2 ^ w) ws ≤ 2 ^ (w + m) :=
      hpow ▸ sumWeights_le (2 ^ w) (2 ^ m) ws fun c hc => hbound c (by rw [Nat.pow_succ]; omega)
    have hwb : sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) ≤ 2 ^ (w + m) :=
      hpow ▸ sumWeights_le (2 ^ w) (2 ^ m) _ fun c hc => hbound (2 ^ w + c) (by rw [Nat.pow_succ]; omega)
    have hsw : sumWeights (2 ^ (w + 1)) ws =
        sumWeights (2 ^ w) ws + sumWeights (2 ^ w) (fun c => ws (2 ^ w + c)) := by
      rw [show 2 ^ (w + 1) = 2 ^ w + 2 ^ w by rw [Nat.pow_succ]; omega]
      simpa using sumWeights_add (2 ^ w) (2 ^ w) 0 ws
    have hcm := colMerge_sorts (w + m) _ _ hwa hwb
    simp only [vtMergeCols]
    by_cases hlt : idx < 2 ^ w * 2 ^ m
    · simp only [hlt, ↓reduceIte]
      rw [bitonicClean_congr (w + m) _ (revPairLo (2 ^ (w + m)) (sorted01 (2 ^ (w + m)) (sumWeights (2 ^ w) ws))
            (sorted01 (2 ^ (w + m)) (sumWeights (2 ^ w) fun c => ws (2 ^ w + c))))
            (fun k hk => by simp only [revPairLo]; rw [hL k (by omega), hR (2 ^ w * 2 ^ m - 1 - k) (by omega), hpow]) idx (by omega),
          hcm.1 idx (by omega), hpow, hpow2, hsw]
    · simp only [hlt, ↓reduceIte]
      rw [bitonicClean_congr (w + m) _ (revPairHi (2 ^ (w + m)) (sorted01 (2 ^ (w + m)) (sumWeights (2 ^ w) ws))
            (sorted01 (2 ^ (w + m)) (sumWeights (2 ^ w) fun c => ws (2 ^ w + c))))
            (fun k hk => by simp only [revPairHi]; rw [hL k (by omega), hR (2 ^ w * 2 ^ m - 1 - k) (by omega), hpow]) (idx - 2 ^ w * 2 ^ m) (by omega),
          hcm.2 (idx - 2 ^ w * 2 ^ m) (by omega), hpow, hpow2, hsw,
          show 2 ^ w * 2 ^ m + (idx - 2 ^ w * 2 ^ m) = idx by omega]

/-- Keeping only `revPairLo` followed by `bitonicClean k` yields the bottom `2^k` elements of two sorted blocks. -/
theorem halfCE_topK_exact (k za zb : Nat) (hza : za ≤ 2 ^ k) (hzb : zb ≤ 2 ^ k) :
    let K := 2 ^ k
    let out := bitonicClean k (revPairLo K (sorted01 K (K - za)) (sorted01 K (K - zb)))
    ∀ i, i < K → out i = sorted01 K (K - min (za + zb) K) i := by
  intro K out i hi
  have h1 := (colMerge_sorts k (2 ^ k - za) (2 ^ k - zb) (by omega) (by omega)).1 i hi
  rw [show out i = _ from h1]; simp only [sorted01, decide_eq_decide]; omega

end VerticalTransposeSort
