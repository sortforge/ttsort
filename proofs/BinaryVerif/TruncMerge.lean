module

public import BinaryVerif.Circuit

@[expose] public section

namespace BinaryVerif

open VerticalTransposeSort

/-- One Knuth bitonic layer at stride `s` truncated to `[0, n)`. -/
def truncLayer (s n : Nat) (v : Nat → Bool) : Nat → Bool := fun i =>
  if i < n then
    if (i / s) % 2 == 0 then if i + s < n then v i && v (i + s) else v i
    else v (i - s) || v i
  else v i

/-- Truncated Knuth bitonic merge on `[0, n)` starting at stride `2^k`. -/
def bitonicMergeTrunc : Nat → Nat → (Nat → Bool) → (Nat → Bool)
  | 0,     n, v => truncLayer 1 n v
  | k + 1, n, v => bitonicMergeTrunc k n (truncLayer (2 ^ (k + 1)) n v)

private def knuthLayer (s : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun i => if (i / s) % 2 == 0 then v i && v (i + s) else v (i - s) || v i

private def knuthClean : Nat → (Nat → Bool) → (Nat → Bool)
  | 0,     v => v
  | m + 1, v => knuthClean m (knuthLayer (2 ^ m) v)

private theorem truncLayer_eq_knuthLayer (s n : Nat) (v : Nat → Bool) (htop : ∀ i, n ≤ i → v i = true) (i : Nat) :
    truncLayer s n v i = knuthLayer s v i := by
  unfold truncLayer knuthLayer
  by_cases hi : i < n
  · simp only [hi, ↓reduceIte]; split
    · by_cases his : i + s < n
      · simp [his]
      · simp [his, htop (i + s) (by omega)]
    · rfl
  · simp only [hi, ↓reduceIte, htop i (by omega)]; split <;> simp [htop (i + s) (by omega)]

private theorem knuthLayer_shift (s off : Nat) (hs : 0 < s) (hdvd : 2 * s ∣ off) (v : Nat → Bool) (i : Nat) :
    knuthLayer s v (off + i) = knuthLayer s (fun j => v (off + j)) i := by
  rcases hdvd with ⟨q, rfl⟩; unfold knuthLayer
  have hdiv : (2 * s * q + i) / s = 2 * q + i / s := by
    rw [show 2 * s * q + i = i + s * (2 * q) by rw [Nat.add_comm, Nat.mul_assoc, Nat.mul_comm 2 (s * q), Nat.mul_assoc, Nat.mul_comm q 2],
        Nat.add_mul_div_left _ _ hs, Nat.add_comm]
  simp only [hdiv, Nat.mul_add_mod]
  cases h0 : ((i / s) % 2 == 0)
  · have his : s ≤ i := Nat.le_of_not_lt fun h => by simp [Nat.div_eq_of_lt h] at h0
    simp only [Bool.false_eq_true, ↓reduceIte, show 2 * s * q + i - s = 2 * s * q + (i - s) by omega]
  · simp only [↓reduceIte, Nat.add_assoc]

private theorem knuthClean_shift (m off : Nat) (hdvd : 2 ^ m ∣ off) (v : Nat → Bool) (i : Nat) :
    knuthClean m v (off + i) = knuthClean m (fun j => v (off + j)) i := by
  induction m generalizing v with
  | zero => rfl
  | succ m ih =>
    simp only [knuthClean]
    have hd1 : 2 ^ m ∣ off := Nat.dvd_trans ⟨2, by rw [Nat.pow_succ]⟩ hdvd
    have hd2 : 2 * 2 ^ m ∣ off := by simpa [Nat.pow_succ, Nat.mul_comm] using hdvd
    rw [ih hd1, show (fun j => knuthLayer (2 ^ m) v (off + j)) = knuthLayer (2 ^ m) (fun j => v (off + j)) from
      funext fun j => knuthLayer_shift (2 ^ m) off (Nat.two_pow_pos m) hd2 v j]

theorem bitonicClean_congr_bv (m : Nat) (u w : Nat → Bool)
    (heq : ∀ j, j < 2 ^ m → u j = w j) (i : Nat) (hi : i < 2 ^ m) :
    bitonicClean m u i = bitonicClean m w i := by
  induction m generalizing u w i with
  | zero => exact heq i hi
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    have hhc : ∀ k, k < 2 ^ (m + 1) → halfClean (2 ^ m) u k = halfClean (2 ^ m) w k := fun k hk => by
      unfold halfClean; by_cases h1 : k < 2 ^ m
      · simp [h1, heq k (by omega), heq (k + 2 ^ m) (by omega)]
      · simp [h1, show k < 2 * 2 ^ m by omega, heq (k - 2 ^ m) (by omega), heq k (by omega)]
    simp only [bitonicClean]
    by_cases h1 : i < 2 ^ m
    · simp only [h1, ↓reduceIte]; exact ih _ _ (fun k hk => hhc k (by omega)) i h1
    · simp only [h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
      exact ih _ _ (fun k hk => hhc (2 ^ m + k) (by omega)) (i - 2 ^ m) (by omega)

private theorem knuthClean_eq_bitonicClean (m : Nat) (v : Nat → Bool) (i : Nat) (hi : i < 2 ^ m) :
    knuthClean m v i = bitonicClean m v i := by
  induction m generalizing v i with
  | zero => rfl
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    have hlayer : ∀ j, j < 2 ^ (m + 1) → knuthLayer (2 ^ m) v j = halfClean (2 ^ m) v j := fun j hj => by
      unfold knuthLayer halfClean; by_cases h1 : j < 2 ^ m
      · simp [h1, Nat.div_eq_of_lt h1]
      · have hdiv : j / 2 ^ m = 1 := by
          rw [show j = (j - 2 ^ m) + 2 ^ m * 1 by omega, Nat.add_mul_div_left _ _ (Nat.two_pow_pos m), Nat.div_eq_of_lt (by omega)]
        simp [h1, show j < 2 * 2 ^ m by omega, hdiv]
    simp only [knuthClean, bitonicClean]
    by_cases h1 : i < 2 ^ m
    · simp only [h1, ↓reduceIte]; rw [ih _ i h1]
      exact bitonicClean_congr_bv m _ _ (fun j hj => hlayer j (by omega)) i h1
    · simp only [h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
      have hsh := knuthClean_shift m (2 ^ m) (Nat.dvd_refl _) (knuthLayer (2 ^ m) v) (i - 2 ^ m)
      rw [show 2 ^ m + (i - 2 ^ m) = i by omega] at hsh
      rw [hsh, ih _ (i - 2 ^ m) (by omega)]
      exact bitonicClean_congr_bv m _ _ (fun j hj => hlayer (2 ^ m + j) (by omega)) (i - 2 ^ m) (by omega)

private theorem bitonicMergeTrunc_eq_knuthClean (k n : Nat) (v : Nat → Bool)
    (htop : ∀ i, n ≤ i → v i = true) (i : Nat) :
    bitonicMergeTrunc k n v i = knuthClean (k + 1) v i := by
  induction k generalizing v with
  | zero => simpa [bitonicMergeTrunc, knuthClean] using truncLayer_eq_knuthLayer 1 n v htop i
  | succ k ih =>
    simp only [bitonicMergeTrunc, knuthClean]
    have hstep : truncLayer (2 ^ (k + 1)) n v = knuthLayer (2 ^ (k + 1)) v := funext (truncLayer_eq_knuthLayer _ n v htop)
    rw [hstep]; exact ih _ (fun j hj => by rw [← hstep]; unfold truncLayer; simp [show ¬(j < n) by omega, htop j hj])

theorem bitonicMergeTrunc_congr (r n : Nat) (u w : Nat → Bool)
    (heq : ∀ idx, idx < n → u idx = w idx) :
    ∀ idx, idx < n → bitonicMergeTrunc r n u idx = bitonicMergeTrunc r n w idx := by
  have hlayer : ∀ s a b, (∀ idx, idx < n → a idx = b idx) → ∀ idx, idx < n → truncLayer s n a idx = truncLayer s n b idx := by
    intro s a b h idx hidx; unfold truncLayer; simp only [hidx, ↓reduceIte]
    cases (idx / s) % 2 == 0
    · simp only [Bool.false_eq_true, ↓reduceIte, h (idx - s) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hidx), h idx hidx]
    · simp only [↓reduceIte]
      by_cases hs : idx + s < n
      · simp [hs, h idx hidx, h (idx + s) hs]
      · simp [hs, h idx hidx]
  induction r generalizing u w with
  | zero => exact hlayer 1 u w heq
  | succ r ih => exact ih _ _ (hlayer (2 ^ (r + 1)) u w heq)

private theorem mod_add_wrap (x M : Nat) (hx : x < 2 * M) :
    x % M = if x < M then x else x - M := by
  by_cases h : x < M
  · simp [h, Nat.mod_eq_of_lt h]
  · simp only [h, ↓reduceIte]
    calc x % M = ((x - M) + M) % M := by congr 1; omega
      _ = (x - M) % M := Nat.add_mod_right _ _
      _ = x - M := Nat.mod_eq_of_lt (by omega)

/-- Truncated bitonic merge sorts a descending `2^k`-prefix followed by an ascending `(n - 2^k)`-suffix. -/
theorem bitonicMergeTrunc_sorts (k n wa wb : Nat)
    (hq_lt : 2 ^ k < n) (hn_le : n ≤ 2 ^ (k + 1))
    (hwa : wa ≤ 2 ^ k) (hwb : wb ≤ n - 2 ^ k) (v : Nat → Bool)
    (hleft : ∀ i, i < 2 ^ k → v i = decide (i < wa))
    (hright : ∀ j, j < n - 2 ^ k → v (2 ^ k + j) = sorted01 (n - 2 ^ k) wb j) :
    ∀ i, i < n → bitonicMergeTrunc k n v i = sorted01 n (wa + wb) i := by
  intro i hi
  let M := 2 ^ (k + 1)
  have hM : M = 2 * 2 ^ k := by dsimp [M]; rw [Nat.pow_succ]; omega
  let vpad : Nat → Bool := fun idx => if idx < n then v idx else true
  rw [bitonicMergeTrunc_congr k n v vpad (fun idx hidx => by simp [vpad, hidx]) i hi,
      bitonicMergeTrunc_eq_knuthClean k n vpad (fun idx hidx => by simp [vpad, show ¬(idx < n) by omega]) i,
      knuthClean_eq_bitonicClean (k + 1) vpad i (by omega)]
  let s := M - (n - wb); let W := wa + wb + (M - n)
  have hvpad : ∀ idx, idx < M → vpad idx = cyclic01 M s W idx := fun idx hidx => by
    simp only [vpad, cyclic01, mod_add_wrap (idx + s) M (by omega)]
    by_cases h1 : idx < 2 ^ k
    · simp only [show idx < n by omega, ↓reduceIte, hleft idx h1, decide_eq_decide]; split <;> omega
    · by_cases h2 : idx < n
      · simp only [h2, ↓reduceIte]
        have hrr := hright (idx - 2 ^ k) (by omega); rw [show 2 ^ k + (idx - 2 ^ k) = idx by omega] at hrr
        rw [hrr]; simp only [sorted01, decide_eq_decide]; split <;> omega
      · simp only [h2, ↓reduceIte]; symm; rw [decide_eq_true_eq]; split <;> omega
  rw [bitonicClean_congr_bv (k + 1) vpad (cyclic01 M s W) hvpad i (by omega),
      bitonicClean_sorts (k + 1) s W (by omega) i (by omega)]
  exact decide_eq_decide.mpr (by omega)

end BinaryVerif