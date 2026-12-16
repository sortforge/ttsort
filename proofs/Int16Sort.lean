module

public import SelectBitSlice
public import VerticalTransposeSort
public import TopK.Algebra
public import VpmSort.Smooth3

@[expose] public section

namespace Int16Sort

open SelectBitSlice VerticalTransposeSort TopK

/-- Sign-bit XOR bijection mapping `u16` ascending order to `i16` signed order. -/
def flipSign16 (u : BitVec 16) : BitVec 16 := u ^^^ 0x8000#16

/-- Bit-flip bijection mapping `u16` descending order to `i16` signed order. -/
def flipSign16Down (u : BitVec 16) : BitVec 16 := u ^^^ 0x7FFF#16

theorem flipSign16_involutive (u : BitVec 16) : flipSign16 (flipSign16 u) = u := by
  unfold flipSign16; rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem flipSign16Down_involutive (u : BitVec 16) : flipSign16Down (flipSign16Down u) = u := by
  unfold flipSign16Down; rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem flipSign16_preserves_lt (a b : BitVec 16) :
    (flipSign16 a).slt (flipSign16 b) = a.ult b := by
  have hm : (0x8000#16 : BitVec 16) = 1#16 <<< 15 := by decide
  have h := SelectBitSlice.flipSign_preserves_lt 16 (by omega) (flipSign16 a) (flipSign16 b)
  unfold flipSign at h; rw [← hm] at h
  simpa [flipSign16, BitVec.xor_assoc] using h

theorem flipSign16Down_reverses_lt (a b : BitVec 16) :
    (flipSign16Down a).slt (flipSign16Down b) = b.ult a := by
  have hm : (0x7FFF#16 : BitVec 16) = ~~~0x8000#16 := by decide
  have heq : ∀ u : BitVec 16, flipSign16Down u = ~~~(flipSign16 u) := fun u => by
    unfold flipSign16Down flipSign16; rw [hm]; ext i; simp only [BitVec.getElem_xor, BitVec.getElem_not, Bool.xor_not]
  rw [heq a, heq b, (topk_xormask_bv_reverses 16 (by omega) _ _).2, flipSign16_preserves_lt]

/-- Number of `true` entries in `v` on `[0, n)`. -/
def countOnes : Nat → (Nat → Bool) → Nat
  | 0,     _ => 0
  | n + 1, v => countOnes n v + if v n then 1 else 0

private theorem countOnes_le (n : Nat) (v : Nat → Bool) : countOnes n v ≤ n := by
  induction n with | zero => exact Nat.le_refl 0 | succ _ ih => unfold countOnes; split <;> omega

private theorem countOnes_add (a b : Nat) (v : Nat → Bool) :
    countOnes (a + b) v = countOnes a v + countOnes b (fun j => v (a + j)) := by
  induction b with | zero => simp [countOnes] | succ b ih => rw [Nat.add_succ, countOnes, countOnes, ih]; omega

private theorem bitonicClean_congr (m : Nat) (u v : Nat → Bool)
    (h : ∀ i, i < 2 ^ m → u i = v i) (i : Nat) (hi : i < 2 ^ m) :
    bitonicClean m u i = bitonicClean m v i := by
  induction m generalizing u v i with
  | zero => exact h i hi
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    have hhc : ∀ k, k < 2 ^ (m + 1) → halfClean (2 ^ m) u k = halfClean (2 ^ m) v k := fun k hk => by
      simp only [halfClean]; by_cases hk1 : k < 2 ^ m
      · simp only [hk1, ↓reduceIte, h k (by omega), h (k + 2 ^ m) (by omega)]
      · simp only [hk1, show k < 2 * 2 ^ m by omega, ↓reduceIte, h (k - 2 ^ m) (by omega), h k (by omega)]
    simp only [bitonicClean]
    by_cases h1 : i < 2 ^ m
    · simp only [h1, ↓reduceIte]; exact ih _ _ (fun k hk => hhc k (by omega)) i h1
    · simp only [h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
      exact ih _ _ (fun k hk => hhc (2 ^ m + k) (by omega)) (i - 2 ^ m) (by omega)

/-- Power-of-2 intra-vector bitonic sorting network on `2^k` lanes. -/
def bitonicNet : Nat → (Nat → Bool) → (Nat → Bool)
  | 0,     v => v
  | k + 1, v =>
    let h := 2 ^ k
    let L := bitonicNet k v; let R := bitonicNet k (fun j => v (h + j))
    fun i => if i < h then bitonicClean k (revPairLo h L R) i
             else if i < 2 * h then bitonicClean k (revPairHi h L R) (i - h) else v i

/-- `bitonicNet k` sorts every Boolean input on `2^k` lanes. -/
theorem bitonicNet_sorts (k : Nat) (v : Nat → Bool) :
    ∀ i, i < 2 ^ k → bitonicNet k v i = sorted01 (2 ^ k) (countOnes (2 ^ k) v) i := by
  induction k generalizing v with
  | zero =>
    intro i hi; have hi0 : i = 0 := by omega
    subst hi0; simp only [bitonicNet, Nat.pow_zero, countOnes, sorted01]; cases v 0 <;> simp
  | succ k ih =>
    intro i hi
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
    have hcnt : countOnes (2 ^ (k + 1)) v = countOnes (2 ^ k) v + countOnes (2 ^ k) (fun j => v (2 ^ k + j)) := by
      rw [hpow, Nat.two_mul, countOnes_add]
    have hcm := colMerge_sorts k (countOnes (2 ^ k) v) (countOnes (2 ^ k) (fun j => v (2 ^ k + j)))
      (countOnes_le ..) (countOnes_le ..)
    simp only [bitonicNet]
    by_cases h1 : i < 2 ^ k
    · simp only [h1, ↓reduceIte]
      rw [bitonicClean_congr k _ (revPairLo (2 ^ k) (sorted01 (2 ^ k) (countOnes (2 ^ k) v)) (sorted01 (2 ^ k) (countOnes (2 ^ k) fun j => v (2 ^ k + j))))
            (fun j hj => by simp only [revPairLo, ih v j hj, ih _ (2 ^ k - 1 - j) (by omega)]) i h1,
          hcm.1 i h1, hcnt, hpow]
    · simp only [h1, show i < 2 * 2 ^ k by omega, ↓reduceIte]
      rw [bitonicClean_congr k _ (revPairHi (2 ^ k) (sorted01 (2 ^ k) (countOnes (2 ^ k) v)) (sorted01 (2 ^ k) (countOnes (2 ^ k) fun j => v (2 ^ k + j))))
            (fun j hj => by simp only [revPairHi, ih v j hj, ih _ (2 ^ k - 1 - j) (by omega)]) (i - 2 ^ k) (by omega),
          hcm.2 (i - 2 ^ k) (by omega), hcnt, hpow, show 2 ^ k + (i - 2 ^ k) = i by omega]

theorem bitonicNet_isSorted (k : Nat) (v : Nat → Bool) : IsSorted (2 ^ k) (bitonicNet k v) :=
  fun i j hij hj hi => by
    rw [bitonicNet_sorts k v i (by omega)] at hi
    rw [bitonicNet_sorts k v j hj]
    exact sorted01_isSorted (2 ^ k) (countOnes (2 ^ k) v) i j hij hj hi

theorem bitonicLane8_sorts  (v : Nat → Bool) : ∀ i, i < 8  → bitonicNet 3 v i = sorted01 8  (countOnes 8  v) i := bitonicNet_sorts 3 v
theorem bitonicLane16_sorts (v : Nat → Bool) : ∀ i, i < 16 → bitonicNet 4 v i = sorted01 16 (countOnes 16 v) i := bitonicNet_sorts 4 v
theorem bitonicLane32_sorts (v : Nat → Bool) : ∀ i, i < 32 → bitonicNet 5 v i = sorted01 32 (countOnes 32 v) i := bitonicNet_sorts 5 v

/-- AVX2 (`w=4`, 16 lanes) and AVX-512BW (`w=5`, 32 lanes) smooth-3 `int16` VPM-Sort (`N=768`: `M=48` and `M=24`). -/
theorem int16_vpm_smooth3_sorts (w m : Nat) (revHi : Bool) (cols : Nat → Nat → Bool) (ws : Nat → Nat)
    (hws : ∀ c, c < 2 ^ w → ws c ≤ 3 * 2 ^ m)
    (hcol : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ m → cols c i = sorted01 (3 * 2 ^ m) (ws c) i) :
    ∀ idx, idx < 2 ^ w * (3 * 2 ^ m) →
      VpmSort.vtMergeCols3 m revHi w cols idx = sorted01 (2 ^ w * (3 * 2 ^ m)) (sumWeights (2 ^ w) ws) idx :=
  VpmSort.vtSort3_sorts m w revHi cols ws hws hcol

end Int16Sort