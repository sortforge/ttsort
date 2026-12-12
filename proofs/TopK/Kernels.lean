module

public import VpmSort
public import TopK.Algebra

@[expose] public section

namespace TopK

open PeriodicMerge
open VerticalTransposeSort
open VpmSort

/-- 16-gate `k = 2` streaming top-2 network on 10 wires. -/
def tk_s2x1p8_net : List TGate :=
  [ .full 1 5, .full 2 6, .full 3 7, .full 4 8, .full 0 4, .full 1 3, .full 2 9, .half 5 7
  , .full 1 2, .half 3 6, .half 4 8, .half 5 9, .half 0 5, .half 1 4, .half 2 3, .half 0 2 ]

private def checkS2x1p8Slice (hi : Nat) : Bool :=
  allPow2 8 0 fun lo =>
    let m := lo ||| (hi <<< 8); let y := applyTGatesMask tk_s2x1p8_net m
    (if !y.testBit 0 then 1 else 0) + (if !y.testBit 1 then 1 else 0) ==
      min (countZeros1D 10 (fun i => m.testBit i)) 2

theorem tk_s2x1p8_valid (v : Nat → Bool) :
    countZeros1D 2 (applyTGates tk_s2x1p8_net v) = min (countZeros1D 10 v) 2 := by
  let m := encodeMask 10 v
  have hm_lt : m < 1024 := by simpa [m] using encodeMask_lt 10 v
  have hslice : checkS2x1p8Slice (m / 256) = true := by
    have : m / 256 = 0 ∨ m / 256 = 1 ∨ m / 256 = 2 ∨ m / 256 = 3 := by omega
    rcases this with h | h | h | h <;> (rw [h]; decide +kernel)
  have hmem := beq_iff_eq.mp (allPow2_sound 8 0 _ hslice (m % 256) (Nat.zero_le _) (by omega))
  have hm_eq : (m % 256) ||| ((m / 256) <<< 8) = m := by
    apply Nat.eq_of_testBit_eq; intro i
    rw [testBit_or_shift (k := 8) (by omega)]
    by_cases hi8 : i < 8
    · simpa [hi8, show (256 : Nat) = 2 ^ 8 by decide] using Nat.testBit_mod_two_pow m 8 i
    · simp only [hi8, ↓reduceIte, show m / 256 = m >>> 8 by rw [Nat.shiftRight_eq_div_pow],
                 Nat.testBit_shiftRight, show 8 + (i - 8) = i by omega]
  rw [hm_eq, countZeros1D_encodeMask] at hmem
  have h0 := (applyTGates_congr 10 tk_s2x1p8_net _ v (by decide) (testBit_encodeMask 10 v) 0 (by omega)).symm
  have h1 := (applyTGates_congr 10 tk_s2x1p8_net _ v (by decide) (testBit_encodeMask 10 v) 1 (by omega)).symm
  rw [← testBit_applyTGatesMask tk_s2x1p8_net (by decide) m 0] at h0
  rw [← testBit_applyTGatesMask tk_s2x1p8_net (by decide) m 1] at h1
  rw [← hmem]; simp only [countZeros1D, sumRange, h0, h1]
  cases (applyTGatesMask tk_s2x1p8_net m).testBit 0 <;>
    cases (applyTGatesMask tk_s2x1p8_net m).testBit 1 <;> rfl

def tk_sort3_net : List (Nat × Nat) := [(1,2),(0,2),(0,1)]
theorem tk_sort3_sorts (v : Nat → Bool) :
    IsSortedWithZeros 3 (countZeros1D 3 v) (applyCEs tk_sort3_net v) :=
  sorts_of_checkSortMask 3 tk_sort3_net (by decide) (by decide) (by decide) v

/-- 12-gate `k = 3` streaming network folding 5 elements into a sorted 3-element bank. -/
def tk_s3p5_net : List TGate :=
  [ .full 3 4, .full 5 6, .full 0 7, .full 3 5, .full 0 3, .half 1 5
  , .half 6 7, .full 1 3, .half 4 6, .full 1 4, .half 2 3, .half 2 4 ]

private def checkS3p5 : Bool :=
  allUpTo 4 fun za => allPow2 5 0 fun u =>
    (applyTGatesMask tk_s3p5_net (sortedMask 3 za ||| (u <<< 3)) &&& 7) ==
      sortedMask 3 (min (za + countZeros1D 5 (fun i => u.testBit i)) 3)

theorem tk_s3p5_valid (za : Nat) (hza : za ≤ 3) (u : Nat → Bool) :
    let v : Nat → Bool := fun i => if i < 3 then decide (za ≤ i) else u (i - 3)
    IsSortedWithZeros 3 (min (za + countZeros1D 5 u) 3) (applyTGates tk_s3p5_net v) := by
  let um := encodeMask 5 u
  have heq := beq_iff_eq.mp (allPow2_sound 5 0 _
    (allUpTo_sound 4 _ (by decide +kernel : checkS3p5 = true) za (by omega))
    um (Nat.zero_le _) (by simpa [um] using encodeMask_lt 5 u))
  rw [countZeros1D_encodeMask] at heq
  exact isSorted_of_tgateMask 8 3 _ tk_s3p5_net (sortedMask 3 za ||| (um <<< 3)) _
    (by omega) (Nat.min_le_right ..) (by decide) (by decide)
    (fun i hi => by
      rw [testBit_or_shift (sortedMask_lt 3 za)]; split
      · exact testBit_sortedMask 3 za i hza ‹_›
      · exact testBit_encodeMask 5 u (i - 3) (by omega)) heq

/-- 13-gate `k = 4` streaming network folding 4 elements into a sorted 4-element bank. -/
def tk_s4p4_net : List TGate :=
  [ .full 4 6, .full 5 7, .full 0 6, .full 1 5, .half 2 7, .half 3 4
  , .full 0 1, .full 2 3, .half 5 6, .full 1 2, .half 3 5, .full 0 1, .full 2 3 ]

private def checkS4p4 : Bool :=
  allUpTo 5 fun za => allPow2 4 0 fun u =>
    (applyTGatesMask tk_s4p4_net (sortedMask 4 za ||| (u <<< 4)) &&& 15) ==
      sortedMask 4 (min (za + countZeros1D 4 (fun i => u.testBit i)) 4)

theorem tk_s4p4_valid (za : Nat) (hza : za ≤ 4) (u : Nat → Bool) :
    let v : Nat → Bool := fun i => if i < 4 then decide (za ≤ i) else u (i - 4)
    IsSortedWithZeros 4 (min (za + countZeros1D 4 u) 4) (applyTGates tk_s4p4_net v) := by
  let um := encodeMask 4 u
  have heq := beq_iff_eq.mp (allPow2_sound 4 0 _
    (allUpTo_sound 5 _ (by decide +kernel : checkS4p4 = true) za (by omega))
    um (Nat.zero_le _) (by simpa [um] using encodeMask_lt 4 u))
  rw [countZeros1D_encodeMask] at heq
  exact isSorted_of_tgateMask 8 4 _ tk_s4p4_net (sortedMask 4 za ||| (um <<< 4)) _
    (by omega) (Nat.min_le_right ..) (by decide) (by decide)
    (fun i hi => by
      rw [testBit_or_shift (sortedMask_lt 4 za)]; split
      · exact testBit_sortedMask 4 za i hza ‹_›
      · exact testBit_encodeMask 4 u (i - 4) (by omega)) heq

def tk_sort4_net : List (Nat × Nat) := [(0,1),(2,3),(0,2),(1,3),(1,2)]
theorem tk_sort4_sorts (v : Nat → Bool) :
    IsSortedWithZeros 4 (countZeros1D 4 v) (applyCEs tk_sort4_net v) :=
  sorts_of_checkSortMask 4 tk_sort4_net (by decide) (by decide) (by decide) v

/-- 15-gate 3-way top-4 merger on three sorted 4-tuples. -/
def tk_m3x4_net : List TGate :=
  [ .half 2 6, .half 3 7, .half 0 11, .half 1 10, .full 5 8, .full 0 5, .full 1 4, .half 2 9
  , .half 3 8, .full 2 5, .half 3 4, .full 1 2, .half 3 5, .full 0 1, .full 2 3 ]

private def checkM3x4 : Bool :=
  allUpTo 5 fun z0 => allUpTo 5 fun z1 => allUpTo 5 fun z2 =>
    let inp := (sortedMask 4 z0 ||| (sortedMask 4 z1 <<< 4)) ||| (sortedMask 4 z2 <<< 8)
    (applyTGatesMask tk_m3x4_net inp &&& 15) == sortedMask 4 (min (z0 + z1 + z2) 4)

theorem tk_m3x4_valid (z0 z1 z2 : Nat) (h0 : z0 ≤ 4) (h1 : z1 ≤ 4) (h2 : z2 ≤ 4) :
    let v : Nat → Bool := fun i =>
      if i < 4 then decide (z0 ≤ i) else if i < 8 then decide (z1 ≤ i - 4) else decide (z2 ≤ i - 8)
    IsSortedWithZeros 4 (min (z0 + z1 + z2) 4) (applyTGates tk_m3x4_net v) := by
  have heq := beq_iff_eq.mp (allUpTo_sound 5 _ (allUpTo_sound 5 _
    (allUpTo_sound 5 _ (by decide +kernel : checkM3x4 = true) z0 (by omega)) z1 (by omega)) z2 (by omega))
  have hlo : sortedMask 4 z0 ||| (sortedMask 4 z1 <<< 4) < 2 ^ 8 :=
    Nat.or_lt_two_pow (Nat.lt_trans (sortedMask_lt 4 z0) (by decide))
      (by rw [Nat.shiftLeft_eq]; have := sortedMask_lt 4 z1; omega)
  exact isSorted_of_tgateMask 12 4 _ tk_m3x4_net _ _ (by omega) (Nat.min_le_right ..) (by decide) (by decide)
    (fun i hi => by
      rw [testBit_or_shift hlo]; by_cases h8 : i < 8
      · simp only [h8, ↓reduceIte]
        rw [testBit_or_shift (sortedMask_lt 4 z0)]
        by_cases h4 : i < 4
        · simp [h4, testBit_sortedMask 4 z0 i h0 h4]
        · simp [h4, testBit_sortedMask 4 z1 (i - 4) h1 (by omega)]
      · simp [h8, show ¬(i < 4) by omega, testBit_sortedMask 4 z2 (i - 8) h2 (by omega)]) heq

/-- 54-gate top-8 selection network on 16 wires. -/
def tk_s8_16_net : List TGate :=
  [ .full 0 1, .full 2 3, .full 4 5, .full 6 7, .full 8 9, .full 10 11, .full 12 13, .full 14 15
  , .full 0 2, .full 1 3, .full 4 6, .full 5 7, .full 8 10, .full 9 11, .full 12 14, .full 13 15
  , .full 0 4, .full 1 5, .full 2 6, .full 3 7, .full 8 12, .full 9 13, .full 10 14, .full 11 15
  , .full 0 8, .full 1 9, .full 2 10, .full 3 11, .full 4 12, .full 5 13, .full 6 14, .half 7 15
  , .full 5 10, .full 6 9, .full 3 12, .half 13 14, .half 7 11, .full 1 2, .full 4 8, .full 1 4
  , .half 7 13, .full 2 8, .full 2 4, .full 5 6, .half 9 10, .full 3 8, .half 7 12, .full 6 8
  , .full 3 5, .half 7 9, .full 3 4, .full 5 6, .half 7 8, .full 6 7 ]

/-- Register-scheduled permutation of `tk_s8_16_net`. -/
def tk_s8_16_pebble_net : List TGate :=
  [ .full 0 1, .full 2 3, .full 0 2, .full 1 3, .full 4 5, .full 6 7, .full 4 6, .full 5 7
  , .full 0 4, .full 1 5, .full 2 6, .full 3 7, .full 8 9, .full 10 11, .full 8 10, .full 9 11
  , .full 12 13, .full 14 15, .full 12 14, .full 13 15, .full 8 12, .full 0 8, .full 9 13
  , .full 10 14, .full 11 15, .full 1 9, .full 2 10, .full 3 11, .full 1 2, .half 7 15
  , .half 7 11, .full 4 12, .full 3 12, .full 4 8, .full 1 4, .full 2 8, .full 2 4, .full 3 8
  , .full 5 13, .full 5 10, .full 6 14, .half 13 14, .half 7 13, .half 7 12, .full 6 9
  , .half 9 10, .half 7 9, .full 5 6, .full 6 8, .half 7 8, .full 3 5, .full 3 4, .full 5 6, .full 6 7 ]

private def tk_s8_16_tail30 : List TGate := tk_s8_16_net.drop 24
private def tk_s8_16_re : List TGate :=
  (q3_net.map fun p => TGate.full p.1 p.2) ++
  (q3_net.map fun p => TGate.full (p.1 + 8) (p.2 + 8)) ++ tk_s8_16_tail30

private def checkS8_16Tail : Bool :=
  q3ImgZ.all fun pa => q3ImgZ.all fun pb =>
    (applyTGatesMask tk_s8_16_tail30 (pa.1 ||| (pb.1 <<< 8)) &&& 255) == sortedMask 8 (min (pa.2 + pb.2) 8)

private theorem applyTGates_map_full (cs : List (Nat × Nat)) (v : Nat → Bool) :
    applyTGates (cs.map fun p => TGate.full p.1 p.2) v = applyCEs cs v := by
  induction cs generalizing v with | nil => rfl | cons p rest ih => exact ih (applyCE p.1 p.2 v)

theorem tk_s8_16_valid (v : Nat → Bool) :
    IsSortedWithZeros 8 (min (countZeros1D 16 v) 8) (applyTGates tk_s8_16_net v) := by
  rw [applyTGates_topoEquivT tk_s8_16_net tk_s8_16_re (by decide +kernel)]
  let vhi : Nat → Bool := fun i => v (i + 8)
  have hqlo := q3_maps_to_imgZ v; have hqhi := q3_maps_to_imgZ vhi
  let a := applyCEsMask q3_net (encodeMask 8 v); let b := applyCEsMask q3_net (encodeMask 8 vhi)
  have heq := beq_iff_eq.mp (List.all_eq_true.mp
    (List.all_eq_true.mp (by decide +kernel : checkS8_16Tail = true) (a, countZeros1D 8 v) hqlo.1)
    (b, countZeros1D 8 vhi) hqhi.1)
  have hZ : countZeros1D 8 v + countZeros1D 8 vhi = countZeros1D 16 v := by
    simp [countZeros1D, sumRange, vhi]; omega
  rw [hZ] at heq
  unfold tk_s8_16_re
  rw [applyTGates_append, applyTGates_append, applyTGates_map_full,
      show (q3_net.map fun p => TGate.full (p.1 + 8) (p.2 + 8)) =
        ((q3_net.map fun p => (p.1 + 8, p.2 + 8)).map fun p => TGate.full p.1 p.2) by rw [List.map_map]; rfl,
      applyTGates_map_full]
  exact isSorted_of_tgateMask 16 8 _ tk_s8_16_tail30 (a ||| (b <<< 8)) _
    (by omega) (Nat.min_le_right ..) (by decide) (by decide)
    (fun u hu => by
      rw [testBit_or_shift (k := 8) (by simpa using hqlo.2.1)]
      by_cases hu8 : u < 8
      · simp [hu8, (applyCEs_shift8 q3_net q3_net_bounds _).1 u hu8, hqlo.2.2 u hu8]; rfl
      · simp only [hu8, ↓reduceIte]
        rw [show u = (u - 8) + 8 by omega, (applyCEs_shift8 q3_net q3_net_bounds _).2 (u - 8)]
        have hfun : (fun i => applyCEs q3_net v (i + 8)) = vhi :=
          funext fun i => applyCEs_lo8_untouched q3_net q3_net_bounds v (i + 8) (by omega)
        rw [hfun, hqhi.2.2 (u - 8) (by omega)]; rfl) heq

theorem tk_s8_16_pebble_valid (v : Nat → Bool) :
    IsSortedWithZeros 8 (min (countZeros1D 16 v) 8) (applyTGates tk_s8_16_pebble_net v) := by
  rw [applyTGates_topoEquivT tk_s8_16_pebble_net tk_s8_16_net (by decide +kernel)]
  exact tk_s8_16_valid v

/-- 65-comparator Batcher odd-even merger on two sorted 16-element sequences. -/
def tk_m32_net : List (Nat × Nat) :=
  (List.range 8).flatMap (fun j => [(j, j + 16), (j + 8, j + 24), (j + 8, j + 16)]) ++
  ([4, 12, 20].flatMap fun b =>
    [ (b, b + 4), (b + 1, b + 5), (b + 2, b + 6), (b + 3, b + 7)
    , (b - 2, b), (b - 1, b + 1), (b + 2, b + 4), (b + 3, b + 5)
    , (b - 3, b - 2), (b - 1, b), (b + 1, b + 2), (b + 3, b + 4) ]) ++
  [ (26, 28), (27, 29), (25, 26), (27, 28), (29, 30) ]

private def checkM32 : Bool :=
  allUpTo 17 fun z0 => allUpTo 17 fun z1 =>
    applyCEsMask tk_m32_net (sortedMask 16 z0 ||| (sortedMask 16 z1 <<< 16)) == sortedMask 32 (z0 + z1)

theorem tk_m32_oddeven_valid (z0 z1 : Nat) (h0 : z0 ≤ 16) (h1 : z1 ≤ 16) :
    let v : Nat → Bool := fun i => if i < 16 then decide (z0 ≤ i) else decide (z1 ≤ i - 16)
    IsSortedWithZeros 32 (z0 + z1) (applyCEs tk_m32_net v) := by
  have heq := beq_iff_eq.mp (allUpTo_sound 17 _
    (allUpTo_sound 17 _ (by decide +kernel : checkM32 = true) z0 (by omega)) z1 (by omega))
  exact isSorted_of_ceMask 32 (z0 + z1) tk_m32_net _ _ (by omega) (by decide) (by decide)
    (fun i hi => by
      rw [testBit_or_shift (sortedMask_lt 16 z0)]; split
      · exact testBit_sortedMask 16 z0 i h0 ‹_›
      · exact testBit_sortedMask 16 z1 (i - 16) h1 (by omega)) heq

theorem tk_bitonic_topk_exact (p za zb : Nat) (hza : za ≤ 2 ^ p) (hzb : zb ≤ 2 ^ p) :
    ∀ i, i < 2 ^ p →
      bitonicClean p (fun j => sorted01 (2 ^ p) (2 ^ p - za) j && sorted01 (2 ^ p) (2 ^ p - zb) (2 ^ p - 1 - j)) i =
        sorted01 (2 ^ p) (2 ^ p - min (za + zb) (2 ^ p)) i :=
  halfCE_topK_exact p za zb hza hzb

end TopK
