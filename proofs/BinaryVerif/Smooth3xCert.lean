module

public import PeriodicMerge.Shift
public import VpmSort.Kernels

/-!
Finite kernel certificates for smooth `3 * 2^k` VPM-Sort primitives:
- `vs12_net`: 39-comparator 12-wire sorting network (`4 × sort3` + `vm4_3_net`)
- `vm4_3_net`: 27-comparator 4-way merger of sorted triples
- `vm2_6_net`: 17-comparator 2-way merger of sorted 6-tuples
- `f2_8_d2`: period-8, span-2 periodic fixup network matching `vf2_8_reg`
-/

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

/-- 39-comparator 12-wire sorting network matching `VPM_VS12_BODY`. -/
def vs12_net : List (Nat × Nat) :=
  [ (0,8),(0,4),(4,8),(1,9),(1,5),(5,9),(0,1),(4,5),(8,9)
  , (2,10),(2,6),(6,10),(3,11),(3,7),(7,11),(2,3),(0,2),(1,3),(1,2)
  , (6,7),(4,6),(5,7),(5,6),(1,4),(10,11),(9,11),(8,10),(9,10),(7,10)
  , (2,8),(3,9),(3,8),(2,4),(7,9),(3,5),(6,8),(3,4),(5,6),(7,8) ]

/-- 27-comparator 4-way merger of row-interleaved sorted triples matching `vm4_3`. -/
def vm4_3_net : List (Nat × Nat) :=
  [ (0,1),(2,3),(0,2),(1,3),(1,2),(4,5),(6,7),(4,6),(5,7),(5,6),(1,4)
  , (8,9),(10,11),(9,11),(8,10),(9,10),(7,10),(2,8),(3,9),(3,8),(2,4)
  , (7,9),(3,5),(6,8),(3,4),(5,6),(7,8) ]

/-- 17-comparator 2-way Batcher merger of 6+6 matching `vm2_6`. -/
def vm2_6_net : List (Nat × Nat) :=
  [ (0,6),(2,8),(4,10),(2,6),(4,8),(4,6)
  , (1,7),(3,9),(5,11),(3,7),(5,9),(5,7)
  , (1,2),(3,4),(5,6),(7,8),(9,10) ]

/-- Period-8, span-2 periodic fixup matching `vf2_8_reg` (12 templates, 137 gates at `R = 12`). -/
def f2_8_d2 : List PGate :=
  [ { u := 4, s := 4 }, { u := 5, s := 4 }, { u := 6, s := 4 }, { u := 7, s := 4 }
  , { u := 2, s := 2 }, { u := 3, s := 2 }, { u := 6, s := 2 }, { u := 7, s := 2 }
  , { u := 1, s := 1 }, { u := 3, s := 1 }, { u := 5, s := 1 }, { u := 7, s := 1 } ]

/-- Two concatenated sorted 6-element 0-1 halves with zero-counts `z0, z1`. -/
def halfCat6 (z0 z1 : Nat) : Nat → Bool := fun i =>
  if i < 6 then decide (z0 ≤ i) else decide (z1 ≤ i - 6)

private def checkVm43Z0 (z0 : Nat) : Bool :=
  allUpTo 4 fun z1 => allUpTo 4 fun z2 => allUpTo 4 fun z3 =>
    applyCEsMask vm4_3_net (encodeMask 12 (quarterInterleave z0 z1 z2 z3)) == sortedMask 12 (z0 + z1 + z2 + z3)

theorem vm4_3_sorts (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ 3) (h1 : z1 ≤ 3) (h2 : z2 ≤ 3) (h3 : z3 ≤ 3) :
    IsSortedWithZeros 12 (z0 + z1 + z2 + z3) (applyCEs vm4_3_net (quarterInterleave z0 z1 z2 z3)) := by
  have hok : checkVm43Z0 z0 = true := by
    have hz : z0 = 0 ∨ z0 = 1 ∨ z0 = 2 ∨ z0 = 3 := by omega
    rcases hz with rfl | rfl | rfl | rfl <;> decide +kernel
  have heq := beq_iff_eq.mp (allUpTo_sound 4 _ (allUpTo_sound 4 _ (allUpTo_sound 4 _ hok z1 (by omega)) z2 (by omega)) z3 (by omega))
  exact isSorted_of_ceMask 12 (z0 + z1 + z2 + z3) vm4_3_net _ _ (by omega)
    (by decide) (by decide) (testBit_encodeMask 12 _) heq

private def vs12_triples : List (Nat × Nat) :=
  [ (0,8),(0,4),(4,8),(1,9),(1,5),(5,9),(2,10),(2,6),(6,10),(3,11),(3,7),(7,11) ]

private def z3 (a b c : Bool) : Nat :=
  (if a = false then 1 else 0) + (if b = false then 1 else 0) + (if c = false then 1 else 0)

private theorem sort3_eq (a b c : Bool) :
    ((a && c) && b) = decide (z3 a b c ≤ 0) ∧
    (((a && c) || b) && (a || c)) = decide (z3 a b c ≤ 1) ∧
    (((a && c) || b) || (a || c)) = decide (z3 a b c ≤ 2) := by
  cases a <;> cases b <;> cases c <;> decide

private theorem z3_le (a b c : Bool) : z3 a b c ≤ 3 := by
  cases a <;> cases b <;> cases c <;> decide

theorem vs12_sorts (v : Nat → Bool) :
    IsSortedWithZeros 12 (countZeros1D 12 v) (applyCEs vs12_net v) := by
  rw [applyCEs_topoEquiv vs12_net (vs12_triples ++ vm4_3_net) (by decide +kernel), applyCEs_append]
  let z0 := z3 (v 0) (v 4) (v 8); let z1 := z3 (v 1) (v 5) (v 9)
  let z2 := z3 (v 2) (v 6) (v 10); let z3' := z3 (v 3) (v 7) (v 11)
  have hZ : z0 + z1 + z2 + z3' = countZeros1D 12 v := by
    simp only [z0, z1, z2, z3', z3, countZeros1D, sumRange]; omega
  have hpre : ∀ w, w < 12 → applyCEs vs12_triples v w = quarterInterleave z0 z1 z2 z3' w := fun w hw => by
    have h0 := sort3_eq (v 0) (v 4) (v 8); have h1 := sort3_eq (v 1) (v 5) (v 9)
    have h2 := sort3_eq (v 2) (v 6) (v 10); have h3 := sort3_eq (v 3) (v 7) (v 11)
    have h12 : w = 0 ∨ w = 1 ∨ w = 2 ∨ w = 3 ∨ w = 4 ∨ w = 5 ∨
               w = 6 ∨ w = 7 ∨ w = 8 ∨ w = 9 ∨ w = 10 ∨ w = 11 := by omega
    rcases h12 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp only [vs12_triples, applyCEs, applyCE, quarterInterleave] <;>
      simp [z0, z1, z2, z3', h0, h1, h2, h3]
  have hm := vm4_3_sorts z0 z1 z2 z3' (z3_le _ _ _) (z3_le _ _ _) (z3_le _ _ _) (z3_le _ _ _)
  rw [hZ] at hm
  refine ⟨hm.1, fun w hw => ?_⟩
  rw [applyCEs_congr 12 vm4_3_net _ _ (by decide) hpre w hw, hm.2 w hw]

private def checkVm26 : Bool :=
  allUpTo 7 fun z0 => allUpTo 7 fun z1 =>
    applyCEsMask vm2_6_net (encodeMask 12 (halfCat6 z0 z1)) == sortedMask 12 (z0 + z1)

theorem vm2_6_sorts (z0 z1 : Nat) (h0 : z0 ≤ 6) (h1 : z1 ≤ 6) :
    IsSortedWithZeros 12 (z0 + z1) (applyCEs vm2_6_net (halfCat6 z0 z1)) := by
  have hok : checkVm26 = true := by decide +kernel
  have heq := beq_iff_eq.mp (allUpTo_sound 7 _ (allUpTo_sound 7 _ hok z0 (by omega)) z1 (by omega))
  exact isSorted_of_ceMask 12 (z0 + z1) vm2_6_net _ _ (by omega)
    (by decide) (by decide) (testBit_encodeMask 12 _) heq

theorem f2_8_d2_wf : ∀ gt ∈ f2_8_d2, gt.WellFormed 8 :=
  wf_of_checkWf (by decide)

theorem f2_8_d2_valid : ValidPeriodic 8 2 f2_8_d2 :=
  validPeriodic_of_check 8 2 (by decide) f2_8_d2 f2_8_d2_wf (by decide +kernel)

end BinaryVerif
