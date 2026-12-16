module

public import PeriodicMerge
public import VerticalTransposeSort
public import VpmSort.Eval
public import VpmSort.Kernels

@[expose] public section

namespace VpmSort

open PeriodicMerge
open VerticalTransposeSort

/-- 40-comparator 12-wire sorting network matching `vs12` in `src/ttsort_vpm.inc`. -/
def vs12_net : List (Nat × Nat) :=
  [ (4,8), (5,6), (7,11), (9,10), (0,5), (1,7), (2,9), (3,4)
  , (0,1), (2,3), (4,5), (6,8), (7,9), (10,11), (0,2), (1,3)
  , (4,10), (5,11), (6,7), (8,9), (1,2), (4,6), (5,7), (8,10)
  , (9,11), (1,4), (2,6), (5,8), (7,10), (2,4), (3,6), (3,5)
  , (6,8), (7,9), (3,4), (5,6), (7,8), (9,10), (6,7), (8,9) ]

/-- 29-comparator 4-way merge of four sorted 3-tuples matching `vm4_3` in `src/ttsort_vpm.inc`. -/
def vm4_3_net : List (Nat × Nat) :=
  [ (0,3), (2,5), (2,3), (1,4), (1,2), (4,3)
  , (6,9), (8,11), (8,9), (7,10), (7,8), (10,9)
  , (0,6), (3,9), (3,6), (2,8), (2,3), (8,6)
  , (1,7), (5,11), (5,7), (4,10), (4,5), (10,7)
  , (1,2), (4,3), (5,8), (10,6), (7,9) ]

/-- Output register store permutation of `vm4_3` in `src/ttsort_vpm.inc`. -/
def vm4_3_perm : List Nat := [0, 1, 2, 4, 3, 5, 8, 10, 6, 7, 9, 11]

/-- Evaluates `vm4_3` including its output store permutation. -/
def applyVm4_3 (v : Nat → Bool) : Nat → Bool :=
  fun i => applyCEs vm4_3_net v (vm4_3_perm.getD i i)

/-- Block-concatenated 0-1 array of four sorted 3-tuples with zero-counts `z0, z1, z2, z3`. -/
def fourTriples (z0 z1 z2 z3 : Nat) : Nat → Bool := fun w =>
  match w / 3 with
  | 0 => decide (z0 ≤ w % 3) | 1 => decide (z1 ≤ w % 3)
  | 2 => decide (z2 ≤ w % 3) | _ => decide (z3 ≤ w % 3)

private def permuteMask12 (m : Nat) : Nat :=
  encodeMask 12 (fun i => m.testBit (vm4_3_perm.getD i i))

private def checkVm43Z0 (z0 : Nat) : Bool :=
  allUpTo 4 fun z1 => allUpTo 4 fun z2 => allUpTo 4 fun z3 =>
    permuteMask12 (applyCEsMask vm4_3_net (encodeMask 12 (fourTriples z0 z1 z2 z3))) ==
      sortedMask 12 (z0 + z1 + z2 + z3)

theorem vs12_net_bounds : ∀ p ∈ vs12_net, p.1 < 12 ∧ p.2 < 12 := by decide
theorem vs12_net_ne     : ∀ p ∈ vs12_net, p.1 ≠ p.2 := by decide
theorem vm4_3_net_bounds : ∀ p ∈ vm4_3_net, p.1 < 12 ∧ p.2 < 12 := by decide
theorem vm4_3_net_ne     : ∀ p ∈ vm4_3_net, p.1 ≠ p.2 := by decide
theorem vm4_3_perm_lt    : ∀ i, i < 12 → vm4_3_perm.getD i i < 12 := by decide

theorem vs12_sorts (v : Nat → Bool) :
    IsSortedWithZeros 12 (countZeros1D 12 v) (applyCEs vs12_net v) :=
  sorts_of_checkSortMask 12 vs12_net vs12_net_bounds vs12_net_ne (by decide +kernel) v

private theorem checkVm43Z0_sound (z0 : Nat) (hok : checkVm43Z0 z0 = true)
    (z1 z2 z3 : Nat) (h0 : z0 ≤ 3) (h1 : z1 ≤ 3) (h2 : z2 ≤ 3) (h3 : z3 ≤ 3) :
    IsSortedWithZeros 12 (z0 + z1 + z2 + z3) (applyVm4_3 (fourTriples z0 z1 z2 z3)) := by
  have heq := beq_iff_eq.mp (allUpTo_sound 4 _ (allUpTo_sound 4 _
    (allUpTo_sound 4 _ hok z1 (by omega)) z2 (by omega)) z3 (by omega))
  refine ⟨by omega, fun w hw => ?_⟩
  have h1 : (permuteMask12 (applyCEsMask vm4_3_net (encodeMask 12 (fourTriples z0 z1 z2 z3)))).testBit w =
      (sortedMask 12 (z0 + z1 + z2 + z3)).testBit w := congrArg (·.testBit w) heq
  rw [permuteMask12, testBit_encodeMask 12 _ w hw,
      testBit_applyCEsMask vm4_3_net vm4_3_net_ne,
      applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds (testBit_encodeMask 12 _) _ (vm4_3_perm_lt w hw),
      testBit_sortedMask 12 (z0 + z1 + z2 + z3) w (by omega) hw] at h1
  exact h1

theorem vm4_3_sorts (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ 3) (h1 : z1 ≤ 3) (h2 : z2 ≤ 3) (h3 : z3 ≤ 3) :
    IsSortedWithZeros 12 (z0 + z1 + z2 + z3) (applyVm4_3 (fourTriples z0 z1 z2 z3)) := by
  have hz : z0 = 0 ∨ z0 = 1 ∨ z0 = 2 ∨ z0 = 3 := by omega
  rcases hz with rfl | rfl | rfl | rfl <;>
    exact checkVm43Z0_sound _ (by decide +kernel) z1 z2 z3 h0 h1 h2 h3

end VpmSort
