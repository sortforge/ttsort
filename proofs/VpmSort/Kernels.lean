module

public import PeriodicMerge
public import VerticalTransposeSort
public import VpmSort.Eval

@[expose] public section

namespace VpmSort

open PeriodicMerge
open VerticalTransposeSort

/-- 19-comparator 8-wire sorting network. -/
def sort8_net : List (Nat × Nat) :=
  [ (0,2), (1,3), (4,6), (5,7), (0,4), (1,5), (2,6), (3,7)
  , (0,1), (2,3), (4,5), (6,7), (2,4), (3,5), (1,4), (3,6), (1,2), (3,4), (5,6) ]

/-- 15-comparator merger of four row-interleaved sorted pairs. -/
def vm4_2_net : List (Nat × Nat) :=
  [ (0,1), (2,3), (0,2), (1,3), (1,2), (4,5), (6,7), (4,6), (5,7), (5,6)
  , (2,4), (3,5), (1,2), (3,4), (5,6) ]

/-- 41-comparator merger of four row-interleaved sorted 4-tuples. -/
def vm4_4_net : List (Nat × Nat) :=
  [ (0,1), (2,3), (0,2), (1,3), (4,5), (6,7), (4,6), (5,7)
  , (8,9), (10,11), (8,10), (9,11), (12,13), (14,15), (12,14), (13,15)
  , (9,10), (1,2), (13,14), (3,12), (11,14), (7,13), (1,4), (2,8)
  , (5,6), (6,9), (2,4), (3,8), (5,12), (7,12), (6,8), (8,10)
  , (3,5), (7,9), (11,13), (10,12), (3,4), (5,6), (9,10), (11,12), (7,8) ]

/-- Register-scheduled permutation of `vm4_4_net`. -/
def vm4_4_pebble_net : List (Nat × Nat) :=
  [ (0,1), (2,3), (0,2), (1,3), (1,2), (4,5), (6,7), (4,6), (1,4), (5,7), (5,6)
  , (8,9), (10,11), (8,10), (9,11), (9,10), (2,8), (2,4), (6,9)
  , (12,13), (14,15), (13,15), (12,14), (13,14), (11,14), (3,12), (7,13), (11,13)
  , (3,8), (5,12), (7,12), (6,8), (8,10), (3,5), (3,4), (5,6), (7,9), (7,8), (10,12), (9,10), (11,12) ]

/-- Row-interleaved 0-1 array of four sorted quarters with zero-counts `z0, z1, z2, z3`. -/
def quarterInterleave (z0 z1 z2 z3 : Nat) : Nat → Bool := fun w =>
  match w % 4 with
  | 0 => decide (z0 ≤ w / 4) | 1 => decide (z1 ≤ w / 4)
  | 2 => decide (z2 ≤ w / 4) | _ => decide (z3 ≤ w / 4)

private def checkQuarterMaskZ0 (m z0 : Nat) (net : List (Nat × Nat)) : Bool :=
  allUpTo (m + 1) fun z1 => allUpTo (m + 1) fun z2 => allUpTo (m + 1) fun z3 =>
    applyCEsMask net (encodeMask (4 * m) (quarterInterleave z0 z1 z2 z3)) == sortedMask (4 * m) (z0 + z1 + z2 + z3)

private theorem checkQuarterMaskZ0_sound (m z0 : Nat) (net : List (Nat × Nat))
    (hb : ∀ p ∈ net, p.1 < 4 * m ∧ p.2 < 4 * m) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (hok : checkQuarterMaskZ0 m z0 net = true)
    (z1 z2 z3 : Nat) (h0 : z0 ≤ m) (h1 : z1 ≤ m) (h2 : z2 ≤ m) (h3 : z3 ≤ m) :
    IsSortedWithZeros (4 * m) (z0 + z1 + z2 + z3) (applyCEs net (quarterInterleave z0 z1 z2 z3)) := by
  have heq := beq_iff_eq.mp (allUpTo_sound (m + 1) _ (allUpTo_sound (m + 1) _
    (allUpTo_sound (m + 1) _ hok z1 (by omega)) z2 (by omega)) z3 (by omega))
  exact isSorted_of_ceMask (4 * m) (z0 + z1 + z2 + z3) net _ _ (by omega) hb hne (testBit_encodeMask (4 * m) _) heq

theorem vm4_2_sorts (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ 2) (h1 : z1 ≤ 2) (h2 : z2 ≤ 2) (h3 : z3 ≤ 2) :
    IsSortedWithZeros 8 (z0 + z1 + z2 + z3) (applyCEs vm4_2_net (quarterInterleave z0 z1 z2 z3)) := by
  have hz : z0 = 0 ∨ z0 = 1 ∨ z0 = 2 := by omega
  rcases hz with rfl | rfl | rfl <;>
    exact checkQuarterMaskZ0_sound 2 _ vm4_2_net (by decide) (by decide) (by decide) z1 z2 z3 h0 h1 h2 h3

theorem vm4_4_sorts (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ 4) (h1 : z1 ≤ 4) (h2 : z2 ≤ 4) (h3 : z3 ≤ 4) :
    IsSortedWithZeros 16 (z0 + z1 + z2 + z3) (applyCEs vm4_4_net (quarterInterleave z0 z1 z2 z3)) := by
  have hz : z0 = 0 ∨ z0 = 1 ∨ z0 = 2 ∨ z0 = 3 ∨ z0 = 4 := by omega
  rcases hz with rfl | rfl | rfl | rfl | rfl <;>
    exact checkQuarterMaskZ0_sound 4 _ vm4_4_net (by decide) (by decide) (by decide +kernel) z1 z2 z3 h0 h1 h2 h3

theorem vm4_4_pebble_sorts (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ 4) (h1 : z1 ≤ 4) (h2 : z2 ≤ 4) (h3 : z3 ≤ 4) :
    IsSortedWithZeros 16 (z0 + z1 + z2 + z3) (applyCEs vm4_4_pebble_net (quarterInterleave z0 z1 z2 z3)) := by
  rw [applyCEs_topoEquiv vm4_4_pebble_net vm4_4_net (by decide +kernel)]
  exact vm4_4_sorts z0 z1 z2 z3 h0 h1 h2 h3

theorem sort8_sorts (v : Nat → Bool) :
    IsSortedWithZeros 8 (countZeros1D 8 v) (applyCEs sort8_net v) :=
  sorts_of_checkSortMask 8 sort8_net (by decide) (by decide) (by decide) v

/-- 60-comparator 16-wire sorting network. -/
def vs16_32_net : List (Nat × Nat) :=
  [ (0,13),(1,12),(2,15),(3,14),(4,8),(5,6),(7,11),(9,10)
  , (0,5),(1,7),(2,9),(3,4),(6,13),(8,14),(10,15),(11,12)
  , (0,1),(2,3),(4,5),(6,8),(7,9),(10,11),(12,13),(14,15)
  , (0,2),(1,3),(4,10),(5,11),(6,7),(8,9),(12,14),(13,15)
  , (1,2),(3,12),(4,6),(5,7),(8,10),(9,11),(13,14),(1,4)
  , (2,6),(5,8),(7,10),(9,13),(11,14),(2,4),(3,6),(9,12)
  , (11,13),(3,5),(6,8),(7,9),(10,12),(3,4),(5,6),(7,8),(9,10),(11,12),(6,7),(8,9) ]

/-- Register-scheduled permutation of `vs16_32_net`. -/
def vs16_pebble_net : List (Nat × Nat) :=
  [ (5,6),(9,10),(1,12),(3,14),(7,11),(1,7),(11,12),(2,15),(10,15),(10,11)
  , (2,9),(7,9),(4,8),(3,4),(8,14),(14,15),(2,3),(0,13),(6,13),(0,5)
  , (4,5),(5,11),(6,8),(8,9),(0,1),(0,2),(4,10),(9,11),(6,7),(4,6)
  , (5,7),(1,3),(1,2),(1,4),(2,6),(2,4),(12,13),(13,15),(12,14),(13,14)
  , (11,14),(9,13),(11,13),(8,10),(7,10),(3,12),(3,6),(9,12),(7,9),(10,12)
  , (11,12),(9,10),(5,8),(6,8),(3,5),(3,4),(5,6),(7,8),(8,9),(6,7) ]

private def q2Val : Nat → Nat | 0 => 0 | 1 => 8 | 2 => 10 | 3 => 12 | 4 => 14 | _ => 15
private def q2Zeros : Nat → Nat | 0 => 4 | 1 => 3 | 2 => 2 | 3 => 2 | 4 => 1 | _ => 0
private def q2Place (w0 w1 w2 w3 idx : Nat) : Nat :=
  let v := q2Val idx
  (if v.testBit 0 then 1 <<< w0 else 0) ||| (if v.testBit 1 then 1 <<< w1 else 0) |||
  (if v.testBit 2 then 1 <<< w2 else 0) ||| (if v.testBit 3 then 1 <<< w3 else 0)

private def q2Class (b0 b1 b2 b3 : Bool) : Nat :=
  let x0 := b0 && b3; let x3 := b0 || b3; let x1 := b1 && b2; let x2 := b1 || b2
  match x0 && x1, x0 || x1, x2 && x3, x2 || x3 with
  | false, false, false, false => 0 | false, false, false, true => 1
  | false, true,  false, true  => 2 | false, false, true,  true => 3
  | false, true,  true,  true  => 4 | _, _, _, _ => 5

private theorem q2Class_props (b0 b1 b2 b3 : Bool) :
    let c := q2Class b0 b1 b2 b3
    let x0 := b0 && b3; let x3 := b0 || b3; let x1 := b1 && b2; let x2 := b1 || b2
    c < 6 ∧
    q2Zeros c = (if b0 = false then 1 else 0) + (if b1 = false then 1 else 0) +
                (if b2 = false then 1 else 0) + (if b3 = false then 1 else 0) ∧
    (q2Val c).testBit 0 = (x0 && x1) ∧ (q2Val c).testBit 1 = (x0 || x1) ∧
    (q2Val c).testBit 2 = (x2 && x3) ∧ (q2Val c).testBit 3 = (x2 || x3) := by
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide

private def vs16_prefix16 : List (Nat × Nat) := vs16_32_net.take 16
private def vs16_tail44   : List (Nat × Nat) := vs16_32_net.drop 16
private def vs16_q2Mask (c0 c1 c2 c3 : Nat) : Nat :=
  q2Place 0 5 6 13 c0 ||| q2Place 1 7 11 12 c1 ||| q2Place 2 9 10 15 c2 ||| q2Place 3 4 8 14 c3

private def checkVs16TailC0 (c0 : Nat) : Bool :=
  allUpTo 6 fun c1 => allUpTo 6 fun c2 => allUpTo 6 fun c3 =>
    applyCEsMask vs16_tail44 (vs16_q2Mask c0 c1 c2 c3) ==
      sortedMask 16 (q2Zeros c0 + q2Zeros c1 + q2Zeros c2 + q2Zeros c3)

private theorem vs16_prefix_eq_q2Mask (v : Nat → Bool) :
    let c0 := q2Class (v 0) (v 5) (v 6) (v 13); let c1 := q2Class (v 1) (v 7) (v 11) (v 12)
    let c2 := q2Class (v 2) (v 9) (v 10) (v 15); let c3 := q2Class (v 3) (v 4) (v 8) (v 14)
    ∀ w, w < 16 → (vs16_q2Mask c0 c1 c2 c3).testBit w = applyCEs vs16_prefix16 v w := by
  intro c0 c1 c2 c3 w hw
  have hb0 := (q2Class_props (v 0) (v 5) (v 6) (v 13)).2.2
  have hb1 := (q2Class_props (v 1) (v 7) (v 11) (v 12)).2.2
  have hb2 := (q2Class_props (v 2) (v 9) (v 10) (v 15)).2.2
  have hb3 := (q2Class_props (v 3) (v 4) (v 8) (v 14)).2.2
  have h16 : w = 0 ∨ w = 1 ∨ w = 2 ∨ w = 3 ∨ w = 4 ∨ w = 5 ∨ w = 6 ∨ w = 7 ∨
      w = 8 ∨ w = 9 ∨ w = 10 ∨ w = 11 ∨ w = 12 ∨ w = 13 ∨ w = 14 ∨ w = 15 := by omega
  rcases h16 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [vs16_prefix16, vs16_32_net, List.take, applyCEs, applyCE, vs16_q2Mask, q2Place,
      Nat.testBit_or, testBit_ite_shiftLeft] <;>
    simp [c0, c1, c2, c3, hb0, hb1, hb2, hb3]

theorem vs16_32_sorts (v : Nat → Bool) :
    IsSortedWithZeros 16 (countZeros1D 16 v) (applyCEs vs16_32_net v) := by
  let c0 := q2Class (v 0) (v 5) (v 6) (v 13); let c1 := q2Class (v 1) (v 7) (v 11) (v 12)
  let c2 := q2Class (v 2) (v 9) (v 10) (v 15); let c3 := q2Class (v 3) (v 4) (v 8) (v 14)
  have hp0 := q2Class_props (v 0) (v 5) (v 6) (v 13); have hp1 := q2Class_props (v 1) (v 7) (v 11) (v 12)
  have hp2 := q2Class_props (v 2) (v 9) (v 10) (v 15); have hp3 := q2Class_props (v 3) (v 4) (v 8) (v 14)
  have hZ : q2Zeros c0 + q2Zeros c1 + q2Zeros c2 + q2Zeros c3 = countZeros1D 16 v := by
    have := hp0.2.1; have := hp1.2.1; have := hp2.2.1; have := hp3.2.1
    simp only [countZeros1D, sumRange] at *; dsimp only [c0, c1, c2, c3]; omega
  have hok : checkVs16TailC0 c0 = true := by
    have hc : c0 = 0 ∨ c0 = 1 ∨ c0 = 2 ∨ c0 = 3 ∨ c0 = 4 ∨ c0 = 5 := by have := hp0.1; omega
    rcases hc with h | h | h | h | h | h <;> (rw [h]; decide +kernel)
  have heq := beq_iff_eq.mp (allUpTo_sound 6 _ (allUpTo_sound 6 _
    (allUpTo_sound 6 _ hok c1 hp1.1) c2 hp2.1) c3 hp3.1)
  rw [hZ] at heq
  rw [show vs16_32_net = vs16_prefix16 ++ vs16_tail44 from rfl, applyCEs_append]
  exact isSorted_of_ceMask 16 (countZeros1D 16 v) vs16_tail44 _ _ (countZeros1D_le 16 v)
    (by decide) (by decide) (vs16_prefix_eq_q2Mask v) heq

theorem vs16_pebble_sorts (v : Nat → Bool) :
    IsSortedWithZeros 16 (countZeros1D 16 v) (applyCEs vs16_pebble_net v) := by
  rw [applyCEs_topoEquiv vs16_pebble_net vs16_32_net (by decide +kernel)]; exact vs16_32_sorts v

/-- 12-comparator 3D hypercube network on 8 wires. -/
def q3_net : List (Nat × Nat) :=
  [ (0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7) ]

/-- 20-element `(outputMask, zeroCount)` image of `q3_net` on `{0,1}^8`. -/
def q3ImgZ : List (Nat × Nat) :=
  [ (0, 8), (128, 7), (136, 6), (160, 6), (168, 5), (170, 4), (192, 6), (200, 5), (204, 4), (224, 5)
  , (232, 4), (234, 3), (236, 3), (238, 2), (240, 4), (248, 3), (250, 2), (252, 2), (254, 1), (255, 0) ]

theorem q3_net_bounds : ∀ p ∈ q3_net, p.1 < 8 ∧ p.2 < 8 := by decide
theorem q3_net_ne     : ∀ p ∈ q3_net, p.1 ≠ p.2 := by decide

private def checkQ3InImgZ : Bool :=
  allPow2 8 0 fun m => q3ImgZ.contains (applyCEsMask q3_net m, countZeros1D 8 (fun i => m.testBit i))

theorem q3_maps_to_imgZ (v : Nat → Bool) :
    let y := applyCEsMask q3_net (encodeMask 8 v)
    (y, countZeros1D 8 v) ∈ q3ImgZ ∧ y < 256 ∧ ∀ w, w < 8 → applyCEs q3_net v w = y.testBit w := by
  let m := encodeMask 8 v
  have hmem := List.contains_iff_mem.mp (allPow2_sound 8 0 _ (by decide +kernel : checkQ3InImgZ = true)
    m (Nat.zero_le _) (by simpa [m] using encodeMask_lt 8 v))
  rw [countZeros1D_encodeMask] at hmem
  have hlt : applyCEsMask q3_net m < 256 :=
    decide_eq_true_eq.mp (List.all_eq_true.mp (by decide : q3ImgZ.all (fun p => decide (p.1 < 256)) = true) _ hmem)
  refine ⟨hmem, hlt, fun w hw => ?_⟩
  rw [← applyCEs_congr 8 q3_net (fun i => m.testBit i) v q3_net_bounds (testBit_encodeMask 8 v) w hw,
      ← testBit_applyCEsMask q3_net q3_net_ne m w]

theorem applyCEs_shift8 (cs : List (Nat × Nat)) (hb : ∀ p ∈ cs, p.1 < 8 ∧ p.2 < 8) (v : Nat → Bool) :
    (∀ w, w < 8 → applyCEs (cs.map fun p => (p.1 + 8, p.2 + 8)) v w = v w) ∧
    (∀ w, applyCEs (cs.map fun p => (p.1 + 8, p.2 + 8)) v (w + 8) = applyCEs cs (fun i => v (i + 8)) w) := by
  induction cs generalizing v with
  | nil => exact ⟨fun _ _ => rfl, fun _ => rfl⟩
  | cons p rest ih =>
    have hp := hb p (List.mem_cons_self ..)
    simp only [List.map_cons, applyCEs]
    have hstep := ih (fun q hq => hb q (List.mem_cons_of_mem _ hq)) (applyCE (p.1 + 8) (p.2 + 8) v)
    refine ⟨fun w hw => ?_, fun w => ?_⟩
    · rw [hstep.1 w hw]; unfold applyCE; grind
    · rw [hstep.2 w]; congr 1; funext i; unfold applyCE; grind

theorem applyCEs_lo8_untouched (cs : List (Nat × Nat)) (hb : ∀ p ∈ cs, p.1 < 8 ∧ p.2 < 8) (v : Nat → Bool) :
    ∀ w, 8 ≤ w → applyCEs cs v w = v w := by
  induction cs generalizing v with
  | nil => intro _ _; rfl
  | cons p rest ih =>
    have hp := hb p (List.mem_cons_self ..)
    intro w hw; rw [applyCEs, ih (fun q hq => hb q (List.mem_cons_of_mem _ hq)) _ w hw]; unfold applyCE; grind

end VpmSort
