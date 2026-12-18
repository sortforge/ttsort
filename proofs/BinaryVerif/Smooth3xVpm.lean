module

public import BinaryVerif.Smooth3xPlans

/-!
Soundness of `Builder.vpm48` and `Builder.vpm96` (`vs12` + `vm4_3` + `f4_4_d4`,
and `vm2_6` + `f2_8_d2`).
-/

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

private theorem add_rot4 (a b c d : Nat) : (d + 1) + a + b + c = (a + b + c + d) + 1 := by omega
private theorem add_rot8 (a b c d e f g h : Nat) :
    (h + 1) + a + b + c + d + e + f + g = (a + b + c + d + e + f + g + h) + 1 := by omega
private theorem div_step (z m : Nat) (hm : 0 < m) :
    (z + 1 + (m - 1) - 0) / m = (z + (m - 1) - (m - 1)) / m + 1 := by
  rw [show z + 1 + (m - 1) - 0 = z + m by omega, show z + (m - 1) - (m - 1) = z by omega]; exact Nat.add_div_right z hm
private theorem sub_step (z m k : Nat) : z + 1 + m - (k + 1) = z + m - k := by omega

private theorem stride4_sum (z : Nat) :
    strideZeroCount z 0 + strideZeroCount z 1 + strideZeroCount z 2 + strideZeroCount z 3 = z := by
  unfold strideZeroCount; induction z with
  | zero => rfl
  | succ z ih => rw [div_step z 4 (by decide), sub_step z 3 0, sub_step z 3 1, sub_step z 3 2, add_rot4, ih]

private def s8 (z t : Nat) : Nat := (z + 7 - t) / 8

private theorem stride8_sum (z : Nat) :
    s8 z 0 + s8 z 1 + s8 z 2 + s8 z 3 + s8 z 4 + s8 z 5 + s8 z 6 + s8 z 7 = z := by
  unfold s8; induction z with
  | zero => rfl
  | succ z ih =>
    rw [div_step z 8 (by decide), sub_step z 7 0, sub_step z 7 1, sub_step z 7 2,
        sub_step z 7 3, sub_step z 7 4, sub_step z 7 5, sub_step z 7 6, add_rot8, ih]

private theorem stride4_mono (z c1 c2 : Nat) (h12 : c1 ≤ c2) : strideZeroCount z c2 ≤ strideZeroCount z c1 := by
  unfold strideZeroCount; exact Nat.div_le_div_right (by omega)
private theorem stride4_le3 (z : Nat) (hz : z ≤ 12) : strideZeroCount z 0 ≤ 3 := by unfold strideZeroCount; omega
private theorem stride4_skew (z : Nat) : strideZeroCount z 0 ≤ strideZeroCount z 3 + 1 := by unfold strideZeroCount; omega
private theorem stride8_mono (z c1 c2 : Nat) (h12 : c1 ≤ c2) : s8 z c2 ≤ s8 z c1 := Nat.div_le_div_right (by omega)
private theorem stride8_le6 (z : Nat) (hz : z ≤ 48) : s8 z 0 ≤ 6 := by unfold s8; omega
private theorem stride8_skew (z : Nat) : s8 z 0 ≤ s8 z 7 + 1 := by unfold s8; omega

private theorem inst_bounds_of_wf (g R : Nat) (net : List PGate) :
    ∀ p ∈ instantiate g R net, p.1 < g * R ∧ p.2 < g * R := fun ⟨a, b⟩ hp => by
  rcases List.mem_flatMap.mp hp with ⟨gt, _, hm⟩
  rcases List.mem_filterMap.mp hm with ⟨k, _, hEq⟩
  dsimp only at hEq; split at hEq <;> simp_all <;> omega

private theorem inst_ne_of_wf (g R : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) : ∀ p ∈ instantiate g R net, p.1 ≠ p.2 := fun p hp =>
  Nat.ne_of_lt (by
    rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hm⟩
    rw [instantiateOne_eq_map g R hg gt] at hm
    rcases List.mem_map.mp hm with ⟨k, _, rfl⟩
    have := (hwf gt hgt).2; omega)

private theorem applyStridedNet_spec (net : List (Nat × Nat)) (stride len : Nat) (ws : Array Nat)
    (hb : ∀ p ∈ net, p.1 < len ∧ p.2 < len) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (st : Builder) (hwf : st.wf) (hlt : ∀ i, i < stride * len → ws.getD i 0 < st.size) :
    ∀ k, k ≤ stride →
      let (lanes, st') := applyStridedNet net stride len ws k #[] st
      st'.wf ∧ st.Extends st' ∧ lanes.size = k ∧
      (∀ t, t < k → (lanes.getD t #[]).size = len ∧ ∀ j, j < len → (lanes.getD t #[]).getD j 0 < st'.size) ∧
      (∀ v t j, t < k → j < len →
        st'.evalW v ((lanes.getD t #[]).getD j 0) = applyCEs net (fun u => st.evalW v (ws.getD (t + stride * u) 0)) j) := by
  intro k hk; induction k with
  | zero => exact ⟨hwf, .refl st, rfl, fun _ h0 => by omega, fun _ _ _ h0 _ => by omega⟩
  | succ k ih =>
    have hp := ih (by omega); simp only [applyStridedNet]
    generalize applyStridedNet net stride len ws k #[] st = r1 at hp ⊢
    rcases r1 with ⟨acc, s1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszA, hltA, hevA⟩
    let sub := (Array.range len).map fun j => ws.getD (k + stride * j) 0
    have hap := Builder.applyNet_spec net len hb hne sub (by simp [sub]) s1 hwf1 fun j hj => by
      rw [getD_map_range len _ 0 j hj]
      have hmul : stride * j + stride ≤ stride * len := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left stride (by omega)
      exact Nat.lt_of_lt_of_le (hlt (k + stride * j) (by omega)) hext1.2.1
    generalize Builder.applyNet net sub s1 = r2 at hap ⊢
    rcases r2 with ⟨subS, s2⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf2, hext2, hszS, hltS, hevS⟩
    refine ⟨hwf2, hext1.trans hext2, by simp [hszA], fun t ht => ?_, fun v t j ht hj => ?_⟩
    · by_cases c : t < k
      · rw [getD_push_lt _ _ _ t (by omega)]
        exact ⟨(hltA t c).1, fun j hj => Nat.lt_of_lt_of_le ((hltA t c).2 j hj) hext2.2.1⟩
      · have heq : t = k := by omega
        subst heq; rw [← hszA, getD_push_eq]; exact ⟨hszS, hltS⟩
    · by_cases c : t < k
      · rw [getD_push_lt _ _ _ t (by omega), hext2.2.2 v _ ((hltA t c).2 j hj)]; exact hevA v t j c hj
      · have heq : t = k := by omega
        subst heq; rw [← hszA, getD_push_eq, hevS v j hj, hszA]
        exact applyCEs_congr len net _ _ hb (fun u hu => by
          rw [getD_map_range len _ 0 u hu]
          have hmul : stride * u + stride ≤ stride * len := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left stride (by omega)
          exact hext1.2.2 v _ (hlt (t + stride * u) (by omega))) j hj

private theorem vs12_slice_spec (ws : Array Nat) (hws_sz : ws.size = 48)
    (st : Builder) (hlt : ∀ i, i < 48 → ws.getD i 0 < st.size)
    (off : Nat) (hoff : off + 12 ≤ 48) (s : Builder) (hswf : s.wf) (hext : st.Extends s) :
    let (q, s') := Builder.applyNet vs12_net (ws.extract off (off + 12)) s
    s'.wf ∧ s.Extends s' ∧ q.size = 12 ∧ (∀ i, i < 12 → q.getD i 0 < s'.size) ∧
    (∀ v i, i < 12 → s'.evalW v (q.getD i 0) = sorted01 12 (countOnes 12 (fun j => st.evalW v (ws.getD (off + j) 0))) i) := by
  have hap := small_net_helper vs12_net 12 (by decide) (by decide) vs12_sorts
    (ws.extract off (off + 12)) (by simp [Array.size_extract, hws_sz]; omega) s hswf fun i hi => by
      rw [getD_extract ws off (off + 12) i (by omega) (by omega)]
      exact Nat.lt_of_lt_of_le (hlt (off + i) (by omega)) hext.2.1
  generalize Builder.applyNet vs12_net (ws.extract off (off + 12)) s = r at hap ⊢
  rcases r with ⟨q, s'⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf', hext', hsz', hlt', hev'⟩
  refine ⟨hwf', hext', hsz', hlt', fun v i hi => ?_⟩
  rw [hev' v i hi, countOnes_extract ws off 12 (by omega) st s hext (fun j hj => hlt (off + j) (by omega)) v]

private theorem vm4_3_lane_spec (ws qall : Array Nat) (st st4 : Builder)
    (hqlt : ∀ i, i < 48 → qall.getD i 0 < st4.size)
    (hqev : ∀ (v : Nat → Bool) (q r : Nat), q < 4 → r < 12 →
      st4.evalW v (qall.getD (12 * q + r) 0) = sorted01 12 (countOnes 12 (fun j => st.evalW v (ws.getD (12 * q + j) 0))) r)
    (t : Nat) (ht : t < 4) (s : Builder) (hswf : s.wf) (hext : st4.Extends s) :
    let (o, s') := Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (t + 4 * ((idx % 4) * 3 + idx / 4)) 0) s
    s'.wf ∧ s.Extends s' ∧ o.size = 12 ∧ (∀ i, i < 12 → o.getD i 0 < s'.size) ∧
    (∀ v i, i < 12 →
      let z0 := 12 - countOnes 12 (fun j => st.evalW v (ws.getD j 0))
      let z1 := 12 - countOnes 12 (fun j => st.evalW v (ws.getD (12 + j) 0))
      let z2 := 12 - countOnes 12 (fun j => st.evalW v (ws.getD (24 + j) 0))
      let z3 := 12 - countOnes 12 (fun j => st.evalW v (ws.getD (36 + j) 0))
      s'.evalW v (o.getD i 0) = decide (strideZeroCount z0 t + strideZeroCount z1 t + strideZeroCount z2 t + strideZeroCount z3 t ≤ i)) := by
  have hap := Builder.applyNet_spec vm4_3_net 12 (by decide) (by decide)
    ((Array.range 12).map fun idx => qall.getD (t + 4 * ((idx % 4) * 3 + idx / 4)) 0) (by simp) s hswf fun i hi => by
    rw [getD_map_range 12 _ 0 i hi]; exact Nat.lt_of_lt_of_le (hqlt _ (by omega)) hext.2.1
  generalize Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (t + 4 * ((idx % 4) * 3 + idx / 4)) 0) s = ro at hap ⊢
  rcases ro with ⟨o, s'⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf', hext', hsz', hlt', hev'⟩
  refine ⟨hwf', hext', hsz', hlt', fun v i hi => ?_⟩
  let w0 := countOnes 12 (fun j => st.evalW v (ws.getD j 0))
  let w1 := countOnes 12 (fun j => st.evalW v (ws.getD (12 + j) 0))
  let w2 := countOnes 12 (fun j => st.evalW v (ws.getD (24 + j) 0))
  let w3 := countOnes 12 (fun j => st.evalW v (ws.getD (36 + j) 0))
  have hw0 := countOnes_le 12 (fun j => st.evalW v (ws.getD j 0))
  have hw1 := countOnes_le 12 (fun j => st.evalW v (ws.getD (12 + j) 0))
  have hw2 := countOnes_le 12 (fun j => st.evalW v (ws.getD (24 + j) 0))
  have hw3 := countOnes_le 12 (fun j => st.evalW v (ws.getD (36 + j) 0))
  have hq_ev : ∀ j, j < 12 → s.evalW v (((Array.range 12).map fun idx => qall.getD (t + 4 * ((idx % 4) * 3 + idx / 4)) 0).getD j 0) =
      quarterInterleave (strideZeroCount (12 - w0) t) (strideZeroCount (12 - w1) t)
        (strideZeroCount (12 - w2) t) (strideZeroCount (12 - w3) t) j := fun j hj => by
    rw [getD_map_range 12 _ 0 j hj, hext.2.2 v _ (hqlt _ (by omega))]
    unfold quarterInterleave strideZeroCount
    have hr : j % 4 = 0 ∨ j % 4 = 1 ∨ j % 4 = 2 ∨ j % 4 = 3 := by omega
    rcases hr with h | h | h | h <;> rw [h]
    · rw [show t + 4 * (0 * 3 + j / 4) = 12 * 0 + (t + 4 * (j / 4)) by omega, hqev v 0 _ (by omega) (by omega)]
      simp only [Nat.mul_zero, Nat.zero_add, sorted01]; exact decide_eq_decide.mpr (by dsimp only [w0]; omega)
    · rw [show t + 4 * (1 * 3 + j / 4) = 12 * 1 + (t + 4 * (j / 4)) by omega, hqev v 1 _ (by omega) (by omega)]
      simp only [Nat.mul_one, sorted01]; exact decide_eq_decide.mpr (by dsimp only [w1]; omega)
    · rw [show t + 4 * (2 * 3 + j / 4) = 12 * 2 + (t + 4 * (j / 4)) by omega, hqev v 2 _ (by omega) (by omega)]
      simp only [show 12 * 2 = 24 by rfl, sorted01]; exact decide_eq_decide.mpr (by dsimp only [w2]; omega)
    · rw [show t + 4 * (3 * 3 + j / 4) = 12 * 3 + (t + 4 * (j / 4)) by omega, hqev v 3 _ (by omega) (by omega)]
      simp only [show 12 * 3 = 36 by rfl, sorted01]; exact decide_eq_decide.mpr (by dsimp only [w3]; omega)
  rw [hev' v i hi, applyCEs_congr 12 vm4_3_net _ _ (by decide) hq_ev i hi]
  exact (vm4_3_sorts _ _ _ _ (by unfold strideZeroCount; omega) (by unfold strideZeroCount; omega)
    (by unfold strideZeroCount; omega) (by unfold strideZeroCount; omega)).2 i hi

private theorem vpm48_profile_ok (w0 w1 w2 w3 : Nat) (hw0 : w0 ≤ 12) (hw1 : w1 ≤ 12) (hw2 : w2 ≤ 12) (hw3 : w3 ≤ 12) :
    let zc (t : Nat) : Nat := strideZeroCount (12 - w0) t + strideZeroCount (12 - w1) t + strideZeroCount (12 - w2) t + strideZeroCount (12 - w3) t
    IsMonotoneProfile 4 4 12 zc ∧ sumRange zc 4 = 48 - (w0 + w1 + w2 + w3) := by
  intro zc
  refine ⟨⟨fun c1 c2 h12 _ => by
      have := stride4_mono (12 - w0) c1 c2 h12; have := stride4_mono (12 - w1) c1 c2 h12
      have := stride4_mono (12 - w2) c1 c2 h12; have := stride4_mono (12 - w3) c1 c2 h12; dsimp only [zc]; omega,
    fun _ => by
      have := stride4_le3 (12 - w0) (by omega); have := stride4_le3 (12 - w1) (by omega)
      have := stride4_le3 (12 - w2) (by omega); have := stride4_le3 (12 - w3) (by omega); dsimp only [zc]; omega,
    fun _ => by
      show zc 0 ≤ zc 3 + 4
      have := stride4_skew (12 - w0); have := stride4_skew (12 - w1)
      have := stride4_skew (12 - w2); have := stride4_skew (12 - w3); dsimp only [zc]; omega⟩, ?_⟩
  have s0 := stride4_sum (12 - w0); have s1 := stride4_sum (12 - w1)
  have s2 := stride4_sum (12 - w2); have s3 := stride4_sum (12 - w3); simp only [sumRange, zc]; omega

theorem vpm48_spec (ws : Array Nat) (hws_sz : ws.size = 48)
    (st : Builder) (hwf : st.wf) (hlt : ∀ i, i < 48 → ws.getD i 0 < st.size) :
    let (out, st') := Builder.vpm48 ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 48 ∧ (∀ i, i < 48 → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 48 → st'.evalW v (out.getD i 0) = sorted01 48 (countOnes 48 (fun j => st.evalW v (ws.getD j 0))) i) := by
  simp only [Builder.vpm48]
  have hq0 := vs12_slice_spec ws hws_sz st hlt 0 (by omega) st hwf (.refl st)
  generalize Builder.applyNet vs12_net (ws.extract 0 12) st = r0 at hq0 ⊢
  rcases r0 with ⟨q0, st1⟩; dsimp only at hq0 ⊢; rcases hq0 with ⟨hwf1, hext1, hsz0, hlt0, hev0⟩
  have hq1 := vs12_slice_spec ws hws_sz st hlt 12 (by omega) st1 hwf1 hext1
  generalize Builder.applyNet vs12_net (ws.extract 12 24) st1 = r1 at hq1 ⊢
  rcases r1 with ⟨q1, st2⟩; dsimp only at hq1 ⊢; rcases hq1 with ⟨hwf2, hext2, hsz1, hlt1, hev1⟩
  have hq2 := vs12_slice_spec ws hws_sz st hlt 24 (by omega) st2 hwf2 (hext1.trans hext2)
  generalize Builder.applyNet vs12_net (ws.extract 24 36) st2 = r2 at hq2 ⊢
  rcases r2 with ⟨q2, st3⟩; dsimp only at hq2 ⊢; rcases hq2 with ⟨hwf3, hext3, hsz2, hlt2, hev2⟩
  have hq3 := vs12_slice_spec ws hws_sz st hlt 36 (by omega) st3 hwf3 ((hext1.trans hext2).trans hext3)
  generalize Builder.applyNet vs12_net (ws.extract 36 48) st3 = r3 at hq3 ⊢
  rcases r3 with ⟨q3, st4⟩; dsimp only at hq3 ⊢; rcases hq3 with ⟨hwf4, hext4, hsz3, hlt3, hev3⟩
  have hext04 : st.Extends st4 := ((hext1.trans hext2).trans hext3).trans hext4
  let qall := q0 ++ q1 ++ q2 ++ q3
  have hq0g : ∀ r, r < 12 → qall.getD r 0 = q0.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ r (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ r (by simp [hsz0, hsz1]; omega), getD_append_lt _ _ r (by omega)]
  have hq1g : ∀ r, r < 12 → qall.getD (12 + r) 0 = q1.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ (12 + r) (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ (12 + r) (by simp [hsz0, hsz1]; omega), getD_append_ge _ _ (12 + r) (by omega) (by omega)]; simp [hsz0]
  have hq2g : ∀ r, r < 12 → qall.getD (24 + r) 0 = q2.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ (24 + r) (by simp [hsz0, hsz1, hsz2]; omega), getD_append_ge _ _ (24 + r) (by simp [hsz0, hsz1]) (by simp [hsz0, hsz1, hsz2]; omega)]; simp [hsz0, hsz1, show 24 + r - 24 = r by omega]
  have hq3g : ∀ r, r < 12 → qall.getD (36 + r) 0 = q3.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_ge _ _ (36 + r) (by simp [hsz0, hsz1, hsz2]) (by simp [hsz0, hsz1, hsz2, hsz3]; omega), show 36 + r - (q0 ++ q1 ++ q2).size = r by simp [hsz0, hsz1, hsz2]]
  have hqlt : ∀ i, i < 48 → qall.getD i 0 < st4.size := fun i hi => by
    by_cases a : i < 12
    · rw [hq0g i a]; exact Nat.lt_of_lt_of_le (hlt0 i a) ((hext2.trans hext3).trans hext4).2.1
    · by_cases b : i < 24
      · rw [show i = 12 + (i - 12) by omega, hq1g _ (by omega)]; exact Nat.lt_of_lt_of_le (hlt1 _ (by omega)) (hext3.trans hext4).2.1
      · by_cases c : i < 36
        · rw [show i = 24 + (i - 24) by omega, hq2g _ (by omega)]; exact Nat.lt_of_lt_of_le (hlt2 _ (by omega)) hext4.2.1
        · rw [show i = 36 + (i - 36) by omega, hq3g _ (by omega)]; exact hlt3 _ (by omega)
  have hqev : ∀ (v : Nat → Bool) (q r : Nat), q < 4 → r < 12 →
      st4.evalW v (qall.getD (12 * q + r) 0) = sorted01 12 (countOnes 12 (fun j => st.evalW v (ws.getD (12 * q + j) 0))) r := fun v q r hq hr => by
    have hqc : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 := by omega
    rcases hqc with rfl | rfl | rfl | rfl
    · simp only [Nat.mul_zero, Nat.zero_add]; rw [hq0g r hr, ((hext2.trans hext3).trans hext4).2.2 v _ (hlt0 r hr), hev0 v r hr]; simp only [Nat.zero_add]
    · simp only [Nat.mul_one]; rw [hq1g r hr, (hext3.trans hext4).2.2 v _ (hlt1 r hr), hev1 v r hr]
    · rw [hq2g r hr, hext4.2.2 v _ (hlt2 r hr), hev2 v r hr]
    · rw [hq3g r hr, hev3 v r hr]
  have hs0 := vm4_3_lane_spec ws qall st st4 hqlt hqev 0 (by omega) st4 hwf4 (.refl st4)
  generalize Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (0 + 4 * ((idx % 4) * 3 + idx / 4)) 0) st4 = rs0 at hs0 ⊢
  rcases rs0 with ⟨s0, st5⟩; dsimp only at hs0 ⊢; rcases hs0 with ⟨hwf5, hext5, hszS0, hltS0, hevS0⟩
  have hs1 := vm4_3_lane_spec ws qall st st4 hqlt hqev 1 (by omega) st5 hwf5 hext5
  generalize Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (1 + 4 * ((idx % 4) * 3 + idx / 4)) 0) st5 = rs1 at hs1 ⊢
  rcases rs1 with ⟨s1, st6⟩; dsimp only at hs1 ⊢; rcases hs1 with ⟨hwf6, hext6, hszS1, hltS1, hevS1⟩
  have hs2 := vm4_3_lane_spec ws qall st st4 hqlt hqev 2 (by omega) st6 hwf6 (hext5.trans hext6)
  generalize Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (2 + 4 * ((idx % 4) * 3 + idx / 4)) 0) st6 = rs2 at hs2 ⊢
  rcases rs2 with ⟨s2, st7⟩; dsimp only at hs2 ⊢; rcases hs2 with ⟨hwf7, hext7, hszS2, hltS2, hevS2⟩
  have hs3 := vm4_3_lane_spec ws qall st st4 hqlt hqev 3 (by omega) st7 hwf7 ((hext5.trans hext6).trans hext7)
  generalize Builder.applyNet vm4_3_net ((Array.range 12).map fun idx => qall.getD (3 + 4 * ((idx % 4) * 3 + idx / 4)) 0) st7 = rs3 at hs3 ⊢
  rcases rs3 with ⟨s3, st8⟩; dsimp only at hs3 ⊢; rcases hs3 with ⟨hwf8, hext8, hszS3, hltS3, hevS3⟩
  let merged := (Array.range 48).map fun i =>
    if i % 4 = 0 then s0.getD (i / 4) 0 else if i % 4 = 1 then s1.getD (i / 4) 0
    else if i % 4 = 2 then s2.getD (i / 4) 0 else s3.getD (i / 4) 0
  have hmlt : ∀ i, i < 48 → merged.getD i 0 < st8.size := fun i hi => by
    rw [getD_map_range 48 _ 0 i hi]
    have hr : i % 4 = 0 ∨ i % 4 = 1 ∨ i % 4 = 2 ∨ i % 4 = 3 := by omega
    rcases hr with h | h | h | h <;> simp only [h, ↓reduceIte, Nat.one_ne_zero, Nat.reduceEqDiff]
    · exact Nat.lt_of_lt_of_le (hltS0 _ (by omega)) ((hext6.trans hext7).trans hext8).2.1
    · exact Nat.lt_of_lt_of_le (hltS1 _ (by omega)) (hext7.trans hext8).2.1
    · exact Nat.lt_of_lt_of_le (hltS2 _ (by omega)) hext8.2.1
    · exact hltS3 _ (by omega)
  have hfin := Builder.applyNet_spec (instantiate 4 12 f4_4_d4) 48 (inst_bounds_of_wf 4 12 f4_4_d4)
    (inst_ne_of_wf 4 12 (by omega) f4_4_d4 f4_4_d4_wf) merged (by simp [merged]) st8 hwf8 hmlt
  generalize Builder.applyNet (instantiate 4 12 f4_4_d4) merged st8 = rf at hfin ⊢
  rcases rf with ⟨out, st9⟩; dsimp only at hfin ⊢; rcases hfin with ⟨hwf9, hext9, hsz9, hlt9, hev9⟩
  refine ⟨hwf9, (hext04.trans (((hext5.trans hext6).trans hext7).trans hext8)).trans hext9, hsz9, hlt9, fun v i hi => ?_⟩
  let w0 := countOnes 12 (fun j => st.evalW v (ws.getD j 0)); let w1 := countOnes 12 (fun j => st.evalW v (ws.getD (12 + j) 0))
  let w2 := countOnes 12 (fun j => st.evalW v (ws.getD (24 + j) 0)); let w3 := countOnes 12 (fun j => st.evalW v (ws.getD (36 + j) 0))
  rcases vpm48_profile_ok w0 w1 w2 w3 (countOnes_le 12 _) (countOnes_le 12 _) (countOnes_le 12 _) (countOnes_le 12 _) with ⟨hprof, hsum⟩
  let zc (t : Nat) : Nat := strideZeroCount (12 - w0) t + strideZeroCount (12 - w1) t + strideZeroCount (12 - w2) t + strideZeroCount (12 - w3) t
  have hfok := f4_4_d4_valid 12 zc hprof
  have htot : countOnes 48 (fun j => st.evalW v (ws.getD j 0)) = w0 + w1 + w2 + w3 := by
    have h1 : countOnes 24 (fun j => st.evalW v (ws.getD j 0)) = w0 + w1 := countOnes_add 12 12 _
    have h2 : countOnes 36 (fun j => st.evalW v (ws.getD j 0)) = countOnes 24 (fun j => st.evalW v (ws.getD j 0)) + w2 := countOnes_add 24 12 _
    have h3 : countOnes 48 (fun j => st.evalW v (ws.getD j 0)) = countOnes 36 (fun j => st.evalW v (ws.getD j 0)) + w3 := countOnes_add 36 12 _
    omega
  rw [hev9 v i hi, applyCEs_congr 48 (instantiate 4 12 f4_4_d4) _ (ProfileInit 4 zc) (inst_bounds_of_wf 4 12 f4_4_d4) (fun j hj => by
    rw [getD_map_range 48 _ 0 j hj]; unfold ProfileInit
    have hr : j % 4 = 0 ∨ j % 4 = 1 ∨ j % 4 = 2 ∨ j % 4 = 3 := by omega
    rcases hr with h | h | h | h <;> simp only [h, ↓reduceIte, Nat.one_ne_zero, Nat.reduceEqDiff]
    · rw [((hext6.trans hext7).trans hext8).2.2 v _ (hltS0 _ (by omega)), hevS0 v _ (by omega)]
    · rw [(hext7.trans hext8).2.2 v _ (hltS1 _ (by omega)), hevS1 v _ (by omega)]
    · rw [hext8.2.2 v _ (hltS2 _ (by omega)), hevS2 v _ (by omega)]
    · exact hevS3 v _ (by omega)) i hi]
  rw [htot]; have hsum' : sumRange zc 4 = 48 - (w0 + w1 + w2 + w3) := hsum
  simpa [applyPNet, hsum', sorted01] using hfok.2 i hi

theorem vpm96_spec (ws : Array Nat) (hws_sz : ws.size = 96)
    (st : Builder) (hwf : st.wf) (hlt : ∀ i, i < 96 → ws.getD i 0 < st.size) :
    let res := Builder.vpm96 ws st
    res.2.wf ∧ st.Extends res.2 ∧ res.1.size = 96 ∧ (∀ i, i < 96 → res.1.getD i 0 < res.2.size) ∧
    (∀ v i, i < 96 → res.2.evalW v (res.1.getD i 0) = sorted01 96 (countOnes 96 (fun j => st.evalW v (ws.getD j 0))) i) := by
  simp only [Builder.vpm96]
  have hh0 := vpm48_spec (ws.extract 0 48) (by simp [Array.size_extract, hws_sz]) st hwf fun i hi => by
    rw [getD_extract ws 0 48 i hi (by omega), Nat.zero_add]; exact hlt i (by omega)
  generalize Builder.vpm48 (ws.extract 0 48) st = r0 at hh0 ⊢
  rcases r0 with ⟨h0, st1⟩; dsimp only at hh0 ⊢; rcases hh0 with ⟨hwf1, hext1, hsz0, hlt0, hev0⟩
  have hh1 := vpm48_spec (ws.extract 48 96) (by simp [Array.size_extract, hws_sz]) st1 hwf1 fun i hi => by
    rw [getD_extract ws 48 96 i hi (by omega)]; exact Nat.lt_of_lt_of_le (hlt (48 + i) (by omega)) hext1.2.1
  generalize Builder.vpm48 (ws.extract 48 96) st1 = r1 at hh1 ⊢
  rcases r1 with ⟨h1, st2⟩; dsimp only at hh1 ⊢; rcases hh1 with ⟨hwf2, hext2, hsz1, hlt1, hev1⟩
  let hall := h0 ++ h1
  have hltH : ∀ i, i < 96 → hall.getD i 0 < st2.size := fun i hi => by
    by_cases c : i < 48
    · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hlt0 i c) hext2.2.1
    · rw [getD_append_ge _ _ i (by omega) (by omega), hsz0]; exact hlt1 (i - 48) (by omega)
  have hstr := applyStridedNet_spec vm2_6_net 8 12 hall (by decide) (by decide) st2 hwf2 hltH 8 (Nat.le_refl 8)
  generalize applyStridedNet vm2_6_net 8 12 hall 8 #[] st2 = r2 at hstr ⊢
  rcases r2 with ⟨lanes, st3⟩; dsimp only at hstr ⊢; rcases hstr with ⟨hwf3, hext3, hszL, hltL, hevL⟩
  let merged := (Array.range 96).map fun i => (lanes.getD (i % 8) #[]).getD (i / 8) 0
  have hmlt : ∀ i, i < 96 → merged.getD i 0 < st3.size := fun i hi => by
    rw [getD_map_range 96 _ 0 i hi]; exact (hltL (i % 8) (by omega)).2 (i / 8) (by omega)
  have hfin := Builder.applyNet_spec (instantiate 8 12 f2_8_d2) 96 (inst_bounds_of_wf 8 12 f2_8_d2)
    (inst_ne_of_wf 8 12 (by omega) f2_8_d2 f2_8_d2_wf) merged (by simp [merged]) st3 hwf3 hmlt
  generalize Builder.applyNet (instantiate 8 12 f2_8_d2) merged st3 = rf at hfin ⊢
  rcases rf with ⟨out, st4⟩; dsimp only at hfin ⊢; rcases hfin with ⟨hwf4, hext4, hsz4, hlt4, hev4⟩
  refine ⟨hwf4, ((hext1.trans hext2).trans hext3).trans hext4, hsz4, hlt4, fun v i hi => ?_⟩
  let w0 := countOnes 48 (fun j => st.evalW v (ws.getD j 0))
  let w1 := countOnes 48 (fun j => st.evalW v (ws.getD (48 + j) 0))
  have hw0 := countOnes_le 48 (fun j => st.evalW v (ws.getD j 0))
  have hw1 := countOnes_le 48 (fun j => st.evalW v (ws.getD (48 + j) 0))
  let zc (t : Nat) : Nat := s8 (48 - w0) t + s8 (48 - w1) t
  have hprof : IsMonotoneProfile 8 2 12 zc :=
    ⟨fun c1 c2 h12 _ => by
        have := stride8_mono (48 - w0) c1 c2 h12; have := stride8_mono (48 - w1) c1 c2 h12
        dsimp only [zc]; omega,
     fun _ => by
        have := stride8_le6 (48 - w0) (by omega); have := stride8_le6 (48 - w1) (by omega)
        dsimp only [zc]; omega,
     fun _ => by
        show zc 0 ≤ zc 7 + 2
        have := stride8_skew (48 - w0); have := stride8_skew (48 - w1)
        dsimp only [zc]; omega⟩
  have hfok := f2_8_d2_valid 12 zc hprof
  have hsum : sumRange zc 8 = 96 - (w0 + w1) := by
    have s0 := stride8_sum (48 - w0); have s1 := stride8_sum (48 - w1)
    simp only [sumRange, zc]; omega
  have htot : countOnes 96 (fun j => st.evalW v (ws.getD j 0)) = w0 + w1 := countOnes_add 48 48 _
  rw [hev4 v i hi, applyCEs_congr 96 (instantiate 8 12 f2_8_d2) _ (ProfileInit 8 zc) (inst_bounds_of_wf 8 12 f2_8_d2) (fun j hj => by
    rw [getD_map_range 96 _ 0 j hj, hevL v (j % 8) (j / 8) (by omega) (by omega)]
    have hm26 := vm2_6_sorts (s8 (48 - w0) (j % 8)) (s8 (48 - w1) (j % 8)) (by unfold s8; omega) (by unfold s8; omega)
    rw [applyCEs_congr 12 vm2_6_net _ (halfCat6 (s8 (48 - w0) (j % 8)) (s8 (48 - w1) (j % 8))) (by decide) (fun u hu => by
      unfold halfCat6
      by_cases cu : u < 6
      · simp only [cu, ↓reduceIte]
        rw [getD_append_lt _ _ (j % 8 + 8 * u) (by omega), hext2.2.2 v _ (hlt0 _ (by omega)), hev0 v _ (by omega),
            countOnes_extract ws 0 48 (by omega) st st (.refl st) (fun k hk => by simpa using hlt k (by omega)) v]
        simp only [Nat.zero_add, sorted01]; exact decide_eq_decide.mpr (by dsimp only [w0]; unfold s8; omega)
      · simp only [cu, ↓reduceIte]
        rw [getD_append_ge _ _ (j % 8 + 8 * u) (by omega) (by omega), hsz0, hev1 v _ (by omega),
            countOnes_extract ws 48 48 (by omega) st st1 hext1 (fun k hk => hlt (48 + k) (by omega)) v]
        simp only [sorted01]; exact decide_eq_decide.mpr (by dsimp only [w1]; unfold s8; omega)) (j / 8) (by omega)]
    exact hm26.2 (j / 8) (by omega)) i hi]
  rw [htot]; simpa [applyPNet, hsum, sorted01] using hfok.2 i hi

end BinaryVerif
