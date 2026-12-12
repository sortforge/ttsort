module

public import PeriodicMerge.Core

@[expose] public section

namespace PeriodicMerge

private theorem instantiate_std (g R : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) : ∀ p ∈ instantiate g R net, p.1 < p.2 := by
  intro p hp; rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
  rw [instantiateOne_eq_map g R hg gt] at hmem; rcases List.mem_map.mp hmem with ⟨k, _, rfl⟩
  have := (hwf gt hgt).2; omega

private theorem pruneDoubleSided_instantiateOne (g R base d : Nat) (hg : 0 < g) (gt : PGate)
    (hgt : gt.WellFormed g) (hbound : base + d ≤ R) :
    pruneDoubleSided (g * base) (g * base + g * d) (instantiateOne g R gt) = instantiateOne g d gt := by
  rw [instantiateOne_eq_map g R hg gt, instantiateOne_eq_map g d hg gt]
  unfold pruneDoubleSided; rw [List.filterMap_map]; simp only [Function.comp_def]
  let lo := min base (R - gt.delta g); let hi := min (base + (d - gt.delta g)) (R - gt.delta g)
  have hcond : ∀ k, k < R - gt.delta g →
      (g * base ≤ gt.u + k * g ∧ gt.u + k * g + gt.s < g * base + g * d ↔ lo ≤ k ∧ k < hi) := fun k _ => by
    have hlo : g * base ≤ gt.u + k * g ↔ base ≤ k := by
      rw [Nat.mul_comm g base, ← Nat.le_div_iff_mul_le hg, Nat.add_comm, (div_mod_mul_add hg hgt.1).1]
    have hhi : gt.u + k * g + gt.s < g * base + g * d ↔ gt.delta g + k < base + d := by
      rw [← Nat.mul_add, gate_lt_rows_iff g (base + d) k hg gt]
    omega
  rw [range_filterMap_band (R - gt.delta g) lo hi
        (fun k => g * base ≤ gt.u + k * g ∧ gt.u + k * g + gt.s < g * base + g * d)
        (fun k => (gt.u + k * g - g * base, gt.u + k * g + gt.s - g * base)) (by omega) (by omega) hcond,
      show hi - lo = d - gt.delta g by omega]
  refine List.map_congr_left fun j hj => ?_
  have hj' := List.mem_range.mp hj; have hlo_eq : lo = base := by omega
  have ha : gt.u + (lo + j) * g = g * base + (gt.u + j * g) := by rw [hlo_eq, Nat.add_mul, Nat.mul_comm base g]; omega
  simp only [Prod.mk.injEq]; omega

private theorem applyPNet_padVec (g R base d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) (hbound : base + d ≤ R) (u : Nat → Bool) :
    applyPNet g R net (padVec (g * d) (g * base) u) = padVec (g * d) (g * base) (applyPNet g d net u) := by
  unfold applyPNet
  rw [doubleSidedPad_comm (g * d) (g * base) (instantiate g R net) (instantiate_std g R hg net hwf) u]; congr 2
  induction net with
  | nil => rfl
  | cons gt rest ih =>
    have h1 := pruneDoubleSided_instantiateOne g R base d hg gt (hwf gt (List.mem_cons_self ..)) hbound
    have h2 := ih fun x hx => hwf x (List.mem_cons_of_mem _ hx)
    change pruneDoubleSided (g * base) (g * base + g * d) (instantiateOne g R gt ++ instantiate g R rest) =
      instantiateOne g d gt ++ instantiate g d rest
    unfold pruneDoubleSided at h1 h2 ⊢; rw [List.filterMap_append, h1, h2]

private theorem profileInit_eq_padVec (g base m : Nat) (hg : 0 < g) (z : Nat → Nat)
    (hlo : ∀ c, c < g → base ≤ z c) (hhi : ∀ c, c < g → z c ≤ base + m) :
    ProfileInit g z = padVec (g * m) (g * base) (ProfileInit g fun c => z c - base) := by
  funext w; unfold padVec ProfileInit; have hc := Nat.mod_lt w hg
  by_cases h1 : w < g * base
  · have := (Nat.div_lt_iff_lt_mul hg).mpr (by rw [Nat.mul_comm]; exact h1)
    have := hlo (w % g) hc; simp [h1, show ¬ (z (w % g) ≤ w / g) by omega]
  · by_cases h2 : w < g * base + g * m
    · let w' := w - g * base; have hw : w = g * base + w' := by omega
      have := hlo (w' % g) (Nat.mod_lt w' hg)
      simp only [h1, h2, ↓reduceIte]; rw [hw, Nat.add_sub_cancel_left, Nat.mul_add_div hg, Nat.mul_add_mod]
      exact decide_eq_decide.mpr (by omega)
    · have hdiv : base + m ≤ w / g := (Nat.le_div_iff_mul_le hg).mpr (by rw [Nat.mul_comm, Nat.mul_add]; omega)
      simp [h1, h2, Nat.le_trans (hhi (w % g) hc) hdiv]

/-- Reduces `ValidPeriodic g d net` for all `R` to normalized profiles on `R = d` with `z (g - 1) = 0`. -/
theorem validPeriodic_of_bounded (g d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g)
    (hfin : ∀ z, IsMonotoneProfile g d d z → z (g - 1) = 0 →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z))) :
    ValidPeriodic g d net := by
  intro R z hz
  let base := z (g - 1); let R' := max R (base + d); let zn : Nat → Nat := fun c => z c - base
  have hbase_le : ∀ c, c < g → base ≤ z c := fun c hc => hz.1 c (g - 1) (by omega) (by omega)
  have hpadR := profileInit_eq_padVec g 0 R hg z (fun _ _ => Nat.zero_le _)
    (fun c hc => by simpa using Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.1 hg))
  have hpadB := profileInit_eq_padVec g base d hg z hbase_le
    (fun c hc => Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.2 hg))
  have hstep1 := applyPNet_padVec g R' 0 R hg net hwf (by omega) (ProfileInit g z)
  have hstep2 := applyPNet_padVec g R' base d hg net hwf (Nat.le_max_right R (base + d)) (ProfileInit g zn)
  simp only [Nat.sub_zero] at hpadR; rw [← hpadR] at hstep1; rw [← hpadB] at hstep2
  have hzn_mono : IsMonotoneProfile g d d zn :=
    ⟨fun c1 c2 h12 hc2 => by have := hz.1 c1 c2 h12 hc2; simp only [zn]; omega,
     fun _ => by have := hz.2.2 hg; simp only [zn]; omega, fun _ => by have := hz.2.2 hg; simp only [zn]; omega⟩
  have hsorted := hfin zn hzn_mono (by simp [zn, base])
  have hsum_z : sumRange z g = sumRange zn g + g * base := by
    rw [← sumRange_const base g, ← sumRange_add]
    exact sumRange_congr fun c hc => by have := hbase_le c hc; simp only [zn]; omega
  have hzn_le : sumRange zn g ≤ g * d := sumRange_le_mul_of_mono g d d hg zn hzn_mono
  refine ⟨sumRange_le_mul_of_mono g d R hg z hz, fun w hw => ?_⟩
  have heqR : applyPNet g R net (ProfileInit g z) w = applyPNet g R' net (ProfileInit g z) w := by
    have := congrFun hstep1 w; unfold padVec at this; simp [hw] at this; exact this.symm
  rw [heqR, hstep2]; unfold padVec
  by_cases h1 : w < g * base
  · simp [h1, show ¬ (sumRange z g ≤ w) by omega]
  · by_cases h2 : w < g * base + g * d
    · simp only [h1, h2, ↓reduceIte, hsorted.2 (w - g * base) (by omega), hsum_z]
      exact decide_eq_decide.mpr (by omega)
    · simp [h1, h2, show sumRange z g ≤ w by omega]

def checkWf (g : Nat) (net : List PGate) : Bool :=
  net.all fun x => decide (x.u < g) && decide (0 < x.s)

theorem wf_of_checkWf {g : Nat} {net : List PGate} (h : checkWf g net = true) :
    ∀ gt ∈ net, gt.WellFormed g := fun gt hgt => by
  have h1 := List.all_eq_true.mp h gt hgt; simp only [Bool.and_eq_true, decide_eq_true_eq] at h1; exact h1

def checkMono (g d : Nat) (net : List PGate) : Nat → Nat → Nat → (Nat → Nat) → Nat → Bool
  | 0, _, _, u, Z => (List.range (g * d)).all fun w => applyPNet g d net (ProfileInit g u) w == decide (Z ≤ w)
  | rem + 1, idx, hi, u, Z => (List.range (hi + 1)).all fun x =>
      checkMono g d net rem (idx + 1) x (fun c => if c = idx then x else u c) (Z + x)

/-- Exhaustive verifier over normalized period-`g` monotone profiles of span `≤ d`. -/
def checkAllProfiles (g d : Nat) (net : List PGate) : Bool :=
  checkMono g d net (g - 1) 0 d (fun _ => 0) 0

theorem validPeriodic_of_check (g d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) (hok : checkAllProfiles g d net = true) :
    ValidPeriodic g d net := by
  refine validPeriodic_of_bounded g d hg net hwf fun z hz hzlast => ?_
  have hrec : ∀ rem idx hi u Z, idx + rem = g - 1 → checkMono g d net rem idx hi u Z = true →
      (∀ c, c < g → u c = if c < idx then z c else 0) → Z = sumRange z idx → (0 < rem → z idx ≤ hi) →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z)) := by
    intro rem; induction rem with
    | zero =>
      intro idx hi u Z _ hchk hu hZ _
      have hinit : ProfileInit g z = ProfileInit g u := by
        funext w; unfold ProfileInit; have hc := Nat.mod_lt w hg; rw [hu (w % g) hc]
        by_cases h : w % g < idx
        · simp [h]
        · simp [show w % g = g - 1 by omega, hzlast]
      have hsum : sumRange z g = Z := by
        have hstep : sumRange z ((g - 1) + 1) = sumRange z (g - 1) + z (g - 1) := rfl
        rw [show (g - 1) + 1 = g by omega] at hstep; rw [show idx = g - 1 by omega] at hZ; omega
      rw [hinit, hsum]
      exact ⟨hsum ▸ sumRange_le_mul_of_mono g d d hg z hz,
             fun w hw => beq_iff_eq.mp (List.all_eq_true.mp hchk w (List.mem_range.mpr hw))⟩
    | succ r ih =>
      intro idx hi u Z _ hchk hu hZ hhi
      have hnext := List.all_eq_true.mp hchk (z idx) (List.mem_range.mpr (by have := hhi (by omega); omega))
      exact ih (idx + 1) (z idx) _ (Z + z idx) (by omega) hnext
        (fun c hc => by have := hu c hc; grind) (by rw [sumRange, hZ]) (fun _ => hz.1 idx (idx + 1) (by omega) (by omega))
  exact hrec (g - 1) 0 d (fun _ => 0) 0 (by omega) hok (fun _ _ => by simp) rfl (fun _ => hz.2.1 hg)

/-- 8-gate period-4 periodic cleanup network for span at most 4. -/
def f4_4 : List PGate :=
  [ { u := 2, s := 6 }, { u := 3, s := 6 }, { u := 1, s := 3 }, { u := 3, s := 3 }
  , { u := 3, s := 5 }, { u := 2, s := 2 }, { u := 3, s := 2 }, { u := 3, s := 1 } ]

theorem f4_4_wf : ∀ gt ∈ f4_4, gt.WellFormed 4 := wf_of_checkWf (by decide)
theorem f4_4_valid : ValidPeriodic 4 4 f4_4 := validPeriodic_of_check 4 4 (by omega) f4_4 f4_4_wf (by decide)

end PeriodicMerge
