module

public import BinaryVerif.Merge
public import VpmSort.Smooth3

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

def step3Loop (ws : Array Nat) (s : Nat) :
    Nat → Array Nat → Array Nat → Array Nat → Builder → Array Nat × Array Nat × Array Nat × Builder
  | 0,     loA, midA, hiA, st => (loA, midA, hiA, st)
  | k + 1, loA, midA, hiA, st =>
    let (loA', midA', hiA', st1) := step3Loop ws s k loA midA hiA st
    let ((a1, b1), st2) := st1.ce (ws.getD k 0) (ws.getD (s + k) 0)
    let ((b2, c2), st3) := st2.ce b1 (ws.getD (2 * s + k) 0)
    let ((a3, b3), st4) := st3.ce a1 b2
    (loA'.push a3, midA'.push b3, hiA'.push c2, st4)

private theorem step3Loop_spec (ws : Array Nat) (s : Nat)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 3 * s → ws.getD i 0 < st.size) :
    ∀ k, k ≤ s →
      let (loA, midA, hiA, st') := step3Loop ws s k #[] #[] #[] st
      st'.wf ∧ st.Extends st' ∧ loA.size = k ∧ midA.size = k ∧ hiA.size = k ∧
      (∀ i, i < k → loA.getD i 0 < st'.size ∧ midA.getD i 0 < st'.size ∧ hiA.getD i 0 < st'.size) ∧
      (∀ v i, i < k →
        let a := st.evalW v (ws.getD i 0)
        let b := st.evalW v (ws.getD (s + i) 0)
        let c := st.evalW v (ws.getD (2 * s + i) 0)
        st'.evalW v (loA.getD i 0) = ((a && b) && ((a || b) && c)) ∧
        st'.evalW v (midA.getD i 0) = ((a && b) || ((a || b) && c)) ∧
        st'.evalW v (hiA.getD i 0) = ((a || b) || c)) := by
  intro k hk; induction k with
  | zero => exact ⟨hwf, .refl st, rfl, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
  | succ k ih =>
    have hp := ih (by omega); simp only [step3Loop]
    generalize step3Loop ws s k #[] #[] #[] st = r1 at hp ⊢
    rcases r1 with ⟨loA, midA, hiA, st1⟩; dsimp only at hp ⊢
    rcases hp with ⟨hwf1, hext1, hszL, hszM, hszH, hlt1, hev1⟩
    have hc1 := Builder.ce_spec st1 hwf1 (ws.getD k 0) (ws.getD (s + k) 0)
      (Nat.lt_of_lt_of_le (hws_lt k (by omega)) hext1.2.1)
      (Nat.lt_of_lt_of_le (hws_lt (s + k) (by omega)) hext1.2.1)
    generalize st1.ce (ws.getD k 0) (ws.getD (s + k) 0) = rc1 at hc1 ⊢
    rcases rc1 with ⟨⟨a1, b1⟩, st2⟩; dsimp only at hc1 ⊢; rcases hc1 with ⟨hwf2, hext2, ha1, hb1, hev2⟩
    have hc2 := Builder.ce_spec st2 hwf2 b1 (ws.getD (2 * s + k) 0) hb1
      (Nat.lt_of_lt_of_le (hws_lt (2 * s + k) (by omega)) (hext1.trans hext2).2.1)
    generalize st2.ce b1 (ws.getD (2 * s + k) 0) = rc2 at hc2 ⊢
    rcases rc2 with ⟨⟨b2, c2⟩, st3⟩; dsimp only at hc2 ⊢; rcases hc2 with ⟨hwf3, hext3, hb2, hc2', hev3⟩
    have hc3 := Builder.ce_spec st3 hwf3 a1 b2 (Nat.lt_of_lt_of_le ha1 hext3.2.1) hb2
    generalize st3.ce a1 b2 = rc3 at hc3 ⊢
    rcases rc3 with ⟨⟨a3, b3⟩, st4⟩; dsimp only at hc3 ⊢; rcases hc3 with ⟨hwf4, hext4, ha3, hb3, hev4⟩
    have hext14 : st1.Extends st4 := (hext2.trans hext3).trans hext4
    refine ⟨hwf4, hext1.trans hext14, by simp [hszL], by simp [hszM], by simp [hszH], fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
        exact ⟨Nat.lt_of_lt_of_le (hlt1 i hlt).1 hext14.2.1, Nat.lt_of_lt_of_le (hlt1 i hlt).2.1 hext14.2.1,
               Nat.lt_of_lt_of_le (hlt1 i hlt).2.2 hext14.2.1⟩
      · have heq : i = k := by omega
        subst heq
        exact ⟨by rw [← hszL, getD_push_eq]; exact ha3,
               by rw [← hszM, getD_push_eq]; exact hb3,
               by rw [← hszH, getD_push_eq]; exact Nat.lt_of_lt_of_le hc2' hext4.2.1⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
            hext14.2.2 v _ (hlt1 i hlt).1, hext14.2.2 v _ (hlt1 i hlt).2.1, hext14.2.2 v _ (hlt1 i hlt).2.2]
        exact hev1 v i hlt
      · have heq : i = k := by omega
        subst heq
        have h4 := hev4 v; have h3 := hev3 v; have h2 := hev2 v
        rw [hext3.2.2 v _ ha1, h2.1, h3.1, h2.2, hext1.2.2 v _ (hws_lt i (by omega)),
            hext1.2.2 v _ (hws_lt (s + i) (by omega)),
            (hext1.trans hext2).2.2 v _ (hws_lt (2 * s + i) (by omega))] at h4
        have hc2_ev : st4.evalW v c2 = ((st.evalW v (ws.getD i 0) || st.evalW v (ws.getD (s + i) 0)) || st.evalW v (ws.getD (2 * s + i) 0)) := by
          rw [hext4.2.2 v _ hc2', h3.2, h2.2, hext1.2.2 v _ (hws_lt i (by omega)),
              hext1.2.2 v _ (hws_lt (s + i) (by omega)),
              (hext1.trans hext2).2.2 v _ (hws_lt (2 * s + i) (by omega))]
        exact ⟨by rw [← hszL, getD_push_eq, hszL]; exact h4.1,
               by rw [← hszM, getD_push_eq, hszM]; exact h4.2,
               by rw [← hszH, getD_push_eq, hszH]; exact hc2_ev⟩

def Builder.clean3xPow2 (m : Nat) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let s := 2 ^ m
  let (lo0, mid0, hi0, st1) := step3Loop ws s s #[] #[] #[] st
  let (lo1, st2) := Builder.bitonicClean m lo0 st1
  let (mid1, st3) := Builder.bitonicClean m mid0 st2
  let (hi1, st4) := Builder.bitonicClean m hi0 st3
  (lo1 ++ mid1 ++ hi1, st4)

theorem Builder.clean3xPow2_spec (m : Nat) (ws : Array Nat) (_hws_sz : ws.size = 3 * 2 ^ m)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 3 * 2 ^ m → ws.getD i 0 < st.size) :
    let (out, st') := Builder.clean3xPow2 m ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 3 * 2 ^ m ∧ (∀ i, i < 3 * 2 ^ m → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 3 * 2 ^ m → st'.evalW v (out.getD i 0) = VpmSort.clean3xPow2 m (fun j => st.evalW v (ws.getD j 0)) i) := by
  let s := 2 ^ m
  have hst := step3Loop_spec ws s st hwf hws_lt s (Nat.le_refl s)
  unfold Builder.clean3xPow2; dsimp only
  generalize step3Loop ws s s #[] #[] #[] st = r1 at hst ⊢
  rcases r1 with ⟨lo0, mid0, hi0, st1⟩; dsimp only at hst ⊢
  rcases hst with ⟨hwf1, hext1, hszL0, hszM0, hszH0, hlt1, hev1⟩
  have hL := Builder.bitonicClean_spec m lo0 hszL0 st1 hwf1 fun i hi => (hlt1 i hi).1
  generalize Builder.bitonicClean m lo0 st1 = rL at hL ⊢
  rcases rL with ⟨lo1, st2⟩; dsimp only at hL ⊢; rcases hL with ⟨hwf2, hext2, hszL1, hltL1, hevL1⟩
  have hM := Builder.bitonicClean_spec m mid0 hszM0 st2 hwf2 fun i hi => Nat.lt_of_lt_of_le (hlt1 i hi).2.1 hext2.2.1
  generalize Builder.bitonicClean m mid0 st2 = rM at hM ⊢
  rcases rM with ⟨mid1, st3⟩; dsimp only at hM ⊢; rcases hM with ⟨hwf3, hext3, hszM1, hltM1, hevM1⟩
  have hH := Builder.bitonicClean_spec m hi0 hszH0 st3 hwf3 fun i hi => Nat.lt_of_lt_of_le (hlt1 i hi).2.2 (hext2.trans hext3).2.1
  generalize Builder.bitonicClean m hi0 st3 = rH at hH ⊢
  rcases rH with ⟨hi1, st4⟩; dsimp only at hH ⊢; rcases hH with ⟨hwf4, hext4, hszH1, hltH1, hevH1⟩
  have hszLM : (lo1 ++ mid1).size = 2 * s := by simp [hszL1, hszM1]; omega
  refine ⟨hwf4, ((hext1.trans hext2).trans hext3).trans hext4, by simp [hszL1, hszM1, hszH1]; omega, fun i hi => ?_, fun v i hi => ?_⟩
  · by_cases h1 : i < s
    · rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega)]
      exact Nat.lt_of_lt_of_le (hltL1 i h1) (hext3.trans hext4).2.1
    · by_cases h2 : i < 2 * s
      · rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega), hszL1]
        exact Nat.lt_of_lt_of_le (hltM1 (i - s) (by omega)) hext4.2.1
      · rw [getD_append_ge _ _ i (by omega) (by simp [hszLM, hszH1]; omega), hszLM]
        exact hltH1 (i - 2 * s) (by omega)
  · unfold VpmSort.clean3xPow2
    by_cases h1 : i < s
    · simp only [show i < 2 ^ m from h1, ↓reduceIte]
      rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega),
          (hext3.trans hext4).2.2 v _ (hltL1 i h1), hevL1 v i h1]
      exact bitonicClean_congr m _ _ (fun j hj => by rw [(hev1 v j hj).1]; simp [step3, hj, s, Nat.add_comm]) i h1
    · by_cases h2 : i < 2 * s
      · simp only [show ¬(i < 2 ^ m) from h1, show i < 2 * 2 ^ m from h2, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega), hszL1,
            hext4.2.2 v _ (hltM1 (i - s) (by omega)), hevM1 v (i - s) (by omega)]
        exact bitonicClean_congr m _ _ (fun j hj => by
          rw [hext2.2.2 v _ (hlt1 j hj).2.1, (hev1 v j hj).2.1]
          simp only [step3, show ¬(2 ^ m + j < 2 ^ m) by omega, show 2 ^ m + j < 2 * 2 ^ m by omega,
                show 2 ^ m + j - 2 ^ m = j by omega, ↓reduceIte, s]; simp [Nat.add_comm]) (i - s) (by omega)
      · simp only [show ¬(i < 2 ^ m) from h1, show ¬(i < 2 * 2 ^ m) from h2, hi, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by simp [hszLM, hszH1]; omega), hszLM, hevH1 v (i - 2 * s) (by omega)]
        exact bitonicClean_congr m _ _ (fun j hj => by
          rw [(hext2.trans hext3).2.2 v _ (hlt1 j hj).2.2, (hev1 v j hj).2.2]
          simp only [step3, show ¬(2 * 2 ^ m + j < 2 ^ m) by omega, show ¬(2 * 2 ^ m + j < 2 * 2 ^ m) by omega,
                show 2 * 2 ^ m + j < 3 * 2 ^ m by omega, show 2 * 2 ^ m + j - 2 * 2 ^ m = j by omega, ↓reduceIte, s]; simp [Nat.add_comm]) (i - 2 * s) (by omega)

attribute [irreducible] Builder.clean3xPow2

private theorem bitonicPairLoop_spec (ws : Array Nat) (h : Nat)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 2 * h → ws.getD i 0 < st.size) :
    ∀ k, k ≤ h →
      let (loA, hiA, st1) := bitonicPairLoop ws h k #[] #[] st
      st1.wf ∧ st.Extends st1 ∧ loA.size = k ∧ hiA.size = k ∧
      (∀ i, i < k → loA.getD i 0 < st1.size ∧ hiA.getD i 0 < st1.size) ∧
      (∀ v i, i < k →
        st1.evalW v (loA.getD i 0) = (st.evalW v (ws.getD i 0) && st.evalW v (ws.getD (h + i) 0)) ∧
        st1.evalW v (hiA.getD i 0) = (st.evalW v (ws.getD i 0) || st.evalW v (ws.getD (h + i) 0))) := by
  intro k hk; induction k with
  | zero => exact ⟨hwf, .refl st, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
  | succ k ih =>
    have hp := ih (by omega); simp only [bitonicPairLoop]
    generalize bitonicPairLoop ws h k #[] #[] st = r1 at hp ⊢
    rcases r1 with ⟨loA, hiA, st1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszL, hszH, hlt1, hev1⟩
    have hc := Builder.ce_spec st1 hwf1 (ws.getD k 0) (ws.getD (h + k) 0)
      (Nat.lt_of_lt_of_le (hws_lt k (by omega)) hext1.2.1) (Nat.lt_of_lt_of_le (hws_lt (h + k) (by omega)) hext1.2.1)
    generalize st1.ce (ws.getD k 0) (ws.getD (h + k) 0) = rc at hc ⊢
    rcases rc with ⟨⟨lo, hi⟩, st2⟩; dsimp only at hc ⊢; rcases hc with ⟨hwf2, hext2, hlo2, hhi2, hev2⟩
    refine ⟨hwf2, hext1.trans hext2, by simp [hszL], by simp [hszH], fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
        exact ⟨Nat.lt_of_lt_of_le (hlt1 i hlt).1 hext2.2.1, Nat.lt_of_lt_of_le (hlt1 i hlt).2 hext2.2.1⟩
      · have heq : i = k := by omega
        subst heq; exact ⟨by rw [← hszL, getD_push_eq]; exact hlo2, by rw [← hszH, getD_push_eq]; exact hhi2⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
            hext2.2.2 v _ (hlt1 i hlt).1, hext2.2.2 v _ (hlt1 i hlt).2]; exact hev1 v i hlt
      · have heq : i = k := by omega
        subst heq; have h2 := hev2 v
        rw [hext1.2.2 v _ (hws_lt i (by omega)), hext1.2.2 v _ (hws_lt (h + i) (by omega))] at h2
        exact ⟨by rw [← hszL, getD_push_eq, hszL]; exact h2.1, by rw [← hszH, getD_push_eq, hszH]; exact h2.2⟩

def Builder.bitonicClean3 (m : Nat) : Nat → Array Nat → Builder → Array Nat × Builder
  | 0,     ws, st => Builder.clean3xPow2 m ws st
  | w + 1, ws, st =>
    let h := 2 ^ w * (3 * 2 ^ m)
    let (loA, hiA, st1) := bitonicPairLoop ws h h #[] #[] st
    let (loB, st2) := Builder.bitonicClean3 m w loA st1
    let (hiB, st3) := Builder.bitonicClean3 m w hiA st2
    (loB ++ hiB, st3)

theorem Builder.bitonicClean3_spec (m w : Nat) (ws : Array Nat) (hws_sz : ws.size = 2 ^ w * (3 * 2 ^ m))
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 2 ^ w * (3 * 2 ^ m) → ws.getD i 0 < st.size) :
    let (out, st') := Builder.bitonicClean3 m w ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 2 ^ w * (3 * 2 ^ m) ∧ (∀ i, i < 2 ^ w * (3 * 2 ^ m) → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 2 ^ w * (3 * 2 ^ m) → st'.evalW v (out.getD i 0) = VpmSort.bitonicClean3 m w (fun j => st.evalW v (ws.getD j 0)) i) := by
  induction w generalizing ws st with
  | zero =>
    simpa [Builder.bitonicClean3, VpmSort.bitonicClean3] using
      Builder.clean3xPow2_spec m ws (by simpa using hws_sz) st hwf (by simpa using hws_lt)
  | succ w ih =>
    let h := 2 ^ w * (3 * 2 ^ m)
    have hpow : 2 ^ (w + 1) * (3 * 2 ^ m) = 2 * h := by dsimp [h]; rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]
    have hloop := bitonicPairLoop_spec ws h st hwf (by simpa [hpow] using hws_lt) h (Nat.le_refl h)
    unfold Builder.bitonicClean3; dsimp only
    generalize bitonicPairLoop ws h h #[] #[] st = r1 at hloop ⊢
    rcases r1 with ⟨loA, hiA, st1⟩; dsimp only at hloop ⊢; rcases hloop with ⟨hwf1, hext1, hszL, hszH, hlt1, hev1⟩
    have hL := ih loA hszL st1 hwf1 fun i hi => (hlt1 i hi).1
    generalize Builder.bitonicClean3 m w loA st1 = rL at hL ⊢
    rcases rL with ⟨loB, st2⟩; dsimp only at hL ⊢; rcases hL with ⟨hwf2, hext2, hszLB, hltLB, hevLB⟩
    have hH := ih hiA hszH st2 hwf2 fun i hi => Nat.lt_of_lt_of_le (hlt1 i hi).2 hext2.2.1
    generalize Builder.bitonicClean3 m w hiA st2 = rH at hH ⊢
    rcases rH with ⟨hiB, st3⟩; dsimp only at hH ⊢; rcases hH with ⟨hwf3, hext3, hszHB, hltHB, hevHB⟩
    refine ⟨hwf3, (hext1.trans hext2).trans hext3, by simp [hszLB, hszHB, hpow]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases h1 : i < h
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltLB i h1) hext3.2.1
      · rw [getD_append_ge _ _ i (by omega) (by rw [hszLB, hszHB]; omega), hszLB]; exact hltHB (i - h) (by omega)
    · unfold VpmSort.bitonicClean3
      by_cases h1 : i < h
      · simp only [show i < 2 ^ w * (3 * 2 ^ m) from h1, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), hext3.2.2 v _ (hltLB i h1), hevLB v i h1]
        exact bitonicClean3_congr m w _ _ (fun j hj => by rw [(hev1 v j hj).1]; simp [halfClean, hj, h, Nat.add_comm]) i h1
      · simp only [show ¬(i < 2 ^ w * (3 * 2 ^ m)) from h1, show i < 2 * (2 ^ w * (3 * 2 ^ m)) by omega, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by rw [hszLB, hszHB]; omega), hszLB, hevHB v (i - h) (by omega)]
        exact bitonicClean3_congr m w _ _ (fun j hj => by
          rw [hext2.2.2 v _ (hlt1 j hj).2, (hev1 v j hj).2]
          simp [halfClean, show ¬(h + j < h) by omega, show h + j < 2 * h by omega, show h + j - h = j by omega, h]) (i - h) (by omega)

attribute [irreducible] Builder.bitonicClean3

end BinaryVerif
