module

public import BinaryVerif.PlanSound
public import BinaryVerif.Smooth3xModel

/-!
`Builder` primitives and soundness proofs for smooth `3 * 2^(k + r)` bitonic cleaning.
-/

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

def halfCleanLoop (h : Nat) (ws : Array Nat) :
    Nat → Array Nat → Array Nat → Builder → Array Nat × Array Nat × Builder
  | 0,     loA, hiA, s => (loA, hiA, s)
  | k + 1, loA, hiA, s =>
    let (loA', hiA', s1) := halfCleanLoop h ws k loA hiA s
    let ((lo, hi), s2) := s1.ce (ws.getD k 0) (ws.getD (h + k) 0)
    (loA'.push lo, hiA'.push hi, s2)

def Builder.halfCleanGen (h : Nat) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (loA, hiA, st1) := halfCleanLoop h ws h #[] #[] st
  (loA ++ hiA, st1)

def sort3Loop (R : Nat) (ws : Array Nat) :
    Nat → Array Nat → Array Nat → Array Nat → Builder → Array Nat × Array Nat × Array Nat × Builder
  | 0,     aA, bA, cA, s => (aA, bA, cA, s)
  | k + 1, aA, bA, cA, s =>
    let (aA', bA', cA', s1) := sort3Loop R ws k aA bA cA s
    let ((a1, c1), s2) := s1.ce (ws.getD k 0) (ws.getD (2 * R + k) 0)
    let ((a2, b1), s3) := s2.ce a1 (ws.getD (R + k) 0)
    let ((b2, c2), s4) := s3.ce b1 c1
    (aA'.push a2, bA'.push b2, cA'.push c2, s4)

def Builder.sort3Layer (R : Nat) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (aA, bA, cA, st1) := sort3Loop R ws R #[] #[] #[] st
  (aA ++ bA ++ cA, st1)

def Builder.bitonic3x : Nat → Nat → Array Nat → Builder → Array Nat × Builder
  | 0, r, ws, st =>
    let R := 2 ^ r
    let (u, st1)  := Builder.sort3Layer R ws st
    let (o0, st2) := Builder.bitonicClean r (u.extract 0 R) st1
    let (o1, st3) := Builder.bitonicClean r (u.extract R (2 * R)) st2
    let (o2, st4) := Builder.bitonicClean r (u.extract (2 * R) (3 * R)) st3
    (o0 ++ o1 ++ o2, st4)
  | k + 1, r, ws, st =>
    let H := 3 * 2 ^ (k + r)
    let (u, st1)  := Builder.halfCleanGen H ws st
    let (lo, st2) := Builder.bitonic3x k r (u.extract 0 H) st1
    let (hi, st3) := Builder.bitonic3x k r (u.extract H (2 * H)) st2
    (lo ++ hi, st3)

private theorem halfCleanGen_spec (h : Nat) (ws : Array Nat) (st : Builder) (hwf : st.wf)
    (hlt : ∀ i, i < 2 * h → ws.getD i 0 < st.size) :
    let (out, st') := Builder.halfCleanGen h ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 2 * h ∧ (∀ i, i < 2 * h → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 2 * h → st'.evalW v (out.getD i 0) = halfClean h (fun j => st.evalW v (ws.getD j 0)) i) := by
  have hloop : ∀ k, k ≤ h →
      let (loA, hiA, st1) := halfCleanLoop h ws k #[] #[] st
      st1.wf ∧ st.Extends st1 ∧ loA.size = k ∧ hiA.size = k ∧
      (∀ i, i < k → loA.getD i 0 < st1.size ∧ hiA.getD i 0 < st1.size) ∧
      (∀ v i, i < k →
        st1.evalW v (loA.getD i 0) = (st.evalW v (ws.getD i 0) && st.evalW v (ws.getD (h + i) 0)) ∧
        st1.evalW v (hiA.getD i 0) = (st.evalW v (ws.getD i 0) || st.evalW v (ws.getD (h + i) 0))) := by
    intro k hk; induction k with
    | zero => exact ⟨hwf, .refl st, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
    | succ k ih =>
      have hp := ih (by omega); simp only [halfCleanLoop]
      generalize halfCleanLoop h ws k #[] #[] st = rp at hp ⊢
      rcases rp with ⟨loA, hiA, s1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszL, hszH, hlt1, hev1⟩
      have hce := Builder.ce_spec s1 hwf1 (ws.getD k 0) (ws.getD (h + k) 0)
        (Nat.lt_of_lt_of_le (hlt k (by omega)) hext1.2.1) (Nat.lt_of_lt_of_le (hlt (h + k) (by omega)) hext1.2.1)
      generalize s1.ce (ws.getD k 0) (ws.getD (h + k) 0) = rc at hce ⊢
      rcases rc with ⟨⟨lo, hi⟩, s2⟩; dsimp only at hce ⊢; rcases hce with ⟨hwf2, hext2, hlo, hhi, hev2⟩
      refine ⟨hwf2, hext1.trans hext2, by simp [hszL], by simp [hszH], fun i hi_k => ?_, fun v i hi_k => ?_⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
          exact ⟨Nat.lt_of_lt_of_le (hlt1 i c).1 hext2.2.1, Nat.lt_of_lt_of_le (hlt1 i c).2 hext2.2.1⟩
        · have heq : i = k := by omega
          subst heq; exact ⟨by rw [← hszL, getD_push_eq]; exact hlo, by rw [← hszH, getD_push_eq]; exact hhi⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
              hext2.2.2 v _ (hlt1 i c).1, hext2.2.2 v _ (hlt1 i c).2]; exact hev1 v i c
        · have heq : i = k := by omega
          subst heq; have hb := hev2 v
          rw [hext1.2.2 v _ (hlt i (by omega)), hext1.2.2 v _ (hlt (h + i) (by omega))] at hb
          exact ⟨by rw [← hszL, getD_push_eq, hszL]; exact hb.1, by rw [← hszH, getD_push_eq, hszH]; exact hb.2⟩
  have hp := hloop h (Nat.le_refl h); simp only [Builder.halfCleanGen]
  generalize halfCleanLoop h ws h #[] #[] st = rp at hp ⊢
  rcases rp with ⟨loA, hiA, s1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszL, hszH, hlt1, hev1⟩
  refine ⟨hwf1, hext1, by simp [Array.size_append]; omega, fun i hi => ?_, fun v i hi => ?_⟩
  · by_cases c : i < h
    · rw [getD_append_lt _ _ i (by omega)]; exact (hlt1 i c).1
    · rw [getD_append_ge _ _ i (by omega) (by omega), hszL]; exact (hlt1 (i - h) (by omega)).2
  · unfold halfClean
    by_cases c : i < h
    · simp only [c, ↓reduceIte]; rw [getD_append_lt _ _ i (by omega), Nat.add_comm i h]; exact (hev1 v i c).1
    · simp only [c, hi, ↓reduceIte]; rw [getD_append_ge _ _ i (by omega) (by omega), hszL]
      simpa [show h + (i - h) = i by omega] using (hev1 v (i - h) (by omega)).2

private theorem sort3Layer_spec (R : Nat) (ws : Array Nat) (st : Builder) (hwf : st.wf)
    (hlt : ∀ i, i < 3 * R → ws.getD i 0 < st.size) :
    let (out, st') := Builder.sort3Layer R ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 3 * R ∧ (∀ i, i < 3 * R → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 3 * R → st'.evalW v (out.getD i 0) = sort3Layer R (fun j => st.evalW v (ws.getD j 0)) i) := by
  have hloop : ∀ k, k ≤ R →
      let (aA, bA, cA, st1) := sort3Loop R ws k #[] #[] #[] st
      st1.wf ∧ st.Extends st1 ∧ aA.size = k ∧ bA.size = k ∧ cA.size = k ∧
      (∀ i, i < k → aA.getD i 0 < st1.size ∧ bA.getD i 0 < st1.size ∧ cA.getD i 0 < st1.size) ∧
      (∀ v i, i < k →
        let a := st.evalW v (ws.getD i 0); let b := st.evalW v (ws.getD (R + i) 0); let c := st.evalW v (ws.getD (2 * R + i) 0)
        st1.evalW v (aA.getD i 0) = ((a && c) && b) ∧
        st1.evalW v (bA.getD i 0) = (((a && c) || b) && (a || c)) ∧
        st1.evalW v (cA.getD i 0) = (((a && c) || b) || (a || c))) := by
    intro k hk; induction k with
    | zero => exact ⟨hwf, .refl st, rfl, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
    | succ k ih =>
      have hp := ih (by omega); simp only [sort3Loop]
      generalize sort3Loop R ws k #[] #[] #[] st = rp at hp ⊢
      rcases rp with ⟨aA, bA, cA, s1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszA, hszB, hszC, hlt1, hev1⟩
      have hce1 := Builder.ce_spec s1 hwf1 (ws.getD k 0) (ws.getD (2 * R + k) 0)
        (Nat.lt_of_lt_of_le (hlt k (by omega)) hext1.2.1) (Nat.lt_of_lt_of_le (hlt (2 * R + k) (by omega)) hext1.2.1)
      generalize s1.ce (ws.getD k 0) (ws.getD (2 * R + k) 0) = r1 at hce1 ⊢
      rcases r1 with ⟨⟨a1, c1⟩, s2⟩; dsimp only at hce1 ⊢; rcases hce1 with ⟨hwf2, hext2, ha1, hc1, hevc1⟩
      have hce2 := Builder.ce_spec s2 hwf2 a1 (ws.getD (R + k) 0) ha1
        (Nat.lt_of_lt_of_le (hlt (R + k) (by omega)) (hext1.trans hext2).2.1)
      generalize s2.ce a1 (ws.getD (R + k) 0) = r2 at hce2 ⊢
      rcases r2 with ⟨⟨a2, b1⟩, s3⟩; dsimp only at hce2 ⊢; rcases hce2 with ⟨hwf3, hext3, ha2, hb1, hevc2⟩
      have hce3 := Builder.ce_spec s3 hwf3 b1 c1 hb1 (Nat.lt_of_lt_of_le hc1 hext3.2.1)
      generalize s3.ce b1 c1 = r3 at hce3 ⊢
      rcases r3 with ⟨⟨b2, c2⟩, s4⟩; dsimp only at hce3 ⊢; rcases hce3 with ⟨hwf4, hext4, hb2, hc2, hevc3⟩
      have he14 : s1.Extends s4 := (hext2.trans hext3).trans hext4
      refine ⟨hwf4, hext1.trans he14, by simp [hszA], by simp [hszB], by simp [hszC], fun i hi_k => ?_, fun v i hi_k => ?_⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
          exact ⟨Nat.lt_of_lt_of_le (hlt1 i c).1 he14.2.1, Nat.lt_of_lt_of_le (hlt1 i c).2.1 he14.2.1, Nat.lt_of_lt_of_le (hlt1 i c).2.2 he14.2.1⟩
        · have heq : i = k := by omega
          subst heq; refine ⟨by rw [← hszA, getD_push_eq]; exact Nat.lt_of_lt_of_le ha2 hext4.2.1,
            by rw [← hszB, getD_push_eq]; exact hb2, by rw [← hszC, getD_push_eq]; exact hc2⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
              he14.2.2 v _ (hlt1 i c).1, he14.2.2 v _ (hlt1 i c).2.1, he14.2.2 v _ (hlt1 i c).2.2]; exact hev1 v i c
        · have heq : i = k := by omega
          subst heq
          have e1 := hevc1 v; have e2 := hevc2 v; have e3 := hevc3 v
          rw [hext1.2.2 v _ (hlt i (by omega)), hext1.2.2 v _ (hlt (2 * R + i) (by omega))] at e1
          rw [e1.1, (hext1.trans hext2).2.2 v _ (hlt (R + i) (by omega))] at e2
          rw [e2.2, hext3.2.2 v _ hc1, e1.2] at e3
          refine ⟨by rw [← hszA, getD_push_eq, hszA, hext4.2.2 v _ ha2]; exact e2.1,
                  by rw [← hszB, getD_push_eq, hszB]; exact e3.1, by rw [← hszC, getD_push_eq, hszC]; exact e3.2⟩
  have hp := hloop R (Nat.le_refl R); simp only [Builder.sort3Layer]
  generalize sort3Loop R ws R #[] #[] #[] st = rp at hp ⊢
  rcases rp with ⟨aA, bA, cA, s1⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf1, hext1, hszA, hszB, hszC, hlt1, hev1⟩
  have hszAB : (aA ++ bA).size = 2 * R := by simp [Array.size_append]; omega
  refine ⟨hwf1, hext1, by simp [Array.size_append]; omega, fun i hi => ?_, fun v i hi => ?_⟩
  · by_cases c1 : i < R
    · rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega)]; exact (hlt1 i c1).1
    · by_cases c2 : i < 2 * R
      · rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega), hszA]
        exact (hlt1 (i - R) (by omega)).2.1
      · rw [getD_append_ge _ _ i (by omega) (by simp [Array.size_append]; omega), hszAB]
        exact (hlt1 (i - 2 * R) (by omega)).2.2
  · unfold sort3Layer
    by_cases c1 : i < R
    · simp only [c1, ↓reduceIte]; rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega)]; exact (hev1 v i c1).1
    · by_cases c2 : i < 2 * R
      · simp only [c1, c2, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega), hszA]
        exact (hev1 v (i - R) (by omega)).2.1
      · simp only [c1, c2, hi, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by simp [Array.size_append]; omega), hszAB]
        exact (hev1 v (i - 2 * R) (by omega)).2.2

theorem Builder.bitonic3x_spec (k r : Nat) (ws : Array Nat) (hws_sz : ws.size = 3 * 2 ^ (k + r))
    (st : Builder) (hwf : st.wf) (hlt : ∀ i, i < 3 * 2 ^ (k + r) → ws.getD i 0 < st.size) :
    let (out, st') := Builder.bitonic3x k r ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 3 * 2 ^ (k + r) ∧ (∀ i, i < 3 * 2 ^ (k + r) → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 3 * 2 ^ (k + r) → st'.evalW v (out.getD i 0) = bitonicClean3x k r (fun j => st.evalW v (ws.getD j 0)) i) := by
  induction k generalizing ws st with
  | zero =>
    simp only [Nat.zero_add] at hws_sz hlt ⊢; simp only [Builder.bitonic3x]
    let R := 2 ^ r
    have hs3 := sort3Layer_spec R ws st hwf hlt
    generalize Builder.sort3Layer R ws st = r0 at hs3 ⊢
    rcases r0 with ⟨u, st1⟩; dsimp only at hs3 ⊢; rcases hs3 with ⟨hwf1, hext1, hszU, hltU, hevU⟩
    have hb0 := Builder.bitonicClean_spec r (u.extract 0 R) (by simp [Array.size_extract]; omega) st1 hwf1
      fun i hi => by rw [getD_extract u 0 R i (by omega) (by omega), Nat.zero_add]; exact hltU i (by omega)
    generalize Builder.bitonicClean r (u.extract 0 R) st1 = r1 at hb0 ⊢
    rcases r1 with ⟨o0, st2⟩; dsimp only at hb0 ⊢; rcases hb0 with ⟨hwf2, hext2, hsz0, hlt0, hev0⟩
    have hb1 := Builder.bitonicClean_spec r (u.extract R (2 * R)) (by simp [Array.size_extract]; omega) st2 hwf2
      fun i hi => by rw [getD_extract u R (2 * R) i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hltU (R + i) (by omega)) hext2.2.1
    generalize Builder.bitonicClean r (u.extract R (2 * R)) st2 = r2 at hb1 ⊢
    rcases r2 with ⟨o1, st3⟩; dsimp only at hb1 ⊢; rcases hb1 with ⟨hwf3, hext3, hsz1, hlt1, hev1⟩
    have hb2 := Builder.bitonicClean_spec r (u.extract (2 * R) (3 * R)) (by simp [Array.size_extract]; omega) st3 hwf3
      fun i hi => by rw [getD_extract u (2 * R) (3 * R) i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hltU (2 * R + i) (by omega)) (hext2.trans hext3).2.1
    generalize Builder.bitonicClean r (u.extract (2 * R) (3 * R)) st3 = r3 at hb2 ⊢
    rcases r3 with ⟨o2, st4⟩; dsimp only at hb2 ⊢; rcases hb2 with ⟨hwf4, hext4, hsz2, hlt2, hev2⟩
    have hsz01 : (o0 ++ o1).size = 2 * R := by simp [Array.size_append]; omega
    refine ⟨hwf4, ((hext1.trans hext2).trans hext3).trans hext4, by simp [Array.size_append]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases c1 : i < R
      · rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega)]
        exact Nat.lt_of_lt_of_le (hlt0 i c1) (hext3.trans hext4).2.1
      · by_cases c2 : i < 2 * R
        · rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega), hsz0]
          exact Nat.lt_of_lt_of_le (hlt1 (i - R) (by omega)) hext4.2.1
        · rw [getD_append_ge _ _ i (by omega) (by simp [Array.size_append]; omega), hsz01]
          exact hlt2 (i - 2 * R) (by omega)
    · simp only [bitonicClean3x]
      by_cases c1 : i < 2 ^ r
      · simp only [c1, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), getD_append_lt _ _ i (by omega),
            (hext3.trans hext4).2.2 v _ (hlt0 i c1), hev0 v i c1]
        exact bitonicClean_congr r _ _ (fun j hj => by rw [getD_extract u 0 R j (by omega) (by omega), Nat.zero_add, hevU v j (by omega)]) i c1
      · by_cases c2 : i < 2 * 2 ^ r
        · simp only [c1, c2, ↓reduceIte]
          rw [getD_append_lt _ _ i (by omega), getD_append_ge _ _ i (by omega) (by omega),
              hsz0, hext4.2.2 v _ (hlt1 (i - R) (by omega)), hev1 v (i - R) (by omega)]
          exact bitonicClean_congr r _ _ (fun j hj => by
            rw [getD_extract u R (2 * R) j (by omega) (by omega), hext2.2.2 v _ (hltU (R + j) (by omega)), hevU v (R + j) (by omega)]) (i - R) (by omega)
        · simp only [c1, c2, hi, ↓reduceIte]
          rw [getD_append_ge _ _ i (by omega) (by simp [Array.size_append]; omega), hsz01, hev2 v (i - 2 * R) (by omega)]
          exact bitonicClean_congr r _ _ (fun j hj => by
            rw [getD_extract u (2 * R) (3 * R) j (by omega) (by omega), (hext2.trans hext3).2.2 v _ (hltU (2 * R + j) (by omega)), hevU v (2 * R + j) (by omega)]) (i - 2 * R) (by omega)
  | succ k ih =>
    let H := 3 * 2 ^ (k + r)
    have hpow : 3 * 2 ^ (k + 1 + r) = 2 * H := by dsimp [H]; rw [show k + 1 + r = (k + r) + 1 by omega, Nat.pow_succ]; omega
    simp only [Builder.bitonic3x]
    have hhc := halfCleanGen_spec H ws st hwf (by simpa [hpow] using hlt)
    generalize Builder.halfCleanGen H ws st = r0 at hhc ⊢
    rcases r0 with ⟨u, st1⟩; dsimp only at hhc ⊢; rcases hhc with ⟨hwf1, hext1, hszU, hltU, hevU⟩
    have hlo := ih (u.extract 0 H) (by simp [Array.size_extract]; omega) st1 hwf1
      fun i hi => by rw [getD_extract u 0 H i (by omega) (by omega), Nat.zero_add]; exact hltU i (by omega)
    generalize Builder.bitonic3x k r (u.extract 0 H) st1 = r1 at hlo ⊢
    rcases r1 with ⟨lo, st2⟩; dsimp only at hlo ⊢; rcases hlo with ⟨hwf2, hext2, hszL, hltL, hevL⟩
    have hhi := ih (u.extract H (2 * H)) (by simp [Array.size_extract]; omega) st2 hwf2
      fun i hi => by rw [getD_extract u H (2 * H) i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hltU (H + i) (by omega)) hext2.2.1
    generalize Builder.bitonic3x k r (u.extract H (2 * H)) st2 = r2 at hhi ⊢
    rcases r2 with ⟨hi, st3⟩; dsimp only at hhi ⊢; rcases hhi with ⟨hwf3, hext3, hszH, hltH, hevH⟩
    refine ⟨hwf3, (hext1.trans hext2).trans hext3, by simp [Array.size_append]; omega, fun i hi_i => ?_, fun v i hi_i => ?_⟩
    · by_cases c : i < H
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltL i c) hext3.2.1
      · rw [getD_append_ge _ _ i (by omega) (by omega), hszL]; exact hltH (i - H) (by omega)
    · simp only [bitonicClean3x]
      by_cases c : i < 3 * 2 ^ (k + r)
      · simp only [c, ↓reduceIte]; rw [getD_append_lt _ _ i (by omega), hext3.2.2 v _ (hltL i c), hevL v i c]
        exact bitonicClean3x_congr k r _ _ (fun j hj => by rw [getD_extract u 0 H j (by omega) (by omega), Nat.zero_add, hevU v j (by omega)]) i c
      · simp only [c, show i < 2 * (3 * 2 ^ (k + r)) by omega, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by omega), hszL, hevH v (i - H) (by omega)]
        exact bitonicClean3x_congr k r _ _ (fun j hj => by
          rw [getD_extract u H (2 * H) j (by omega) (by omega), hext2.2.2 v _ (hltU (H + j) (by omega)), hevU v (H + j) (by omega)]) (i - H) (by omega)

end BinaryVerif
