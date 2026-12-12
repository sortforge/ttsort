module

public import BinaryVerif.Builder

@[expose] public section

namespace BinaryVerif

open VerticalTransposeSort

def bitonicPairLoop (ws : Array Nat) (h : Nat) :
    Nat → Array Nat → Array Nat → Builder → Array Nat × Array Nat × Builder
  | 0,     loA, hiA, s => (loA, hiA, s)
  | k + 1, loA, hiA, s =>
    let (loA', hiA', s1) := bitonicPairLoop ws h k loA hiA s
    let ((lo, hi), s2) := s1.ce (ws.getD k 0) (ws.getD (h + k) 0)
    (loA'.push lo, hiA'.push hi, s2)

def Builder.bitonicClean : Nat → Array Nat → Builder → Array Nat × Builder
  | 0,     ws, st => (ws, st)
  | m + 1, ws, st =>
    let h := 2 ^ m
    let (loA, hiA, st1) := bitonicPairLoop ws h h #[] #[] st
    let (loB, st2) := Builder.bitonicClean m loA st1
    let (hiB, st3) := Builder.bitonicClean m hiA st2
    (loB ++ hiB, st3)

theorem Builder.bitonicClean_spec (m : Nat) (ws : Array Nat) (hws_sz : ws.size = 2 ^ m)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 2 ^ m → ws.getD i 0 < st.size) :
    let (ws', st') := Builder.bitonicClean m ws st
    st'.wf ∧ st.Extends st' ∧ ws'.size = 2 ^ m ∧ (∀ i, i < 2 ^ m → ws'.getD i 0 < st'.size) ∧
    (∀ v i, i < 2 ^ m → st'.evalW v (ws'.getD i 0) =
      VerticalTransposeSort.bitonicClean m (fun j => st.evalW v (ws.getD j 0)) i) := by
  induction m generalizing ws st with
  | zero => exact ⟨hwf, .refl st, hws_sz, hws_lt, fun _ _ _ => rfl⟩
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ]; omega
    let h := 2 ^ m
    have hloop : ∀ k, k ≤ h →
        let (loA, hiA, st1) := bitonicPairLoop ws h k #[] #[] st
        st1.wf ∧ st.Extends st1 ∧ loA.size = k ∧ hiA.size = k ∧
        (∀ i, i < k → loA.getD i 0 < st1.size ∧ hiA.getD i 0 < st1.size) ∧
        (∀ v i, i < k →
          st1.evalW v (loA.getD i 0) = (st.evalW v (ws.getD i 0) && st.evalW v (ws.getD (h + i) 0)) ∧
          st1.evalW v (hiA.getD i 0) = (st.evalW v (ws.getD i 0) || st.evalW v (ws.getD (h + i) 0))) := by
      intro k hk; induction k with
      | zero => exact ⟨hwf, .refl st, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
      | succ k ihk =>
        have hprev := ihk (by omega); simp only [bitonicPairLoop]
        generalize bitonicPairLoop ws h k #[] #[] st = r1 at hprev ⊢
        rcases r1 with ⟨loA, hiA, st1⟩; dsimp only at hprev ⊢
        rcases hprev with ⟨hwf1, hext1, hszL, hszH, hlt1, heval1⟩
        have hce := Builder.ce_spec st1 hwf1 (ws.getD k 0) (ws.getD (h + k) 0)
          (Nat.lt_of_lt_of_le (hws_lt k (by omega)) hext1.2.1)
          (Nat.lt_of_lt_of_le (hws_lt (h + k) (by omega)) hext1.2.1)
        generalize st1.ce (ws.getD k 0) (ws.getD (h + k) 0) = r2 at hce ⊢
        rcases r2 with ⟨⟨lo, hi⟩, st2⟩; dsimp only at hce ⊢
        rcases hce with ⟨hwf2, hext2, hlo2, hhi2, heval2⟩
        refine ⟨hwf2, hext1.trans hext2, by simp [hszL], by simp [hszH], fun i hi_k => ?_, fun v i hi_k => ?_⟩
        · by_cases hlt : i < k
          · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
            exact ⟨Nat.lt_of_lt_of_le (hlt1 i hlt).1 hext2.2.1, Nat.lt_of_lt_of_le (hlt1 i hlt).2 hext2.2.1⟩
          · have heq : i = k := by omega
            subst heq; exact ⟨by rw [← hszL, getD_push_eq]; exact hlo2, by rw [← hszH, getD_push_eq]; exact hhi2⟩
        · by_cases hlt : i < k
          · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
                hext2.2.2 v _ (hlt1 i hlt).1, hext2.2.2 v _ (hlt1 i hlt).2]; exact heval1 v i hlt
          · have heq : i = k := by omega
            subst heq; have h2 := heval2 v
            rw [hext1.2.2 v _ (hws_lt i (by omega)), hext1.2.2 v _ (hws_lt (h + i) (by omega))] at h2
            exact ⟨by rw [← hszL, getD_push_eq, hszL]; exact h2.1, by rw [← hszH, getD_push_eq, hszH]; exact h2.2⟩
    have hres := hloop h (Nat.le_refl h); simp only [Builder.bitonicClean]
    generalize bitonicPairLoop ws h h #[] #[] st = r1 at hres ⊢
    rcases r1 with ⟨loA, hiA, st1⟩; dsimp only at hres ⊢; rcases hres with ⟨hwf1, hext1, hszL, hszH, hlt1, heval1⟩
    have hrecL := ih loA hszL st1 hwf1 (fun i hi => (hlt1 i hi).1)
    generalize Builder.bitonicClean m loA st1 = rL at hrecL ⊢
    rcases rL with ⟨loB, st2⟩; dsimp only at hrecL ⊢; rcases hrecL with ⟨hwf2, hext2, hszLB, hltLB, hevalLB⟩
    have hrecH := ih hiA hszH st2 hwf2 (fun i hi => Nat.lt_of_lt_of_le (hlt1 i hi).2 hext2.2.1)
    generalize Builder.bitonicClean m hiA st2 = rH at hrecH ⊢
    rcases rH with ⟨hiB, st3⟩; dsimp only at hrecH ⊢; rcases hrecH with ⟨hwf3, hext3, hszHB, hltHB, hevalHB⟩
    refine ⟨hwf3, (hext1.trans hext2).trans hext3, by simp [hszLB, hszHB, hpow]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases h1 : i < h
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltLB i h1) hext3.2.1
      · rw [getD_append_ge _ _ i (by omega) (by omega), hszLB]; exact hltHB (i - h) (by omega)
    · simp only [VerticalTransposeSort.bitonicClean]
      by_cases h1 : i < h
      · simp only [show i < 2 ^ m from h1, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), hext3.2.2 v _ (hltLB i h1), hevalLB v i h1]
        exact bitonicClean_congr_bv m _ _ (fun j hj => by rw [(heval1 v j hj).1]; simp [halfClean, hj, h, Nat.add_comm]) i h1
      · simp only [show ¬(i < 2 ^ m) from h1, show i < 2 * 2 ^ m by omega, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by omega), hszLB, hevalHB v (i - h) (by omega)]
        refine bitonicClean_congr_bv m _ _ (fun j hj => ?_) (i - h) (by omega)
        rw [hext2.2.2 v _ (hlt1 j hj).2, (heval1 v j hj).2]
        simp [halfClean, show ¬(h + j < h) by omega, show h + j < 2 * h by omega, h, show h + j - h = j by omega]

attribute [irreducible] Builder.bitonicClean

def truncLayerLoop (s n : Nat) : Nat → Array Nat → Builder → Array Nat × Builder
  | 0,     cur, acc => (cur, acc)
  | idx + 1, cur, acc =>
    let (cur1, acc1) := truncLayerLoop s n idx cur acc
    if (idx / s) % 2 == 0 && idx + s < n then
      let ((lo, hi), acc2) := acc1.ce (cur1.getD idx 0) (cur1.getD (idx + s) 0)
      ((cur1.set! idx lo).set! (idx + s) hi, acc2)
    else (cur1, acc1)

def Builder.truncLayer (s : Nat) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  truncLayerLoop s ws.size ws.size ws st

theorem Builder.truncLayer_spec (s : Nat) (hs : 0 < s) (ws : Array Nat)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < ws.size → ws.getD i 0 < st.size) :
    let (ws', st') := Builder.truncLayer s ws st
    st'.wf ∧ st.Extends st' ∧ ws'.size = ws.size ∧ (∀ i, i < ws.size → ws'.getD i 0 < st'.size) ∧
    (∀ v i, i < ws.size → st'.evalW v (ws'.getD i 0) =
      BinaryVerif.truncLayer s ws.size (fun j => st.evalW v (ws.getD j 0)) i) := by
  let n := ws.size
  have hgo : ∀ k, k ≤ n →
      let (cur, acc) := truncLayerLoop s n k ws st
      acc.wf ∧ st.Extends acc ∧ cur.size = n ∧ (∀ i, i < n → cur.getD i 0 < acc.size) ∧
      (∀ v i, i < n → acc.evalW v (cur.getD i 0) =
        if (i / s) % 2 == 0 then
          if i < k && i + s < n then st.evalW v (ws.getD i 0) && st.evalW v (ws.getD (i + s) 0) else st.evalW v (ws.getD i 0)
        else
          if i - s < k then st.evalW v (ws.getD (i - s) 0) || st.evalW v (ws.getD i 0) else st.evalW v (ws.getD i 0)) := by
    intro k hk; induction k with
    | zero => refine ⟨hwf, .refl st, rfl, hws_lt, fun _ i _ => by by_cases hp : (i / s) % 2 == 0 <;> simp [hp]⟩
    | succ k ihk =>
      have hprev := ihk (by omega); simp only [truncLayerLoop]
      generalize truncLayerLoop s n k ws st = r1 at hprev ⊢
      rcases r1 with ⟨cur1, acc1⟩; dsimp only at hprev ⊢; rcases hprev with ⟨hwf1, hext1, hsz1, hlt1, heval1⟩
      have hge_of_odd : ∀ i, ((i / s) % 2 == 0) = false → s ≤ i := fun i hp =>
        Nat.le_of_not_lt fun h => by simp [Nat.div_eq_of_lt h] at hp
      by_cases hcond : ((k / s) % 2 == 0 && decide (k + s < n)) = true
      · simp only [hcond, ↓reduceIte]
        have hpar_k := (Bool.and_eq_true .. |>.mp hcond).1
        have hks : k + s < n := of_decide_eq_true (Bool.and_eq_true .. |>.mp hcond).2
        have hce := Builder.ce_spec acc1 hwf1 (cur1.getD k 0) (cur1.getD (k + s) 0) (hlt1 k (by omega)) (hlt1 (k + s) hks)
        generalize acc1.ce (cur1.getD k 0) (cur1.getD (k + s) 0) = r2 at hce ⊢
        rcases r2 with ⟨⟨lo, hi⟩, acc2⟩; dsimp only at hce ⊢; rcases hce with ⟨hwf2, hext2, hlo2, hhi2, heval2⟩
        have hpar_ks : (((k + s) / s) % 2 == 0) = false := by
          rw [Nat.add_div_right _ hs]; have := beq_iff_eq.mp hpar_k; simp [show (k / s + 1) % 2 = 1 by omega]
        have hcur_k : ∀ v, acc1.evalW v (cur1.getD k 0) = st.evalW v (ws.getD k 0) := fun v => by rw [heval1 v k (by omega)]; simp [hpar_k]
        have hcur_ks : ∀ v, acc1.evalW v (cur1.getD (k + s) 0) = st.evalW v (ws.getD (k + s) 0) := fun v => by
          rw [heval1 v (k + s) hks]; simp [hpar_ks, show k + s - s = k by omega]
        refine ⟨hwf2, hext1.trans hext2, by simp [hsz1], fun i hi_n => ?_, fun v i hi_n => ?_⟩
        · by_cases h1 : i = k + s
          · subst h1; rw [getD_set_eq _ _ _ (by simp [hsz1, hks])]; exact hhi2
          · rw [getD_set_ne _ (k + s) i _ (Ne.symm h1)]
            by_cases h2 : i = k
            · subst h2; rw [getD_set_eq _ _ _ (by omega)]; exact hlo2
            · rw [getD_set_ne _ k i _ (Ne.symm h2)]; exact Nat.lt_of_lt_of_le (hlt1 i hi_n) hext2.2.1
        · by_cases h1 : i = k + s
          · subst h1; rw [getD_set_eq _ _ _ (by simp [hsz1, hks]), (heval2 v).2, hcur_k, hcur_ks]; simp [hpar_ks, show k + s - s = k by omega]
          · rw [getD_set_ne _ (k + s) i _ (Ne.symm h1)]
            by_cases h2 : i = k
            · subst h2; rw [getD_set_eq _ _ _ (by omega), (heval2 v).1, hcur_k, hcur_ks]; simp [hpar_k, hks]
            · rw [getD_set_ne _ k i _ (Ne.symm h2), hext2.2.2 v _ (hlt1 i hi_n), heval1 v i hi_n]
              cases hp : ((i / s) % 2 == 0)
              · have := hge_of_odd i hp; simp only [Bool.false_eq_true, ↓reduceIte, show (i - s < k) ↔ (i - s < k + 1) by omega]
              · simp only [↓reduceIte, show decide (i < k) = decide (i < k + 1) by exact decide_eq_decide.mpr (by omega)]
      · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
        refine ⟨hwf1, hext1, hsz1, hlt1, fun v i hi_n => ?_⟩; rw [heval1 v i hi_n]
        cases hp : ((i / s) % 2 == 0)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hik : i - s = k
          · have his := hge_of_odd i hp
            have hpar_k : ((k / s) % 2 == 0) = true := by
              rw [show i = k + s by omega, Nat.add_div_right _ hs] at hp
              have : (k / s + 1) % 2 ≠ 0 := fun h0 => by simp [h0] at hp
              simp [show (k / s) % 2 = 0 by omega]
            exact absurd (by simp [hpar_k, show k + s < n by omega]) hcond
          · simp only [show (i - s < k) ↔ (i - s < k + 1) by omega]
        · simp only [↓reduceIte]
          by_cases hik : i = k
          · subst hik; simp [show ¬(i + s < n) from fun hlt => hcond (by simp [hp, hlt])]
          · simp only [show decide (i < k) = decide (i < k + 1) by exact decide_eq_decide.mpr (by omega)]
  rcases hgo n (Nat.le_refl n) with ⟨hwf', hext', hsz', hlt', heval'⟩
  refine ⟨hwf', hext', hsz', hlt', fun v i hi => ?_⟩
  rw [heval' v i hi]; unfold BinaryVerif.truncLayer; simp only [hi, ↓reduceIte]
  cases ((i / s) % 2 == 0) <;> simp [n, hi, show i - s < ws.size by omega]

attribute [irreducible] Builder.truncLayer

def Builder.bitonicMergeTrunc : Nat → Array Nat → Builder → Array Nat × Builder
  | 0,     ws, st => Builder.truncLayer 1 ws st
  | k + 1, ws, st => let (ws1, st1) := Builder.truncLayer (2 ^ (k + 1)) ws st; Builder.bitonicMergeTrunc k ws1 st1

theorem Builder.bitonicMergeTrunc_spec (k : Nat) (ws : Array Nat)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < ws.size → ws.getD i 0 < st.size) :
    let (ws', st') := Builder.bitonicMergeTrunc k ws st
    st'.wf ∧ st.Extends st' ∧ ws'.size = ws.size ∧ (∀ i, i < ws.size → ws'.getD i 0 < st'.size) ∧
    (∀ v i, i < ws.size → st'.evalW v (ws'.getD i 0) =
      BinaryVerif.bitonicMergeTrunc k ws.size (fun j => st.evalW v (ws.getD j 0)) i) := by
  induction k generalizing ws st with
  | zero => exact Builder.truncLayer_spec 1 (by omega) ws st hwf hws_lt
  | succ k ih =>
    simp only [Builder.bitonicMergeTrunc]
    have h1 := Builder.truncLayer_spec (2 ^ (k + 1)) (Nat.two_pow_pos _) ws st hwf hws_lt
    generalize Builder.truncLayer (2 ^ (k + 1)) ws st = r1 at h1 ⊢
    rcases r1 with ⟨ws1, st1⟩; dsimp only at h1 ⊢; rcases h1 with ⟨hwf1, hext1, hsz1, hlt1, heval1⟩
    have h2 := ih ws1 st1 hwf1 (by simpa [hsz1] using hlt1)
    generalize Builder.bitonicMergeTrunc k ws1 st1 = r2 at h2 ⊢
    rcases r2 with ⟨ws2, st2⟩; dsimp only at h2 ⊢; rcases h2 with ⟨hwf2, hext2, hsz2, hlt2, heval2⟩
    refine ⟨hwf2, hext1.trans hext2, by omega, by simpa [hsz1] using hlt2, fun v i hi => ?_⟩
    rw [heval2 v i (by omega), hsz1]; exact bitonicMergeTrunc_congr k ws.size _ _ (heval1 v) i hi

attribute [irreducible] Builder.bitonicMergeTrunc

/-- Concatenating ascending `q`-array (`wa` ones) and descending `q`-array (`wb` ones) equals `cyclic01 (2 * q) (q + wa) (wa + wb)`. -/
theorem ascDesc_eq_cyclic01 (q wa wb : Nat) (hwa : wa ≤ q) (hwb : wb ≤ q) (f : Nat → Bool)
    (hL : ∀ j, j < q → f j = sorted01 q wa j) (hR : ∀ j, j < q → f (q + j) = decide (j < wb)) :
    ∀ j, j < 2 * q → f j = cyclic01 (2 * q) (q + wa) (wa + wb) j := fun j hj => by
  unfold cyclic01
  by_cases h1 : j < q
  · rw [hL j h1]; simp only [sorted01, decide_eq_decide]
    by_cases h2 : j + (q + wa) < 2 * q
    · rw [Nat.mod_eq_of_lt h2]; omega
    · rw [show j + (q + wa) = (j + wa - q) + 2 * q by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]; omega
  · rw [← show q + (j - q) = j by omega, hR (j - q) (by omega)]
    rw [show q + (j - q) + (q + wa) = (j - q + wa) + 2 * q by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    exact decide_eq_decide.mpr (by omega)

/-- Reversing `Builder.bitonicClean (k + 1)` on ascending `lOut` ++ descending `rOut` sorts descending. -/
theorem Builder.bitonicJoinDown_spec (k : Nat) (lOut rOut : Array Nat)
    (hszL : lOut.size = 2 ^ k) (hszR : rOut.size = 2 ^ k) (st : Builder) (hwf : st.wf)
    (hltL : ∀ i, i < 2 ^ k → lOut.getD i 0 < st.size) (hltR : ∀ i, i < 2 ^ k → rOut.getD i 0 < st.size) :
    let (out, st') := Builder.bitonicClean (k + 1) (lOut ++ rOut) st
    let rev := out.reverse
    st'.wf ∧ st.Extends st' ∧ rev.size = 2 ^ k + 2 ^ k ∧
    (∀ i, i < 2 ^ k + 2 ^ k → rev.getD i 0 < st'.size) ∧
    (∀ (v : Nat → Bool) (wa wb : Nat), wa ≤ 2 ^ k → wb ≤ 2 ^ k →
      (∀ j, j < 2 ^ k → st.evalW v (lOut.getD j 0) = sorted01 (2 ^ k) wa j) →
      (∀ j, j < 2 ^ k → st.evalW v (rOut.getD j 0) = decide (j < wb)) →
      ∀ i, i < 2 ^ k + 2 ^ k → st'.evalW v (rev.getD i 0) = decide (i < wa + wb)) := by
  let q := 2 ^ k
  have hpow : 2 ^ (k + 1) = 2 * q := by dsimp [q]; rw [Nat.pow_succ]; omega
  have hbc := Builder.bitonicClean_spec (k + 1) (lOut ++ rOut) (by simp [hszL, hszR, hpow]; omega) st hwf fun i hi => by
    by_cases h1 : i < q
    · rw [getD_append_lt _ _ i (by omega)]; exact hltL i h1
    · rw [getD_append_ge _ _ i (by omega) (by rw [hszL, hszR]; omega), hszL]; exact hltR (i - q) (by omega)
  generalize Builder.bitonicClean (k + 1) (lOut ++ rOut) st = rbc at hbc ⊢
  rcases rbc with ⟨out, st'⟩; dsimp only at hbc ⊢; rcases hbc with ⟨hwf', hext', hsz', hlt', hev'⟩
  refine ⟨hwf', hext', by simp [hsz', hpow]; omega,
    fun i hi => by rw [getD_reverse out i (by omega)]; exact hlt' _ (by omega), fun v wa wb hwa hwb hL hR i hi => ?_⟩
  have hidx : 2 ^ (k + 1) - 1 - i < 2 ^ (k + 1) := by omega
  rw [getD_reverse out i (by omega), hsz', hev' v _ hidx]
  have hcg := bitonicClean_congr_bv (k + 1) (fun j => st.evalW v ((lOut ++ rOut).getD j 0))
    (cyclic01 (2 ^ (k + 1)) (q + wa) (wa + wb)) (fun j hj => by
      rw [hpow] at hj ⊢
      exact ascDesc_eq_cyclic01 q wa wb hwa hwb (fun x => st.evalW v ((lOut ++ rOut).getD x 0))
        (fun x hx => by rw [getD_append_lt _ _ x (by omega)]; exact hL x hx)
        (fun x hx => by rw [getD_append_ge _ _ (q + x) (by omega) (by rw [hszL, hszR]; omega), hszL, show q + x - q = x by omega]; exact hR x hx) j hj) _ hidx
  rw [hcg, VerticalTransposeSort.bitonicClean_sorts (k + 1) (q + wa) (wa + wb) (by omega) _ hidx]
  exact decide_eq_decide.mpr (by omega)

end BinaryVerif