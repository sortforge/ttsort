module

public import BinaryVerif.Smooth3xVpm

/-!
End-to-end integer sorting soundness theorems (`CircuitSortsInt`) for
`circuit_i32_768` and `circuit_i32_761` via Knuth's 0-1 principle.
-/

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

abbrev CircuitSortsInt (c : Circuit) (n : Nat) (topVal : Int) (v : Nat → Int) : Prop :=
  c.WellFormed ∧ c.outputs.size = n ∧
  (∀ i j, i ≤ j → j < n → c.evalInt topVal v i ≤ c.evalInt topVal v j) ∧
  (∀ t : Int, countOnes n (fun i => decide (t ≤ c.evalInt topVal v i)) = countOnes n (fun i => decide (t ≤ v i)))

private theorem getD_range (n i : Nat) (hi : i < n) : (Array.range n).getD i 0 = i := by
  simp [Array.getD, hi]

private theorem getD_push_at {α : Type} (a : Array α) (x d : α) (i : Nat) (h : a.size = i) :
    (a.push x).getD i d = x := by
  subst h; exact getD_push_eq a x d

private theorem col96_size (ws : Array Nat) (c : Nat) : (col96 ws c).size = 96 := by
  simp [col96]

private theorem col96_getD (ws : Array Nat) (c r : Nat) (hr : r < 96) :
    (col96 ws c).getD r 0 = ws.getD (r * 8 + c) 0 := by
  unfold col96; exact getD_map_range 96 _ 0 r hr

private abbrev Sort96Spec (f : Array Nat → Builder → Array Nat × Builder) : Prop :=
  ∀ ws, ws.size = 96 → ∀ st, st.wf → (∀ i, i < 96 → ws.getD i 0 < st.size) →
    let res := f ws st
    res.2.wf ∧ st.Extends res.2 ∧ res.1.size = 96 ∧ (∀ i, i < 96 → res.1.getD i 0 < res.2.size) ∧
    (∀ v i, i < 96 → res.2.evalW v (res.1.getD i 0) = sorted01 96 (countOnes 96 (fun j => st.evalW v (ws.getD j 0))) i)

private abbrev Build768Spec (f : Array Nat → Builder → Array Nat × Builder) : Prop :=
  ∀ ws st, st.wf → (∀ i, i < 768 → ws.getD i 0 < st.size) →
    let res := f ws st
    res.2.wf ∧ st.Extends res.2 ∧ res.1.size = 768 ∧ (∀ i, i < 768 → res.1.getD i 0 < res.2.size) ∧
    (∀ v i, i < 768 → res.2.evalW v (res.1.getD i 0) = sorted01 768 (countOnes 768 (fun j => st.evalW v (ws.getD j 0))) i)

private theorem buildCols96_spec (ws : Array Nat) (st : Builder) (hwf : st.wf)
    (hlt : ∀ i, i < 768 → ws.getD i 0 < st.size) :
    ∀ c, c ≤ 8 →
      let r := buildCols96 ws c #[] st
      r.2.wf ∧ st.Extends r.2 ∧ r.1.size = c ∧
      (∀ k, k < c → (r.1.getD k #[]).size = 96 ∧ ∀ j, j < 96 → (r.1.getD k #[]).getD j 0 < r.2.size) ∧
      (∀ v k j, k < c → j < 96 → r.2.evalW v ((r.1.getD k #[]).getD j 0) =
        sorted01 96 (countOnes 96 (fun u => st.evalW v (ws.getD (u * 8 + k) 0))) j) := by
  intro c hc; induction c with
  | zero => exact ⟨hwf, .refl st, rfl, fun _ h0 => by omega, fun _ _ _ h0 _ => by omega⟩
  | succ c ih =>
    rcases ih (by omega) with ⟨hwf1, hext1, hszA, hltA, hevA⟩
    have step : ∀ (f : Array Nat → Builder → Array Nat × Builder), Sort96Spec f →
        let r1 := buildCols96 ws c #[] st
        let r2 := f (col96 ws c) r1.2
        let r := (r1.1.push r2.1, r2.2)
        r.2.wf ∧ st.Extends r.2 ∧ r.1.size = c + 1 ∧
        (∀ k, k < c + 1 → (r.1.getD k #[]).size = 96 ∧ ∀ j, j < 96 → (r.1.getD k #[]).getD j 0 < r.2.size) ∧
        (∀ v k j, k < c + 1 → j < 96 → r.2.evalW v ((r.1.getD k #[]).getD j 0) =
          sorted01 96 (countOnes 96 (fun u => st.evalW v (ws.getD (u * 8 + k) 0))) j) := by
      intro f hf
      rcases hf (col96 ws c) (col96_size ws c) (buildCols96 ws c #[] st).2 hwf1 (fun j hj => by
        rw [col96_getD ws c j hj]; exact Nat.lt_of_lt_of_le (hlt (j * 8 + c) (by omega)) hext1.2.1) with
        ⟨hwf2, hext2, hszC, hltC, hevC⟩
      refine ⟨hwf2, hext1.trans hext2, by simp [hszA], fun k hk => ?_, fun v k j hk hj => ?_⟩
      · by_cases ck : k < c
        · rw [getD_push_lt _ _ _ k (by omega)]; exact ⟨(hltA k ck).1, fun j hj => Nat.lt_of_lt_of_le ((hltA k ck).2 j hj) hext2.2.1⟩
        · have heq : k = c := by omega
          subst heq; rw [getD_push_at _ _ _ k hszA]; exact ⟨hszC, hltC⟩
      · by_cases ck : k < c
        · rw [getD_push_lt _ _ _ k (by omega), hext2.2.2 v _ ((hltA k ck).2 j hj)]; exact hevA v k j ck hj
        · have heq : k = c := by omega
          subst heq; rw [getD_push_at _ _ _ k hszA, hevC v j hj]
          rw [countOnes_congr 96 _ (fun u => st.evalW v (ws.getD (u * 8 + k) 0)) fun u hu => by
            rw [col96_getD ws k u hu, hext1.2.2 v _ (hlt (u * 8 + k) (by omega))]]
    exact step Builder.vpm96 vpm96_spec

private theorem build768_aux (ws : Array Nat) (st : Builder)
    (r1 : Array (Array Nat) × Builder)
    (hr1 : r1.2.wf ∧ st.Extends r1.2 ∧ r1.1.size = 8 ∧
      (∀ k, k < 8 → (r1.1.getD k #[]).size = 96 ∧ ∀ j, j < 96 → (r1.1.getD k #[]).getD j 0 < r1.2.size) ∧
      (∀ v k j, k < 8 → j < 96 → r1.2.evalW v ((r1.1.getD k #[]).getD j 0) =
        sorted01 96 (countOnes 96 (fun u => st.evalW v (ws.getD (u * 8 + k) 0))) j))
    (fMerge : Array (Array Nat) → Builder → Array Nat × Builder)
    (hfM : ∀ cols, cols.size = 8 → (∀ c, c < 8 → (cols.getD c #[]).size = 96) →
      ∀ s, s.wf → (∀ c i, c < 8 → i < 96 → (cols.getD c #[]).getD i 0 < s.size) →
        let res := fMerge cols s
        res.2.wf ∧ s.Extends res.2 ∧ res.1.size = 768 ∧ (∀ i, i < 768 → res.1.getD i 0 < res.2.size) ∧
        (∀ v i, i < 768 → res.2.evalW v (res.1.getD i 0) =
          vtMergeCols3x 1 4 3 (fun c j => s.evalW v ((cols.getD c #[]).getD j 0)) i)) :
    let res := fMerge r1.1 r1.2
    res.2.wf ∧ st.Extends res.2 ∧ res.1.size = 768 ∧ (∀ i, i < 768 → res.1.getD i 0 < res.2.size) ∧
    (∀ v i, i < 768 → res.2.evalW v (res.1.getD i 0) = sorted01 768 (countOnes 768 (fun j => st.evalW v (ws.getD j 0))) i) := by
  rcases hr1 with ⟨hwf1, hext1, hszC, hltC, hevC⟩
  rcases hfM r1.1 hszC (fun c hc => (hltC c hc).1) r1.2 hwf1 (fun c j hc hj => (hltC c hc).2 j hj) with
    ⟨hwf2, hext2, hsz2, hlt2, hev2⟩
  refine ⟨hwf2, hext1.trans hext2, hsz2, hlt2, fun v i hi => ?_⟩
  rw [hev2 v i hi]
  have hvs := vtSort3x_sorts 1 4 3 (fun c j => r1.2.evalW v ((r1.1.getD c #[]).getD j 0))
    (fun c => countOnes 96 (fun j => st.evalW v (ws.getD (j * 8 + c) 0)))
    (fun c _ => countOnes_le 96 _) (fun c j hc hj => hevC v c j hc hj) i hi
  rw [hvs, countOnes_strided_sum 8 96 (fun j => st.evalW v (ws.getD j 0))]

private theorem build768_spec : Build768Spec Builder.build768 := fun ws st hwf hlt =>
  build768_aux ws st (buildCols96 ws 8 #[] st) (buildCols96_spec ws st hwf hlt 8 (Nat.le_refl 8))
    (Builder.vtMerge3x 1 4 3) (fun cols hcs hsz s hs hlt' => Builder.vtMerge3x_spec 1 4 3 cols hcs hsz s hs hlt')

private theorem mk768_sorts_int (f : Array Nat → Builder → Array Nat × Builder) (hf : Build768Spec f)
    (t : Int) (v : Nat → Int) (h : ∀ i, i < 768 → v i ≤ t) :
    CircuitSortsInt (let rb := f (Array.range 768) init768; { numInputs := 768, gates := rb.2.gates, outputs := rb.1 }) 768 t v := by
  rcases hf (Array.range 768) init768 (fun k hk => by simp [init768] at hk)
    (fun i hi => by rw [getD_range 768 i hi]; simp [init768, Builder.size]; omega) with
    ⟨hwf, hext, hsz, hlt, hev⟩
  have hni : (f (Array.range 768) init768).2.numInputs = 768 := hext.1
  let c : Circuit := { numInputs := 768, gates := (f (Array.range 768) init768).2.gates, outputs := (f (Array.range 768) init768).1 }
  have cwf : c.WellFormed :=
    ⟨fun k hk => by simpa [c, hni] using hwf k hk,
     fun i hi => by
       have hi' : i < 768 := by simpa [c, hsz] using hi
       simpa [c, Builder.size, hni, Array.getD, hi] using hlt i hi'⟩
  have hbool : ∀ (bv : Nat → Bool) (i : Nat), i < 768 → c.evalBool bv i = sorted01 768 (countOnes 768 bv) i := fun bv i hi => by
    have hev' : c.evalBool bv i = (f (Array.range 768) init768).2.evalW bv ((f (Array.range 768) init768).1.getD i 0) := by
      simp [c, Circuit.evalBool, Circuit.evalBoolArr, Builder.evalW, Builder.evalArr, hni]
    rw [hev', hev bv i hi, countOnes_congr 768 _ bv fun j hj => by rw [getD_range 768 j hj]; exact evalW_input init768 bv j hj]
  have hzo := Circuit.zeroOne_sorts c cwf hsz hbool t v h
  exact ⟨cwf, hsz, hzo.1, hzo.2⟩

private theorem inp761_getD_lt (i : Nat) (hi : i < 761) : inp761.getD i 0 = i := by
  unfold inp761; rw [getD_append_lt _ _ i (by simp; omega), getD_range 761 i hi]

private theorem inp761_getD_ge (i : Nat) (h1 : 761 ≤ i) (h2 : i < 768) : inp761.getD i 0 = 761 := by
  unfold inp761; rw [getD_append_ge _ _ i (by simp; omega) (by simp; omega), Array.size_range, getD_map_range 7 _ 0 (i - 761) (by omega)]

private theorem mk761_sorts_int (f : Array Nat → Builder → Array Nat × Builder) (hf : Build768Spec f)
    (t : Int) (v : Nat → Int) (h : ∀ i, i < 761 → v i ≤ t) :
    CircuitSortsInt (let rb := f inp761 init761; { numInputs := 761, gates := rb.2.gates, outputs := rb.1.extract 0 761 }) 761 t v := by
  have hinp_lt : ∀ i, i < 768 → inp761.getD i 0 < init761.size := fun i hi => by
    by_cases c : i < 761
    · rw [inp761_getD_lt i c]; simp [init761, Builder.size]; omega
    · rw [inp761_getD_ge i (by omega) hi]; simp [init761, Builder.size]
  rcases hf inp761 init761 (fun k hk => by simp [init761] at hk) hinp_lt with ⟨hwf, hext, hsz, hlt, hev⟩
  have hni : (f inp761 init761).2.numInputs = 761 := hext.1
  let c : Circuit := { numInputs := 761, gates := (f inp761 init761).2.gates, outputs := (f inp761 init761).1.extract 0 761 }
  have hszE : c.outputs.size = 761 := by simp [c, Array.size_extract, hsz]
  have hget : ∀ i, i < 761 → c.outputs.getD i 0 = (f inp761 init761).1.getD i 0 := fun i hi => by
    simp only [c]; rw [getD_extract _ 0 761 i hi (by omega), Nat.zero_add]
  have cwf : c.WellFormed :=
    ⟨fun k hk => by simpa [c, hni] using hwf k hk,
     fun i hi => by
       have hi' : i < 761 := by simpa [hszE] using hi
       have h1 : c.outputs[i]'hi = c.outputs.getD i 0 := by simp [Array.getD, hi]
       rw [h1, hget i hi']
       simpa [c, Builder.size, hni] using hlt i (by omega)⟩
  have hbool : ∀ (bv : Nat → Bool) (i : Nat), i < 761 → c.evalBool bv i = sorted01 761 (countOnes 761 bv) i := fun bv i hi => by
    have hev' : c.evalBool bv i = (f inp761 init761).2.evalW bv ((f inp761 init761).1.getD i 0) := by
      rw [← hget i hi]; simp [c, Circuit.evalBool, Circuit.evalBoolArr, Builder.evalW, Builder.evalArr, hni]
    rw [hev', hev bv i (by omega)]
    have hco : countOnes 768 (fun j => init761.evalW bv (inp761.getD j 0)) = countOnes 761 bv + 7 := by
      rw [show (768 : Nat) = 761 + 7 by rfl, countOnes_add]
      have h1 : countOnes 761 (fun j => init761.evalW bv (inp761.getD j 0)) = countOnes 761 bv :=
        countOnes_congr 761 _ _ fun j hj => by rw [inp761_getD_lt j hj]; exact evalW_input init761 bv j hj
      have h2 : countOnes 7 (fun j => init761.evalW bv (inp761.getD (761 + j) 0)) = 7 := by
        rw [countOnes_congr 7 _ (fun _ => true) fun j hj => by rw [inp761_getD_ge (761 + j) (by omega) (by omega)]; exact evalW_top init761 bv]
        decide
      rw [h1, h2]
    rw [hco]; simp only [sorted01, decide_eq_decide]; have := countOnes_le 761 bv; omega
  have hzo := Circuit.zeroOne_sorts c cwf hszE hbool t v h
  exact ⟨cwf, hszE, hzo.1, hzo.2⟩

theorem circuit_i32_768_sorts_int (t : Int) (v : Nat → Int) (h : ∀ i, i < 768 → v i ≤ t) :
    CircuitSortsInt circuit_i32_768 768 t v :=
  mk768_sorts_int Builder.build768 build768_spec t v h

theorem circuit_i32_761_sorts_int (t : Int) (v : Nat → Int) (h : ∀ i, i < 761 → v i ≤ t) :
    CircuitSortsInt circuit_i32_761 761 t v :=
  mk761_sorts_int Builder.build768 build768_spec t v h

end BinaryVerif
