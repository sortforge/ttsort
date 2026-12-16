module

public import BinaryVerif.Plan

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

abbrev BuildFuelSpec (fuel : Nat) : Prop :=
  ∀ (p : Plan), p.measure ≤ fuel → p.valid = true →
    ∀ (ws : Array Nat), ws.size = p.len →
    ∀ (st : Builder), st.wf → (∀ i, i < p.len → ws.getD i 0 < st.size) →
    let (out, st') := Plan.buildFuel fuel p ws st
    st'.wf ∧ st.Extends st' ∧ out.size = p.len ∧ (∀ i, i < p.len → out.getD i 0 < st'.size) ∧
    (∀ v i, i < p.len → st'.evalW v (out.getD i 0) =
      let w := countOnes p.len (fun j => st.evalW v (ws.getD j 0))
      if p.isDown then decide (i < w) else sorted01 p.len w i)

theorem buildFuel_vtSort3 (fuel : Nat) (ih : BuildFuelSpec fuel) (w m : Nat) (colPlan : Plan) (revHi : Bool)
    (hm : (Plan.vtSort3 w m colPlan revHi).measure ≤ fuel + 1) (hval : (Plan.vtSort3 w m colPlan revHi).valid = true)
    (ws : Array Nat) (_hws_sz : ws.size = (Plan.vtSort3 w m colPlan revHi).len)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < (Plan.vtSort3 w m colPlan revHi).len → ws.getD i 0 < st.size) :
    let p := Plan.vtSort3 w m colPlan revHi
    let (out, st') := Plan.buildFuel (fuel + 1) p ws st
    st'.wf ∧ st.Extends st' ∧ out.size = p.len ∧ (∀ i, i < p.len → out.getD i 0 < st'.size) ∧
    (∀ v i, i < p.len → st'.evalW v (out.getD i 0) =
      let w := countOnes p.len (fun j => st.evalW v (ws.getD j 0))
      if p.isDown then decide (i < w) else sorted01 p.len w i) := by
  simp only [Plan.valid, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hval
  rcases hval with ⟨⟨hc_val, hc_len⟩, hc_down⟩
  have hc_meas : colPlan.measure ≤ fuel := by simp [Plan.measure] at hm; omega
  let W := 2 ^ w; let M := 3 * 2 ^ m
  have hgrid : ∀ r c, r < M → c < W → r * W + c < W * M := fun r c hr hc => by
    have h1 : (r + 1) * W ≤ M * W := Nat.mul_le_mul_right W (by omega)
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm M W] at h1; omega
  simp only [Plan.buildFuel, Plan.len, Plan.isDown, Bool.false_eq_true, ↓reduceIte]
  have hcols_loop : ∀ k, k ≤ W →
      let (cols, st1) := buildColsLoop (Plan.buildFuel fuel) colPlan ws W M k #[] st
      st1.wf ∧ st.Extends st1 ∧ cols.size = k ∧ (∀ c, c < k → (cols.getD c #[]).size = M) ∧
      (∀ c r, c < k → r < M → (cols.getD c #[]).getD r 0 < st1.size) ∧
      (∀ v c r, c < k → r < M → st1.evalW v ((cols.getD c #[]).getD r 0) =
        sorted01 M (countOnes M (fun j => st.evalW v (ws.getD (j * W + c) 0))) r) := by
    intro k hk; induction k with
    | zero => exact ⟨hwf, .refl st, rfl, fun _ h => by omega, fun _ _ h _ => by omega, fun _ _ _ h _ => by omega⟩
    | succ k ihk =>
      have hprev := ihk (by omega); simp only [buildColsLoop]
      generalize buildColsLoop (Plan.buildFuel fuel) colPlan ws W M k #[] st = r1 at hprev ⊢
      rcases r1 with ⟨acc1, s1⟩; dsimp only at hprev ⊢; rcases hprev with ⟨hwf1, hext1, hsz1, hcsz1, hclt1, hcev1⟩
      let col := (Array.range M).map fun r => ws.getD (r * W + k) 0
      have hcol_s := ih colPlan hc_meas hc_val col (by simp [col, hc_len, M]) s1 hwf1 fun r hr => by
        rw [getD_map_range M _ 0 r (by omega)]; exact Nat.lt_of_lt_of_le (hws_lt _ (hgrid r k (by omega) (by omega))) hext1.2.1
      generalize Plan.buildFuel fuel colPlan col s1 = r2 at hcol_s ⊢
      rcases r2 with ⟨colS, s2⟩; dsimp only at hcol_s ⊢; rcases hcol_s with ⟨hwf2, hext2, hszC, hltC, hevC⟩
      refine ⟨hwf2, hext1.trans hext2, by simp [hsz1], fun c hc => ?_, fun c r hc hr => ?_, fun v c r hc hr => ?_⟩
      · by_cases hlt : c < k
        · rw [getD_push_lt _ _ _ c (by omega)]; exact hcsz1 c hlt
        · rw [show c = k by omega, ← hsz1, getD_push_eq]; omega
      · by_cases hlt : c < k
        · rw [getD_push_lt _ _ _ c (by omega)]; exact Nat.lt_of_lt_of_le (hclt1 c r hlt hr) hext2.2.1
        · rw [show c = k by omega, ← hsz1, getD_push_eq]; exact hltC r (by omega)
      · by_cases hlt : c < k
        · rw [getD_push_lt _ _ _ c (by omega), hext2.2.2 v _ (hclt1 c r hlt hr)]; exact hcev1 v c r hlt hr
        · rw [show c = k by omega, ← hsz1, getD_push_eq, hsz1, hevC v r (by omega)]
          simp only [hc_down, Bool.false_eq_true, ↓reduceIte, hc_len]
          rw [countOnes_congr M _ _ fun j hj => by
            rw [getD_map_range M _ 0 j hj, hext1.2.2 v _ (hws_lt _ (hgrid j k hj (by omega)))]]
  have hcols := hcols_loop W (Nat.le_refl W)
  generalize buildColsLoop (Plan.buildFuel fuel) colPlan ws W M W #[] st = r1 at hcols ⊢
  rcases r1 with ⟨cols, st1⟩; dsimp only at hcols ⊢; rcases hcols with ⟨hwf1, hext1, hsz1, hcsz1, hclt1, hcev1⟩
  have hmrg := Builder.vtMergeCols3_spec m w revHi cols hsz1 hcsz1 st1 hwf1 hclt1
  generalize Builder.vtMergeCols3 m revHi w cols st1 = r2 at hmrg ⊢
  rcases r2 with ⟨out, st2⟩; dsimp only at hmrg ⊢; rcases hmrg with ⟨hwf2, hext2, hsz2, hlt2, hev2⟩
  refine ⟨hwf2, hext1.trans hext2, hsz2, hlt2, fun v i hi => ?_⟩
  rw [hev2 v i hi, VpmSort.vtSort3_sorts m w revHi _ (fun c => countOnes M fun j => st.evalW v (ws.getD (j * W + c) 0))
    (fun _ _ => countOnes_le M _) (fun c r hc hr => hcev1 v c r hc hr) i hi]
  dsimp only [W, M]; rw [countOnes_strided_sum (2 ^ w) (3 * 2 ^ m) (fun j => st.evalW v (ws.getD j 0))]

end BinaryVerif
