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

private theorem buildFuel_vpm4d4 (fuel : Nat) (ih : BuildFuelSpec fuel) (b k : Nat) (pebble : Bool)
    (hm : (Plan.vpm4d4 b k pebble).measure ≤ fuel + 1) (hval : (Plan.vpm4d4 b k pebble).valid = true)
    (ws : Array Nat) (hws_sz : ws.size = (Plan.vpm4d4 b k pebble).len)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < (Plan.vpm4d4 b k pebble).len → ws.getD i 0 < st.size) :
    let p := Plan.vpm4d4 b k pebble
    let (out, st') := Plan.buildFuel (fuel + 1) p ws st
    st'.wf ∧ st.Extends st' ∧ out.size = p.len ∧ (∀ i, i < p.len → out.getD i 0 < st'.size) ∧
    (∀ v i, i < p.len → st'.evalW v (out.getD i 0) =
      let w := countOnes p.len (fun j => st.evalW v (ws.getD j 0))
      if p.isDown then decide (i < w) else sorted01 p.len w i) := by
  have hb : b = 2 ∨ b = 4 := by simpa [Plan.valid, Bool.or_eq_true, beq_iff_eq] using hval
  let m := b * 4 ^ k; let cp := vpmSubPlan b pebble k
  have hcp_meas : cp.measure ≤ fuel := by
    cases k with
    | zero => rcases hb with rfl | rfl <;> simp [cp, vpmSubPlan, Plan.measure] at hm ⊢ <;> omega
    | succ k' => cases k' with
      | zero => rcases hb with rfl | rfl <;> cases pebble <;> simp [cp, vpmSubPlan, Plan.measure] at hm ⊢ <;> omega
      | succ k'' => simp [cp, vpmSubPlan, Plan.measure] at hm ⊢; omega
  have hcp_val : cp.valid = true := by
    cases k with
    | zero => rcases hb with rfl | rfl <;> cases pebble <;> decide
    | succ k' => cases k' with
      | zero => rcases hb with rfl | rfl <;> cases pebble <;> decide
      | succ k'' => rcases hb with rfl | rfl <;> simp [cp, vpmSubPlan, Plan.valid]
  have hcp_len : cp.len = m := by
    cases k with
    | zero => rcases hb with rfl | rfl <;> simp [cp, vpmSubPlan, Plan.len, m]
    | succ k' => cases k' with
      | zero => rcases hb with rfl | rfl <;> cases pebble <;> simp [cp, vpmSubPlan, Plan.len, m]
      | succ k'' =>
        dsimp [cp, vpmSubPlan, Plan.len, m]
        rw [Nat.pow_succ 4 (k'' + 1), Nat.mul_comm (4 ^ (k'' + 1)) 4, ← Nat.mul_assoc, Nat.mul_comm 4 b, Nat.mul_assoc]
  have hcp_down : cp.isDown = false := by
    cases k with
    | zero => rcases hb with rfl | rfl <;> rfl
    | succ k' => cases k' with | zero => rcases hb with rfl | rfl <;> cases pebble <;> rfl | succ _ => rfl
  simp only [Plan.buildFuel, Plan.len, Plan.isDown, Bool.false_eq_true, ↓reduceIte]
  have hex_sz : ∀ off, off + m ≤ 4 * m → (ws.extract off (off + m)).size = cp.len := fun off _ => by
    simp [Array.size_extract, hws_sz, Plan.len, m, hcp_len]; omega
  have hex_lt : ∀ off, off + m ≤ 4 * m → ∀ i, i < cp.len → (ws.extract off (off + m)).getD i 0 < st.size := fun off hoff i hi => by
    rw [getD_extract ws off (off + m) i (by omega) (by rw [hws_sz]; exact hoff)]; exact hws_lt (off + i) (by simp [Plan.len]; omega)
  have hq0 := ih cp hcp_meas hcp_val (ws.extract 0 m) (by simpa using hex_sz 0 (by omega)) st hwf (by simpa using hex_lt 0 (by omega))
  generalize Plan.buildFuel fuel cp (ws.extract 0 m) st = r0 at hq0 ⊢
  rcases r0 with ⟨q0, st1⟩; dsimp only at hq0 ⊢; rcases hq0 with ⟨hwf1, hext1, hsz0, hlt0, hev0⟩
  have hq1 := ih cp hcp_meas hcp_val (ws.extract m (2 * m)) (by simpa [Nat.two_mul] using hex_sz m (by omega)) st1 hwf1
    fun i hi => Nat.lt_of_lt_of_le (by simpa [Nat.two_mul] using hex_lt m (by omega) i hi) hext1.2.1
  generalize Plan.buildFuel fuel cp (ws.extract m (2 * m)) st1 = r1 at hq1 ⊢
  rcases r1 with ⟨q1, st2⟩; dsimp only at hq1 ⊢; rcases hq1 with ⟨hwf2, hext2, hsz1, hlt1, hev1⟩
  have hq2 := ih cp hcp_meas hcp_val (ws.extract (2 * m) (3 * m)) (by simpa [show 2 * m + m = 3 * m by omega] using hex_sz (2 * m) (by omega)) st2 hwf2
    fun i hi => Nat.lt_of_lt_of_le (by simpa [show 2 * m + m = 3 * m by omega] using hex_lt (2 * m) (by omega) i hi) (hext1.trans hext2).2.1
  generalize Plan.buildFuel fuel cp (ws.extract (2 * m) (3 * m)) st2 = r2 at hq2 ⊢
  rcases r2 with ⟨q2, st3⟩; dsimp only at hq2 ⊢; rcases hq2 with ⟨hwf3, hext3, hsz2, hlt2, hev2⟩
  have hq3 := ih cp hcp_meas hcp_val (ws.extract (3 * m) (4 * m)) (by simpa [show 3 * m + m = 4 * m by omega] using hex_sz (3 * m) (by omega)) st3 hwf3
    fun i hi => Nat.lt_of_lt_of_le (by simpa [show 3 * m + m = 4 * m by omega] using hex_lt (3 * m) (by omega) i hi) ((hext1.trans hext2).trans hext3).2.1
  generalize Plan.buildFuel fuel cp (ws.extract (3 * m) (4 * m)) st3 = r3 at hq3 ⊢
  rcases r3 with ⟨q3, st4⟩; dsimp only at hq3 ⊢; rcases hq3 with ⟨hwf4, hext4, hsz3, hlt3, hev3⟩
  have hext04 : st.Extends st4 := ((hext1.trans hext2).trans hext3).trans hext4
  let qall := q0 ++ q1 ++ q2 ++ q3
  have hq0_get : ∀ r, r < m → qall.getD r 0 = q0.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ r (by simp [hsz0, hsz1, hsz2, hcp_len]; omega), getD_append_lt _ _ r (by simp [hsz0, hsz1, hcp_len]; omega), getD_append_lt _ _ r (by omega)]
  have hq1_get : ∀ r, r < m → qall.getD (m + r) 0 = q1.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ (m + r) (by simp [hsz0, hsz1, hsz2, hcp_len]; omega), getD_append_lt _ _ (m + r) (by simp [hsz0, hsz1, hcp_len]; omega), getD_append_ge _ _ (m + r) (by omega) (by omega)]; simp [hsz0, hcp_len]
  have hq2_get : ∀ r, r < m → qall.getD (2 * m + r) 0 = q2.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_lt _ _ (2 * m + r) (by simp [hsz0, hsz1, hsz2, hcp_len]; omega), getD_append_ge _ _ (2 * m + r) (by simp [hsz0, hsz1, hcp_len]; omega) (by simp [hsz0, hsz1, hsz2, hcp_len]; omega)]; simp [hsz0, hsz1, hcp_len, show 2 * m + r - (m + m) = r by omega]
  have hq3_get : ∀ r, r < m → qall.getD (3 * m + r) 0 = q3.getD r 0 := fun r hr => by
    simp only [qall]; rw [getD_append_ge _ _ (3 * m + r) (by simp [hsz0, hsz1, hsz2, hcp_len]; omega) (by simp [hsz0, hsz1, hsz2, hsz3, hcp_len]; omega), show 3 * m + r - (q0 ++ q1 ++ q2).size = r by simp [hsz0, hsz1, hsz2, hcp_len]; omega]
  have hqall_lt : ∀ i, i < 4 * m → qall.getD i 0 < st4.size := fun i hi => by
    by_cases h1 : i < m
    · rw [hq0_get i h1]; exact Nat.lt_of_lt_of_le (hlt0 i (by omega)) ((hext2.trans hext3).trans hext4).2.1
    · by_cases h2 : i < 2 * m
      · rw [show i = m + (i - m) by omega, hq1_get _ (by omega)]; exact Nat.lt_of_lt_of_le (hlt1 _ (by omega)) (hext3.trans hext4).2.1
      · by_cases h3 : i < 3 * m
        · rw [show i = 2 * m + (i - 2 * m) by omega, hq2_get _ (by omega)]; exact Nat.lt_of_lt_of_le (hlt2 _ (by omega)) hext4.2.1
        · rw [show i = 3 * m + (i - 3 * m) by omega, hq3_get _ (by omega)]; exact hlt3 _ (by omega)
  have hmrg := Builder.vpmMerge4D4_spec b hb k qall (by simp [qall, hsz0, hsz1, hsz2, hsz3, hcp_len]; omega) st4 hwf4 hqall_lt
  generalize Builder.vpmMerge4D4 b k qall st4 = rm at hmrg ⊢
  rcases rm with ⟨ws5, st5⟩; dsimp only at hmrg ⊢; rcases hmrg with ⟨hwf5, hext5, hsz5, hlt5, hev5⟩
  refine ⟨hwf5, hext04.trans hext5, hsz5, hlt5, fun v i hi => ?_⟩
  let w0 := countOnes m (fun j => st.evalW v (ws.getD j 0))
  let w1 := countOnes m (fun j => st.evalW v (ws.getD (m + j) 0))
  let w2 := countOnes m (fun j => st.evalW v (ws.getD (2 * m + j) 0))
  let w3 := countOnes m (fun j => st.evalW v (ws.getD (3 * m + j) 0))
  have hw0 := countOnes_le m (fun j => st.evalW v (ws.getD j 0))
  have hw1 := countOnes_le m (fun j => st.evalW v (ws.getD (m + j) 0))
  have hw2 := countOnes_le m (fun j => st.evalW v (ws.getD (2 * m + j) 0))
  have hw3 := countOnes_le m (fun j => st.evalW v (ws.getD (3 * m + j) 0))
  have htot : countOnes (4 * m) (fun j => st.evalW v (ws.getD j 0)) = w0 + w1 + w2 + w3 :=
    calc countOnes (4 * m) (fun j => st.evalW v (ws.getD j 0))
        = countOnes (3 * m) (fun j => st.evalW v (ws.getD j 0)) + w3 := by rw [show 4 * m = 3 * m + m by omega, countOnes_add]
      _ = countOnes (2 * m) (fun j => st.evalW v (ws.getD j 0)) + w2 + w3 := by rw [show 3 * m = 2 * m + m by omega, countOnes_add]
      _ = w0 + w1 + w2 + w3 := by rw [show 2 * m = m + m by omega, countOnes_add]
  have hres := hev5 v (m - w0) (m - w1) (m - w2) (m - w3) (by omega) (by omega) (by omega) (by omega)
    (fun r hr => by
      rw [hq0_get r hr, ((hext2.trans hext3).trans hext4).2.2 v _ (hlt0 r (by omega)), hev0 v r (by omega)]
      simp only [hcp_down, Bool.false_eq_true, ↓reduceIte, hcp_len, sorted01]
      have hco := countOnes_extract ws 0 m (by rw [hws_sz]; simp [Plan.len]; omega) st st (.refl st) (fun j hj => by simpa using hws_lt j (by simp [Plan.len]; omega)) v
      simp only [Nat.zero_add] at hco; rw [hco])
    (fun r hr => by
      rw [hq1_get r hr, (hext3.trans hext4).2.2 v _ (hlt1 r (by omega)), hev1 v r (by omega)]
      simp only [hcp_down, Bool.false_eq_true, ↓reduceIte, hcp_len, sorted01]
      have hco := countOnes_extract ws m m (by rw [hws_sz]; simp [Plan.len]; omega) st st1 hext1 (fun j hj => hws_lt (m + j) (by simp [Plan.len]; omega)) v
      rw [show m + m = 2 * m by omega] at hco; rw [hco])
    (fun r hr => by
      rw [hq2_get r hr, hext4.2.2 v _ (hlt2 r (by omega)), hev2 v r (by omega)]
      simp only [hcp_down, Bool.false_eq_true, ↓reduceIte, hcp_len, sorted01]
      have hco := countOnes_extract ws (2 * m) m (by rw [hws_sz]; simp [Plan.len]; omega) st st2 (hext1.trans hext2) (fun j hj => hws_lt (2 * m + j) (by simp [Plan.len]; omega)) v
      rw [show 2 * m + m = 3 * m by omega] at hco; rw [hco])
    (fun r hr => by
      rw [hq3_get r hr, hev3 v r (by omega)]
      simp only [hcp_down, Bool.false_eq_true, ↓reduceIte, hcp_len, sorted01]
      have hco := countOnes_extract ws (3 * m) m (by rw [hws_sz]; simp [Plan.len]; omega) st st3 ((hext1.trans hext2).trans hext3) (fun j hj => hws_lt (3 * m + j) (by simp [Plan.len]; omega)) v
      rw [show 3 * m + m = 4 * m by omega] at hco; rw [hco])
    i hi
  rw [hres, htot]; exact decide_eq_decide.mpr (by omega)

private theorem buildFuel_vtSort (fuel : Nat) (ih : BuildFuelSpec fuel) (w m : Nat) (colPlan : Plan) (down : Bool)
    (hm : (Plan.vtSort w m colPlan down).measure ≤ fuel + 1) (hval : (Plan.vtSort w m colPlan down).valid = true)
    (ws : Array Nat) (hws_sz : ws.size = (Plan.vtSort w m colPlan down).len)
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < (Plan.vtSort w m colPlan down).len → ws.getD i 0 < st.size) :
    let p := Plan.vtSort w m colPlan down
    let (out, st') := Plan.buildFuel (fuel + 1) p ws st
    st'.wf ∧ st.Extends st' ∧ out.size = p.len ∧ (∀ i, i < p.len → out.getD i 0 < st'.size) ∧
    (∀ v i, i < p.len → st'.evalW v (out.getD i 0) =
      let w := countOnes p.len (fun j => st.evalW v (ws.getD j 0))
      if p.isDown then decide (i < w) else sorted01 p.len w i) := by
  simp only [Plan.valid, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hval
  rcases hval with ⟨⟨hc_val, hc_len⟩, hc_down⟩
  have hc_meas : colPlan.measure ≤ fuel := by simp [Plan.measure] at hm; omega
  let W := 2 ^ w; let M := 2 ^ m
  have hgrid : ∀ r c, r < M → c < W → r * W + c < W * M := fun r c hr hc => by
    have h1 : (r + 1) * W ≤ M * W := Nat.mul_le_mul_right W (by omega)
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm M W] at h1; omega
  simp only [Plan.buildFuel, Plan.len, Plan.isDown]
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
  have hmrg := Builder.vtMergeCols_spec m w cols hsz1 hcsz1 st1 hwf1 hclt1
  generalize Builder.vtMergeCols m w cols st1 = r2 at hmrg ⊢
  rcases r2 with ⟨out, st2⟩; dsimp only at hmrg ⊢; rcases hmrg with ⟨hwf2, hext2, hsz2, hlt2, hev2⟩
  have hev_asc : ∀ v i, i < W * M → st2.evalW v (out.getD i 0) = sorted01 (W * M) (countOnes (W * M) (fun j => st.evalW v (ws.getD j 0))) i := fun v i hi => by
    rw [hev2 v i hi, VerticalTransposeSort.vtSort_sorts m w _ (fun c => countOnes M fun j => st.evalW v (ws.getD (j * W + c) 0))
      (fun _ _ => countOnes_le M _) (fun c r hc hr => hcev1 v c r hc hr) i hi]
    dsimp only [W, M]; rw [countOnes_strided_sum (2 ^ w) (2 ^ m) (fun j => st.evalW v (ws.getD j 0))]
  cases down with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨hwf2, hext1.trans hext2, hsz2, hlt2, hev_asc⟩
  | true =>
    simp only [↓reduceIte]
    refine ⟨hwf2, hext1.trans hext2, by simp [hsz2], fun i hi => by rw [getD_reverse out i (by omega)]; exact hlt2 _ (by omega), fun v i hi => ?_⟩
    rw [getD_reverse out i (by omega), hsz2, hev_asc v _ (by dsimp [W, M] at *; omega)]
    have := countOnes_le (W * M) (fun j => st.evalW v (ws.getD j 0))
    exact decide_eq_decide.mpr (by dsimp [W, M] at *; omega)

theorem Plan.buildFuel_spec (fuel : Nat) : BuildFuelSpec fuel := by
  induction fuel with
  | zero => intro p hm; cases p <;> simp [Plan.measure] at hm
  | succ fuel ih =>
    intro p hm hval ws hws_sz st hwf hws_lt
    cases p with
    | sort1 =>
      simp only [Plan.buildFuel, Plan.len, Plan.isDown, Bool.false_eq_true, ↓reduceIte] at hws_sz hws_lt ⊢
      refine ⟨hwf, .refl st, hws_sz, hws_lt, fun v i hi => ?_⟩
      have hi0 : i = 0 := by omega
      subst hi0; simp only [countOnes, sorted01]
      exact (by decide : ∀ b : Bool, b = decide (1 - (0 + if b = true then 1 else 0) ≤ 0)) _
    | sort2       => exact small_net_helper sort2_net 2 (by decide) (by decide) sort2_sorts ws hws_sz st hwf hws_lt
    | sort4       => exact small_net_helper sort4_net 4 (by decide) (by decide) sort4_sorts ws hws_sz st hwf hws_lt
    | sort8       => exact small_net_helper sort8_net 8 (by decide) (by decide) sort8_sorts ws hws_sz st hwf hws_lt
    | vs16_32     => exact small_net_helper vs16_32_net 16 (by decide) (by decide) vs16_32_sorts ws hws_sz st hwf hws_lt
    | vs16_pebble => exact small_net_helper vs16_pebble_net 16 (by decide) (by decide) vs16_pebble_sorts ws hws_sz st hwf hws_lt
    | vpm4d4 b k pebble      => exact buildFuel_vpm4d4 fuel ih b k pebble hm hval ws hws_sz st hwf hws_lt
    | vtSort w m colPlan d   => exact buildFuel_vtSort fuel ih w m colPlan d hm hval ws hws_sz st hwf hws_lt
    | bitonicJoin k l r =>
      simp only [Plan.valid, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', decide_eq_true_eq] at hval
      rcases hval with ⟨⟨⟨⟨⟨⟨hl_val, hr_val⟩, hl_len⟩, hl_down⟩, hr_down⟩, hr_pos⟩, hr_le⟩
      let q := 2 ^ k; let n := l.len + r.len
      simp only [Plan.buildFuel, Plan.len, Plan.isDown, Bool.false_eq_true, ↓reduceIte]
      have hL := ih l (by simp [Plan.measure] at hm; omega) hl_val (ws.extract 0 q) (by simp [Array.size_extract, hws_sz, Plan.len, hl_len, q]) st hwf
        fun i hi => by rw [getD_extract ws 0 q i (by omega) (by simp [hws_sz, Plan.len, hl_len, q]), Nat.zero_add]; exact hws_lt i (by simp [Plan.len]; omega)
      generalize Plan.buildFuel fuel l (ws.extract 0 q) st = rL at hL ⊢
      rcases rL with ⟨lOut, st1⟩; dsimp only at hL ⊢; rcases hL with ⟨hwf1, hext1, hszL, hltL, hevL⟩
      have hR := ih r (by simp [Plan.measure] at hm; omega) hr_val (ws.extract q ws.size) (by simp [Array.size_extract, hws_sz, Plan.len, hl_len, q]) st1 hwf1
        fun i hi => by rw [getD_extract ws q ws.size i (by simp [hws_sz, Plan.len, hl_len, q]; omega) (Nat.le_refl _)]; exact Nat.lt_of_lt_of_le (hws_lt (q + i) (by simp [Plan.len, hl_len, q]; omega)) hext1.2.1
      generalize Plan.buildFuel fuel r (ws.extract q ws.size) st1 = rR at hR ⊢
      rcases rR with ⟨rOut, st2⟩; dsimp only at hR ⊢; rcases hR with ⟨hwf2, hext2, hszR, hltR, hevR⟩
      have hlr_sz : (lOut ++ rOut).size = n := by simp [hszL, hszR, n]
      have hmrg := Builder.bitonicMergeTrunc_spec k (lOut ++ rOut) st2 hwf2 fun i hi => by
        by_cases h1 : i < l.len
        · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltL i h1) hext2.2.1
        · rw [getD_append_ge _ _ i (by omega) (by omega), hszL]; exact hltR (i - l.len) (by omega)
      generalize Builder.bitonicMergeTrunc k (lOut ++ rOut) st2 = rm at hmrg ⊢
      rcases rm with ⟨out3, st3⟩; dsimp only at hmrg ⊢; rcases hmrg with ⟨hwf3, hext3, hsz3, hlt3, hev3⟩
      refine ⟨hwf3, (hext1.trans hext2).trans hext3, by omega, by simpa [hlr_sz, n] using hlt3, fun v i hi => ?_⟩
      rw [hev3 v i (by omega), hlr_sz]
      have htot : countOnes n (fun j => st.evalW v (ws.getD j 0)) =
          countOnes q (fun j => st.evalW v (ws.getD j 0)) + countOnes r.len (fun j => st.evalW v (ws.getD (q + j) 0)) := by
        dsimp [n]; rw [hl_len]; exact countOnes_add q r.len _
      have hpow2 : 2 ^ (k + 1) = 2 * q := by dsimp [q]; rw [Nat.pow_succ]; omega
      rw [htot]
      exact bitonicMergeTrunc_sorts k n _ _ (by omega) (by omega) (countOnes_le _ _) (by have := countOnes_le r.len (fun j => st.evalW v (ws.getD (q + j) 0)); omega)
        (fun j => st2.evalW v ((lOut ++ rOut).getD j 0))
        (fun j hj => by
          rw [getD_append_lt _ _ j (by omega), hext2.2.2 v _ (hltL j (by omega)), hevL v j (by omega)]
          simp only [hl_down, ↓reduceIte, hl_len]
          have hco := countOnes_extract ws 0 q (by simp [hws_sz, Plan.len, hl_len, q]) st st (.refl st) (fun x hx => by simpa using hws_lt x (by simp [Plan.len, hl_len]; omega)) v
          simp only [Nat.zero_add] at hco; rw [hco])
        (fun j hj => by
          rw [getD_append_ge _ _ (q + j) (by omega) (by omega)]; simp only [hszL, hl_len, q, show 2 ^ k + j - 2 ^ k = j by omega]
          rw [hevR v j (by omega)]; simp only [hr_down, Bool.false_eq_true, ↓reduceIte, show n - 2 ^ k = r.len by omega]
          have hco := countOnes_extract ws q r.len (by simp [hws_sz, Plan.len, hl_len, q]) st st1 hext1 (fun x hx => hws_lt (q + x) (by simp [Plan.len, hl_len, q]; omega)) v
          rw [show q + r.len = ws.size by simp [hws_sz, Plan.len, hl_len, q]] at hco; rw [hco]) i hi
    | bitonicJoinDown k l r =>
      simp only [Plan.valid, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hval
      rcases hval with ⟨⟨⟨⟨⟨hl_val, hr_val⟩, hl_len⟩, hr_len⟩, hl_down⟩, hr_down⟩
      let q := 2 ^ k
      simp only [Plan.buildFuel, Plan.len, Plan.isDown, ↓reduceIte]
      have hL := ih l (by simp [Plan.measure] at hm; omega) hl_val (ws.extract 0 q) (by simp [Array.size_extract, hws_sz, Plan.len, hl_len, q]) st hwf
        fun i hi => by rw [getD_extract ws 0 q i (by omega) (by simp [hws_sz, Plan.len, hl_len, q]), Nat.zero_add]; exact hws_lt i (by simp [Plan.len]; omega)
      generalize Plan.buildFuel fuel l (ws.extract 0 q) st = rL at hL ⊢
      rcases rL with ⟨lOut, st1⟩; dsimp only at hL ⊢; rcases hL with ⟨hwf1, hext1, hszL, hltL, hevL⟩
      have hR := ih r (by simp [Plan.measure] at hm; omega) hr_val (ws.extract q ws.size) (by simp [Array.size_extract, hws_sz, Plan.len, hl_len, q]) st1 hwf1
        fun i hi => by rw [getD_extract ws q ws.size i (by simp [hws_sz, Plan.len, hl_len, q]; omega) (Nat.le_refl _)]; exact Nat.lt_of_lt_of_le (hws_lt (q + i) (by simp [Plan.len, hl_len, q]; omega)) hext1.2.1
      generalize Plan.buildFuel fuel r (ws.extract q ws.size) st1 = rR at hR ⊢
      rcases rR with ⟨rOut, st2⟩; dsimp only at hR ⊢; rcases hR with ⟨hwf2, hext2, hszR, hltR, hevR⟩
      have hmrg := Builder.bitonicJoinDown_spec k lOut rOut (by omega) (by omega) st2 hwf2
        (fun i hi => Nat.lt_of_lt_of_le (hltL i (by omega)) hext2.2.1) (fun i hi => hltR i (by omega))
      generalize Builder.bitonicClean (k + 1) (lOut ++ rOut) st2 = rbc at hmrg ⊢
      rcases rbc with ⟨out3, st3⟩; dsimp only at hmrg ⊢; rcases hmrg with ⟨hwf3, hext3, hsz3, hlt3, hev3⟩
      refine ⟨hwf3, (hext1.trans hext2).trans hext3, by omega, by simpa [hl_len, hr_len] using hlt3, fun v i hi => ?_⟩
      have htot : countOnes (l.len + r.len) (fun j => st.evalW v (ws.getD j 0)) =
          countOnes q (fun j => st.evalW v (ws.getD j 0)) + countOnes q (fun j => st.evalW v (ws.getD (q + j) 0)) := by
        rw [hl_len, hr_len]; exact countOnes_add q q _
      simp only [htot]
      exact hev3 v _ _ (countOnes_le _ _) (countOnes_le _ _)
        (fun j hj => by
          rw [hext2.2.2 v _ (hltL j (by omega)), hevL v j (by omega)]; simp only [hl_down, Bool.false_eq_true, ↓reduceIte, hl_len]
          have hco := countOnes_extract ws 0 q (by simp [hws_sz, Plan.len, hl_len, q]) st st (.refl st) (fun x hx => by simpa using hws_lt x (by simp [Plan.len, hl_len]; omega)) v
          simp only [Nat.zero_add] at hco; rw [hco])
        (fun j hj => by
          rw [hevR v j (by omega)]; simp only [hr_down, ↓reduceIte, hr_len]
          have hco := countOnes_extract ws q q (by simp [hws_sz, Plan.len, hl_len, hr_len, q]) st st1 hext1 (fun x hx => hws_lt (q + x) (by simp [Plan.len, hl_len, hr_len, q]; omega)) v
          rw [show q + q = ws.size by simp [hws_sz, Plan.len, hl_len, hr_len, q]] at hco; rw [hco]) i (by omega)
    | padInf n cap inner =>
      simp only [Plan.valid, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', decide_eq_true_eq] at hval
      rcases hval with ⟨⟨⟨hi_val, hi_len⟩, hncap⟩, hi_down⟩
      simp only [Plan.buildFuel, Plan.len, Plan.isDown, Bool.false_eq_true, ↓reduceIte]
      let pad := (Array.range (cap - n)).map fun _ => st.numInputs
      let inp := ws.extract 0 n ++ pad
      have hsz_e : (ws.extract 0 n).size = n := by simp [Array.size_extract, hws_sz, Plan.len]
      have hI := ih inner (by simp [Plan.measure] at hm; omega) hi_val inp (by simp [inp, pad, hsz_e, hi_len]; omega) st hwf fun i hi => by
        by_cases h1 : i < n
        · rw [getD_append_lt _ _ i (by omega), getD_extract ws 0 n i (by omega) (by simp [hws_sz, Plan.len]), Nat.zero_add]; exact hws_lt i (by simp [Plan.len]; omega)
        · rw [getD_append_ge _ _ i (by omega) (by simp [pad, hsz_e]; omega), hsz_e, getD_map_range (cap - n) _ 0 (i - n) (by omega)]; unfold Builder.size; omega
      generalize Plan.buildFuel fuel inner inp st = rI at hI ⊢
      rcases rI with ⟨out, st1⟩; dsimp only at hI ⊢; rcases hI with ⟨hwf1, hext1, hsz1, hlt1, hev1⟩
      refine ⟨hwf1, hext1, by simp [Array.size_extract, hsz1, hi_len, hncap],
        fun i hi => by rw [getD_extract out 0 n i (by omega) (by omega), Nat.zero_add]; exact hlt1 i (by omega), fun v i hi => ?_⟩
      rw [getD_extract out 0 n i (by omega) (by omega), Nat.zero_add, hev1 v i (by omega)]
      simp only [hi_down, Bool.false_eq_true, ↓reduceIte, hi_len]
      have hco : countOnes cap (fun j => st.evalW v (inp.getD j 0)) = countOnes n (fun j => st.evalW v (ws.getD j 0)) + (cap - n) := by
        conv => lhs; rw [show cap = n + (cap - n) by omega]
        rw [countOnes_add]
        congr 1
        · exact countOnes_congr n _ _ fun j hj => by rw [getD_append_lt _ _ j (by omega), getD_extract ws 0 n j (by omega) (by simp [hws_sz, Plan.len]), Nat.zero_add]
        · exact countOnes_all_true (cap - n) _ fun j hj => by rw [getD_append_ge _ _ (n + j) (by omega) (by simp [pad, hsz_e]; omega), hsz_e, show n + j - n = j by omega, getD_map_range (cap - n) _ 0 j hj, evalW_top]
      rw [hco]; have := countOnes_le n (fun j => st.evalW v (ws.getD j 0)); exact decide_eq_decide.mpr (by omega)

abbrev PlanSortsInt (p : Plan) (topVal : Int) (v : Nat → Int) : Prop :=
  let c := p.compile
  c.WellFormed ∧ c.outputs.size = p.len ∧
  (∀ i j, i ≤ j → j < p.len → c.evalInt topVal v i ≤ c.evalInt topVal v j) ∧
  (∀ t : Int, countOnes p.len (fun i => decide (t ≤ c.evalInt topVal v i)) = countOnes p.len (fun i => decide (t ≤ v i)))

/-- Every valid ascending `Plan` compiles to a well-formed `min`/`max` DAG that sorts `Int` inputs bounded by `topVal`. -/
theorem Plan.compile_sorts_int (p : Plan) (hval : p.valid = true) (hup : p.isDown = false)
    (topVal : Int) (v : Nat → Int) (hbound : ∀ i, i < p.len → v i ≤ topVal) :
    PlanSortsInt p topVal v := by
  let initWs := Array.range p.len; let initSt : Builder := { numInputs := p.len, gates := #[] }
  have hb := Plan.buildFuel_spec p.measure p (Nat.le_refl _) hval initWs (by simp [initWs]) initSt
    (fun k hk => by simp [initSt] at hk) (fun i hi => by
      have : initWs.getD i 0 = i := by simp [initWs, Array.getD, hi]
      rw [this]; simp [Builder.size, initSt]; omega)
  rcases hb with ⟨hwfF, hextF, hszF, hltF, hevF⟩
  have hnum : (Plan.buildFuel p.measure p initWs initSt).2.numInputs = p.len := hextF.1
  let c : Circuit := { numInputs := p.len, gates := (Plan.buildFuel p.measure p initWs initSt).2.gates,
                       outputs := (Plan.buildFuel p.measure p initWs initSt).1 }
  have hc_wf : c.WellFormed :=
    ⟨fun k hk => by simpa [c, hnum] using hwfF k hk,
     fun i hi => by have hlt := hltF i (by simpa [c, hszF] using hi); simpa [c, Builder.size, hnum, Array.getD, hi] using hlt⟩
  have hbool : ∀ (b : Nat → Bool) (i : Nat), i < p.len → c.evalBool b i = sorted01 p.len (countOnes p.len b) i := fun b i hi => by
    have h1 : c.evalBool b i = (Plan.buildFuel p.measure p initWs initSt).2.evalW b ((Plan.buildFuel p.measure p initWs initSt).1.getD i 0) := by
      simp [c, Circuit.evalBool, Circuit.evalBoolArr, Builder.evalW, Builder.evalArr, hnum]
    rw [h1, hevF b i hi, hup]; simp only [Bool.false_eq_true, ↓reduceIte]
    rw [countOnes_congr p.len _ b fun j hj => by rw [show initWs.getD j 0 = j by simp [initWs, Array.getD, hj], evalW_input initSt b j hj]]
  have hzo := Circuit.zeroOne_sorts c hc_wf hszF hbool topVal v hbound
  exact ⟨hc_wf, hszF, hzo.1, hzo.2⟩

end BinaryVerif