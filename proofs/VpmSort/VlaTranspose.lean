module

@[expose] public section

namespace VpmSort

/-- Single unit-stride `ZIP1`/`ZIP2` stage on a `W × W` tile (`W = 2^w`). -/
def zipStep (W : Nat) (p : Nat × Nat) : Nat × Nat :=
  let h := W / 2
  (2 * (p.1 % h) + p.2 / h, 2 * (p.2 % h) + p.1 / h)

/-- Iterated `s`-stage `ZIP1`/`ZIP2` transform on a `W × W` tile. -/
def zipStages (W : Nat) : Nat → Nat × Nat → Nat × Nat
  | 0, p => p
  | s + 1, p => zipStep W (zipStages W s p)

private theorem div_mul_add_lt (q r m : Nat) (hr : r < m) : (q * m + r) / m = q := by
  have hm : 0 < m := by omega
  rw [Nat.mul_comm q m, Nat.mul_add_div hm, Nat.div_eq_of_lt hr, Nat.add_zero]

private theorem zipStep_linear (w i j : Nat) (hw : 1 ≤ w) (hi : i < 2 ^ w) (hj : j < 2 ^ w) :
    let W := 2 ^ w; let p := zipStep W (i, j); let x := i * W + j; let M := W * W
    p.1 < W ∧ p.2 < W ∧ p.1 * W + p.2 = (2 * x) % M + (2 * x) / M := by
  have hW : 2 ^ w = 2 * 2 ^ (w - 1) := by
    have h1 : 2 ^ w = 2 ^ (w - 1 + 1) := by congr 1; omega
    rw [h1, Nat.pow_succ, Nat.mul_comm]
  have hpos : 0 < 2 ^ (w - 1) := Nat.two_pow_pos _
  simp only [zipStep, show 2 ^ w / 2 = 2 ^ (w - 1) by omega]
  have hih : i / 2 ^ (w - 1) < 2 := by rw [Nat.div_lt_iff_lt_mul hpos]; omega
  have hjh : j / 2 ^ (w - 1) < 2 := by rw [Nat.div_lt_iff_lt_mul hpos]; omega
  have him : i % 2 ^ (w - 1) < 2 ^ (w - 1) := Nat.mod_lt _ hpos
  have hjm : j % 2 ^ (w - 1) < 2 ^ (w - 1) := Nat.mod_lt _ hpos
  refine ⟨by omega, by omega, ?_⟩
  have hdi : i = i / 2 ^ (w - 1) * 2 ^ (w - 1) + i % 2 ^ (w - 1) := by
    have := Nat.div_add_mod i (2 ^ (w - 1)); rw [Nat.mul_comm] at this; omega
  have hdj : j = j / 2 ^ (w - 1) * 2 ^ (w - 1) + j % 2 ^ (w - 1) := by
    have := Nat.div_add_mod j (2 ^ (w - 1)); rw [Nat.mul_comm] at this; omega
  have hmul : 2 * (2 ^ (w - 1) * 2 ^ w) = 2 ^ w * 2 ^ w := by rw [hW, Nat.mul_assoc]
  have h2x : 2 * (i * 2 ^ w + j) =
      (i / 2 ^ (w - 1)) * (2 ^ w * 2 ^ w) +
      ((2 * (i % 2 ^ (w - 1)) + j / 2 ^ (w - 1)) * 2 ^ w + 2 * (j % 2 ^ (w - 1))) := by
    have h1 : 2 * (i / 2 ^ (w - 1) * 2 ^ (w - 1) * 2 ^ w) = i / 2 ^ (w - 1) * (2 ^ w * 2 ^ w) := by
      rw [← hmul, Nat.mul_assoc (i / 2 ^ (w - 1)), Nat.mul_left_comm]
    have h2 : 2 * (j / 2 ^ (w - 1) * 2 ^ (w - 1)) = j / 2 ^ (w - 1) * 2 ^ w := by
      rw [hW, Nat.mul_left_comm]
    have h3 : 2 * (i % 2 ^ (w - 1) * 2 ^ w) = 2 * (i % 2 ^ (w - 1)) * 2 ^ w :=
      (Nat.mul_assoc 2 (i % 2 ^ (w - 1)) (2 ^ w)).symm
    have h4 : 2 * (i * 2 ^ w + j) =
        2 * ((i / 2 ^ (w - 1) * 2 ^ (w - 1) + i % 2 ^ (w - 1)) * 2 ^ w +
             (j / 2 ^ (w - 1) * 2 ^ (w - 1) + j % 2 ^ (w - 1))) := by
      rw [← hdi, ← hdj]
    rw [h4, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add, h1, h2, h3, Nat.add_mul]
    omega
  have hrem_lt : (2 * (i % 2 ^ (w - 1)) + j / 2 ^ (w - 1)) * 2 ^ w + 2 * (j % 2 ^ (w - 1)) < 2 ^ w * 2 ^ w := by
    have hle : (2 * (i % 2 ^ (w - 1)) + j / 2 ^ (w - 1) + 1) * 2 ^ w ≤ 2 ^ w * 2 ^ w :=
      Nat.mul_le_mul_right (2 ^ w) (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  rw [h2x, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hrem_lt,
      div_mul_add_lt _ _ _ hrem_lt]; omega

private theorem rotL1_step (w s x : Nat) (hs : s < w) (hx : x < 2 ^ w * 2 ^ w) :
    let M := 2 ^ w * 2 ^ w
    (2 * ((x * 2 ^ s) % M + (x * 2 ^ s) / M)) % M +
    (2 * ((x * 2 ^ s) % M + (x * 2 ^ s) / M)) / M =
    (x * 2 ^ (s + 1)) % M + (x * 2 ^ (s + 1)) / M := by
  intro M
  have hMpos : 0 < M := Nat.mul_pos (Nat.two_pow_pos w) (Nat.two_pow_pos w)
  have h2s_dvd_M : 2 ^ (s + 1) ∣ M := by
    have h2w : M = 2 ^ (2 * w) := by simp only [M, ← Nat.pow_add, show w + w = 2 * w by omega]
    rw [h2w]; exact Nat.pow_dvd_pow 2 (by omega)
  have hq_lt : (x * 2 ^ s) / M < 2 ^ s := by
    rw [Nat.div_lt_iff_lt_mul hMpos, Nat.mul_comm (2 ^ s) M]
    exact Nat.mul_lt_mul_of_pos_right hx (Nat.two_pow_pos s)
  have ha_dvd : 2 ^ s ∣ (x * 2 ^ s) % M := by
    have hd1 : 2 ^ s ∣ x * 2 ^ s := ⟨x, Nat.mul_comm _ _⟩
    have hd2 : 2 ^ s ∣ M := Nat.dvd_trans (Nat.pow_dvd_pow 2 (by omega)) h2s_dvd_M
    exact (Nat.dvd_mod_iff hd2).mpr hd1
  rcases ha_dvd with ⟨k, hk⟩
  rcases h2s_dvd_M with ⟨m, hm⟩
  have h2M : M = 2 ^ s * (2 * m) := by rw [hm, Nat.pow_succ]; ac_rfl
  have ha_lt : (x * 2 ^ s) % M < M := Nat.mod_lt _ hMpos
  have hk_lt : k < 2 * m :=
    Nat.lt_of_mul_lt_mul_left (show 2 ^ s * k < 2 ^ s * (2 * m) by rw [← hk, ← h2M]; exact ha_lt)
  have hxs1 : x * 2 ^ (s + 1) = (2 * ((x * 2 ^ s) / M)) * M + 2 * ((x * 2 ^ s) % M) := by
    calc x * 2 ^ (s + 1)
      _ = 2 * (x * 2 ^ s) := by rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm _ 2]
      _ = 2 * (M * ((x * 2 ^ s) / M) + (x * 2 ^ s) % M) := by rw [Nat.div_add_mod]
      _ = (2 * ((x * 2 ^ s) / M)) * M + 2 * ((x * 2 ^ s) % M) := by
          rw [Nat.mul_add, Nat.mul_left_comm 2 M, Nat.mul_comm M]
  by_cases hhalf : k < m
  · have h2a_le : 2 * ((x * 2 ^ s) % M) + 2 * 2 ^ s ≤ M := by
      have h1 : (k + 1) * (2 * 2 ^ s) ≤ m * (2 * 2 ^ s) := Nat.mul_le_mul_right _ (by omega)
      have hl : (k + 1) * (2 * 2 ^ s) = 2 * (2 ^ s * k) + 2 * 2 ^ s := by
        rw [Nat.add_mul, Nat.one_mul]; congr 1; ac_rfl
      have hr : m * (2 * 2 ^ s) = M := by rw [hm, Nat.pow_succ]; ac_rfl
      rw [hk, ← hr, ← hl]; exact h1
    have h2a_lt : 2 * ((x * 2 ^ s) % M) + 2 * ((x * 2 ^ s) / M) < M := by omega
    have h2m_lt : 2 * ((x * 2 ^ s) % M) < M := by omega
    rw [Nat.mul_add, Nat.mod_eq_of_lt h2a_lt, Nat.div_eq_of_lt h2a_lt, hxs1,
        Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt h2m_lt,
        div_mul_add_lt _ _ _ h2m_lt]; omega
  · have h2a_ge : M ≤ 2 * ((x * 2 ^ s) % M) := by
      have h1 : m * (2 * 2 ^ s) ≤ k * (2 * 2 ^ s) := Nat.mul_le_mul_right _ (by omega)
      have hl : m * (2 * 2 ^ s) = M := by rw [hm, Nat.pow_succ]; ac_rfl
      have hr : k * (2 * 2 ^ s) = 2 * (2 ^ s * k) := by ac_rfl
      rw [hk, ← hl, ← hr]; exact h1
    have h2a_le2 : 2 * ((x * 2 ^ s) % M) + 2 * 2 ^ s ≤ 2 * M := by
      have h1 : (k + 1) * (2 * 2 ^ s) ≤ (2 * m) * (2 * 2 ^ s) := Nat.mul_le_mul_right _ (by omega)
      have hl : (k + 1) * (2 * 2 ^ s) = 2 * (2 ^ s * k) + 2 * 2 ^ s := by
        rw [Nat.add_mul, Nat.one_mul]; congr 1; ac_rfl
      have hr : (2 * m) * (2 * 2 ^ s) = 2 * M := by rw [hm, Nat.pow_succ]; ac_rfl
      rw [hk, ← hr, ← hl]; exact h1
    have h2a_lt2 : 2 * ((x * 2 ^ s) % M) + 2 * ((x * 2 ^ s) / M) < 2 * M := by omega
    have hmod1 : (2 * ((x * 2 ^ s) % M + (x * 2 ^ s) / M)) % M =
        2 * ((x * 2 ^ s) % M) + 2 * ((x * 2 ^ s) / M) - M := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; omega
    have hdiv1 : (2 * ((x * 2 ^ s) % M + (x * 2 ^ s) / M)) / M = 1 :=
      Nat.div_eq_of_lt_le (by omega) (by omega)
    have hmod2 : (2 * ((x * 2 ^ s) % M)) % M = 2 * ((x * 2 ^ s) % M) - M := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    have hdiv2 : (2 * ((x * 2 ^ s) % M)) / M = 1 :=
      Nat.div_eq_of_lt_le (by omega) (by omega)
    have hxs1_div : ((2 * ((x * 2 ^ s) / M)) * M + 2 * ((x * 2 ^ s) % M)) / M =
        2 * ((x * 2 ^ s) / M) + (2 * ((x * 2 ^ s) % M)) / M := by
      rw [Nat.mul_comm (2 * ((x * 2 ^ s) / M)) M, Nat.mul_add_div hMpos]
    rw [hmod1, hdiv1, hxs1, Nat.mul_add_mod_self_right, hmod2, hxs1_div, hdiv2]; omega

private theorem zipStages_inv (w s i j : Nat) (hw : 1 ≤ w) (hs : s ≤ w)
    (hi : i < 2 ^ w) (hj : j < 2 ^ w) :
    let W := 2 ^ w; let p := zipStages W s (i, j); let x := i * W + j; let M := W * W
    p.1 < W ∧ p.2 < W ∧ p.1 * W + p.2 = (x * 2 ^ s) % M + (x * 2 ^ s) / M := by
  have hxlt : i * 2 ^ w + j < 2 ^ w * 2 ^ w := by
    have := Nat.mul_le_mul_right (2 ^ w) (show i + 1 ≤ 2 ^ w by omega)
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  induction s with
  | zero =>
    simp only [zipStages, Nat.pow_zero, Nat.mul_one, Nat.mod_eq_of_lt hxlt, Nat.div_eq_of_lt hxlt]
    exact ⟨hi, hj, by omega⟩
  | succ s ih =>
    have ⟨hp1, hp2, hlin⟩ := ih (by omega)
    have hstep := zipStep_linear w (zipStages (2 ^ w) s (i, j)).1 (zipStages (2 ^ w) s (i, j)).2 hw hp1 hp2
    simp only [zipStages]
    refine ⟨hstep.1, hstep.2.1, ?_⟩
    rw [hstep.2.2, hlin]
    exact rotL1_step w s (i * 2 ^ w + j) (by omega) hxlt

/-- `w` unit-stride `ZIP1`/`ZIP2` stages transpose every `2^w × 2^w` tile `(i, j) ↦ (j, i)`. -/
theorem zipStages_transpose (w i j : Nat) (hw : 1 ≤ w) (hi : i < 2 ^ w) (hj : j < 2 ^ w) :
    zipStages (2 ^ w) w (i, j) = (j, i) := by
  have ⟨hp1, hp2, hlin⟩ := zipStages_inv w w i j hw (Nat.le_refl w) hi hj
  have hW : 0 < 2 ^ w := Nat.two_pow_pos w
  have hxj : (i * 2 ^ w + j) * 2 ^ w = i * (2 ^ w * 2 ^ w) + j * 2 ^ w := by
    rw [Nat.add_mul, Nat.mul_assoc]
  have hjW : j * 2 ^ w < 2 ^ w * 2 ^ w := Nat.mul_lt_mul_of_pos_right hj hW
  rw [hxj, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hjW,
      div_mul_add_lt _ _ _ hjW] at hlin
  have hq := congrArg (· / 2 ^ w) hlin
  have hr := congrArg (· % 2 ^ w) hlin
  rw [div_mul_add_lt _ _ _ hp2, div_mul_add_lt _ _ _ hi] at hq
  rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hp2,
      Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hi] at hr
  exact Prod.ext hq hr

/-- In-place `B × W` vector permutation `(b * W + c) ↦ (c * B + b)` used in `ttsort_vla.inc`. -/
def vlaVecPerm (B W idx : Nat) : Nat := (idx % W) * B + idx / W

/-- `B = 1` fast path is the identity; `B = W` fast path is the symmetric swap `(b, c) ↔ (c, b)`. -/
theorem vlaVecPerm_cases (W b c : Nat) (hc : c < W) :
    vlaVecPerm 1 W c = c ∧ vlaVecPerm W W (b * W + c) = c * W + b := by
  refine ⟨?_, ?_⟩
  · simp only [vlaVecPerm, Nat.mul_one, Nat.mod_eq_of_lt hc, Nat.div_eq_of_lt hc, Nat.add_zero]
  · simp only [vlaVecPerm, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc, div_mul_add_lt _ _ _ hc]

/-- Full unit-stride VLA transpose (per-tile ZIP stages + vector permutation + optional reversal)
maps logical `(r, c)` (`r < B * 2^w`, `c < 2^w`) to the exact column-major position of `vtSort_sorts`. -/
theorem vlaTranspose_eq_colMajor (w B r c : Nat) (down : Bool)
    (hw : 1 ≤ w) (hB : 1 ≤ B) (hr : r < B * 2 ^ w) (hc : c < 2 ^ w) :
    let W := 2 ^ w; let M := B * W
    let b := r / W; let i := r % W
    let t := zipStages W w (i, c)
    let v := vlaVecPerm B W (b * W + t.1)
    let dst := if down then (M - 1 - v) * W + (W - 1 - t.2) else v * W + t.2
    dst = if down then M * W - 1 - (c * M + r) else c * M + r := by
  have hW : 0 < 2 ^ w := Nat.two_pow_pos w
  have hi : r % 2 ^ w < 2 ^ w := Nat.mod_lt r hW
  have hb : r / 2 ^ w < B := by rw [Nat.div_lt_iff_lt_mul hW]; exact hr
  have hzt := zipStages_transpose w (r % 2 ^ w) c hw hi hc
  have hbr : r / 2 ^ w * 2 ^ w + r % 2 ^ w = r := by
    have := Nat.div_add_mod r (2 ^ w); rw [Nat.mul_comm] at this; exact this
  have hv : vlaVecPerm B (2 ^ w) (r / 2 ^ w * 2 ^ w + c) = c * B + r / 2 ^ w := by
    simp only [vlaVecPerm, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc, div_mul_add_lt _ _ _ hc]
  have hlin : (c * B + r / 2 ^ w) * 2 ^ w + r % 2 ^ w = c * (B * 2 ^ w) + r := by
    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, hbr]
  have hv_lt : c * B + r / 2 ^ w < B * 2 ^ w := by
    have h1 : (c + 1) * B ≤ 2 ^ w * B := Nat.mul_le_mul_right B (by omega)
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (2 ^ w) B] at h1; omega
  simp only [hzt, hv]
  cases down
  · simpa using hlin
  · simp only [↓reduceIte]
    have hM : 1 ≤ B * 2 ^ w := Nat.mul_pos hB hW
    have hsub : (B * 2 ^ w - 1 - (c * B + r / 2 ^ w)) * 2 ^ w + (2 ^ w - 1 - r % 2 ^ w) +
        ((c * B + r / 2 ^ w) * 2 ^ w + r % 2 ^ w) + 1 = B * 2 ^ w * 2 ^ w := by
      have h1 : (B * 2 ^ w - 1 - (c * B + r / 2 ^ w)) * 2 ^ w + (c * B + r / 2 ^ w) * 2 ^ w =
          (B * 2 ^ w - 1) * 2 ^ w := by rw [← Nat.add_mul]; congr 1; omega
      have h2 : (B * 2 ^ w - 1) * 2 ^ w + 2 ^ w = B * 2 ^ w * 2 ^ w := by
        have := Nat.add_mul (B * 2 ^ w - 1) 1 (2 ^ w); rw [Nat.one_mul] at this
        rw [← this, show B * 2 ^ w - 1 + 1 = B * 2 ^ w by omega]
      omega
    omega

end VpmSort
