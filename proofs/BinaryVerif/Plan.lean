module

public import BinaryVerif.Merge
public import BinaryVerif.Smooth3Sort

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

/-- Compositional sorting plan compiled into a `min`/`max` DAG. -/
inductive Plan where
  | sort1           : Plan
  | sort2           : Plan
  | sort4           : Plan
  | sort8           : Plan
  | vs16_32         : Plan
  | vs16_pebble     : Plan
  | vsort96         : Plan
  | vpm4d4          : (b : Nat) → (k : Nat) → (pebble : Bool := true) → Plan
  | vtSort          : (w m : Nat) → Plan → (down : Bool) → Plan
  | vtSort3         : (w m : Nat) → Plan → (revHi : Bool := false) → Plan
  | bitonicJoin     : (k : Nat) → Plan → Plan → Plan
  | bitonicJoinDown : (k : Nat) → Plan → Plan → Plan
  | padInf          : (n cap : Nat) → Plan → Plan
  deriving Repr

def Plan.len : Plan → Nat
  | .sort1                 => 1
  | .sort2                 => 2
  | .sort4                 => 4
  | .sort8                 => 8
  | .vs16_32               => 16
  | .vs16_pebble           => 16
  | .vsort96               => 96
  | .vpm4d4 b k _          => 4 * (b * 4 ^ k)
  | .vtSort w m _ _        => 2 ^ w * 2 ^ m
  | .vtSort3 w m _ _       => 2 ^ w * (3 * 2 ^ m)
  | .bitonicJoin _ l r     => l.len + r.len
  | .bitonicJoinDown _ l r => l.len + r.len
  | .padInf n _ _          => n

def Plan.isDown : Plan → Bool
  | .vtSort _ _ _ d        => d
  | .bitonicJoinDown _ _ _ => true
  | _                      => false

def Plan.valid : Plan → Bool
  | .sort1 | .sort2 | .sort4 | .sort8 | .vs16_32 | .vs16_pebble | .vsort96 => true
  | .vpm4d4 b _ _          => b == 2 || b == 4
  | .vtSort _ m c _        => c.valid && c.len == 2 ^ m && !c.isDown
  | .vtSort3 _ m c _       => c.valid && c.len == 3 * 2 ^ m && !c.isDown
  | .bitonicJoin k l r     => l.valid && r.valid && l.len == 2 ^ k && l.isDown && !r.isDown && 1 ≤ r.len && r.len ≤ 2 ^ k
  | .bitonicJoinDown k l r => l.valid && r.valid && l.len == 2 ^ k && r.len == 2 ^ k && !l.isDown && r.isDown
  | .padInf n cap p        => p.valid && p.len == cap && n ≤ cap && !p.isDown

def Plan.measure : Plan → Nat
  | .sort1 | .sort2 | .sort4 | .sort8 | .vs16_32 | .vs16_pebble | .vsort96 => 1
  | .vpm4d4 _ k _          => k + 2
  | .vtSort _ _ c _        => c.measure + 1
  | .vtSort3 _ _ c _       => c.measure + 1
  | .bitonicJoin _ l r     => l.measure + r.measure + 1
  | .bitonicJoinDown _ l r => l.measure + r.measure + 1
  | .padInf _ _ p          => p.measure + 1

def vpmSubPlan (b : Nat) (pebble : Bool := true) : Nat → Plan
  | 0      => if b == 2 then .sort2 else .sort4
  | 1      => if b == 2 then .sort8 else (if pebble then .vs16_pebble else .vs16_32)
  | k' + 2 => .vpm4d4 b (k' + 1) pebble

def buildColsLoop (buildFn : Plan → Array Nat → Builder → Array Nat × Builder)
    (colPlan : Plan) (ws : Array Nat) (W M : Nat) :
    Nat → Array (Array Nat) → Builder → Array (Array Nat) × Builder
  | 0,     acc, s => (acc, s)
  | c + 1, acc, s =>
    let (acc1, s1) := buildColsLoop buildFn colPlan ws W M c acc s
    let col := (Array.range M).map fun r => ws.getD (r * W + c) 0
    let (colS, s2) := buildFn colPlan col s1
    (acc1.push colS, s2)

/-- Compiles `p` onto wire array `ws` in `Builder`, bounded by `fuel`. -/
def Plan.buildFuel : Nat → Plan → Array Nat → Builder → Array Nat × Builder
  | 0,        _, ws, st => (ws, st)
  | fuel + 1, p, ws, st =>
    match p with
    | .sort1       => (ws, st)
    | .sort2       => Builder.applyNet sort2_net ws st
    | .sort4       => Builder.applyNet sort4_net ws st
    | .sort8       => Builder.applyNet sort8_net ws st
    | .vs16_32     => Builder.applyNet vs16_32_net ws st
    | .vs16_pebble => Builder.applyNet vs16_pebble_net ws st
    | .vsort96     => Builder.vsort96 ws st
    | .vpm4d4 b k pebble =>
      let m := b * 4 ^ k; let cp := vpmSubPlan b pebble k
      let (q0, st1) := Plan.buildFuel fuel cp (ws.extract 0 m) st
      let (q1, st2) := Plan.buildFuel fuel cp (ws.extract m (2 * m)) st1
      let (q2, st3) := Plan.buildFuel fuel cp (ws.extract (2 * m) (3 * m)) st2
      let (q3, st4) := Plan.buildFuel fuel cp (ws.extract (3 * m) (4 * m)) st3
      Builder.vpmMerge4D4 b k (q0 ++ q1 ++ q2 ++ q3) st4
    | .vtSort w m colPlan down =>
      let W := 2 ^ w; let M := 2 ^ m
      let (cols, st1) := buildColsLoop (Plan.buildFuel fuel) colPlan ws W M W #[] st
      let (out, st2)  := Builder.vtMergeCols m w cols st1
      (if down then out.reverse else out, st2)
    | .vtSort3 w m colPlan revHi =>
      let W := 2 ^ w; let M := 3 * 2 ^ m
      let (cols, st1) := buildColsLoop (Plan.buildFuel fuel) colPlan ws W M W #[] st
      Builder.vtMergeCols3 m revHi w cols st1
    | .bitonicJoin k l r =>
      let q := 2 ^ k
      let (lOut, st1) := Plan.buildFuel fuel l (ws.extract 0 q) st
      let (rOut, st2) := Plan.buildFuel fuel r (ws.extract q ws.size) st1
      Builder.bitonicMergeTrunc k (lOut ++ rOut) st2
    | .bitonicJoinDown k l r =>
      let q := 2 ^ k
      let (lOut, st1) := Plan.buildFuel fuel l (ws.extract 0 q) st
      let (rOut, st2) := Plan.buildFuel fuel r (ws.extract q ws.size) st1
      let (out, st3)  := Builder.bitonicClean (k + 1) (lOut ++ rOut) st2
      (out.reverse, st3)
    | .padInf n cap inner =>
      let pad := (Array.range (cap - n)).map fun _ => st.numInputs
      let (out, st1) := Plan.buildFuel fuel inner (ws.extract 0 n ++ pad) st
      (out.extract 0 n, st1)

def Plan.build (p : Plan) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  Plan.buildFuel p.measure p ws st

def Plan.compile (p : Plan) : Circuit :=
  let n := p.len
  let (outs, finSt) := Plan.build p (Array.range n) { numInputs := n, gates := #[] }
  { numInputs := n, gates := finSt.gates, outputs := outs }

theorem countOnes_strided_sum (W M : Nat) (f : Nat → Bool) :
    sumWeights W (fun c => countOnes M (fun r => f (r * W + c))) = countOnes (W * M) f := by
  induction M with
  | zero =>
    simp only [Nat.mul_zero, countOnes]; clear f
    induction W with | zero => rfl | succ W ih => simp [sumWeights, ih]
  | succ M ih =>
    have hadd : ∀ k (a b : Nat → Nat), sumWeights k (fun c => a c + b c) = sumWeights k a + sumWeights k b := by
      intro k a b; induction k with | zero => rfl | succ k ihk => simp [sumWeights, ihk]; omega
    have hrow : ∀ k, sumWeights k (fun c => if f (M * W + c) then 1 else 0) = countOnes k (fun c => f (M * W + c)) := by
      intro k; induction k with | zero => rfl | succ k ihk => simp [sumWeights, countOnes, ihk]
    rw [show sumWeights W (fun c => countOnes (M + 1) (fun r => f (r * W + c))) =
        sumWeights W (fun c => countOnes M (fun r => f (r * W + c))) + sumWeights W (fun c => if f (M * W + c) then 1 else 0) by
          simpa [countOnes] using hadd W (fun c => countOnes M (fun r => f (r * W + c))) (fun c => if f (M * W + c) then 1 else 0),
        ih, hrow W, Nat.mul_succ, countOnes_add, Nat.mul_comm M W]

theorem sorted01_eq_zeros (n : Nat) (f : Nat → Bool) (i : Nat) :
    decide (countZeros1D n f ≤ i) = sorted01 n (countOnes n f) i := by
  have := countOnes_plus_countZeros n f; exact decide_eq_decide.mpr (by omega)

theorem small_net_helper (net : List (Nat × Nat)) (n : Nat)
    (hb : ∀ p ∈ net, p.1 < n ∧ p.2 < n) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (hsorts : ∀ v, IsSortedWithZeros n (countZeros1D n v) (applyCEs net v))
    (ws : Array Nat) (hws_sz : ws.size = n) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < n → ws.getD i 0 < st.size) :
    let (out, st') := Builder.applyNet net ws st
    st'.wf ∧ st.Extends st' ∧ out.size = n ∧ (∀ i, i < n → out.getD i 0 < st'.size) ∧
    (∀ v i, i < n → st'.evalW v (out.getD i 0) = sorted01 n (countOnes n (fun j => st.evalW v (ws.getD j 0))) i) := by
  have hap := Builder.applyNet_spec net n hb hne ws hws_sz st hwf hws_lt
  generalize Builder.applyNet net ws st = rap at hap ⊢
  rcases rap with ⟨out, st'⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf', hext', hsz', hlt', hev'⟩
  exact ⟨hwf', hext', hsz', hlt', fun v i hi => by rw [hev' v i hi, (hsorts _).2 i hi, sorted01_eq_zeros]⟩

theorem countOnes_extract (ws : Array Nat) (off len : Nat) (hb : off + len ≤ ws.size)
    (st st' : Builder) (hext : st.Extends st') (hlt : ∀ j, j < len → ws.getD (off + j) 0 < st.size)
    (v : Nat → Bool) :
    countOnes len (fun j => st'.evalW v ((ws.extract off (off + len)).getD j 0)) =
      countOnes len (fun j => st.evalW v (ws.getD (off + j) 0)) :=
  countOnes_congr len _ _ fun j hj => by
    rw [getD_extract ws off (off + len) j (by omega) hb, hext.2.2 v _ (hlt j hj)]

end BinaryVerif