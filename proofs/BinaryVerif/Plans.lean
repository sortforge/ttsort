module

public import BinaryVerif.PlanSound

/-!
Binary-verification plans for AVX2, AVX-512, ARM64 NEON, and bitonic circuits.
-/

@[expose] public section

namespace BinaryVerif

/-! ### AVX2 plans -/

def plan_i32_16   : Plan := .vtSort 3 1 .sort2 false
def plan_i32_64   : Plan := .vtSort 3 3 .sort8 false
def plan_i32_128  : Plan := .vtSort 3 4 .vs16_32 false
def plan_i32_256  : Plan := .bitonicJoin 7 (.vtSort 3 4 .vs16_32 true) (.vtSort 3 4 .vs16_32 false)
def plan_i32_512d : Plan := .vtSort 3 6 (.vpm4d4 4 1 true) true
def plan_i32_761  : Plan := .bitonicJoin 9 plan_i32_512d (.padInf 249 256 plan_i32_256)
def plan_i32_1024 : Plan := .vtSort 3 7 (.vpm4d4 2 2 true) false

def plan_i64_16   : Plan := .vtSort 2 2 .sort4 false
def plan_i64_64   : Plan := .vtSort 2 4 .vs16_32 false
def plan_i64_128  : Plan := .vtSort 2 5 (.vpm4d4 2 1 true) false

/-! ### AVX-512 plans -/

def plan_avx512_i64_8    : Plan := .vtSort 3 0 .sort1 false
def plan_avx512_i64_16   : Plan := .vtSort 3 1 .sort2 false
def plan_avx512_i64_32   : Plan := .vtSort 3 2 .sort4 false
def plan_avx512_i64_64   : Plan := .vtSort 3 3 .sort8 false
def plan_avx512_i64_128  : Plan := .vtSort 3 4 .vs16_32 false
def plan_avx512_i64_256  : Plan := .vtSort 3 5 (.vpm4d4 2 1 false) false
def plan_avx512_i64_512  : Plan := .vtSort 3 6 (.vpm4d4 4 1 false) false

def plan_avx512_i32_64   : Plan := .vtSort 4 2 .sort4 false
def plan_avx512_i32_128  : Plan := .vtSort 4 3 .sort8 false
def plan_avx512_i32_256  : Plan := .vtSort 4 4 .vs16_32 false
def plan_avx512_i32_256d : Plan := .vtSort 4 4 .vs16_32 true
def plan_avx512_i32_512  : Plan := .bitonicJoin 8 plan_avx512_i32_256d plan_avx512_i32_256
def plan_avx512_i32_512d : Plan := .bitonicJoinDown 8 plan_avx512_i32_256 plan_avx512_i32_256d
def plan_avx512_i32_249  : Plan := .bitonicJoin 7 (.vtSort 4 3 .sort8 true) (.padInf 121 128 plan_avx512_i32_128)
def plan_avx512_i32_761  : Plan := .bitonicJoin 9 plan_avx512_i32_512d plan_avx512_i32_249
def plan_avx512_i32_1024 : Plan := .vtSort 4 6 (.vpm4d4 4 1 false) false

def bitonicPlan : Nat → Bool → Plan
  | 0,     false => .sort1
  | 0,     true  => .vtSort 0 0 .sort1 true
  | k + 1, false => .bitonicJoin k (bitonicPlan k true) (bitonicPlan k false)
  | k + 1, true  => .bitonicJoinDown k (bitonicPlan k false) (bitonicPlan k true)

def plan_bitonic_16 : Plan := bitonicPlan 4 false
def plan_bitonic_32 : Plan := bitonicPlan 5 false

/-! ### ARM64 NEON plans -/

def plan_neon_i32_256  : Plan := .vtSort 2 6 (.vpm4d4 4 1 false) false
def plan_neon_i32_512  : Plan := .vtSort 2 7 (.vpm4d4 2 2 false) false
def plan_neon_i32_1024 : Plan := .vtSort 2 8 (.vpm4d4 4 2 false) false
def plan_neon_i64_64   : Plan := .bitonicJoin 5 (.vtSort 1 4 .vs16_32 true) (.vtSort 1 4 .vs16_32 false)
def plan_sse42_i64_64  : Plan := .vtSort 1 5 (.vpm4d4 2 1 false) false
def plan_neon_i64_128  : Plan := .vtSort 1 6 (.vpm4d4 4 1 false) false

theorem plan_i32_16_sorts_int       (t : Int) (v : Nat → Int) (h : ∀ i, i < 16 → v i ≤ t)   : PlanSortsInt plan_i32_16 t v       := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i32_64_sorts_int       (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_i32_64 t v       := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i32_761_sorts_int      (t : Int) (v : Nat → Int) (h : ∀ i, i < 761 → v i ≤ t)  : PlanSortsInt plan_i32_761 t v      := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i32_1024_sorts_int     (t : Int) (v : Nat → Int) (h : ∀ i, i < 1024 → v i ≤ t) : PlanSortsInt plan_i32_1024 t v     := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i64_16_sorts_int       (t : Int) (v : Nat → Int) (h : ∀ i, i < 16 → v i ≤ t)   : PlanSortsInt plan_i64_16 t v       := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i64_64_sorts_int       (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_i64_64 t v       := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_i64_128_sorts_int      (t : Int) (v : Nat → Int) (h : ∀ i, i < 128 → v i ≤ t)  : PlanSortsInt plan_i64_128 t v      := Plan.compile_sorts_int _ (by decide) (by decide) t v h

theorem plan_avx512_i64_8_sorts_int    (t : Int) (v : Nat → Int) (h : ∀ i, i < 8 → v i ≤ t)    : PlanSortsInt plan_avx512_i64_8 t v    := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_16_sorts_int   (t : Int) (v : Nat → Int) (h : ∀ i, i < 16 → v i ≤ t)   : PlanSortsInt plan_avx512_i64_16 t v   := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_32_sorts_int   (t : Int) (v : Nat → Int) (h : ∀ i, i < 32 → v i ≤ t)   : PlanSortsInt plan_avx512_i64_32 t v   := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_64_sorts_int   (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_avx512_i64_64 t v   := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_128_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 128 → v i ≤ t)  : PlanSortsInt plan_avx512_i64_128 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_256_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 256 → v i ≤ t)  : PlanSortsInt plan_avx512_i64_256 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i64_512_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 512 → v i ≤ t)  : PlanSortsInt plan_avx512_i64_512 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_64_sorts_int   (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_avx512_i32_64 t v   := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_128_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 128 → v i ≤ t)  : PlanSortsInt plan_avx512_i32_128 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_256_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 256 → v i ≤ t)  : PlanSortsInt plan_avx512_i32_256 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_512_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 512 → v i ≤ t)  : PlanSortsInt plan_avx512_i32_512 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_761_sorts_int  (t : Int) (v : Nat → Int) (h : ∀ i, i < 761 → v i ≤ t)  : PlanSortsInt plan_avx512_i32_761 t v  := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_avx512_i32_1024_sorts_int (t : Int) (v : Nat → Int) (h : ∀ i, i < 1024 → v i ≤ t) : PlanSortsInt plan_avx512_i32_1024 t v := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_bitonic_16_sorts_int      (t : Int) (v : Nat → Int) (h : ∀ i, i < 16 → v i ≤ t)   : PlanSortsInt plan_bitonic_16 t v      := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_bitonic_32_sorts_int      (t : Int) (v : Nat → Int) (h : ∀ i, i < 32 → v i ≤ t)   : PlanSortsInt plan_bitonic_32 t v      := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_neon_i32_256_sorts_int    (t : Int) (v : Nat → Int) (h : ∀ i, i < 256 → v i ≤ t)  : PlanSortsInt plan_neon_i32_256 t v    := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_neon_i32_512_sorts_int    (t : Int) (v : Nat → Int) (h : ∀ i, i < 512 → v i ≤ t)  : PlanSortsInt plan_neon_i32_512 t v    := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_neon_i32_1024_sorts_int   (t : Int) (v : Nat → Int) (h : ∀ i, i < 1024 → v i ≤ t) : PlanSortsInt plan_neon_i32_1024 t v   := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_neon_i64_64_sorts_int     (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_neon_i64_64 t v     := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_sse42_i64_64_sorts_int    (t : Int) (v : Nat → Int) (h : ∀ i, i < 64 → v i ≤ t)   : PlanSortsInt plan_sse42_i64_64 t v    := Plan.compile_sorts_int _ (by decide) (by decide) t v h
theorem plan_neon_i64_128_sorts_int    (t : Int) (v : Nat → Int) (h : ∀ i, i < 128 → v i ≤ t)  : PlanSortsInt plan_neon_i64_128 t v    := Plan.compile_sorts_int _ (by decide) (by decide) t v h

end BinaryVerif