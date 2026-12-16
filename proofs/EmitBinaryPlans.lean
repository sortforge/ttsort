import BinaryVerif

open BinaryVerif

private def dumpCircuit (name : String) (p : Plan) : IO Unit := do
  let c := p.compile
  IO.println s!"PLAN {name} {c.numInputs} {c.gates.size} {c.outputs.size}"
  for g in c.gates do
    match g with
    | .min a b => IO.println s!"m {a} {b}"
    | .max a b => IO.println s!"M {a} {b}"
  let outs := String.intercalate " " (c.outputs.toList.map toString)
  IO.println s!"OUT {outs}"

def main (args : List String) : IO Unit := do
  let all : List (String × Plan) :=
    [ ("ttsort_avx2_int32_16",     plan_i32_16)
    , ("ttsort_avx2_int32_64",     plan_i32_64)
    , ("ttsort_avx2_int32_761",    plan_i32_761)
    , ("ttsort_avx2_int32_1024",   plan_i32_1024)
    , ("ttsort_avx2_int64_16",     plan_i64_16)
    , ("ttsort_avx2_int64_64",     plan_i64_64)
    , ("ttsort_avx2_int64_128",    plan_i64_128)
    , ("ttsort_avx512_int64_8",    plan_avx512_i64_8)
    , ("ttsort_avx512_int64_16",   plan_avx512_i64_16)
    , ("ttsort_avx512_int64_32",   plan_avx512_i64_32)
    , ("ttsort_avx512_int64_64",   plan_avx512_i64_64)
    , ("ttsort_avx512_int64_128",  plan_avx512_i64_128)
    , ("ttsort_avx512_int64_256",  plan_avx512_i64_256)
    , ("ttsort_avx512_int64_512",  plan_avx512_i64_512)
    , ("ttsort_avx512_int64_761",  plan_avx512_i64_761)
    , ("ttsort_avx512_int32_64",   plan_avx512_i32_64)
    , ("ttsort_avx512_int32_128",  plan_avx512_i32_128)
    , ("ttsort_avx512_int32_256",  plan_avx512_i32_256)
    , ("ttsort_avx512_int32_512",  plan_avx512_i32_512)
    , ("ttsort_avx512_int32_761",  plan_avx512_i32_761)
    , ("ttsort_avx512_int32_1024", plan_avx512_i32_1024)
    , ("ttsort_bitonic_16",        plan_bitonic_16)
    , ("ttsort_bitonic_32",        plan_bitonic_32)
    , ("ttsort_neon_int32_256",    plan_neon_i32_256)
    , ("ttsort_neon_int32_512",    plan_neon_i32_512)
    , ("ttsort_neon_int32_1024",   plan_neon_i32_1024)
    , ("ttsort_neon_int64_64",     plan_neon_i64_64)
    , ("ttsort_neon_int64_128",    plan_neon_i64_128) ]
  let selected := if args.isEmpty then all else all.filter fun (k, _) => args.contains k
  for (name, plan) in selected do
    dumpCircuit name plan
