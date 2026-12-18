import BinaryVerif

open BinaryVerif

private def dumpRawCircuit (name : String) (c : Circuit) : IO Unit := do
  IO.println s!"PLAN {name} {c.numInputs} {c.gates.size} {c.outputs.size}"
  for g in c.gates do
    match g with
    | .min a b => IO.println s!"m {a} {b}"
    | .max a b => IO.println s!"M {a} {b}"
  let outs := String.intercalate " " (c.outputs.toList.map toString)
  IO.println s!"OUT {outs}"

def main (args : List String) : IO Unit := do
  let all : List (String × Circuit) :=
    [ ("ttsort_avx2_int32_16",     plan_i32_16.compile)
    , ("ttsort_avx2_int32_64",     plan_i32_64.compile)
    , ("ttsort_avx2_int32_761",    circuit_i32_761)
    , ("ttsort_avx2_int32_768",    circuit_i32_768)
    , ("ttsort_avx2_int32_1024",   plan_i32_1024.compile)
    , ("ttsort_avx2_int64_16",     plan_i64_16.compile)
    , ("ttsort_avx2_int64_64",     plan_i64_64.compile)
    , ("ttsort_avx2_int64_128",    plan_i64_128.compile)
    , ("ttsort_avx512_int64_8",    plan_avx512_i64_8.compile)
    , ("ttsort_avx512_int64_16",   plan_avx512_i64_16.compile)
    , ("ttsort_avx512_int64_32",   plan_avx512_i64_32.compile)
    , ("ttsort_avx512_int64_64",   plan_avx512_i64_64.compile)
    , ("ttsort_avx512_int64_128",  plan_avx512_i64_128.compile)
    , ("ttsort_avx512_int64_256",  plan_avx512_i64_256.compile)
    , ("ttsort_avx512_int64_512",  plan_avx512_i64_512.compile)
    , ("ttsort_avx512_int32_64",   plan_avx512_i32_64.compile)
    , ("ttsort_avx512_int32_128",  plan_avx512_i32_128.compile)
    , ("ttsort_avx512_int32_256",  plan_avx512_i32_256.compile)
    , ("ttsort_avx512_int32_512",  plan_avx512_i32_512.compile)
    , ("ttsort_avx512_int32_761",  plan_avx512_i32_761.compile)
    , ("ttsort_avx512_int32_1024", plan_avx512_i32_1024.compile)
    , ("ttsort_bitonic_16",        plan_bitonic_16.compile)
    , ("ttsort_bitonic_32",        plan_bitonic_32.compile)
    , ("ttsort_neon_int32_256",    plan_neon_i32_256.compile)
    , ("ttsort_neon_int32_512",    plan_neon_i32_512.compile)
    , ("ttsort_neon_int32_1024",   plan_neon_i32_1024.compile)
    , ("ttsort_neon_int64_64",     plan_neon_i64_64.compile)
    , ("ttsort_sse42_int64_64",    plan_sse42_i64_64.compile)
    , ("ttsort_neon_int64_128",    plan_neon_i64_128.compile) ]
  let selected := if args.isEmpty then all else all.filter fun (k, _) => args.contains k
  for (name, circ) in selected do
    dumpRawCircuit name circ
