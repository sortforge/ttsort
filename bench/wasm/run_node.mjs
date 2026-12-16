#!/usr/bin/env node
// Single-process interleaved Node.js (V8) benchmark for ttsort WASM SIMD128.
import fs from "node:fs";

const [simdPath, scalarPath, rustPath] = process.argv.slice(2);
if (!simdPath || !scalarPath) {
  console.error("Usage: run_node.mjs <ttsort_wasm128.wasm> <ttsort_scalar.wasm> [rust_ipnsort.wasm]");
  process.exit(2);
}

async function loadWasm(path) {
  const bytes = fs.readFileSync(path);
  const mod = await WebAssembly.compile(bytes);
  const imports = {};
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (!imports[imp.module]) imports[imp.module] = {};
    imports[imp.module][imp.name] = () => 0;
  }
  const instance = await WebAssembly.instantiate(mod, imports);
  return instance.exports;
}

const simd = await loadWasm(simdPath);
const scalar = await loadWasm(scalarPath);
const rust = rustPath && fs.existsSync(rustPath) ? await loadWasm(rustPath) : null;

const jsonPath = process.env.TTSORT_JSON_OUT || "";
function emitJson(obj) {
  if (jsonPath) fs.appendFileSync(jsonPath, JSON.stringify(obj) + "\n");
}

let rngState = 0x243f6a8885a308d3n;
const MASK64 = (1n << 64n) - 1n;
function splitmix64() {
  rngState = (rngState + 0x9e3779b97f4a7c15n) & MASK64;
  let z = rngState;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return (z ^ (z >> 31n)) & MASK64;
}

const MAXN = 65536;
const srcI32 = new Int32Array(MAXN);
const srcI64 = new BigInt64Array(MAXN);
const srcF32 = new Float32Array(MAXN);
const srcU32 = new Uint32Array(MAXN);
const srcMarks = new Uint8Array(MAXN);

for (let i = 0; i < MAXN; i++) {
  const v = splitmix64();
  srcI32[i] = Number(BigInt.asIntN(32, v));
  srcI64[i] = BigInt.asIntN(64, v);
  srcU32[i] = Number(v & 0xffffffffn);
  srcF32[i] = (Number(v & 0x1fffffn) - 1048576) * 0.125;
  srcMarks[i] = Number((v >> 63n) & 1n);
}

const SIZES = [16, 64, 256, 761, 1024, 4096, 16384, 65536];
const ROUNDS = 5;

function quantiles(arr, n) {
  const sorted = arr.slice().sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)] / n;
  const p25 = sorted[Math.floor(sorted.length / 4)] / n;
  const p75 = sorted[Math.floor((3 * sorted.length) / 4)] / n;
  return { median: +med.toFixed(4), p25: +p25.toFixed(4), p75: +p75.toFixed(4), iqr: +(p75 - p25).toFixed(4) };
}

function benchSort(op, ArrayCtor, src, contenders) {
  console.log(`\n=== NODE V8 (${process.version}) ${op} (ns/el) ===`);
  console.log(
    "N".padEnd(7) +
      contenders.map((c) => " | " + c.name.padStart(14)).join("") +
      " | " +
      "vs scalar".padStart(10)
  );
  for (const n of SIZES) {
    const ref = new ArrayCtor(src.subarray(0, n));
    ref.sort();
    for (const c of contenders) {
      c.prepare(n);
      c.run(n);
      const out = c.read(n);
      for (let i = 0; i < n; i++) {
        if (out[i] !== ref[i]) {
          console.error(`MISMATCH ${op}/${c.name} N=${n} at ${i}: ${out[i]} != ${ref[i]}`);
          process.exit(3);
        }
      }
    }
    const iters = n <= 1024 ? 15 : n <= 16384 ? 7 : 5;
    const warm = n <= 256 ? 64 : n <= 2048 ? 16 : 3;
    const samples = contenders.map(() => []);
    for (let r = 0; r < ROUNDS; r++) {
      for (let j = 0; j < contenders.length; j++) {
        const k = (j + r) % contenders.length;
        const c = contenders[k];
        for (let w = 0; w < warm; w++) {
          c.prepare(n);
          c.run(n);
        }
        for (let it = 0; it < iters; it++) {
          c.prepare(n);
          const t0 = process.hrtime.bigint();
          c.run(n);
          samples[k].push(Number(process.hrtime.bigint() - t0));
        }
      }
    }
    const impls = {};
    const meds = contenders.map((c, k) => {
      const q = quantiles(samples[k], n);
      impls[c.name] = q;
      return q.median;
    });
    const ratio = meds[0] > 0 ? (meds[1] / meds[0]).toFixed(2) + "x" : "n/a";
    console.log(
      String(n).padEnd(7) +
        meds.map((m) => " | " + m.toFixed(2).padStart(14)).join("") +
        " | " +
        ratio.padStart(10)
    );
    emitJson({ suite: "wasm", runtime: "node-v8", node_version: process.version, op, unit: "ns/el", n, impls });
  }
}

function makeWasmContender(name, mod, fnName, ArrayCtor, src) {
  const ptr = mod.arena_ptr();
  const fn = mod[fnName];
  return {
    name,
    prepare(n) {
      new ArrayCtor(mod.memory.buffer, ptr, n).set(src.subarray(0, n));
    },
    run(n) {
      fn(ptr, n);
    },
    read(n) {
      return new ArrayCtor(mod.memory.buffer, ptr, n);
    },
  };
}

function makeJsContender(ArrayCtor, src) {
  const buf = new ArrayCtor(MAXN);
  let view = buf;
  return {
    name: "js_typedarray",
    prepare(n) {
      view = buf.subarray(0, n);
      view.set(src.subarray(0, n));
    },
    run() {
      view.sort();
    },
    read() {
      return view;
    },
  };
}

for (const [op, fnWasm, fnRust, ArrayCtor, src] of [
  ["i32", "sort_i32", "ipnsort_i32", Int32Array, srcI32],
  ["i64", "sort_i64", "ipnsort_i64", BigInt64Array, srcI64],
  ["f32", "sort_f32", "ipnsort_f32", Float32Array, srcF32],
]) {
  const contenders = [
    makeWasmContender("ttsort_wasm128", simd, fnWasm, ArrayCtor, src),
    makeWasmContender("ttsort_scalar", scalar, fnWasm, ArrayCtor, src),
  ];
  if (rust) contenders.push(makeWasmContender("rust_ipnsort", rust, fnRust, ArrayCtor, src));
  contenders.push(makeJsContender(ArrayCtor, src));
  benchSort(op, ArrayCtor, src, contenders);
}

// Primitives in Node/V8: topk_i32_k8, compact_u32, select_i32
let sink = 0;
function benchWasmPrim(op, sizes, setupFn, runFn) {
  console.log(`\n=== NODE V8 (${process.version}) ${op} (ns/el) ===`);
  console.log("N".padEnd(7) + " | " + "ttsort_wasm128".padStart(14) + " | " + "ttsort_scalar".padStart(14) + " | " + "speedup".padStart(10));
  const mods = [
    { name: "ttsort_wasm128", mod: simd },
    { name: "ttsort_scalar", mod: scalar },
  ];
  for (const n of sizes) {
    const iters = n <= 4096 ? 15 : 7;
    const warm = n <= 4096 ? 20 : 4;
    const samples = [[], []];
    for (let r = 0; r < ROUNDS; r++) {
      for (let j = 0; j < 2; j++) {
        const k = (j + r) & 1;
        const m = mods[k].mod;
        const ptr = m.arena_ptr();
        for (let w = 0; w < warm; w++) {
          setupFn(m, ptr, n);
          sink += runFn(m, ptr, n);
        }
        for (let it = 0; it < iters; it++) {
          setupFn(m, ptr, n);
          const t0 = process.hrtime.bigint();
          sink += runFn(m, ptr, n);
          samples[k].push(Number(process.hrtime.bigint() - t0));
        }
      }
    }
    const q0 = quantiles(samples[0], n);
    const q1 = quantiles(samples[1], n);
    console.log(
      String(n).padEnd(7) +
        " | " + q0.median.toFixed(2).padStart(14) +
        " | " + q1.median.toFixed(2).padStart(14) +
        " | " + (q0.median > 0 ? (q1.median / q0.median).toFixed(2) + "x" : "n/a").padStart(10)
    );
    emitJson({
      suite: "wasm",
      runtime: "node-v8",
      node_version: process.version,
      op,
      unit: "ns/el",
      n,
      impls: { ttsort_wasm128: q0, ttsort_scalar: q1 },
    });
  }
}

benchWasmPrim(
  "topk_i32_k8",
  [1024, 4096, 16384, 65536],
  (m, ptr, n) => new Int32Array(m.memory.buffer, ptr, n).set(srcI32.subarray(0, n)),
  (m, ptr, n) => {
    const out = ptr + n * 4 + 64;
    m.topk_i32(ptr, n, 8, out);
    return new Int32Array(m.memory.buffer, out, 1)[0];
  }
);

benchWasmPrim(
  "compact_u32",
  [256, 1024, 4096, 16384],
  (m, ptr, n) => {
    new Uint32Array(m.memory.buffer, ptr, n).set(srcU32.subarray(0, n));
    new Uint8Array(m.memory.buffer, ptr + n * 4 + 64, n).set(srcMarks.subarray(0, n));
  },
  (m, ptr, n) => m.compact_u32(ptr, ptr + n * 4 + 64, n)
);

benchWasmPrim(
  "select_i32",
  [1024, 4096, 16384, 65536],
  (m, ptr, n) => new Int32Array(m.memory.buffer, ptr, n).set(srcI32.subarray(0, n)),
  (m, ptr, n) => m.select_i32(ptr, n, (n - 1) >> 1)
);

if (sink === 0x7fffffff) console.log(sink);
