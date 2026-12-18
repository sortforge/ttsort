/* SSE4.2 backend for int32x4 and int64x2 (shared 128-bit template). */
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#include "ttsort_internal.h"
#include <nmmintrin.h>

/* Prevent GCC/Clang from folding bitwise mask-selects into variable-time pblendvb. */
#if defined(__GNUC__) || defined(__clang__)
#define SSE42_AINLINE static inline __attribute__((always_inline))
#define SSE42_NO_PBLEND(v) __asm__("" : "+x"(v))
#else
#define SSE42_AINLINE static inline
#define SSE42_NO_PBLEND(v) ((void)(v))
#endif

SSE42_AINLINE __m128i tts_loadu128(const void *p) {
    return _mm_loadu_si128((const __m128i *)p);
}

SSE42_AINLINE void tts_storeu128(void *p, __m128i v) {
    _mm_storeu_si128((__m128i *)p, v);
}

TTSORT_UNUSED static inline __m128i tts32_tail_load(const int32_t *ptr, long long rem) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i off = _mm_setr_epi32(0, 1, 2, 3);
    __m128i inf = _mm_set1_epi32(INT32_MAX);
    __m128i idx = _mm_add_epi8(ramp, _mm_set1_epi8((char)(4 * (4 - rem))));
    __m128i sh = _mm_shuffle_epi8(tts_loadu128(ptr + rem - 4), idx);
    __m128i mask = _mm_cmpgt_epi32(_mm_set1_epi32((int)rem), off);
    SSE42_NO_PBLEND(mask);
    return _mm_or_si128(_mm_and_si128(mask, sh), _mm_andnot_si128(mask, inf));
}

TTSORT_UNUSED static inline void tts32_tail_store(int32_t *ptr, long long rem, __m128i v) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i off = _mm_setr_epi32(0, 1, 2, 3);
    long long sh = 4 - rem;
    __m128i idx = _mm_sub_epi8(ramp, _mm_set1_epi8((char)(4 * sh)));
    __m128i vsh = _mm_shuffle_epi8(v, idx);
    __m128i keep = tts_loadu128(ptr + rem - 4);
    __m128i mask = _mm_cmpgt_epi32(_mm_set1_epi32((int)sh), off);
    SSE42_NO_PBLEND(mask);
    tts_storeu128(ptr + rem - 4,
                  _mm_or_si128(_mm_and_si128(mask, keep), _mm_andnot_si128(mask, vsh)));
}

TTSORT_UNUSED static inline __m128i tts32_load_tail(const int32_t *x, long long base, long long n) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i off = _mm_setr_epi32(0, 1, 2, 3);
    long long pos = n < base + 4 ? n : base + 4;
    char sh_bytes = (char)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    __m128i raw = tts_loadu128(x + pos - 4);
    __m128i idx = _mm_add_epi8(ramp, _mm_set1_epi8(sh_bytes));
    __m128i sh = _mm_shuffle_epi8(raw, idx);
    __m128i mask = _mm_cmpgt_epi32(_mm_set1_epi32((int)pos),
                                   _mm_add_epi32(_mm_set1_epi32((int)base), off));
    SSE42_NO_PBLEND(mask);
    return _mm_or_si128(_mm_and_si128(mask, sh),
                        _mm_andnot_si128(mask, _mm_set1_epi32(INT32_MAX)));
}

TTSORT_UNUSED static inline void tts32_store_tail(int32_t *x, long long base, long long n, __m128i v) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    long long pos = n < base + 4 ? n : base + 4;
    char sh_bytes = (char)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    __m128i idx = _mm_sub_epi8(ramp, _mm_set1_epi8(sh_bytes));
    tts_storeu128(x + pos - 4, _mm_shuffle_epi8(v, idx));
}

TTSORT_UNUSED static inline __m128i tts_u32_tail_load(const uint32_t *ptr, long long rem) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i off = _mm_setr_epi32(0, 1, 2, 3);
    __m128i inf = _mm_set1_epi32(-1);
    __m128i idx = _mm_add_epi8(ramp, _mm_set1_epi8((char)(4 * (4 - rem))));
    __m128i sh = _mm_shuffle_epi8(tts_loadu128(ptr + rem - 4), idx);
    __m128i mask = _mm_cmpgt_epi32(_mm_set1_epi32((int)rem), off);
    SSE42_NO_PBLEND(mask);
    return _mm_or_si128(_mm_and_si128(mask, sh), _mm_andnot_si128(mask, inf));
}

TTSORT_UNUSED static inline void tts_u32_tail_store(uint32_t *ptr, long long rem, __m128i v) {
    tts32_tail_store((int32_t *)ptr, rem, v);
}

TTSORT_UNUSED static inline __m128i tts_u32_load_tail(const uint32_t *x, long long base, long long n) {
    __m128i ramp = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i off = _mm_setr_epi32(0, 1, 2, 3);
    long long pos = n < base + 4 ? n : base + 4;
    char sh_bytes = (char)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    __m128i raw = tts_loadu128(x + pos - 4);
    __m128i idx = _mm_add_epi8(ramp, _mm_set1_epi8(sh_bytes));
    __m128i sh = _mm_shuffle_epi8(raw, idx);
    __m128i mask = _mm_cmpgt_epi32(_mm_set1_epi32((int)pos),
                                   _mm_add_epi32(_mm_set1_epi32((int)base), off));
    SSE42_NO_PBLEND(mask);
    return _mm_or_si128(_mm_and_si128(mask, sh), _mm_andnot_si128(mask, _mm_set1_epi32(-1)));
}

TTSORT_UNUSED static inline void tts_u32_store_tail(uint32_t *x, long long base, long long n, __m128i v) {
    tts32_store_tail((int32_t *)x, base, n, v);
}

TTSORT_UNUSED static inline __m128i tts64_tail_load(const int64_t *ptr, long long rem) {
    (void)rem;
    return _mm_set_epi64x(INT64_MAX, *ptr);
}

TTSORT_UNUSED static inline __m128i tts64_tail_load_xor(const int64_t *ptr, long long rem) {
    (void)rem;
    return _mm_set_epi64x(INT64_MAX, (long long)((uint64_t)*ptr ^ 0x8000000000000000ULL));
}

TTSORT_UNUSED static inline void tts64_tail_store(int64_t *ptr, long long rem, __m128i v) {
    (void)rem;
    *ptr = _mm_cvtsi128_si64(v);
}

TTSORT_UNUSED static inline __m128i tts32_float_flip(__m128i v) {
    return _mm_xor_si128(v, _mm_srli_epi32(_mm_srai_epi32(v, 31), 1));
}

TTSORT_UNUSED static inline __m128i tts64_float_flip(__m128i v) {
    return _mm_xor_si128(v, _mm_srli_epi64(_mm_cmpgt_epi64(_mm_setzero_si128(), v), 1));
}

#define V128_B      sse42
#define V128_PFX32  tts32
#define V128_PFX32U tts32_u
#define V128_PFX32F tts32f
#define V128_PFX64  tts64
#define V128_PFX64F tts64f
#define V128_VEC    __m128i

#define V128_LOAD32(p)     tts_loadu128(p)
#define V128_STORE32(p, v) tts_storeu128((p), (v))
#define V128_LOAD64(p)     tts_loadu128(p)
#define V128_STORE64(p, v) tts_storeu128((p), (v))
#define V128_SET1_32(x)    _mm_set1_epi32((int)(x))
#define V128_SET1_64(x)    _mm_set1_epi64x((long long)(x))
#define V128_XOR(a, b)     _mm_xor_si128((a), (b))

#define V128_MM32(a, b) do { \
    __m128i tt_lo = _mm_min_epi32((a), (b)); \
    (b) = _mm_max_epi32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MM32U(a, b) do { \
    __m128i tt_lo = _mm_min_epu32((a), (b)); \
    (b) = _mm_max_epu32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN32(a, b) do { \
    (a) = _mm_min_epi32((a), (b)); \
} while (0)

#define V128_MM64(a, b) do { \
    __m128d tt_m = _mm_castsi128_pd(_mm_cmpgt_epi64((a), (b))); \
    __m128d tt_a = _mm_castsi128_pd((a)), tt_b = _mm_castsi128_pd((b)); \
    (a) = _mm_castpd_si128(_mm_blendv_pd(tt_a, tt_b, tt_m)); \
    (b) = _mm_castpd_si128(_mm_blendv_pd(tt_b, tt_a, tt_m)); \
} while (0)

#define V128_MIN64(a, b) do { \
    __m128d tt_m = _mm_castsi128_pd(_mm_cmpgt_epi64((a), (b))); \
    (a) = _mm_castpd_si128(_mm_blendv_pd(_mm_castsi128_pd((a)), _mm_castsi128_pd((b)), tt_m)); \
} while (0)

#define V128_REV4_32(v)       _mm_shuffle_epi32((v), _MM_SHUFFLE(0, 1, 2, 3))
#define V128_REV2_64(v)       _mm_shuffle_epi32((v), _MM_SHUFFLE(1, 0, 3, 2))
#define V128_SWAP_PAIRS32(v)  _mm_shuffle_epi32((v), _MM_SHUFFLE(2, 3, 0, 1))
#define V128_SWAP_HALVES32(v) _mm_shuffle_epi32((v), _MM_SHUFFLE(1, 0, 3, 2))
#define V128_SPLIT_EO32(a, b) do { \
    __m128 tt_fa = _mm_castsi128_ps((a)), tt_fb = _mm_castsi128_ps((b)); \
    (a) = _mm_castps_si128(_mm_shuffle_ps(tt_fa, tt_fb, 0x88)); \
    (b) = _mm_castps_si128(_mm_shuffle_ps(tt_fa, tt_fb, 0xDD)); \
} while (0)
#define V128_R1_32(vk, vm) do { \
    __m128i r1_lo = *(vk), r1_hi = _mm_shuffle_epi32(*(vm), _MM_SHUFFLE(2, 3, 0, 1)); \
    V128_MM32(r1_lo, r1_hi); \
    *(vk) = _mm_blend_epi16(r1_lo, r1_hi, 0xCC); \
    *(vm) = _mm_shuffle_epi32(_mm_blend_epi16(r1_hi, r1_lo, 0xCC), _MM_SHUFFLE(2, 3, 0, 1)); \
} while (0)
#define V128_R1_32U(vk, vm) do { \
    __m128i r1_lo = *(vk), r1_hi = _mm_shuffle_epi32(*(vm), _MM_SHUFFLE(2, 3, 0, 1)); \
    V128_MM32U(r1_lo, r1_hi); \
    *(vk) = _mm_blend_epi16(r1_lo, r1_hi, 0xCC); \
    *(vm) = _mm_shuffle_epi32(_mm_blend_epi16(r1_hi, r1_lo, 0xCC), _MM_SHUFFLE(2, 3, 0, 1)); \
} while (0)
#define V128_R1_64(vk, vm) do { \
    __m128i r1_lo = *(vk), r1_hi = _mm_shuffle_epi32(*(vm), _MM_SHUFFLE(1, 0, 3, 2)); \
    V128_MM64(r1_lo, r1_hi); \
    *(vk) = _mm_blend_epi16(r1_lo, r1_hi, 0xF0); \
    *(vm) = _mm_alignr_epi8(r1_hi, r1_lo, 8); \
} while (0)

#define V128_TRN1_32(a, b) _mm_blend_epi16((a), _mm_slli_epi64((b), 32), 0xCC)
#define V128_TRN2_32(a, b) _mm_blend_epi16(_mm_srli_epi64((a), 32), (b), 0xCC)
#define V128_ZIP1_32(a, b) _mm_unpacklo_epi32((a), (b))
#define V128_ZIP2_32(a, b) _mm_unpackhi_epi32((a), (b))
#define V128_ZIP1_64(a, b) _mm_unpacklo_epi64((a), (b))
#define V128_ZIP2_64(a, b) _mm_unpackhi_epi64((a), (b))

#define V128_TAIL_LOAD32(p, rem)          tts32_tail_load((p), (rem))
#define V128_TAIL_STORE32(p, rem, v)      tts32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD32U(p, rem)         tts_u32_tail_load((p), (rem))
#define V128_TAIL_STORE32U(p, rem, v)     tts_u32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD64(p, rem)          tts64_tail_load((p), (rem))
#define V128_TAIL_LOAD64_XOR(p, rem)      tts64_tail_load_xor((p), (rem))
#define V128_TAIL_STORE64(p, rem, v)      tts64_tail_store((p), (rem), (v))
#define V128_LOAD_TAIL32(x, base, n)      tts32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32(x, base, n, v)  tts32_store_tail((x), (base), (n), (v))
#define V128_LOAD_TAIL32U(x, base, n)     tts_u32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32U(x, base, n, v) tts_u32_store_tail((x), (base), (n), (v))

#define V128_FLOAT_FLIP32(v) tts32_float_flip((v))
#define V128_FLOAT_FLIP64(v) tts64_float_flip((v))
#define V128_AUX_BACKEND     5

#include "ttsort_vec128.inc"

#undef SSE42_AINLINE
#undef SSE42_NO_PBLEND
#endif /* __x86_64__ || _M_X64 || _M_AMD64 */
