/* Shared constant-time streaming top-k template. */
#ifdef TOPK_SCALAR_FLIP
#define TOPK_IN_ELEM(v, m)  ((TOPK_TY)(TOPK_SCALAR_FLIP((TOPK_UTY)(v)) ^ (m)))
#define TOPK_OUT_ELEM(v, m) ((TOPK_TY)TOPK_SCALAR_FLIP((TOPK_UTY)(v) ^ (m)))
#else
#define TOPK_IN_ELEM(v, m)  ((TOPK_TY)((TOPK_UTY)(v) ^ (m)))
#define TOPK_OUT_ELEM(v, m) ((TOPK_TY)((TOPK_UTY)(v) ^ (m)))
#endif

static void TOPK_FN(const TOPK_TY *x, long long n, long long k, TOPK_TY *out, TOPK_UTY xormask) {
    if (k <= 0 || n <= 0) return;
    if (k > n) k = n;
#ifdef TOPK_FAST_PATH
    TOPK_FAST_PATH
#endif
    TOPK_TY stack_buf[2 * TOPK_STACK_MAX_B];
    uint64_t Bu = 8ULL;
    int ov = 0;
    while (Bu < (uint64_t)k) {
        if (Bu > (UINT64_MAX >> 3)) { ov = 1; break; }
        Bu <<= 1;
    }
    long long B = ov ? 0 : (long long)Bu;
    if (!ov && n <= 2 * B) {
        TOPK_TY *tmp = (n <= 2 * TOPK_STACK_MAX_B)
            ? stack_buf
            : (TOPK_TY *)ttsort_alloc(n, sizeof *tmp);
        if (!tmp) goto scalar_fallback;
        for (long long i = 0; i < n; i++) tmp[i] = TOPK_IN_ELEM(x[i], xormask);
        TOPK_SORT_FULL(tmp, n);
        for (long long i = 0; i < k; i++) out[i] = TOPK_OUT_ELEM(tmp[i], xormask);
        if (tmp != stack_buf) ttsort_free_zero(tmp, (size_t)n * sizeof *tmp);
        else ttsort_secure_zero(stack_buf, (size_t)n * sizeof *tmp);
        return;
    }
    TOPK_TY *acc = (!ov && B <= TOPK_STACK_MAX_B)
        ? stack_buf
        : (ov ? NULL : (TOPK_TY *)ttsort_alloc(2 * B, sizeof *acc));
    if (!acc) {
scalar_fallback:
        for (long long j = 0; j < k; j++) out[j] = TOPK_MAX;
        for (long long i = 0; i < n; i++) {
            TOPK_TY cur = TOPK_IN_ELEM(x[i], xormask);
            for (long long j = 0; j < k; j++) TOPK_SCALAR_MM(&out[j], &cur);
        }
        for (long long j = 0; j < k; j++) out[j] = TOPK_OUT_ELEM(out[j], xormask);
        return;
    }
    TOPK_TY *blk = acc + B;
    for (long long i = 0; i < B; i++) acc[i] = TOPK_IN_ELEM(x[i], xormask);
    TOPK_SORT_POW2_ASC;
    long long pos = B;
    for (; pos + B <= n; pos += B) {
        for (long long i = 0; i < B; i++) blk[i] = TOPK_IN_ELEM(x[pos + i], xormask);
        TOPK_SORT_POW2_DESC;
        TOPK_MERGE_MIN;
        TOPK_MERGE_POW2_ASC;
    }
    if (pos < n) {
        long long rem = n - pos;
        for (long long i = 0; i < rem; i++) blk[i] = TOPK_IN_ELEM(x[pos + i], xormask);
        for (long long i = rem; i < B; i++) blk[i] = TOPK_MAX;
        TOPK_SORT_POW2_DESC;
        TOPK_MERGE_MIN;
        TOPK_MERGE_POW2_ASC;
    }
    for (long long i = 0; i < k; i++) out[i] = TOPK_OUT_ELEM(acc[i], xormask);
    if (acc != stack_buf) ttsort_free_zero(acc, (size_t)(2 * B) * sizeof *acc);
    else ttsort_secure_zero(stack_buf, (size_t)(2 * B) * sizeof *acc);
}

#ifdef TOPK_FLOAT_TY
void TOPK_PUB_SMALL(const TOPK_FLOAT_TY *x, long long n, long long k, TOPK_FLOAT_TY *out) {
    TOPK_FN((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_ZERO);
}
void TOPK_PUB_LARGE(const TOPK_FLOAT_TY *x, long long n, long long k, TOPK_FLOAT_TY *out) {
    TOPK_FN((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_ONES);
}
#else
void TOPK_PUB_SMALL(const TOPK_TY *x, long long n, long long k, TOPK_TY *out) {
    TOPK_FN(x, n, k, out, TOPK_MASK_ZERO);
}
void TOPK_PUB_LARGE(const TOPK_TY *x, long long n, long long k, TOPK_TY *out) {
    TOPK_FN(x, n, k, out, TOPK_MASK_ONES);
}
#ifdef TOPK_PUB_U_SMALL
void TOPK_PUB_U_SMALL(const TOPK_UTY *x, long long n, long long k, TOPK_UTY *out) {
    TOPK_FN((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_SIGN);
}
void TOPK_PUB_U_LARGE(const TOPK_UTY *x, long long n, long long k, TOPK_UTY *out) {
    TOPK_FN((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_SIGN_INV);
}
#endif
#endif

#undef TOPK_IN_ELEM
#undef TOPK_OUT_ELEM
#undef TOPK_FN
#undef TOPK_TY
#undef TOPK_UTY
#undef TOPK_MAX
#undef TOPK_SCALAR_MM
#undef TOPK_SORT_FULL
#undef TOPK_SORT_POW2_ASC
#undef TOPK_SORT_POW2_DESC
#undef TOPK_MERGE_POW2_ASC
#undef TOPK_STACK_MAX_B
#undef TOPK_MERGE_MIN
#undef TOPK_FAST_PATH
#undef TOPK_PUB_SMALL
#undef TOPK_PUB_LARGE
#undef TOPK_PUB_U_SMALL
#undef TOPK_PUB_U_LARGE
#undef TOPK_MASK_ZERO
#undef TOPK_MASK_ONES
#undef TOPK_MASK_SIGN
#undef TOPK_MASK_SIGN_INV
#undef TOPK_FLOAT_TY
#undef TOPK_SCALAR_FLIP
