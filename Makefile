CC      ?= cc
AR      ?= ar
VERSION := 0.3.1
CFLAGS  ?= -O3 -std=c99 -fno-strict-aliasing -fvisibility=hidden -Wall -Wextra -Werror -Iinclude -Isrc
HDRS    := include/ttsort.h src/ttsort_internal.h src/ttsort_vpm.inc src/ttsort_merge.inc \
           src/ttsort_topk.inc src/ttsort_topk_vec.inc src/ttsort_compact.inc \
           src/ttsort_select.inc src/ttsort_kv.inc src/ttsort_16.inc src/ttsort_128.inc \
           src/ttsort_pub_sort.inc src/ttsort_vec128.inc src/ttsort_vec128_32.inc src/ttsort_vec128_64.inc \
           src/ttsort_vec128_i16.inc src/ttsort_avx2_32.inc src/ttsort_avx2_i64.inc \
           src/ttsort_avx512_32.inc src/ttsort_avx512_64.inc \
           src/ttsort_avx2_i16.inc src/ttsort_avx512_i16.inc \
           src/ttsort_vla_core.inc src/ttsort_vla.inc
UNAME_M := $(shell uname -m)
UNAME_S := $(shell uname -s)
TARGET_ARCH ?= $(UNAME_M)
IS_CLANG := $(findstring clang,$(shell $(CC) --version 2>&1))

ifeq ($(IS_CLANG),)
  STACK_WARN := -Wstack-usage=6144
else
  STACK_WARN := -Wframe-larger-than=6144
endif

ifeq ($(filter x86_64 amd64,$(TARGET_ARCH)),$(TARGET_ARCH))
  DISP_FLAGS := -DTTSORT_ENABLE_SSE42 -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512
  MODS       := dispatch sse42 avx2 avx512 portable
else ifeq ($(filter aarch64 arm64,$(TARGET_ARCH)),$(TARGET_ARCH))
  ifeq ($(UNAME_S),Linux)
    DISP_FLAGS := -DTTSORT_ENABLE_NEON -DTTSORT_ENABLE_SVE
    MODS       := dispatch neon sve portable
  else
    DISP_FLAGS := -DTTSORT_ENABLE_NEON
    MODS       := dispatch neon portable
  endif
else ifeq ($(TARGET_ARCH),riscv64)
  DISP_FLAGS := -march=rv64gc -DTTSORT_ENABLE_RVV
  MODS       := dispatch rvv portable
else ifeq ($(filter wasm32 wasm32-wasi,$(TARGET_ARCH)),$(TARGET_ARCH))
  DISP_FLAGS := -msimd128 -DTTSORT_ENABLE_WASM128
  MODS       := dispatch wasm128 portable
else
  DISP_FLAGS :=
  MODS       := dispatch portable
endif

FLAGS_dispatch := $(DISP_FLAGS)
FLAGS_sse42    := -msse4.2 -DTTSORT_ENABLE_SSE42
FLAGS_avx2     := -mavx2 -DTTSORT_ENABLE_AVX2
FLAGS_avx512   := -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512
FLAGS_neon     := -DTTSORT_ENABLE_NEON
FLAGS_sve      := -march=armv8-a+sve -DTTSORT_ENABLE_SVE
FLAGS_rvv      := -march=rv64gcv -DTTSORT_ENABLE_RVV
FLAGS_wasm128  := -msimd128 -DTTSORT_ENABLE_WASM128
ifeq ($(TARGET_ARCH),riscv64)
  FLAGS_portable := -march=rv64gc
else
  FLAGS_portable :=
endif

OBJS         := $(addprefix build/ttsort_,$(addsuffix .o,$(MODS)))
SAN_CFLAGS   := -O1 -g -std=c99 -fno-strict-aliasing -fvisibility=hidden -Wall -Wextra -Werror -fsanitize=undefined,address -fno-omit-frame-pointer -Iinclude -Isrc
SAN_OBJS     := $(addprefix build/san_,$(addsuffix .o,$(MODS)))
NOALLOC_CFLAGS := $(CFLAGS) -DTTSORT_NO_MALLOC -DTTSORT_MAX_STACK_BYTES=4096 $(STACK_WARN)
NOALLOC_OBJS := $(addprefix build/noalloc_,$(addsuffix .o,$(MODS)))

.PHONY: all lib install test test-portable test-oob test-oom test-cov test-san test-noalloc test-ct test-supercop verif bench bench-supercop bench-srr bench-primitives bench-wasm bench-all audit audit-perf check-parity clean

all: lib test audit

lib: build/libttsort.a

build:
	@mkdir -p build

define GEN_OBJ_RULE
build/$(1)_$(2).o: src/ttsort_$(2).c $$(HDRS) | build
	$$(CC) $$($(3)) $$(FLAGS_$(2)) -c $$< -o $$@
endef

$(foreach m,$(MODS),$(eval $(call GEN_OBJ_RULE,ttsort,$(m),CFLAGS)))
$(foreach m,$(MODS),$(eval $(call GEN_OBJ_RULE,san,$(m),SAN_CFLAGS)))
$(foreach m,$(MODS),$(eval $(call GEN_OBJ_RULE,noalloc,$(m),NOALLOC_CFLAGS)))

build/libttsort.a: $(OBJS)
	rm -f $@ && $(AR) rcs $@ $(OBJS)

build/test_ttsort: tests/test_ttsort.c build/libttsort.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) tests/test_ttsort.c build/libttsort.a -lm -o $@

build/test_oob: tests/test_oob.c build/libttsort.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) tests/test_oob.c build/libttsort.a -o $@

build/bench_ttsort: bench/bench_ttsort.c build/libttsort.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) bench/bench_ttsort.c build/libttsort.a -o $@

build/dispatch_portable.o: src/ttsort_dispatch.c $(HDRS) | build
	$(CC) $(CFLAGS) -c $< -o $@

build/test_ttsort_portable: tests/test_ttsort.c build/dispatch_portable.o build/ttsort_portable.o
	$(CC) $(CFLAGS) tests/test_ttsort.c build/dispatch_portable.o build/ttsort_portable.o -lm -o $@

test: build/test_ttsort build/test_oob test-portable
	./build/test_ttsort
	./build/test_oob

test-portable: build/test_ttsort_portable
	./build/test_ttsort_portable

test-oob: build/test_oob
	./build/test_oob

build/test_oom: tests/test_oom.c build/libttsort.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) tests/test_oom.c build/libttsort.a -Wl,--wrap=malloc -o $@

test-oom: build/test_oom
	./build/test_oom

test-cov:
	python3 scripts/check_coverage.py

test-matrix:
	python3 scripts/check_compile_matrix.py --arch $(if $(TARGET_ARCH),$(TARGET_ARCH),auto) --cc $(CC)

build/test_san: tests/test_ttsort.c $(SAN_OBJS)
	$(CC) $(SAN_CFLAGS) $(DISP_FLAGS) tests/test_ttsort.c $(SAN_OBJS) -lm -o $@

test-san: build/test_san
	./build/test_san

# The whole suite under ASan and UBSan with stack limits below 4096, with and without malloc.
SMALL_STACK_MODES := 0 1024 2048 0_noalloc 1024_noalloc 2048_noalloc
define SMALL_STACK_RULES
SMALL_$(1)_CFLAGS := $(SAN_CFLAGS) -DTTSORT_MAX_STACK_BYTES=$(firstword $(subst _, ,$(1))) $(if $(findstring noalloc,$(1)),-DTTSORT_NO_MALLOC)
build/test_small_$(1): tests/test_ttsort.c $(foreach m,$(MODS),build/small_$(1)_$(m).o)
	$$(CC) $$(SAN_CFLAGS) $$(DISP_FLAGS) $$^ -lm -o $$@
run-small-$(1): build/test_small_$(1)
	TTSORT_SKIP_DUDECT=1 ./build/test_small_$(1)
endef
$(foreach s,$(SMALL_STACK_MODES),$(eval $(call SMALL_STACK_RULES,$(s))))
$(foreach s,$(SMALL_STACK_MODES),$(foreach m,$(MODS),$(eval $(call GEN_OBJ_RULE,small_$(s),$(m),SMALL_$(s)_CFLAGS))))
.PHONY: test-small-stack $(addprefix run-small-,$(SMALL_STACK_MODES))
test-small-stack: $(addprefix run-small-,$(SMALL_STACK_MODES))

build/libttsort_noalloc.a: $(NOALLOC_OBJS)
	rm -f $@ && $(AR) rcs $@ $(NOALLOC_OBJS)

build/test_ttsort_noalloc: tests/test_ttsort.c build/libttsort_noalloc.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) tests/test_ttsort.c build/libttsort_noalloc.a -lm -o $@

build/test_oob_noalloc: tests/test_oob.c build/libttsort_noalloc.a
	$(CC) $(CFLAGS) $(DISP_FLAGS) tests/test_oob.c build/libttsort_noalloc.a -o $@

test-noalloc: build/libttsort_noalloc.a build/test_ttsort_noalloc build/test_oob_noalloc
	@if nm -u build/libttsort_noalloc.a | grep -Eq '\b_?(malloc|calloc|realloc|free)\b'; then \
		echo "FAIL: libttsort_noalloc.a links heap allocator symbols!" >&2; \
		nm -u build/libttsort_noalloc.a | grep -E '\b_?(malloc|calloc|realloc|free)\b' >&2; \
		exit 1; \
	fi
	@echo "PASS [build/libttsort_noalloc.a]: 0 heap allocator symbols | max stack frame <= 6 KiB"
	python3 scripts/audit_ct_binary.py $(NOALLOC_OBJS)
	./build/test_ttsort_noalloc
	./build/test_oob_noalloc

build/test_ct_valgrind: tests/test_ct_valgrind.c build/libttsort.a
	$(CC) $(CFLAGS) -g tests/test_ct_valgrind.c build/libttsort.a -o $@

build/test_ct_valgrind_noalloc: tests/test_ct_valgrind.c build/libttsort_noalloc.a
	$(CC) $(CFLAGS) -g tests/test_ct_valgrind.c build/libttsort_noalloc.a -o $@

test-ct: build/test_ct_valgrind build/test_ct_valgrind_noalloc
	valgrind --error-exitcode=1 --track-origins=yes ./build/test_ct_valgrind
	valgrind --error-exitcode=1 --track-origins=yes ./build/test_ct_valgrind_noalloc

test-supercop:
	python3 scripts/test_supercop.py --cc $(CC)

bench: build/bench_ttsort
	./build/bench_ttsort

bench-supercop:
	./bench/bench.sh --supercop

bench-srr:
	./bench/bench.sh --srr

bench-primitives:
	./bench/bench.sh --primitives

bench-wasm:
	./bench/bench.sh --wasm

bench-all:
	./bench/bench.sh --all

audit: $(OBJS)
	python3 scripts/audit_ct_binary.py --self-test
	python3 scripts/audit_ct_binary.py $(OBJS)
	python3 scripts/audit_perf_gates.py --self-test $(OBJS)

audit-perf: $(OBJS)
	python3 scripts/audit_perf_gates.py --self-test $(OBJS)

check-parity:
	python3 scripts/check_bench_parity.py --self-test
	python3 scripts/check_bench_parity.py

verif: $(OBJS)
	python3 scripts/verify_binary_angr.py --arch all

PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCDIR ?= $(PREFIX)/include

install: build/libttsort.a
	install -d "$(DESTDIR)$(LIBDIR)/pkgconfig" "$(DESTDIR)$(INCDIR)"
	install -m 644 build/libttsort.a "$(DESTDIR)$(LIBDIR)/libttsort.a"
	install -m 644 include/ttsort.h "$(DESTDIR)$(INCDIR)/ttsort.h"
	sed -e 's|@CMAKE_INSTALL_PREFIX@|$(PREFIX)|g' \
	    -e 's|@TTSORT_PC_LIBDIR@|$(LIBDIR)|g' \
	    -e 's|@TTSORT_PC_INCLUDEDIR@|$(INCDIR)|g' \
	    -e 's|@PROJECT_VERSION@|$(VERSION)|g' \
	    ttsort.pc.in > "$(DESTDIR)$(LIBDIR)/pkgconfig/ttsort.pc"
	chmod 644 "$(DESTDIR)$(LIBDIR)/pkgconfig/ttsort.pc"

clean:
	rm -rf build
