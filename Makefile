CC      ?= gcc
CFLAGS  ?= -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic -pthread -fPIC
CPPFLAGS = -Iinclude
LDLIBS   = -lm -pthread

SRC   = src/distance.c src/topk.c src/flat.c src/io.c src/visited.c src/hnsw.c src/persist.c
OBJ   = $(SRC:src/%.c=build/%.o)
LIB   = build/libvecsearch.a
SHLIB = build/libvecsearch.so
TESTS = build/test_distance build/test_topk build/test_flat build/test_io \
        build/test_level build/test_visited build/test_hnsw \
        build/test_simd build/test_batch build/test_persist build/test_filter build/test_concurrent

all: $(LIB) $(SHLIB) $(TESTS) build/bench_flat build/bench_hnsw

build/%.o: src/%.c include/vs.h src/hnsw_internal.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJ)
	ar rcs $@ $^

# Shared library for the Python bindings (python/vecsearch)
$(SHLIB): $(OBJ)
	$(CC) -shared $(CFLAGS) $^ $(LDLIBS) -o $@

build/test_%: tests/test_%.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDLIBS) -o $@

build/bench_flat: bench/bench_flat.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDLIBS) -o $@

build/bench_hnsw: bench/bench_hnsw.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDLIBS) -o $@

build:
	mkdir -p build

test: $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

# Python tests: pip install -r requirements.txt
pytest: $(SHLIB)
	PYTHONPATH=python:. python3 -m pytest -q python/tests service/tests rag/tests

# Debug build with AddressSanitizer + UBSan: make asan
asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -march=native -std=c11 -Wall -Wextra -pthread -fsanitize=address,undefined -fno-omit-frame-pointer" \
	        LDLIBS="-lm -pthread -fsanitize=address,undefined" test
	$(MAKE) clean    # so the next plain `make` rebuilds normal (non-sanitizer) objects

# Data-race check for the threaded batch search: make tsan
tsan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -march=native -std=c11 -Wall -Wextra -pthread -fsanitize=thread" \
	        LDLIBS="-lm -pthread -fsanitize=thread" build/test_batch build/test_concurrent
	./build/test_batch
	./build/test_concurrent
	$(MAKE) clean

bench: build/bench_flat
	./build/bench_flat

bench_hnsw: build/bench_hnsw
	./build/bench_hnsw

clean:
	rm -rf build

.PHONY: all test pytest asan tsan bench bench_hnsw clean
