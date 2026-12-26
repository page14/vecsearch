CC      ?= gcc
CFLAGS  ?= -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS = -Iinclude
LDLIBS   = -lm

SRC   = src/distance.c src/topk.c src/flat.c src/io.c src/visited.c src/hnsw.c
OBJ   = $(SRC:src/%.c=build/%.o)
LIB   = build/libvecsearch.a
TESTS = build/test_distance build/test_topk build/test_flat build/test_io \
        build/test_level build/test_visited build/test_hnsw

all: $(LIB) $(TESTS) build/bench_flat build/bench_hnsw

build/%.o: src/%.c include/vs.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJ)
	ar rcs $@ $^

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

# Debug build with AddressSanitizer + UBSan: make asan
asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -std=c11 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer" \
	        LDLIBS="-lm -fsanitize=address,undefined" test

bench: build/bench_flat
	./build/bench_flat

bench_hnsw: build/bench_hnsw
	./build/bench_hnsw

clean:
	rm -rf build

.PHONY: all test asan bench bench_hnsw clean
