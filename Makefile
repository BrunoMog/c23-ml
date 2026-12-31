CC      ?= gcc
CLANG   ?= clang
CSTD    := -std=c23
WARN    := -Wall -Wextra -Wpedantic -Wconversion -Werror
SAN     := -fsanitize=address,undefined
LDFLAGS := -lm
WRAP    := -Wl,--wrap=calloc

BUILD_DIR := build

LIB_SRCS := src/libs/matrix.c src/libs/rng.c src/libs/activation.c src/libs/dense_layer.c
LIB_OBJS := $(patsubst src/libs/%.c,$(BUILD_DIR)/%.o,$(LIB_SRCS))
TEST_COMMON_SRCS := src/tests/test_harness.c src/tests/test_oom_wrap.c
MATRIX_TEST_SRCS := $(wildcard src/tests/libs/matrix/*.c) $(wildcard src/tests/libs/matrix/math/*.c)
ALL_MATRIX_TEST_SRCS := src/libs/matrix.c $(TEST_COMMON_SRCS) $(MATRIX_TEST_SRCS)
ALL_MATRIX_TEST_HDRS := src/libs/matrix.h \
                        src/tests/test_harness.h \
                        src/tests/test_oom_wrap.h \
                        $(wildcard src/tests/libs/matrix/*.h) \
                        $(wildcard src/tests/libs/matrix/math/*.h)

RNG_TEST_SRCS := $(wildcard src/tests/libs/rng/*.c)
ALL_RNG_TEST_SRCS := src/libs/rng.c $(TEST_COMMON_SRCS) $(RNG_TEST_SRCS)
ALL_RNG_TEST_HDRS := src/libs/rng.h \
                     src/tests/test_harness.h \
                     src/tests/test_oom_wrap.h \
                     $(wildcard src/tests/libs/rng/*.h)

ACT_TEST_SRCS := $(wildcard src/tests/libs/activation/*.c)
ALL_ACT_TEST_SRCS := src/libs/activation.c src/libs/matrix.c $(TEST_COMMON_SRCS) $(ACT_TEST_SRCS)
ALL_ACT_TEST_HDRS := src/libs/activation.h \
                     src/libs/matrix.h \
                     src/tests/test_harness.h \
                     src/tests/test_oom_wrap.h \
                     $(wildcard src/tests/libs/activation/*.h)

DENSE_TEST_SRCS := $(wildcard src/tests/libs/dense_layer/*.c)
ALL_DENSE_TEST_SRCS := src/libs/dense_layer.c src/libs/activation.c src/libs/matrix.c src/libs/rng.c $(TEST_COMMON_SRCS) $(DENSE_TEST_SRCS)
ALL_DENSE_TEST_HDRS := src/libs/dense_layer.h \
                       src/libs/activation.h \
                       src/libs/matrix.h \
                       src/libs/rng.h \
                       src/tests/test_harness.h \
                       src/tests/test_oom_wrap.h \
                       $(wildcard src/tests/libs/dense_layer/*.h)

.PHONY: all lib test test-release check-clang clean

all: lib

lib: $(LIB_OBJS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/libs/%.c src/libs/%.h | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -c $< -o $@

$(BUILD_DIR)/activation.o: src/libs/matrix.h
$(BUILD_DIR)/dense_layer.o: src/libs/matrix.h src/libs/activation.h src/libs/rng.h

test: $(BUILD_DIR)/test_matrix $(BUILD_DIR)/test_rng $(BUILD_DIR)/test_activation $(BUILD_DIR)/test_dense_layer
	./$(BUILD_DIR)/test_matrix
	./$(BUILD_DIR)/test_rng
	./$(BUILD_DIR)/test_activation
	./$(BUILD_DIR)/test_dense_layer

$(BUILD_DIR)/test_matrix: $(ALL_MATRIX_TEST_SRCS) $(ALL_MATRIX_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_MATRIX_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_rng: $(ALL_RNG_TEST_SRCS) $(ALL_RNG_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_RNG_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_activation: $(ALL_ACT_TEST_SRCS) $(ALL_ACT_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_ACT_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_dense_layer: $(ALL_DENSE_TEST_SRCS) $(ALL_DENSE_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_DENSE_TEST_SRCS) $(LDFLAGS) -o $@

test-release: $(BUILD_DIR)/test_matrix_release $(BUILD_DIR)/test_rng_release $(BUILD_DIR)/test_activation_release $(BUILD_DIR)/test_dense_layer_release
	./$(BUILD_DIR)/test_matrix_release
	./$(BUILD_DIR)/test_rng_release
	./$(BUILD_DIR)/test_activation_release
	./$(BUILD_DIR)/test_dense_layer_release

$(BUILD_DIR)/test_matrix_release: $(ALL_MATRIX_TEST_SRCS) $(ALL_MATRIX_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(WRAP) $(ALL_MATRIX_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_rng_release: $(ALL_RNG_TEST_SRCS) $(ALL_RNG_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(WRAP) $(ALL_RNG_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_activation_release: $(ALL_ACT_TEST_SRCS) $(ALL_ACT_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(WRAP) $(ALL_ACT_TEST_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_dense_layer_release: $(ALL_DENSE_TEST_SRCS) $(ALL_DENSE_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(WRAP) $(ALL_DENSE_TEST_SRCS) $(LDFLAGS) -o $@

check-clang: | $(BUILD_DIR)
	$(CLANG) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_MATRIX_TEST_SRCS) $(LDFLAGS) -o $(BUILD_DIR)/test_matrix_clang
	$(CLANG) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_RNG_TEST_SRCS) $(LDFLAGS) -o $(BUILD_DIR)/test_rng_clang
	$(CLANG) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_ACT_TEST_SRCS) $(LDFLAGS) -o $(BUILD_DIR)/test_activation_clang
	$(CLANG) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_DENSE_TEST_SRCS) $(LDFLAGS) -o $(BUILD_DIR)/test_dense_layer_clang
	./$(BUILD_DIR)/test_matrix_clang
	./$(BUILD_DIR)/test_rng_clang
	./$(BUILD_DIR)/test_activation_clang
	./$(BUILD_DIR)/test_dense_layer_clang

clean:
	rm -rf $(BUILD_DIR)
