CC      ?= gcc
CLANG   ?= clang
CSTD    := -std=c23
WARN    := -Wall -Wextra -Wpedantic -Wconversion -Werror
SAN     := -fsanitize=address,undefined
LDFLAGS := -lm
WRAP    := -Wl,--wrap=calloc

BUILD_DIR := build

LIB_SRCS := src/libs/matrix.c
TEST_COMMON_SRCS := src/tests/test_harness.c src/tests/test_oom_wrap.c
MATRIX_TEST_SRCS := $(wildcard src/tests/libs/matrix/*.c) $(wildcard src/tests/libs/matrix/math/*.c)
ALL_TEST_SRCS := $(LIB_SRCS) $(TEST_COMMON_SRCS) $(MATRIX_TEST_SRCS)
ALL_TEST_HDRS := src/libs/matrix.h \
                 src/tests/test_harness.h \
                 src/tests/test_oom_wrap.h \
                 $(wildcard src/tests/libs/matrix/*.h) \
                 $(wildcard src/tests/libs/matrix/math/*.h)

.PHONY: all lib test test-release check-clang clean

all: lib

lib: $(BUILD_DIR)/matrix.o

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/matrix.o: $(LIB_SRCS) src/libs/matrix.h | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -c $(LIB_SRCS) -o $@

test: $(BUILD_DIR)/test_matrix
	./$(BUILD_DIR)/test_matrix

$(BUILD_DIR)/test_matrix: $(ALL_TEST_SRCS) $(ALL_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_TEST_SRCS) $(LDFLAGS) -o $@

test-release: $(BUILD_DIR)/test_matrix_release
	./$(BUILD_DIR)/test_matrix_release

$(BUILD_DIR)/test_matrix_release: $(ALL_TEST_SRCS) $(ALL_TEST_HDRS) | $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(WRAP) $(ALL_TEST_SRCS) $(LDFLAGS) -o $@

check-clang: | $(BUILD_DIR)
	$(CLANG) $(CSTD) $(WARN) -g $(SAN) $(WRAP) $(ALL_TEST_SRCS) $(LDFLAGS) -o $(BUILD_DIR)/test_matrix_clang
	./$(BUILD_DIR)/test_matrix_clang

clean:
	rm -rf $(BUILD_DIR)
