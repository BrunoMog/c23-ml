#include "test_oom_wrap.h"

static bool fail_next_calloc = false;

void *__real_calloc(size_t count, size_t size);
void *__wrap_calloc(size_t count, size_t size);

void test_oom_fail_next_calloc(bool enable) {
    fail_next_calloc = enable;
}

void *__wrap_calloc(size_t count, size_t size) {
    if (fail_next_calloc) {
        fail_next_calloc = false;
        return nullptr;
    }
    return __real_calloc(count, size);
}
