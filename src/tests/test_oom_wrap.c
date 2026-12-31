#include "test_oom_wrap.h"

static bool fail_armed = false;
static size_t skip_count = 0;

void *__real_calloc(size_t count, size_t size);
void *__wrap_calloc(size_t count, size_t size);

void test_oom_fail_next_calloc(bool enable) {
    fail_armed = enable;
    skip_count = 0;
}

void test_oom_fail_after(size_t skip) {
    fail_armed = true;
    skip_count = skip;
}

bool test_oom_is_armed(void) {
    return fail_armed;
}

void *__wrap_calloc(size_t count, size_t size) {
    if (fail_armed) {
        if (skip_count == 0) {
            fail_armed = false;
            return nullptr;
        }
        skip_count--;
    }
    return __real_calloc(count, size);
}
