#ifndef TEST_OOM_WRAP_H
#define TEST_OOM_WRAP_H

#include <stddef.h>

/* Requires linking with: -Wl,--wrap=calloc */
void test_oom_fail_next_calloc(bool enable);

#endif
