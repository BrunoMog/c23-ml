#ifndef TEST_OOM_WRAP_H
#define TEST_OOM_WRAP_H

#include <stddef.h>

/* Requires linking with: -Wl,--wrap=calloc */
void test_oom_fail_next_calloc(bool enable);

/* Lets `skip` calloc calls succeed, then fails the (skip + 1)-th call. */
void test_oom_fail_after(size_t skip);

/* Returns true if an armed OOM failure has not yet been triggered. */
bool test_oom_is_armed(void);

#endif
