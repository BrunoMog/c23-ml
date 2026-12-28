#include "rng.h"
#include <stdlib.h>
#include <math.h>

struct Rng {
    uint64_t state[4];
    double spare;
    bool has_spare;  
};

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static inline uint64_t rotl(uint64_t x, unsigned int k) {
    return (x << k) | (x >> (64U - k));
}

RngStatus rng_create(Rng **rng, uint64_t seed) {
    if (rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    if (*rng != nullptr) {
        return RNG_ERR_NOT_NULL_RNG;
    }

    Rng *tmp;
    tmp = calloc(1, sizeof(struct Rng));
    if (tmp == nullptr) {
        return RNG_ERR_OOM;
    }

    tmp->state[0] = splitmix64_next(&seed);
    tmp->state[1] = splitmix64_next(&seed);
    tmp->state[2] = splitmix64_next(&seed);
    tmp->state[3] = splitmix64_next(&seed);
    *rng = tmp;

    return RNG_OK;
}

void rng_free(Rng **rng) {
    if (rng == nullptr || *rng == nullptr) { return; }
    free(*rng);
    *rng = nullptr;
}

static inline uint64_t rng_next_u64(Rng *rng) {
    uint64_t result, tmp;

    result = rotl(rng->state[1] * 5, 7) * 9;
    tmp = rng->state[1] << 17;

    rng->state[2] ^= rng->state[0];
    rng->state[3] ^= rng->state[1];
    rng->state[1] ^= rng->state[2];
    rng->state[0] ^= rng->state[3];

    rng->state[2]  ^= tmp;
    rng->state[3] = rotl(rng->state[3], 45);

    return result;
}

static double rng_next_uniform01(Rng *rng) {
    uint64_t tmp = rng_next_u64(rng);
    return (double)(tmp >> 11) * 0x1.0p-53;
}

static double rng_next_normal(Rng *rng) {
    if (rng->has_spare) {
        rng->has_spare = false;
        return rng->spare;
    }

    double s, u, v;
    do {
        u = (2.0 * rng_next_uniform01(rng)) - 1.0;
        v = (2.0 * rng_next_uniform01(rng)) - 1.0;
        s = (u * u) + (v * v);
    } while (s >= 1.0 || s == 0.0);

    double f = sqrt(-2.0 * (log(s) / s));

    rng->spare = v * f;
    rng->has_spare = true;

    return u * f;
}

RngStatus rng_u64(uint64_t *out, Rng *rng) {
    if (out == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    
    *out = rng_next_u64(rng);

    return RNG_OK;
}

RngStatus rng_uniform01(double *out, Rng *rng) {
    if (out == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }

    *out = rng_next_uniform01(rng);

    return RNG_OK;
}

RngStatus rng_uniform_range(double *out, Rng *rng, double low, double high) {
    if (out == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    if (!isfinite(low) || !isfinite(high)) {
        return RNG_ERR_NAN_OR_INF;
    }
    if (high <= low || !isfinite(high - low)) {
        return RNG_ERR_INVALID_RANGE;
    }

    double u = rng_next_uniform01(rng);
    *out = low + ((high - low) * u);

    return RNG_OK;
}

RngStatus rng_normal(double *out, Rng *rng, double mean, double std) {
    if (out == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    if (!isfinite(mean) || !isfinite(std)) {
        return RNG_ERR_NAN_OR_INF;
    }
    if (std < 0.0) {
        return RNG_ERR_INVALID_STD;
    }
    if (std == 0.0) {
        *out = mean;
        return RNG_OK;
    }
    
    double z = rng_next_normal(rng);
    *out = mean + std * z;

    return RNG_OK;
}

RngStatus rng_fill_uniform(double *buf, Rng *rng, size_t len, double low, double high) {
    if (buf == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    if (!isfinite(low) || !isfinite(high)) {
        return RNG_ERR_NAN_OR_INF;
    }
    if (high <= low || !isfinite(high - low)) {
        return RNG_ERR_INVALID_RANGE;
    }
    if (len == 0) {
        return RNG_OK;
    }

    for (size_t i = 0; i < len; i++) {
        double u = rng_next_uniform01(rng);
        buf[i] = low + ((high - low) * u);
    }

    return RNG_OK;
}

RngStatus rng_fill_normal(double *buf, Rng *rng, size_t len, double mean, double std) {
    if (buf == nullptr || rng == nullptr) {
        return RNG_ERR_NULL_ARG;
    }
    if (!isfinite(mean) || !isfinite(std)) {
        return RNG_ERR_NAN_OR_INF;
    }
    if (std < 0.0) {
        return RNG_ERR_INVALID_STD;
    }
    if (std == 0.0) {
        for (size_t i = 0; i < len; i++) {
            buf[i] = mean;
        }

        return RNG_OK;
    }

    for (size_t i = 0; i < len; i++) {
        buf[i] = mean + (std * rng_next_normal(rng));
    }

    return RNG_OK;
}

const char *rng_status_str(RngStatus s) {
    switch (s) {
    case RNG_OK:
        return "ok";

    case RNG_ERR_NULL_ARG:
        return "null pointer argument";

    case RNG_ERR_NOT_NULL_RNG:
        return "pointer must be null to create a new rng";

    case RNG_ERR_OOM:
        return "out of memory";

    case RNG_ERR_NAN_OR_INF:
        return "value must be finite (not NaN or Inf)";

    case RNG_ERR_INVALID_RANGE:
        return "invalid range (requires high > low and finite span)";

    case RNG_ERR_INVALID_STD:
        return "standard deviation must be non-negative";

    default:
        return "unknown rng error";
    }
}
