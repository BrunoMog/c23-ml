/**
 * @file rng.h
 * @brief Opaque deterministic pseudo-random number generator (ISO C23).
 *
 * Uses SplitMix64 for 64-bit seed expansion, Xoshiro256** as the 64-bit core
 * engine, 53-bit IEEE 754 conversion for uniform doubles, and the Marsaglia
 * polar method (with spare caching) for Gaussian variates.
 *
 * Not suitable for cryptographic or security-sensitive applications.
 *
 * Error policy: on error, output pointers (@p out, @p buf) and generator
 * state are left unchanged.
 */

#ifndef RNG_H
#define RNG_H

#include <stddef.h>
#include <stdint.h>

/** @brief Opaque RNG handle created by rng_create() and released by rng_free(). */
typedef struct Rng Rng;

/** @brief Status codes returned by RNG API operations. */
typedef enum : int {
    RNG_OK = 0,             /**< Operation succeeded. */
    RNG_ERR_NULL_ARG,       /**< Required pointer argument is null. */
    RNG_ERR_NOT_NULL_RNG,   /**< Output handle passed to rng_create() is not null. */
    RNG_ERR_OOM,            /**< Memory allocation failed. */
    RNG_ERR_NAN_OR_INF,     /**< Scalar parameter is NaN or +/-Inf. */
    RNG_ERR_INVALID_RANGE,  /**< Range satisfies high <= low or (high - low) overflows double. */
    RNG_ERR_INVALID_STD,    /**< Standard deviation is negative. */
} RngStatus;

/**
 * @brief Returns a human-readable description for a status code.
 *
 * @param s Status code to describe.
 * @return Static null-terminated string (never null).
 */
const char *rng_status_str(RngStatus s);

/* ---------- Create / Free ---------- */

/**
 * @brief Allocates and seeds a new deterministic RNG instance.
 *
 * @param rng Address of an RNG handle that must currently be null.
 *            Unchanged on error; set to the new RNG on success.
 * @param seed 64-bit initial seed (any value, including 0, is valid).
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p rng is null.
 * @return RNG_ERR_NOT_NULL_RNG if @p *rng is not null.
 * @return RNG_ERR_OOM if calloc fails.
 */
[[nodiscard]] RngStatus rng_create(Rng **rng, uint64_t seed);

/**
 * @brief Frees an RNG instance and sets its handle to null.
 *
 * Safe to call with @p rng == null or @p *rng == null (no-op).
 *
 * @param rng Address of the RNG handle to release.
 */
void rng_free(Rng **rng);

/* ---------- Sampling ---------- */

/**
 * @brief Generates the next 64-bit unsigned pseudo-random integer.
 *
 * Leaves @p *out unchanged on error.
 *
 * @param out Output pointer receiving the generated value.
 * @param rng RNG instance to advance.
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p out or @p rng is null.
 */
[[nodiscard]] RngStatus rng_u64(uint64_t *out, Rng *rng);

/**
 * @brief Generates a uniform double in the half-open interval [0.0, 1.0).
 *
 * Leaves @p *out unchanged on error.
 *
 * @param out Output pointer receiving the generated value.
 * @param rng RNG instance to advance.
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p out or @p rng is null.
 */
[[nodiscard]] RngStatus rng_uniform01(double *out, Rng *rng);

/**
 * @brief Generates a uniform double in [low, high) (subject to IEEE 754 rounding near @p high).
 *
 * Leaves @p *out and @p rng unchanged on error.
 *
 * @param out Output pointer receiving the generated value.
 * @param rng RNG instance to advance.
 * @param low Lower bound (finite).
 * @param high Upper bound (finite, @p high > @p low, and @p high - @p low finite).
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p out or @p rng is null.
 * @return RNG_ERR_NAN_OR_INF if @p low or @p high is NaN or +/-Inf.
 * @return RNG_ERR_INVALID_RANGE if @p high <= @p low or (@p high - @p low) overflows double.
 */
[[nodiscard]] RngStatus rng_uniform_range(double *out, Rng *rng, double low, double high);

/**
 * @brief Generates a Gaussian variate drawn from N(mean, std^2).
 *
 * When @p std == 0.0, writes @p mean to @p *out without advancing @p rng.
 * Leaves @p *out and @p rng unchanged on error.
 *
 * @param out Output pointer receiving the generated value.
 * @param rng RNG instance to advance.
 * @param mean Distribution mean (finite).
 * @param std Distribution standard deviation (finite and >= 0.0).
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p out or @p rng is null.
 * @return RNG_ERR_NAN_OR_INF if @p mean or @p std is NaN or +/-Inf.
 * @return RNG_ERR_INVALID_STD if @p std < 0.0.
 */
[[nodiscard]] RngStatus rng_normal(double *out, Rng *rng, double mean, double std);

/* ---------- Bulk Fill ---------- */

/**
 * @brief Fills @p buf with @p len uniform doubles in [low, high).
 *
 * When @p len == 0 (with valid non-null arguments and valid range), succeeds as a
 * no-op without advancing @p rng. Leaves @p buf and @p rng unchanged on error.
 *
 * @param buf Destination array of at least @p len doubles.
 * @param rng RNG instance to advance.
 * @param len Number of elements to write.
 * @param low Lower bound (finite).
 * @param high Upper bound (finite, @p high > @p low, and @p high - @p low finite).
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p buf or @p rng is null.
 * @return RNG_ERR_NAN_OR_INF if @p low or @p high is NaN or +/-Inf.
 * @return RNG_ERR_INVALID_RANGE if @p high <= @p low or (@p high - @p low) overflows double.
 */
[[nodiscard]] RngStatus rng_fill_uniform(double *buf, Rng *rng, size_t len, double low, double high);

/**
 * @brief Fills @p buf with @p len Gaussian variates drawn from N(mean, std^2).
 *
 * When @p len == 0 (with valid arguments), succeeds as a no-op without advancing
 * @p rng. When @p std == 0.0, fills @p buf with @p mean without advancing @p rng.
 * Leaves @p buf and @p rng unchanged on error.
 *
 * @param buf Destination array of at least @p len doubles.
 * @param rng RNG instance to advance.
 * @param len Number of elements to write.
 * @param mean Distribution mean (finite).
 * @param std Distribution standard deviation (finite and >= 0.0).
 *
 * @return RNG_OK on success.
 * @return RNG_ERR_NULL_ARG if @p buf or @p rng is null.
 * @return RNG_ERR_NAN_OR_INF if @p mean or @p std is NaN or +/-Inf.
 * @return RNG_ERR_INVALID_STD if @p std < 0.0.
 */
[[nodiscard]] RngStatus rng_fill_normal(double *buf, Rng *rng, size_t len, double mean, double std);

#endif
