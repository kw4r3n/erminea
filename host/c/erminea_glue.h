/* External C11 Host Boundary Glue Helpers for Erminea (`host/c/erminea_glue.h`).
 *
 * Completely decoupled from the Erminea compiler TCB. Bridges idiomatic C11 host types
 * (`const void *` / `char *`, `size_t`, potentially-NULL empty slices) to Erminea's
 * formally proved `<spec>_req_<proc>(...)` predicates and `<spec>_proc_<proc>(...)` kernels. */
#ifndef ERMINEA_GLUE_H
#define ERMINEA_GLUE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Normalizes potentially-NULL empty byte slices `(NULL, 0)` to a valid non-NULL pointer,
 * eliminating per-callsite `static const uint8_t empty_b = 0u;` and `(const uint8_t *)` casts. */
static inline const uint8_t *erminea_u8_slice(const void *ptr, size_t len) {
    static const uint8_t empty = 0u;
    return (ptr != NULL && len > 0u) ? (const uint8_t *)ptr : &empty;
}

/* Converts a read-only slice length `size_t -> uint32_t` without truncation, rejecting
 * `(NULL, len > 0)` and `len > UINT32_MAX`. Pair with `<spec>_req_<proc>(...)`. */
static inline bool erminea_u32_slice_len(const void *ptr, size_t len, uint32_t *out_len) {
    if (len > (size_t)UINT32_MAX || (len > 0u && ptr == NULL)) {
        *out_len = 0u;
        return false;
    }
    *out_len = (uint32_t)len;
    return true;
}

/* Converts a mutable buffer capacity `size_t -> uint32_t` without truncation, rejecting
 * `(NULL, cap > 0)` and `cap > UINT32_MAX`. Pair with `<spec>_req_<proc>(...)`. */
static inline bool erminea_u32_mut_cap(void *ptr, size_t cap, uint32_t *out_cap) {
    if (cap > (size_t)UINT32_MAX || (cap > 0u && ptr == NULL)) {
        *out_cap = 0u;
        return false;
    }
    *out_cap = (uint32_t)cap;
    return true;
}

#endif /* ERMINEA_GLUE_H */
