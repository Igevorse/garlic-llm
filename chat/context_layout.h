#ifndef GARLIC_CONTEXT_LAYOUT_H
#define GARLIC_CONTEXT_LAYOUT_H

#include <stdint.h>

enum {
    TQ_BANK_TOKENS = 8192,
    TEXT_CONTEXT_16K = 2 * TQ_BANK_TOKENS,
    TEXT_CONTEXT_20K = TEXT_CONTEXT_16K + TQ_BANK_TOKENS / 2,
    TEXT_CONTEXT_24K = 3 * TQ_BANK_TOKENS,
    CONTEXT_ARENA_GUARD = 8 << 20,
};

static inline int context_bump(uint64_t* cursor, uint64_t limit, uint64_t bytes, uint64_t* offset) {
    if (*cursor > UINT64_MAX - 255) return -1;
    uint64_t start = (*cursor + 255) & ~UINT64_C(255);
    if (start > limit || bytes > limit - start) return -1;
    *offset = start;
    *cursor = start + bytes;
    return 0;
}

static inline int context_arena_fits(uint64_t used, uint64_t limit) {
    return used <= limit && CONTEXT_ARENA_GUARD <= limit - used;
}

static inline const char* context_budget_reason(uint64_t extended_end, uint64_t reserved, uint64_t ceiling) {
    if (!context_arena_fits(extended_end, reserved))
        return "extended context fallback: reserved arena cannot preserve speech and 8 MiB guard";
    if (!context_arena_fits(extended_end, ceiling)) return "extended context fallback: diagnostic ceiling";
    return 0;
}

static inline int context_kernel_abi(int model_9b, unsigned legacy_kernels, unsigned banked_kernels) {
    return model_9b ? legacy_kernels == 0 && banked_kernels == 7 : banked_kernels == 0;
}

static inline uint32_t context_tail_tokens(uint32_t capacity) {
    return capacity > TEXT_CONTEXT_16K ? capacity - TEXT_CONTEXT_16K : 0;
}

static inline uint64_t tq_vector_bank_bytes(uint32_t n_kv, uint32_t head_dim, uint32_t tokens) {
    return (uint64_t)n_kv * tokens * (head_dim / 2 + 4);
}

static inline int context_span_fits(uint32_t pos, uint32_t count, uint32_t limit) {
    return pos <= limit && count <= limit - pos;
}

static inline int context_prompt_fits(uint32_t prompt, uint32_t reply, uint32_t limit) {
    return limit >= 2 && context_span_fits(prompt, reply, limit - 2);
}

static inline uint32_t context_draft_pairs(uint32_t active, uint32_t base, uint32_t capacity) {
    uint32_t pairs = base < active ? active - base - 1 : 0;
    return pairs < capacity ? pairs : capacity;
}

#endif
