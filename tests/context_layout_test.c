// Build: cc -std=c99 -Wall -Wextra -I chat tests/context_layout_test.c -o context_layout_test
#include "context_layout.h"
#include "../shaders/tq_layout.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void check_arena(void) {
    uint64_t cursor = 17, off;
    assert(!context_bump(&cursor, 512, 256, &off) && off == 256 && cursor == 512);
    assert(context_bump(&cursor, 512, 1, &off) && cursor == 512);
    cursor = UINT64_MAX - 100;
    assert(context_bump(&cursor, UINT64_MAX, 0, &off) && cursor == UINT64_MAX - 100);
    cursor = 512;
    assert(context_bump(&cursor, UINT64_MAX, UINT64_MAX, &off) && cursor == 512);

    uint64_t end = UINT64_C(4762771400), threshold = end + CONTEXT_ARENA_GUARD;
    assert(!context_budget_reason(end, threshold, threshold));
    const char* reason = context_budget_reason(end, threshold - 1, threshold);
    assert(reason && strstr(reason, "reserved arena"));
    reason = context_budget_reason(end, threshold + 1, threshold - 1);
    assert(reason && strstr(reason, "diagnostic ceiling"));
}

static void check_banks(uint32_t capacity) {
    static const struct { uint32_t pos, bank, local; } cases[] = {
        {0, 0, 0}, {8191, 0, 8191}, {8192, 1, 0}, {16383, 1, 8191}, {16384, 2, 0},
        {20479, 2, 4095}, {24575, 2, 8191},
    };
    const uint64_t full_layer = 2 * tq_vector_bank_bytes(4, 256, TQ_BANK_TOKENS);
    const uint64_t bank = 8 * full_layer;
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        uint32_t pos = cases[i].pos;
        if (!context_span_fits(pos, 1, capacity)) continue;
        uint32_t seq = TQ_BANK_CAPACITY(pos, TQ_BANK_TOKENS, context_tail_tokens(capacity));
        uint64_t vec = tq_vector_bank_bytes(4, 256, seq), layer = 2 * vec;
        uint64_t off = TQ_BANK_OFFSET(pos, TQ_BANK_TOKENS, bank);
        uint32_t local = TQ_BANK_POS(pos, TQ_BANK_TOKENS);
        assert(off == cases[i].bank * bank && local == cases[i].local);
        assert(TQ_BANK_OFFSET(pos, TQ_BANK_TOKENS, full_layer) == cases[i].bank * full_layer);
        assert(TQ_BANK_POS(pos / 64 * 64, TQ_BANK_TOKENS) + 63 < seq);
        uint64_t k_last_code = (127ull * seq + local) * 4;
        uint64_t v_last_code = (4ull * local + 3) * 128 + 127;
        uint64_t k_last_scale = (131ull * seq + local) * 4;
        uint64_t v_last_scale = 512ull * seq + (4ull * local + 3) * 4;
        assert(k_last_code + 4 <= vec && v_last_code + 1 <= vec);
        assert(k_last_scale + 4 <= vec && v_last_scale + 4 <= vec);
        if (pos == capacity - 1) assert(7 * layer + vec + v_last_scale + 4 == 8 * layer);
    }
    assert(context_span_fits(capacity - 1, 1, capacity));
    assert(!context_span_fits(capacity, 1, capacity));
    assert(!context_span_fits(8192, 1, TQ_BANK_TOKENS));
    const unsigned heads = 16, dim = 256, stride = capacity / 64, value_end = heads * stride * dim;
    assert(TQ_PART_INDEX(heads - 1, stride - 1, stride) * dim + dim == value_end);
    assert(value_end + TQ_PART_INDEX(2 * heads - 1, stride - 1, stride) + 1 == heads * stride * (dim + 2));
}

static void check_abi_and_draft(void) {
    assert(context_kernel_abi(1, 0, 7));
    assert(!context_kernel_abi(1, 7, 0));
    assert(!context_kernel_abi(1, 0, 3));
    assert(!context_kernel_abi(1, 1, 7));
    assert(context_kernel_abi(0, 7, 0));
    assert(context_kernel_abi(0, 0, 0));
    assert(!context_kernel_abi(0, 0, 7));

    uint32_t pairs = context_draft_pairs(TEXT_CONTEXT_24K, 8192, TEXT_CONTEXT_24K);
    assert(pairs == 16383 && context_span_fits(16381, 2, pairs) && !context_span_fits(16381, 3, pairs));
    pairs = context_draft_pairs(TEXT_CONTEXT_24K, 0, TEXT_CONTEXT_24K);
    assert(pairs == 24575 && context_span_fits(24574, 1, pairs) && !context_span_fits(24575, 1, pairs));
    pairs = context_draft_pairs(TEXT_CONTEXT_20K, 4096, TEXT_CONTEXT_20K);
    assert(pairs == 16383 && context_span_fits(16381, 2, pairs) && !context_span_fits(16381, 3, pairs));
    assert(!context_draft_pairs(8192, 8192, TEXT_CONTEXT_24K));
}

int main(void) {
    check_arena();
    check_banks(TEXT_CONTEXT_16K);
    check_banks(TEXT_CONTEXT_20K);
    check_banks(TEXT_CONTEXT_24K);
    check_abi_and_draft();
    puts("context layout checks passed");
    return 0;
}
