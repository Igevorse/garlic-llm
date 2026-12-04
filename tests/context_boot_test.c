/* Linux host test of the PS4 engine's startup layouts. From the repository root with OpenOrbis headers:
   cc -std=gnu99 -ffunction-sections -fdata-sections -idirafter "$OO/include" tests/context_boot_test.c \
      -Wl,--gc-sections,--wrap=open,--wrap=lseek,--wrap=read -lm -o context_boot_test */
#define _GNU_SOURCE
#include "../chat/engine.c"

#include <assert.h>
#include <sys/mman.h>

static int weights_fd = -1, flex_calls, flex_fails, flex_releases, missing_nemotron, custom_mtp;
static void* flex_address;
int __real_open(const char* path, int flags, ...);
off_t __real_lseek(int fd, off_t offset, int whence);
ssize_t __real_read(int fd, void* buf, size_t count);

int __wrap_open(const char* path, int flags, ...) {
    if (!strcmp(path, "chat/assets/mtp.idx")) path = "chat/assets_9b/mtp.idx";   // package overlay
    // The packed indexes are real; the size checks don't need multi-GiB weights on the host.
    if (!strncmp(path, "/app0/models/", 13)) {
        errno = ENOENT;
        return -1;
    }
    if ((!strncmp(path, "/data/", 6) && strstr(path, ".bin") &&
         !(missing_nemotron && strstr(path, "nemotron-3.5-asr"))) ||
        (custom_mtp && !strcmp(path, "/fixtures/custom/qwen3.5-9b-mtp.bin"))) {
        weights_fd = __real_open("/dev/null", flags);
        return weights_fd;
    }
    weights_fd = -1;
    return __real_open(path, flags);
}

off_t __wrap_lseek(int fd, off_t offset, int whence) {
    if (fd == weights_fd && whence == SEEK_END) return (off_t)(UINT64_C(5) << 30);
    return __real_lseek(fd, offset, whence);
}

ssize_t __wrap_read(int fd, void* buf, size_t count) {
    if (fd == weights_fd) return (ssize_t)count;  // leave the mock model arena untouched
    return __real_read(fd, buf, count);
}

int32_t sceKernelMapFlexibleMemory(void** addr, size_t size, int32_t prot, int flags) {
    (void)prot;
    (void)flags;
    assert(size >= 338u << 20 && size <= 340u << 20 && !flex_address);
    flex_calls++;
    if (flex_fails) return -1;
    flex_address = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    assert(flex_address != MAP_FAILED);
    *addr = flex_address;
    return 0;
}

int32_t sceKernelDebugOutText(int32_t channel, const char* text, ...) {
    (void)channel;
    (void)text;
    return 0;
}

int32_t sceKernelMunmap(void* addr, size_t size) {
    assert(addr == flex_address && size >= 338u << 20 && size <= 340u << 20);
    assert(!munmap(addr, size));
    flex_address = NULL;
    flex_releases++;
    return 0;
}

void say(const char* fmt, ...) { (void)fmt; }

int32_t sceGnmSubmitCommandBuffers(uint32_t count, void* dcb[], uint32_t* db, void* ccb[], uint32_t* cb) {
    (void)count; (void)dcb; (void)db; (void)ccb; (void)cb;
    assert(!"layout and preload checks must not submit GPU work");
    return -1;
}

int32_t sceGnmSubmitDone(void) { return 0; }
uint64_t sceKernelReadTsc(void) { return 0; }
int32_t sceKernelUsleep(uint32_t us) { (void)us; return 0; }

static void check_command_bounds(void) {
    uint32_t dcb[9] = {[8] = 123}, label = 0;
    uint64_t stamps[2];
    uint8_t arguments[65] = {[64] = 42};
    Engine e = {.dcb = dcb, .ndw = 8, .dcb_cap = 8, .kargs = arguments, .kargs_used = 60, .kargs_cap = 64,
                .stamps = stamps, .label = &label};
    assert(!args(&e, "u", 1u) && arguments[64] == 42);
    assert(submit_go(&e) < 0 && dcb[8] == 123 && strstr(e.error, "command buffer overflow"));
}

static void init_layout(Engine* e, const char* model, const char* kernels, uint32_t rows, uint64_t size) {
    e->mem = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    assert(e->mem != MAP_FAILED);
    e->mem_size = size;
    e->pf_rows = rows;
    e->t3.fd = -1;
    e->next = DCB_BYTES + KARGS_BYTES + 512;
    assert(!load_index(e, model) && !load_kernels(e, kernels) && gpu_alloc(e, 1024));
    e->boot_layout_mark = e->next;
    e->conv_n = 2ull * e->n_kh * e->dk + (uint64_t)e->n_vh * e->dv;
    e->state_bytes = (uint64_t)e->n_vh * e->dk * e->dv * 4;
    e->kc = calloc(e->n_layers, sizeof(uint64_t));
    e->vc = calloc(e->n_layers, sizeof(uint64_t));
    assert(e->kc && e->vc);
}

static void check_late_startup(Engine* e, uint64_t required, uint64_t legacy_end, uint32_t window) {
    static const char* const failures[] = {"T3 startup", "full dictation", "thinking workspace", "spoken reply", "MTP startup"};
    for (unsigned i = 0; i < sizeof(failures) / sizeof(*failures); i++) {
        e->t3.ready = e->asr.ready = e->s3.loaded = 1;
        e->t3.pf_scratch = e->model;
        e->asr.max_frames = ASR_MAX_FRAMES;
        e->asr.ws_begin = e->model;
        e->asr.ws_end = e->model + (55u << 20);
        assert(!engine_startup_issue(e, 1, 1) && e->ctx_limit == window);
        switch (i) {
        case 0: e->t3.ready = 0; break;
        case 1: e->asr.max_frames--; break;
        case 2: e->asr.ws_end = e->asr.ws_begin; break;
        }
        const char* reason = engine_startup_issue(e, i != 3, i != 4);
        assert(reason && strstr(reason, failures[i]));
        int released = flex_releases;
        if (i == 0) {
            e->gpu_pending = 1;
            assert(engine_startup_fallback(e, reason, NULL, NULL) < 0 && flex_releases == released);
            e->gpu_pending = 0;
        }
        assert(!engine_startup_fallback(e, reason, NULL, NULL));
        assert(flex_releases == released + 1 && e->next == legacy_end && !e->asr.ready && !e->s3.loaded);
        assert(e->ctx_limit == TEXT_CONTEXT_16K && !e->tq_tail_k[3] && e->tq_part_stride == 256 && e->context_reason == reason);
        uint64_t loan;
        assert(engine_kv_lend(e, &loan) && loan == (UINT64_C(965) << 20) / 10 && e->ctx_limit == TQ_BANK_TOKENS);
        engine_kv_return(e);
        assert(e->ctx_limit == TEXT_CONTEXT_16K && !engine_startup_issue(e, 0, 0));
        if (i + 1 < sizeof(failures) / sizeof(*failures)) {
            e->next = e->boot_layout_mark;
            assert(!reserve_context_layout(e, "chat/assets", required, ASR_PARAKEET));
        }
    }
}

static void check_9b(uint32_t rows, uint64_t arena_size) {
    Engine e = {.neo = rows == 64};
    uint32_t window = e.neo ? TEXT_CONTEXT_24K : TEXT_CONTEXT_20K;
    init_layout(&e, "chat/assets_9b", "chat/assets_9b", rows, arena_size);
    assert(e.tq && e.tq_banked);
    uint64_t mark = e.next;
    e.max_seq = TEXT_CONTEXT_16K;
    assert(!model_layout(&e));
    uint64_t legacy_end = e.next;
    assert(e.tq_part_stride == 256 && e.kv_split == (UINT64_C(965) << 20) / 10);
    e.next = mark;
    e.max_seq = window;
    assert(!model_layout(&e));
    assert(e.tq_part_stride == (e.neo ? 384 : 320) && e.kv_split == (e.neo ? 132u : 99u) << 20 && e.lend_ctx == 8192);
    assert(e.kv_hi == e.kc[3] + e.tq_split);
    assert(e.tq_tail_k[3] == e.kv_hi + (66u << 20));
    assert(e.tq_tail_k[31] + (e.neo ? 66u : 33u) * (1u << 17) == e.kv_hi + e.kv_split);
    uint64_t extended_delta = e.next - legacy_end;
    assert(extended_delta == (e.neo ? UINT64_C(41435136) : UINT64_C(4726784)));
    uint64_t required = e.next;
    uint64_t t3 = boot_weight_size("chat/assets", "t3", "PT3I", 152, 64, 128, 1);
    Spec draft = {0};
    uint64_t draft_bytes;
    assert(!spec_read_index(&e, &draft, "chat/assets") && !spec_layout(&e, &draft, 0, t3, &draft_bytes));
    assert(draft.tail_k == draft.kc + (33u << 19));
    assert(draft.E - draft.tail_k == (e.neo ? 66u : 33u) * (1u << 17));
    assert(t3 && !t3_layout(&e, NULL, t3, &required));
    assert(!asr_layout(&e, NULL, ASR_PARAKEET, 0, ASR_MAX_FRAMES, &required));
    required += CONTEXT_ARENA_GUARD;
    assert(required < arena_size);

    e.mem_size = required - 1;
    flex_calls = 0;
    e.next = mark;
    assert(!reserve_context_layout(&e, "chat/assets", e.mem_size, ASR_PARAKEET) &&
           e.ctx_limit == 16384 && e.tq_part_stride == 256 && !flex_calls);
    assert(strstr(e.context_reason, "reserved arena"));

    e.mem_size = required;
    e.next = mark;
    assert(!reserve_context_layout(&e, "chat/assets", required - 1, ASR_PARAKEET) && e.ctx_limit == 16384 && !flex_calls);
    assert(strstr(e.context_reason, "diagnostic ceiling"));

    e.next = mark;
    flex_fails = 1;
    assert(!reserve_context_layout(&e, "chat/assets", required, ASR_PARAKEET) &&
           e.ctx_limit == 16384 && flex_calls == 1 && !e.asr_boot_model);
    assert(strstr(e.context_reason, "flexible ASR"));

    e.next = mark;
    flex_fails = 0;
    assert(!reserve_context_layout(&e, "chat/assets", required, ASR_PARAKEET) &&
           e.ctx_limit == window && e.tq_part_stride == window / 64 && flex_calls == 2 && e.asr_boot_model);
    assert(strstr(e.context_reason, "fits"));
    uint64_t bytes;
    assert(engine_kv_lend(&e, &bytes) == e.kv_hi && bytes == e.kv_split && e.ctx_limit == 8192);
    engine_kv_return(&e);
    assert(e.ctx_limit == window);
    e.s3.loaded = 1;
    engine_kv_will_write(&e, 8192);
    assert(e.s3.loaded);
    engine_kv_will_write(&e, 8193);
    assert(!e.s3.loaded);
    assert(!s3g_init(&e, "chat/assets") && e.s3.nvoice == 4);
    uint64_t loan = engine_kv_lend(&e, &bytes);
    assert(loan && !s3g_load(&e, loan, bytes, e.model, 55u << 20) && e.s3.loaded);
    e.gpu_pending = 1;
    assert(s3g_prepare(&e) < 0 && e.s3.loaded);
    engine_kv_return(&e);
    assert(e.ctx_limit == TQ_BANK_TOKENS);
    e.gpu_pending = 0;
    engine_kv_return(&e);
    assert(e.ctx_limit == window);
    e.gpu_pending = 1;
    assert(!engine_kv_lend(&e, &bytes) && !bytes && e.ctx_limit == window);
    e.gpu_pending = 0;
    s3g_voice(&e, "ar");
    assert(e.s3.ptok == e.s3.voice[2].ptok && !strcmp(e.s3.voice[2].lang, "ar"));
    s3g_voice(&e, "ja");
    assert(e.s3.ptok == e.s3.voice[3].ptok && !strcmp(e.s3.voice[3].lang, "ja"));
    check_late_startup(&e, required, legacy_end, window);

    e.mem_size = arena_size;
    e.next = mark;
    eng_mtp_dir = "/fixtures/custom";
    assert(!reserve_context_layout(&e, "chat/assets", arena_size, ASR_PARAKEET));
    assert(e.ctx_limit == TEXT_CONTEXT_16K && !e.asr_boot_model && strstr(e.context_reason, "MTP"));
    custom_mtp = 1;
    e.next = mark;
    assert(!reserve_context_layout(&e, "chat/assets", arena_size, ASR_PARAKEET));
    assert(e.ctx_limit == window && e.asr_boot_model);
    assert(!asr_discard(&e));
    custom_mtp = 0;
    eng_mtp_dir = NULL;

    e.next = mark;
    assert(!reserve_context_layout(&e, "chat/assets", arena_size, ASR_NEMOTRON));
    assert(e.ctx_limit == window && e.asr_boot_model);
    assert(!t3_layout(&e, NULL, t3, &e.next));
    assert(!asr_init(&e, "chat/assets", ASR_NEMOTRON, 10));
    assert(e.asr.ready && e.asr.max_frames == ASR_MAX_FRAMES && e.asr.prompt == 10 && !e.asr.pe && e.asr.pbias);
    assert(e.asr.ws_begin < e.asr.mel_in && e.asr.mel_in < e.asr.ws_end && !e.asr_boot_model);
    assert(!asr_discard(&e));
    missing_nemotron = 1;
    e.next = mark;
    assert(!reserve_context_layout(&e, "chat/assets", arena_size, ASR_NEMOTRON));
    assert(e.ctx_limit == window && e.asr_boot_model);
    assert(!t3_layout(&e, NULL, t3, &e.next));
    uint64_t reservation = e.asr_boot_model;
    int allocations = flex_calls, releases = flex_releases;
    flex_fails = 1;   // the reserved mapping is the only one available
    assert(asr_init(&e, "chat/assets", ASR_NEMOTRON, 10) == -1);
    assert(e.asr_boot_model == reservation && flex_releases == releases);
    assert(!asr_init(&e, "chat/assets", ASR_PARAKEET, 0));
    assert(e.asr.model == reservation && flex_calls == allocations && !e.asr_boot_model);
    assert(e.asr.ready && e.asr.max_frames == ASR_MAX_FRAMES && e.asr.pe && !e.asr.pbias);
    assert(!asr_discard(&e));
    assert(flex_releases == releases + 1);
    flex_fails = 0;
    missing_nemotron = 0;
    printf("9B, %u prefill rows: %llu MiB arena; %u tokens add %llu bytes; full Parakeet layout plus guard needs %llu bytes\n",
           rows, (unsigned long long)(arena_size >> 20), window, (unsigned long long)extended_delta,
           (unsigned long long)required);
    e.next = mark;
    e.tq = 0;
    e.max_seq = TQ_BANK_TOKENS;
    assert(!reserve_context_layout(&e, "chat/assets", arena_size, ASR_PARAKEET));
    assert(e.ctx_limit == 8192 && e.lend_ctx == 4096 && !e.asr_boot_model);
    free(e.kc); free(e.vc); free(e.layer_base); free(e.t);
    assert(!munmap(e.mem, arena_size));
}

int main(void) {
    check_command_bounds();
    check_9b(64, UINT64_C(4704) << 20);
    check_9b(32, UINT64_C(4512) << 20);
    Engine e = {0};
    uint64_t size = UINT64_C(4608) << 20;
    init_layout(&e, "chat/assets_4b", "chat/assets", 32, size);
    assert(!e.tq_banked);
    uint64_t mark = e.next;
    e.max_seq = e.tq && e.tq16 ? TEXT_CONTEXT_16K : TQ_BANK_TOKENS;
    uint32_t legacy = e.max_seq;
    assert(!model_layout(&e) && e.ctx_limit == legacy);
    e.next = mark;
    e.tq = 0;
    e.max_seq = TQ_BANK_TOKENS;
    assert(!model_layout(&e) && e.ctx_limit == 8192 && e.lend_ctx == 4096);
    free(e.kc); free(e.vc); free(e.layer_base); free(e.t);
    assert(!munmap(e.mem, size));
    puts("production startup layout checks passed");
    return 0;
}
