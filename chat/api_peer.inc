// libSceNet SO_ERROR returns a raw Orbis errno, not the extended SCE error code.
#define API_SO_ERROR 0x1007
#define API_NET_ECONNABORTED 53
#define API_NET_ECONNRESET 54

typedef struct {
    int pending, result;
    OrbisNetSocklen_t len;
    int32_t error;
} ApiProbeWarning;

static int api_probe_disconnected(ApiJob* job, ApiProbeWarning* warning) {
    if (job->disconnected) return 1;
    int32_t error = 0;
    OrbisNetSocklen_t len = sizeof(error);
    int r = sceNetGetsockopt(job->fd, API_SOL_SOCKET, API_SO_ERROR, &error, &len);
    if (r == 0 && len == sizeof(error)) {
        // SO_ERROR clears the pending error. Keep it with this job, never with the reusable fd.
        if (error == API_NET_ECONNRESET || error == API_NET_ECONNABORTED) return job->disconnected = 1;
        if (!error) return 0;
    }
    if (!job->probe_reported) {
        job->probe_reported = 1;
        *warning = (ApiProbeWarning){1, r, len, error};
    }
    return 0;
}

static void api_warn_probe(const ApiProbeWarning* warning) {
    if (warning->pending)
        say("api: SO_ERROR probe inconclusive (result 0x%08X, size %u, value 0x%08X)",
            (unsigned)warning->result, (unsigned)warning->len, (unsigned)warning->error);
}

int api_disconnected(void* ctx) {
    ApiProbeWarning warning = {0};
    int disconnected = api_probe_disconnected(ctx, &warning);
    api_warn_probe(&warning);
    return disconnected;
}

// Under the queue lock: once main has taken the job, only main can probe it.
static int api_drop_disconnected_job(ApiJob** slot, int* busy, ApiJob* job, ApiProbeWarning* warning) {
    if (*slot != job || !api_probe_disconnected(job, warning)) return 0;
    *slot = NULL;
    *busy = 0;
    return 1;
}
