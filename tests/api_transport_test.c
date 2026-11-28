// Host test for the production Orbis probe and queued-job withdrawal, with a POSIX TCP loopback shim.
// Build: cc -std=gnu11 -Wall -Wextra -I chat tests/api_transport_test.c -o api_transport_test
#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "api.h"

typedef uint32_t OrbisNetSocklen_t;
#define API_SOL_SOCKET 0xffff
static int real_socket, orbis_error, probe_result, short_result, probes, logs;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static void say(const char* fmt, ...) {
    (void)fmt;
    logs++;
}

static int sceNetGetsockopt(int fd, int level, int name, void* value, OrbisNetSocklen_t* len) {
    CHECK(level == API_SOL_SOCKET && name == 0x1007 && *len == sizeof(int32_t));
    probes++;
    if (real_socket) {
        int error;
        socklen_t size = sizeof(error);
        CHECK(getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) == 0);
        CHECK(size == sizeof(error));
        CHECK(!error || error == ECONNRESET || error == ECONNABORTED);
        *(int32_t*)value = error == ECONNRESET ? 54 : error == ECONNABORTED ? 53 : 0;
        return 0;
    }
    *(int32_t*)value = orbis_error;
    orbis_error = 0;
    if (short_result) *len = 1;
    return probe_result;
}

#include "api_peer.inc"

static void test_probe(void) {
    ApiJob job = {.fd = 3};
    CHECK(!api_disconnected(&job) && !logs);
    static const int inconclusive[] = {4, 35, 51, 60, (int32_t)0x80410136u};
    for (size_t i = 0; i < sizeof(inconclusive) / sizeof(*inconclusive); i++) {
        orbis_error = inconclusive[i];
        CHECK(!api_disconnected(&job));
    }
    CHECK(logs == 1);
    probe_result = -1;
    orbis_error = 54;
    CHECK(!api_disconnected(&job));
    probe_result = 0;
    short_result = 1;
    orbis_error = 54;
    CHECK(!api_disconnected(&job));
    short_result = 0;
    orbis_error = 54;
    CHECK(api_disconnected(&job) && orbis_error == 0);
    int calls = probes;
    CHECK(api_disconnected(&job) && probes == calls);
    ApiJob next = {.fd = 3};
    CHECK(!api_disconnected(&next) && probes == calls + 1);
    orbis_error = 53;
    CHECK(api_disconnected(&next));
}

static void test_queue(void) {
    ApiJob job = {.fd = 3};
    ApiJob* slot = &job;
    int busy = 1;
    ApiProbeWarning warning = {0};
    probe_result = -1;
    int old_logs = logs;
    CHECK(!api_drop_disconnected_job(&slot, &busy, &job, &warning) && slot == &job && busy);
    CHECK(warning.pending && logs == old_logs);
    api_warn_probe(&warning);  // the listener reports only after releasing the queue lock
    CHECK(logs == old_logs + 1);
    probe_result = 0;
    orbis_error = 54;
    CHECK(api_drop_disconnected_job(&slot, &busy, &job, &warning));
    CHECK(!slot && !busy && !job.done && job.disconnected);

    // Main wins the queue lock and takes the next job. The listener must not consume its pending error.
    ApiJob taken = {.fd = 3};
    busy = 1;
    orbis_error = 54;
    int calls = probes;
    CHECK(!api_drop_disconnected_job(&slot, &busy, &taken, &warning) && busy && probes == calls);
    CHECK(api_disconnected(&taken) && !taken.done && busy);

    ApiJob next = {.fd = 3};
    slot = &next;
    CHECK(!api_drop_disconnected_job(&slot, &busy, &taken, &warning) && slot == &next && busy);
    CHECK(!api_drop_disconnected_job(&slot, &busy, &next, &warning) && slot == &next && busy);
}

static void tcp_pair(int* server, int* client) {
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(listener >= 0);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t size = sizeof(addr);
    CHECK(bind(listener, (const struct sockaddr*)&addr, size) == 0);
    CHECK(getsockname(listener, (struct sockaddr*)&addr, &size) == 0);
    CHECK(listen(listener, 1) == 0);
    *client = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(*client >= 0 && connect(*client, (const struct sockaddr*)&addr, size) == 0);
    *server = accept(listener, NULL, NULL);
    CHECK(*server >= 0 && close(listener) == 0);
}

static void wait_readable(int fd) {
    struct pollfd event = {.fd = fd, .events = POLLIN};
    CHECK(poll(&event, 1, 2000) == 1);
}

static void test_loopback(void) {
    int server, client;
    real_socket = 1;
    tcp_pair(&server, &client);
    ApiJob live = {.fd = server};
    char ch;
    CHECK(!api_disconnected(&live));  // Live connection without pending data.
    CHECK(shutdown(client, SHUT_WR) == 0);
    wait_readable(server);
    CHECK(recv(server, &ch, 1, 0) == 0 && !api_disconnected(&live));
    CHECK(send(server, "reply", 5, 0) == 5);
    wait_readable(client);  // The client has not read anything yet.
    CHECK(!api_disconnected(&live));
    char reply[5];
    CHECK(recv(client, reply, sizeof(reply), MSG_WAITALL) == sizeof(reply));
    CHECK(!memcmp(reply, "reply", sizeof(reply)));
    CHECK(close(client) == 0 && close(server) == 0);

    tcp_pair(&server, &client);
    ApiJob reset = {.fd = server};
    CHECK(!api_disconnected(&reset));
    struct linger abortive = {.l_onoff = 1, .l_linger = 0};
    CHECK(setsockopt(client, SOL_SOCKET, SO_LINGER, &abortive, sizeof(abortive)) == 0);
    CHECK(close(client) == 0);
    wait_readable(server);
    CHECK(api_disconnected(&reset) && api_disconnected(&reset));
    int error;
    socklen_t size = sizeof(error);
    CHECK(getsockopt(server, SOL_SOCKET, SO_ERROR, &error, &size) == 0 && !error);
    CHECK(close(server) == 0);
}

int main(void) {
    test_probe();
    test_queue();
    test_loopback();
    puts("API transport checks passed");
    return 0;
}
