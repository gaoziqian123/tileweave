// Block programs on the phone, CPU side.   pick_run <manifest> <library> <out.jsonl> [--samples N] [--target US] [--seed S]
// manifest (tw_pick/phone.py):   call <id> <number of buffers> <loads> <data file>   then per buffer:  buf <bytes> <0: float16 | 1: float32 | 2: int32> <given> <asked>
//                                point <id> <call id> <library>
// data file: the given buffers of load 0, 1, ..; then the right answers of load 0, 1, .. in the type of the buffer, NaN (int32: the lowest number) where anything may stand.
// One line per point: {"id":..,"rc":..,"status":..,"buffers":..,"nmse":[[per asked buffer] per load],"few":..,"many":..,"clock":[..8],"runs":[[reps,ticks,pcycles],..]}
// Exit 10: a point took the DSP process with it.  Started again with the same out file it goes on with the points that have no line; <out>.now names the point that was running.
#include "pick_iface.h"
#include "rpcmem.h"
#include "remote.h"
#include "AEEStdErr.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>
struct Buf { uint32 bytes; int type, given, asked; };
struct Call { std::vector<Buf> bufs; uint32 loads; std::string file; };
struct Point { std::string id, call; };
static double f16(uint16_t h) { int s = h >> 15, e = h >> 10 & 31, m = h & 1023; double v = e == 31 ? (m ? NAN : INFINITY) : e ? ldexp(1024 + m, e - 25) : ldexp(m, -24); return s ? -v : v; }
static double at(const unsigned char *p, int type, size_t i) {
    if (type == 0) { uint16_t h; memcpy(&h, p + 2 * i, 2); return f16(h); }
    if (type == 1) { float f; memcpy(&f, p + 4 * i, 4); return f; }
    int32_t v; memcpy(&v, p + 4 * i, 4); return v == INT32_MIN ? NAN : v;
}
// the rule of tw_pick/bench.py error()
static double error(const unsigned char *g, const unsigned char *w, int type, size_t bytes) {
    size_t n = bytes / (type ? 4 : 2); double e = 0, s = 0, tiny = type ? ldexp(1, -126) : ldexp(1, -14);
    for (size_t i = 0; i < n; ++i) {
        double b = at(w, type, i), a; if (std::isnan(b)) continue;
        a = at(g, type, i); if (!type && a == -65504 && b == -INFINITY) a = b;
        if (std::isnan(a) || std::isinf(a) != std::isinf(b) || (std::isinf(b) && a != b)) return INFINITY;
        if (std::isinf(b) || (fabs(b) < tiny && fabs(a) <= tiny)) continue;
        e += (a - b) * (a - b); s += b * b;
    }
    return s > 0 ? e / s : e;
}
int main(int argc, char **argv) {
    if (argc < 4 || argc % 2) return 2;
    unsigned samples = 9, target = 400, seed = 1, rest = 0;          // rest: ms without work before every point: under a load that does not end the phone lowers the clocks
    for (int i = 4; i < argc; i += 2) { std::string k = argv[i]; unsigned v = atoi(argv[i + 1]); if (k == "--samples") samples = v; else if (k == "--target") target = v; else if (k == "--seed") seed = v; else if (k == "--rest") rest = v; else return 2; }
    std::map<std::string, Call> calls; std::vector<Point> points; Call *now = nullptr;
    FILE *m = fopen(argv[1], "r"); if (!m) return 2; char word[16], a[64], b[64], c[256];
    while (fscanf(m, "%15s", word) == 1) {
        if (!strcmp(word, "call")) { unsigned n, l; if (fscanf(m, "%63s %u %u %255s", a, &n, &l, c) != 4) return 2; now = &calls[a]; now->loads = l; now->file = c; }
        else if (!strcmp(word, "buf")) { Buf x; if (!now || fscanf(m, "%u %d %d %d", &x.bytes, &x.type, &x.given, &x.asked) != 4) return 2; now->bufs.push_back(x); }
        else if (!strcmp(word, "point")) { if (fscanf(m, "%63s %63s %63s", a, b, c) != 3) return 2; if (!strcmp(c, argv[2])) points.push_back({a, b}); }
        else return 2;
    }
    fclose(m);
    size_t most = 0; std::map<std::string, std::pair<size_t, size_t>> size;
    for (auto &p : points) { auto &k = calls.at(p.call); size_t in = 0, out = 0; for (auto &x : k.bufs) { in += x.given ? x.bytes : 0; out += x.asked ? x.bytes : 0; } size[p.call] = {in * k.loads, out * k.loads}; most = std::max(most, (in + out) * k.loads); }
    const size_t head = (64u << 20) + 4096, bytes = head + most;
    rpcmem_init(); auto *slab = (unsigned char *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
    if (!slab || ((uintptr_t)slab & 127)) { printf("pick_run no memory\n"); return 3; }
    memset(slab, 0, bytes); remote_register_buf_attr2(slab, bytes, rpcmem_to_fd(slab), FASTRPC_ATTR_COHERENT | FASTRPC_ATTR_KEEP_MAP | FASTRPC_ATTR_TRY_MAP_STATIC);
    remote_rpc_control_unsigned_module control = {3, 1}; remote_handle64 h = 0; std::string uri = std::string("file:///lib") + argv[2] + ".so?pick_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    int error_ = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &control, sizeof(control)); if (!error_) error_ = pick_iface_open(uri.c_str(), &h);
    if (error_) { printf("pick_open error=%d\n", error_); return 4; }
    int32 w[16] = {0}; error_ = pick_iface_power_on(h, w, 16); int32 s[8] = {0}; if (!error_) error_ = pick_iface_settle(h, 500, s, 8);
    printf("pick_power rc=%d before_core=%d before_hmx=%d settled=%d ms=%d core=%d hmx=%d\n", error_, w[9], w[11], s[0], s[1], s[3], s[4]); fflush(stdout);
    if (error_ || !s[0]) { pick_iface_close(h); return 5; }
    std::map<std::string, unsigned> index; unsigned char id[64]; uint32 count = 1;
    for (uint32 i = 0; i < count; ++i) { if (pick_iface_info(h, i, id, 64, &count)) return 6; index[(const char *)id] = i; }
    // the points of one call follow each other; the calls, and the points of a call, in an order drawn from the seed
    auto draw = [&](unsigned n) { seed = seed * 1103515245u + 12345u; return (seed >> 8) % n; };
    std::map<std::string, std::vector<unsigned>> of; std::vector<std::string> order;
    for (unsigned i = 0; i < points.size(); ++i) { if (!of.count(points[i].call)) order.push_back(points[i].call); of[points[i].call].push_back(i); }
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[draw(i)]);
    std::set<std::string> done; { FILE *g = fopen(argv[3], "r"); int ch; std::string l; while (g && (ch = fgetc(g)) != EOF) if (ch != '\n') l += (char)ch; else { if (l.size() > 7 && l.back() == '}') done.insert(l.substr(7, l.find('"', 7) - 7)); l.clear(); } if (g) fclose(g); }
    FILE *f = fopen(argv[3], "a"); if (!f) return 8;
    const std::string now_file = std::string(argv[3]) + ".now"; auto running = [&](const std::string &x) { FILE *g = fopen(now_file.c_str(), "w"); if (g) { fputs(x.c_str(), g); fclose(g); } };
    if (FILE *g = fopen(now_file.c_str(), "r")) { char x[64] = {0}; if (fscanf(g, "%63s", x) == 1 && !done.count(x)) { fprintf(f, "\n{\"id\":\"%s\",\"rc\":-1,\"status\":0,\"buffers\":0,\"few\":0,\"many\":0,\"nmse\":[],\"clock\":[0,0,0,0,0,0,0,0],\"runs\":[]}\n", x); fflush(f); done.insert(x); } fclose(g); }
    unsigned bad = 0, busy = 0; std::vector<uint64_t> o(32 + 3 * 2 * (samples + 1));
    for (auto &name : order) {
        Call &k = calls.at(name); auto [in, out] = size[name]; std::vector<unsigned char> want(out); std::vector<uint32> desc;
        for (auto &x : k.bufs) { desc.push_back(x.bytes); desc.push_back(x.given); desc.push_back(x.asked); }
        auto &ps = of[name]; size_t left = 0; for (unsigned i : ps) left += !done.count(points[i].id); if (!left) continue;
        for (size_t i = ps.size(); i > 1; --i) std::swap(ps[i - 1], ps[draw(i)]);
        FILE *d = fopen(k.file.c_str(), "rb"); if (!d || fread(slab + head, 1, in, d) != in || fread(want.data(), 1, out, d) != out) { printf("pick_run data %s\n", k.file.c_str()); return 9; } fclose(d);
        for (unsigned i : ps) {
            if (done.count(points[i].id)) continue; running(points[i].id);
            int rc = 0; if (!index.count(points[i].id)) { printf("pick_run unknown %s\n", points[i].id.c_str()); return 7; }
            memset(slab + head + in, 0x7F, out);
            if (rest) usleep(rest * 1000);
            for (int t = 0; t < 3; ++t) {       // VTCM held by another client: the program was not entered; wait and try again
                rc = pick_iface_run(h, slab, (int)bytes, index[points[i].id], k.loads, desc.data(), (int)desc.size(), samples, target, (uint64 *)o.data(), (int)o.size());
                if (!(rc == AEE_ENOMEMORY || (unsigned)rc == 0x80000402u) || busy >= 4) break;
                ++busy; printf("pick_busy %s rc=%d\n", points[i].id.c_str(), rc); fflush(stdout); sleep(5 * (t + 1));
            }
            bad += rc || (int64_t)o[1];
            fprintf(f, "{\"id\":\"%s\",\"rc\":%d,\"status\":%lld,\"buffers\":%llu,\"few\":%llu,\"many\":%llu,\"nmse\":[", points[i].id.c_str(), rc, (long long)o[1], (unsigned long long)o[5], (unsigned long long)o[2], (unsigned long long)o[3]);
            const unsigned char *g = slab + head + in, *r = want.data();
            for (uint32 l = 0; !rc && l < k.loads; ++l) { fprintf(f, l ? ",[" : "["); bool first = true; for (auto &x : k.bufs) if (x.asked) { double e = error(g, r, x.type, x.bytes); fprintf(f, std::isfinite(e) ? "%s%.3e" : "%s1e999", first ? "" : ",", e); first = false; g += x.bytes; r += x.bytes; } fprintf(f, "]"); }
            fprintf(f, "],\"clock\":["); for (int q = 8; q < 16; ++q) fprintf(f, "%s%u", q > 8 ? "," : "", (unsigned)o[q]);
            fprintf(f, "],\"runs\":["); for (uint64_t q = 0; !rc && q < o[4]; ++q) { const uint64_t *p = &o[32 + 3 * q]; fprintf(f, "%s[%llu,%llu,%llu]", q ? "," : "", (unsigned long long)p[0], (unsigned long long)p[1], (unsigned long long)p[2]); }
            fprintf(f, "]}\n"); fflush(f);
            if (rc) { printf("pick_point %s rc=%d\n", points[i].id.c_str(), rc); fflush(stdout); if (rc != AEE_ENOMEMORY) { fclose(f); return 10; } }      // the DSP process is gone: the caller starts again
        }
    }
    fclose(f); pick_iface_close(h); remote_register_buf(slab, bytes, -1); rpcmem_free(slab); rpcmem_deinit();
    printf("pick_done points=%zu bad=%u\n", points.size(), bad); return bad ? 11 : 0;
}
