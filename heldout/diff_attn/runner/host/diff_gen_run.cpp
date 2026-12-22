// ARM runner of the held-out differential-attention probe (libdiff_gen_skel.so, entry diff_attn).
//
//   diff_gen_run --tokens T --heads H --lam L --input inputs.bin --output-dir DIR [--warmup 3] [--samples 20]
//
// inputs.bin = Q1 Q2 K1 K2 V mask as raw fp16, each region exactly as in the slab without padding
// (sizes from diff_wire.h).  Stale-output guard as the Mamba-2 generated probe runner: before EVERY call the
// output region is refilled with 0xff (NaN); after every call a 64-bit FNV-1a hash of the output is taken and all
// calls must agree; inputs must be unchanged and the canary intact.  Timing = DSP HAP time around the entry.
// Outputs: DIR/diff_gen.out.f32, DIR/run.json.  Exit: 0 PASS, 1 RPC, 2 usage, 3 file, 4 slab checks, 20+N status.
#include "diff_wire.h"
#include "diff_gen_iface.h"
#include "remote.h"
#include "rpcmem.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
const char *kUri = "file:///libdiff_gen_skel.so?diff_gen_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
const size_t kCanary = 128;

uint64_t fnv1a64(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
unsigned parse(const char *s, unsigned max) {
    char *end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (!*s || *end || v > max) { std::fprintf(stderr, "bad number %s\n", s); std::exit(2); }
    return (unsigned)v;
}
bool write_file(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    return std::fclose(f) == 0 && ok;
}
std::string hex64(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "%016llx", (unsigned long long)v);
    return b;
}
}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string input, outdir;
    unsigned tokens = 0, heads = 12, warmup = 3, samples = 20;
    float lam = 0.8f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--tokens") tokens = parse(next(), 1024);
        else if (a == "--heads") heads = parse(next(), 64);
        else if (a == "--lam") lam = std::strtof(next(), nullptr);
        else if (a == "--input") input = next();
        else if (a == "--output-dir") outdir = next();
        else if (a == "--warmup") warmup = parse(next(), 100);
        else if (a == "--samples") samples = parse(next(), 1000);
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    diff_slab_offsets off;
    if (!tokens || outdir.empty() || input.empty() || !samples || diff_slab_build(tokens, heads, &off) != DIFF_OK) {
        std::fprintf(stderr, "usage: diff_gen_run --tokens T [--heads 12] [--lam 0.8] --input FILE --output-dir DIR "
                             "[--warmup 3] [--samples 20]\n");
        return 2;
    }
    const size_t qk = (size_t)heads * tokens * DIFF_D * 2u, vb = (size_t)heads * tokens * DIFF_DV * 2u,
                 mb = (size_t)tokens * tokens * 2u;
    const size_t parts[6][2] = {{off.q1, qk}, {off.q2, qk}, {off.k1, qk}, {off.k2, qk}, {off.v, vb}, {off.mask, mb}};
    size_t in_bytes = 0;
    for (auto &p : parts) in_bytes += p[1];
    std::vector<unsigned char> raw(in_bytes);
    {
        FILE *f = std::fopen(input.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", input.c_str()); return 3; }
        size_t got = std::fread(raw.data(), 1, raw.size(), f);
        int extra = std::fgetc(f);
        std::fclose(f);
        if (got != raw.size() || extra != EOF) { std::fprintf(stderr, "input size mismatch: expected %zu\n", raw.size()); return 3; }
    }
    std::printf("DIFF_GEN_RUN T=%u H=%u lam=%.9g warmup=%u samples=%u input=%s slab_bytes=%zu\n", tokens, heads, (double)lam,
                warmup, samples, input.c_str(), off.bytes);
    remote_rpc_control_unsigned_module ctl = {3, 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl));
    if (rc) { std::printf("ERROR unsigned_module rc=0x%08x\n", (unsigned)rc); return 1; }
    remote_handle64 h = 0;
    rc = diff_gen_iface_open(kUri, &h);
    std::printf("OPEN rc=0x%08x\n", (unsigned)rc);
    if (rc) return 1;
    unsigned char *slab = (unsigned char *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(off.bytes + kCanary));
    if (!slab) { std::printf("ERROR rpcmem_alloc\n"); diff_gen_iface_close(h); return 1; }
    std::memset(slab, 0, off.bytes);
    std::memset(slab + off.bytes, 0xa5, kCanary);
    remote_register_buf_attr2(slab, (int)(off.bytes + kCanary), rpcmem_to_fd(slab),
                              FASTRPC_ATTR_COHERENT | FASTRPC_ATTR_KEEP_MAP | FASTRPC_ATTR_TRY_MAP_STATIC);
    size_t at = 0;
    for (auto &p : parts) { std::memcpy(slab + p[0], raw.data() + at, p[1]); at += p[1]; }
    std::vector<unsigned char> before(slab, slab + off.out);
    std::vector<double> times;
    std::vector<uint64_t> hashes;
    int exit_code = 0;
    uint32 vtcm = 0;
    auto call = [&](bool record) -> bool {
        int32 status = -1;
        uint64 us = 0;
        std::memset(slab + off.out, 0xff, off.bytes - off.out);
        int err = diff_gen_iface_prefill(h, slab, (int)off.bytes, tokens, heads, lam, &status, &us, &vtcm);
        if (err) { std::printf("RPC_ERROR rc=0x%08x\n", (unsigned)err); exit_code = 1; return false; }
        if (status != DIFF_OK) { std::printf("STATUS code=%d\n", status); exit_code = 20 + status; return false; }
        hashes.push_back(fnv1a64(slab + off.out, off.bytes - off.out));
        if (record) times.push_back((double)us);
        return true;
    };
    bool ok = true;
    for (unsigned w = 0; ok && w < warmup; ++w) ok = call(false);
    for (unsigned s = 0; ok && s < samples; ++s) ok = call(true);
    diff_gen_iface_close(h);
    if (!ok) { std::printf("RESULT FAIL exit=%d\n", exit_code); return exit_code; }
    size_t mismatch = 0;
    for (auto v : hashes) mismatch += v != hashes[0];
    bool canary = true;
    for (size_t i = 0; i < kCanary; ++i) canary &= slab[off.bytes + i] == 0xa5;
    const bool unchanged = !std::memcmp(slab, before.data(), before.size());
    size_t bad = 0;
    const float *o = (const float *)(slab + off.out);
    for (size_t i = 0; i < (off.bytes - off.out) / 4; ++i) bad += !std::isfinite(o[i]);
    if (!write_file(outdir + "/diff_gen.out.f32", slab + off.out, off.bytes - off.out)) { std::printf("ERROR write\n"); return 3; }
    std::vector<double> t = times;
    std::sort(t.begin(), t.end());
    const double median = t.size() % 2 ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
    for (size_t i = 0; i < times.size(); ++i) std::printf("SAMPLE index=%zu dsp_us=%.0f\n", i, times[i]);
    std::printf("BENCH median_us=%.1f min_us=%.0f max_us=%.0f samples=%zu\n", median, t.front(), t.back(), t.size());
    std::printf("CHECK canary=%d inputs_unchanged=%d nonfinite=%zu calls=%zu hash_mismatch=%zu hash=%s\n", canary, unchanged,
                bad, hashes.size(), mismatch, hex64(hashes[0]).c_str());
    std::string js = "{\n \"tokens\": " + std::to_string(tokens) + ", \"heads\": " + std::to_string(heads) +
        ", \"lam\": " + std::to_string(lam) + ", \"warmup\": " + std::to_string(warmup) + ", \"samples\": " +
        std::to_string(samples) + ", \"vtcm_bytes\": " + std::to_string(vtcm) + ", \"input\": \"" + input + "\"" +
        ",\n \"timing\": \"HAP_perf_get_time_us around the entry call on the DSP; excludes RPC\"" +
        ",\n \"median_us\": " + std::to_string(median) + ", \"min_us\": " + std::to_string(t.front()) +
        ", \"canary\": " + (canary ? "true" : "false") + ", \"inputs_unchanged\": " + (unchanged ? "true" : "false") +
        ", \"nonfinite\": " + std::to_string(bad) + ", \"hash_mismatch\": " + std::to_string(mismatch) +
        ", \"fnv1a64\": \"" + hex64(hashes[0]) + "\", \"samples_us\": [";
    for (size_t i = 0; i < times.size(); ++i) js += (i ? ", " : "") + std::to_string((long long)times[i]);
    js += "]\n}\n";
    write_file(outdir + "/run.json", js.data(), js.size());
    remote_register_buf(slab, (int)(off.bytes + kCanary), -1);
    rpcmem_free(slab);
    const bool pass = canary && unchanged && mismatch == 0;
    std::printf("RESULT %s vtcm_bytes=%u\n", pass ? "PASS_TRANSPORT_AND_SLAB_CHECKS" : "FAIL_SLAB_CHECKS", vtcm);
    return pass ? 0 : 4;
}
