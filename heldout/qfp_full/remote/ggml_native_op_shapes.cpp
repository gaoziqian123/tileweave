// ggml_native_op: run one op through the unmodified llama.cpp ggml-hexagon backend
// (HTP0 session, upstream libggml-htp-v81.so skel) and time it.
//
// usage: ggml_native_op <op> <indir> <outdir> [--warmup N] [--samples N] [--w-plain] [--tag S]
//   op: gemm_prefill gemm_decode fa_prefill fa_decode gdn_prefill gdn_decode
//   indir: raw inputs from tools/extract_inputs.py (<role>.bin)
//
// Timing reported per sample:
//   wall_us : host steady_clock around ggml_backend_graph_compute + ggml_backend_synchronize
//             (includes host opbatch build, dspqueue round trip, DSP batch-level D-cache
//              flush/invalidate, op execution, response).
//   op_us   : DSP-side per-op time reported by the upstream profiler (GGML_HEXAGON_PROFILE=1):
//             HAP qtimer around proc_op_req() in htp/main.c (op dispatch + compute on the
//             DSP; excludes RPC and the batch-level cache maintenance).
//   batch_us: DSP-side OPBATCH time (whole batch incl. cache flush).
// The op_us/batch_us values are parsed from the backend's own log lines through ggml_log_set;
// no backend source is modified.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-hexagon.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<double> g_op_us, g_batch_us, g_op_mhz;
static std::string g_last_profile_line;
static bool g_capture = false;

static void log_cb(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    (void) level;
    fputs(text, stderr);
    const char * p = strstr(text, "profile-op ");
    if (!p || !g_capture) return;
    const char * u = strstr(p, "|usec ");
    if (!u) return;
    unsigned usec = 0; unsigned long long cyc = 0, start = 0; float mhz = 0;
    if (sscanf(u, "|usec %u cycles %llu start %llu mhz %f", &usec, &cyc, &start, &mhz) < 1) return;
    if (strncmp(p + 11, "OPBATCH", 7) == 0) {
        g_batch_us.push_back(usec);
    } else {
        g_op_us.push_back(usec);
        g_op_mhz.push_back(mhz);
        g_last_profile_line = text;
    }
}

static std::vector<char> read_file(const std::string & path, size_t expect) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(3); }
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() != expect) { fprintf(stderr, "%s: size %zu != %zu\n", path.c_str(), b.size(), expect); exit(3); }
    return b;
}

struct input { ggml_tensor * t; std::string role; };

static double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double vmin(const std::vector<double> & v) { return v.empty() ? NAN : *std::min_element(v.begin(), v.end()); }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s op indir outdir [--warmup N] [--samples N] [--w-plain] [--tag S]\n", argv[0]); return 2; }
    std::string op = argv[1], indir = argv[2], outdir = argv[3], tag = "run";
    int warmup = 3, samples = 20; bool w_plain = false;
    std::vector<int64_t> dims;   // sweep driver: shapes from --dims
    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--samples" && i + 1 < argc) samples = atoi(argv[++i]);
        else if (a == "--w-plain") w_plain = true;
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--dims" && i + 1 < argc) { char * p = argv[++i]; while (*p) { dims.push_back(strtoll(p, &p, 10)); if (*p == ',') p++; } }
        else { fprintf(stderr, "bad arg %s\n", a.c_str()); return 2; }
    }
    ggml_log_set(log_cb, nullptr);

    ggml_backend_reg_t reg = ggml_backend_hexagon_reg();
    if (!reg || ggml_backend_reg_dev_count(reg) < 1) { fprintf(stderr, "no hexagon device\n"); return 4; }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) { fprintf(stderr, "backend init failed\n"); return 4; }
    printf("DEVICE name=%s desc=%s backend=%s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), ggml_backend_name(be));

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);   // weight-like tensors (GEMM W) -> WEIGHTS-usage buffer
    ggml_context * ctx   = ggml_init(ip);   // activations + result
    std::vector<input> ins;
    ggml_tensor * res = nullptr;
    auto in_t = [&](ggml_context * c, const char * role, ggml_type ty, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
        ggml_tensor * t = ggml_new_tensor_4d(c, ty, n0, n1, n2, n3);
        ggml_set_name(t, role);
        ggml_set_input(t);
        ins.push_back({t, role});
        return t;
    };
    const float fa_scale = 0.0883883476f;
    if (op == "gemm_prefill" || op == "gemm_decode") {
        if (dims.size() != 3) { fprintf(stderr, "--dims M,N,K required\n"); return 2; }
        const int64_t M = dims[0], N = dims[1], K = dims[2];
        ggml_tensor * X = in_t(ctx, "X", GGML_TYPE_F16, K, M, 1, 1);
        ggml_tensor * W = in_t(w_plain ? ctx : ctx_w, "W", GGML_TYPE_F16, K, N, 1, 1);
        res = ggml_mul_mat(ctx, W, X);                    // ne = (N, M) f32 == Y[M][N]
    } else if (op == "fa_prefill" || op == "fa_decode") {
        if (dims.size() != 5) { fprintf(stderr, "--dims S,NQ,H,HKV,D required\n"); return 2; }
        const int64_t S = dims[0], NQ = dims[1], H = dims[2], HKV = dims[3], D = dims[4];
        ggml_tensor * Q = in_t(ctx, "Q", GGML_TYPE_F16, D, NQ, H, 1);
        ggml_tensor * Kt = in_t(ctx, "K", GGML_TYPE_F16, D, S, HKV, 1);
        ggml_tensor * V = in_t(ctx, "V", GGML_TYPE_F16, D, S, HKV, 1);
        ggml_tensor * Mk = in_t(ctx, "mask", GGML_TYPE_F16, S, NQ, 1, 1);
        res = ggml_flash_attn_ext(ctx, Q, Kt, V, Mk, fa_scale, 0.0f, 0.0f);   // ne = (D, H, NQ) f32
        ggml_flash_attn_ext_set_prec(res, GGML_PREC_F32);                       // as llama-graph does
    } else if (op == "gdn_prefill" || op == "gdn_decode") {
        if (dims.size() != 4) { fprintf(stderr, "--dims T,HK,HV,D required\n"); return 2; }
        const int64_t T = dims[0], HK = dims[1], HV = dims[2], D = dims[3];
        ggml_tensor * Q = in_t(ctx, "Q", GGML_TYPE_F32, D, HK, T, 1);
        ggml_tensor * Kt = in_t(ctx, "K", GGML_TYPE_F32, D, HK, T, 1);
        ggml_tensor * V = in_t(ctx, "V", GGML_TYPE_F32, D, HV, T, 1);
        ggml_tensor * G = in_t(ctx, "gates", GGML_TYPE_F32, 1, HV, T, 1);
        ggml_tensor * B = in_t(ctx, "betas", GGML_TYPE_F32, 1, HV, T, 1);
        ggml_tensor * S0 = in_t(ctx, "S0", GGML_TYPE_F32, D, D, HV, 1);
        res = ggml_gated_delta_net(ctx, Q, Kt, V, G, B, S0, 1);              // ne = (D*HV, T + D) f32
    } else {
        fprintf(stderr, "unknown op %s\n", op.c_str()); return 2;
    }
    ggml_set_name(res, "result");
    ggml_set_output(res);

    const bool supported = ggml_backend_supports_op(be, res);
    printf("SUPPORTS_OP op=%s ggml_op=%s supported=%d\n", op.c_str(), ggml_op_name(res->op), (int) supported);
    if (!supported) { fprintf(stderr, "op not supported by HTP backend (no CPU fallback in this driver)\n"); return 5; }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);

    ggml_backend_buffer_t buf_w = nullptr;
    if (ggml_get_first_tensor(ctx_w)) {
        buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        if (!buf_w) { fprintf(stderr, "alloc w failed\n"); return 6; }
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);   // as llama model loader
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 6; }
    printf("BUFFERS w=%s act=%s w_plain=%d\n", buf_w ? ggml_backend_buffer_name(buf_w) : "none", ggml_backend_buffer_name(buf), (int) w_plain);

    std::vector<std::vector<char>> host_in;
    for (auto & in : ins) {
        host_in.push_back(read_file(indir + "/" + in.role + ".bin", ggml_nbytes(in.t)));
        ggml_backend_tensor_set(in.t, host_in.back().data(), 0, host_in.back().size());
    }
    // poison output so stale data cannot pass
    {
        std::vector<float> nanbuf(ggml_nelements(res), NAN);
        ggml_backend_tensor_set(res, nanbuf.data(), 0, ggml_nbytes(res));
    }

    std::vector<double> wall;
    int rc = 0;
    for (int i = 0; i < warmup + samples; i++) {
        g_capture = i >= warmup;
        auto t0 = std::chrono::steady_clock::now();
        ggml_status st = ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        auto t1 = std::chrono::steady_clock::now();
        if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "graph_compute status %d at iter %d\n", (int) st, i); rc = 7; break; }
        if (i >= warmup) wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    g_capture = false;

    // outputs
    std::vector<char> out(ggml_nbytes(res));
    ggml_backend_tensor_get(res, out.data(), 0, out.size());
    std::string opath = outdir + "/" + op + "." + tag + ".out.bin";
    { std::ofstream f(opath, std::ios::binary); f.write(out.data(), out.size()); }
    size_t nonfinite = 0;
    for (size_t i = 0; i < out.size() / 4; i++) { float v; memcpy(&v, out.data() + 4 * i, 4); if (!std::isfinite(v)) nonfinite++; }
    // inputs unchanged
    int inputs_unchanged = 1;
    for (size_t k = 0; k < ins.size(); k++) {
        std::vector<char> back(host_in[k].size());
        ggml_backend_tensor_get(ins[k].t, back.data(), 0, back.size());
        if (memcmp(back.data(), host_in[k].data(), back.size()) != 0) { inputs_unchanged = 0; printf("INPUT_CHANGED role=%s\n", ins[k].role.c_str()); }
    }

    for (size_t i = 0; i < wall.size(); i++)
        printf("SAMPLE tag=%s op=%s i=%zu wall_us=%.1f op_us=%.0f batch_us=%.0f mhz=%.1f\n", tag.c_str(), op.c_str(), i, wall[i],
               i < g_op_us.size() ? g_op_us[i] : NAN, i < g_batch_us.size() ? g_batch_us[i] : NAN, i < g_op_mhz.size() ? g_op_mhz[i] : NAN);
    printf("PROFILE_LINE %s", g_last_profile_line.c_str());
    printf("RESULT tag=%s op=%s rc=%d warmup=%d samples=%zu wall_median_us=%.1f wall_min_us=%.1f op_median_us=%.1f op_min_us=%.1f batch_median_us=%.1f op_samples=%zu mhz_median=%.1f nonfinite=%zu inputs_unchanged=%d w_plain=%d out=%s\n",
           tag.c_str(), op.c_str(), rc, warmup, wall.size(), median(wall), vmin(wall), median(g_op_us), vmin(g_op_us), median(g_batch_us),
           g_op_us.size(), median(g_op_mhz), nonfinite, inputs_unchanged, (int) w_plain, opath.c_str());
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    if (buf_w) ggml_backend_buffer_free(buf_w);
    ggml_free(ctx); ggml_free(ctx_w);
    ggml_backend_free(be);
    // Marker: everything owned by this driver is released.  Anything after this line runs in
    // process-exit static destructors (the upstream registry owns and tears down the sessions).
    printf("TEARDOWN_DONE rc=%d\n", rc);
    fflush(stdout);
    return rc;
}
