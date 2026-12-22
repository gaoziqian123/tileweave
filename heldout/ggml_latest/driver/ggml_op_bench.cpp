// ggml_op_bench: run one op through an UNMODIFIED llama.cpp ggml-hexagon backend (HTP0 session, upstream
// libggml-htp-v81.so skel) and time it.  dev-ggml-latest-baseline-20261210.
//
// Derived from tileweave/heldout/qfp_full/remote/ggml_native_op_shapes.cpp (the driver of the 12-08 sweep and of
// the 12-09 rerun).  Same timing method; differences (all in this file, no backend source modified):
//   * ops added: kda (GATED_DELTA_NET with per-channel gate g[S_v,H,T]), ssd (SSM_SCAN, Mamba-2 form, A[1,H]),
//     dsa (LIGHTNING_INDEXER)
//   * op_us of one sample = SUM of all DSP profile-op lines of that graph_compute (the new backend may emit more
//     than one HTP op per ggml op; the count and the op/kernel descriptors are printed per sample)
//   * the activation/result buffer gets GGML_BACKEND_BUFFER_USAGE_COMPUTE (as llama's graph allocator does).  With
//     the newer backend this keeps a --w-plain weight untiled (runtime repack only applies to non-COMPUTE buffers);
//     weights for the "tiled" column still go to a WEIGHTS-usage buffer as in the model loader.
//   * build with -DGGML_OLD_API for llama.cpp 5aeac37a3 (ggml_gated_delta_net(..., K) instead of _ext)
//
// usage: ggml_op_bench <op> <indir> <outdir> --dims a,b,.. [--warmup N] [--samples N] [--w-plain] [--tag S]
//   gemm_prefill/gemm_decode  dims M,N,K           X[K,M] f16, W[K,N] f16                 -> Y (N,M) f32
//   fa_prefill/fa_decode      dims S,NQ,H,HKV,D    Q[D,NQ,H] K,V[D,S,HKV] mask[S,NQ] f16   -> (D,H,NQ) f32
//   gdn_prefill/gdn_decode    dims T,HK,HV,D       f32 Q,K[D,HK,T] V[D,HV,T] g,b[1,HV,T] S0[D,D,HV]
//   kda                       dims T,H,D           f32 q,k,v,g[D,H,T] beta[1,H,T] S0[D,D,H]
//   ssd                       dims T,H,G,P,N       f32 S0[N,P,H] x[P,H,T] dt[H,T] A[1,H] B,C[N,G,T]; ids i32[1]=0
//   dsa                       dims T,S,H,D         q f32[D,H,T] k f16[D,1,S] w f32[H,T] mask f16[S,T]
// Timing per sample: wall_us (host steady_clock around graph_compute + synchronize), op_us (DSP qtimer around
// proc_op_req() of every op of the batch, GGML_HEXAGON_PROFILE=1), batch_us (DSP OPBATCH), mhz (op cycles/usec).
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

struct iter_prof { double op_us = 0, batch_us = 0, mhz = 0; int n_ops = 0; std::string desc; };
static std::vector<iter_prof> g_prof;
static int g_iter = -1;

static void log_cb(enum ggml_log_level level, const char * text, void * user) {
    (void) user; (void) level;
    fputs(text, stderr);
    const char * p = strstr(text, "profile-op ");
    if (!p || g_iter < 0 || g_iter >= (int) g_prof.size()) return;
    const char * u = strstr(p, "|usec ");
    if (!u) return;
    unsigned usec = 0; unsigned long long cyc = 0, start = 0; float mhz = 0;
    if (sscanf(u, "|usec %u cycles %llu start %llu mhz %f", &usec, &cyc, &start, &mhz) < 1) return;
    iter_prof & ip = g_prof[g_iter];
    if (strncmp(p + 11, "OPBATCH", 7) == 0) {
        ip.batch_us += usec;
    } else {
        ip.op_us += usec;
        if (ip.n_ops == 0) ip.mhz = mhz;
        ip.n_ops++;
        std::string d(p + 11, u - (p + 11));
        if (!ip.desc.empty()) ip.desc += " ;; ";
        ip.desc += d;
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
    if (argc < 4) { fprintf(stderr, "usage: %s op indir outdir --dims .. [--warmup N] [--samples N] [--w-plain] [--tag S]\n", argv[0]); return 2; }
    std::string op = argv[1], indir = argv[2], outdir = argv[3], tag = "run";
    int warmup = 3, samples = 20; bool w_plain = false;
    std::vector<int64_t> dims;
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
    ggml_context * ctx_w = ggml_init(ip);   // GEMM W (tiled column) -> WEIGHTS-usage buffer
    ggml_context * ctx   = ggml_init(ip);   // everything else -> COMPUTE-usage buffer
    std::vector<input> ins;
    ggml_tensor * res = nullptr;
    auto in_t = [&](ggml_context * c, const char * role, ggml_type ty, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
        ggml_tensor * t = ggml_new_tensor_4d(c, ty, n0, n1, n2, n3);
        ggml_set_name(t, role);
        ggml_set_input(t);
        ins.push_back({t, role});
        return t;
    };
    auto need = [&](size_t n, const char * what) { if (dims.size() != n) { fprintf(stderr, "--dims %s required\n", what); exit(2); } };
    const float fa_scale = 0.0883883476f;
    ggml_tensor * ids = nullptr;
    if (op == "gemm_prefill" || op == "gemm_decode") {
        need(3, "M,N,K");
        const int64_t M = dims[0], N = dims[1], K = dims[2];
        ggml_tensor * X = in_t(ctx, "X", GGML_TYPE_F16, K, M, 1, 1);
        ggml_tensor * W = in_t(w_plain ? ctx : ctx_w, "W", GGML_TYPE_F16, K, N, 1, 1);
        res = ggml_mul_mat(ctx, W, X);
    } else if (op == "fa_prefill" || op == "fa_decode") {
        need(5, "S,NQ,H,HKV,D");
        const int64_t S = dims[0], NQ = dims[1], H = dims[2], HKV = dims[3], D = dims[4];
        ggml_tensor * Q = in_t(ctx, "Q", GGML_TYPE_F16, D, NQ, H, 1);
        ggml_tensor * Kt = in_t(ctx, "K", GGML_TYPE_F16, D, S, HKV, 1);
        ggml_tensor * V = in_t(ctx, "V", GGML_TYPE_F16, D, S, HKV, 1);
        ggml_tensor * Mk = in_t(ctx, "mask", GGML_TYPE_F16, S, NQ, 1, 1);
        res = ggml_flash_attn_ext(ctx, Q, Kt, V, Mk, fa_scale, 0.0f, 0.0f);
#ifdef GGML_OLD_API
        ggml_flash_attn_ext_set_prec(res, GGML_PREC_F32);   // as llama-graph does (5aeac37a3)
#else
        ggml_prec_set_acc(res, GGML_PREC_F32);              // as llama-graph does (03ab4fa02, src/llama-graph.cpp:3266)
#endif
    } else if (op == "gdn_prefill" || op == "gdn_decode" || op == "kda") {
        int64_t T, HK, HV, D, G0;
        if (op == "kda") { need(3, "T,H,D"); T = dims[0]; HK = HV = dims[1]; D = dims[2]; G0 = D; }
        else { need(4, "T,HK,HV,D"); T = dims[0]; HK = dims[1]; HV = dims[2]; D = dims[3]; G0 = 1; }
        const bool kda = op == "kda";
        ggml_tensor * Q = in_t(ctx, kda ? "q" : "Q", GGML_TYPE_F32, D, HK, T, 1);
        ggml_tensor * Kt = in_t(ctx, kda ? "k" : "K", GGML_TYPE_F32, D, HK, T, 1);
        ggml_tensor * V = in_t(ctx, kda ? "v" : "V", GGML_TYPE_F32, D, HV, T, 1);
        ggml_tensor * G = in_t(ctx, kda ? "g" : "gates", GGML_TYPE_F32, G0, HV, T, 1);
        ggml_tensor * B = in_t(ctx, kda ? "beta" : "betas", GGML_TYPE_F32, 1, HV, T, 1);
        ggml_tensor * S0 = in_t(ctx, "S0", GGML_TYPE_F32, D, D, HV, 1);
#ifdef GGML_OLD_API
        res = ggml_gated_delta_net(ctx, Q, Kt, V, G, B, S0, 1);
#else
        res = ggml_gated_delta_net_ext(ctx, Q, Kt, V, G, B, S0, nullptr, nullptr, nullptr, nullptr, false);
#endif
    } else if (op == "ssd") {
        need(5, "T,H,G,P,N");
        const int64_t T = dims[0], H = dims[1], G = dims[2], P = dims[3], N = dims[4];
        ggml_tensor * S0 = in_t(ctx, "S0", GGML_TYPE_F32, N, P, H, 1);
        ggml_tensor * x  = in_t(ctx, "x", GGML_TYPE_F32, P, H, T, 1);
        ggml_tensor * dt = in_t(ctx, "dt", GGML_TYPE_F32, H, T, 1, 1);
        ggml_tensor * A  = in_t(ctx, "A", GGML_TYPE_F32, 1, H, 1, 1);
        ggml_tensor * B  = in_t(ctx, "B", GGML_TYPE_F32, N, G, T, 1);
        ggml_tensor * C  = in_t(ctx, "C", GGML_TYPE_F32, N, G, T, 1);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(ids, "ids");
        ggml_set_input(ids);
        res = ggml_ssm_scan(ctx, S0, x, dt, A, B, C, ids, 1);
    } else if (op == "dsa") {
        need(4, "T,S,H,D");
        const int64_t T = dims[0], S = dims[1], H = dims[2], D = dims[3];
        ggml_tensor * q = in_t(ctx, "q", GGML_TYPE_F32, D, H, T, 1);
        ggml_tensor * k = in_t(ctx, "k", GGML_TYPE_F16, D, 1, S, 1);
        ggml_tensor * w = in_t(ctx, "w", GGML_TYPE_F32, H, T, 1, 1);
        ggml_tensor * m = in_t(ctx, "mask", GGML_TYPE_F16, S, T, 1, 1);
        res = ggml_lightning_indexer(ctx, q, k, w, m);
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
    // every compute node of the graph must run on the HTP backend (reshape/view nodes are not compute)
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        printf("GRAPH_NODE %d op=%s supported=%d\n", i, ggml_op_name(n->op), (int) ggml_backend_supports_op(be, n));
    }

    ggml_backend_buffer_t buf_w = nullptr;
    if (ggml_get_first_tensor(ctx_w)) {
        buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        if (!buf_w) { fprintf(stderr, "alloc w failed\n"); return 6; }
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 6; }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    printf("BUFFERS w=%s act=%s w_plain=%d act_usage=COMPUTE\n", buf_w ? ggml_backend_buffer_name(buf_w) : "none", ggml_backend_buffer_name(buf), (int) w_plain);

    std::vector<std::vector<char>> host_in;
    for (auto & in : ins) {
        host_in.push_back(read_file(indir + "/" + in.role + ".bin", ggml_nbytes(in.t)));
        ggml_backend_tensor_set(in.t, host_in.back().data(), 0, host_in.back().size());
    }
    if (ids) { int32_t z = 0; ggml_backend_tensor_set(ids, &z, 0, sizeof(z)); }
    {
        std::vector<float> nanbuf(ggml_nelements(res), NAN);
        ggml_backend_tensor_set(res, nanbuf.data(), 0, ggml_nbytes(res));
    }

    std::vector<double> wall;
    g_prof.assign(warmup + samples, iter_prof());
    int rc = 0;
    for (int i = 0; i < warmup + samples; i++) {
        g_iter = i;
        auto t0 = std::chrono::steady_clock::now();
        ggml_status st = ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        auto t1 = std::chrono::steady_clock::now();
        if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "graph_compute status %d at iter %d\n", (int) st, i); rc = 7; break; }
        wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    g_iter = -1;

    std::vector<char> out(ggml_nbytes(res));
    ggml_backend_tensor_get(res, out.data(), 0, out.size());
    std::string opath = outdir + "/" + op + "." + tag + ".out.bin";
    { std::ofstream f(opath, std::ios::binary); f.write(out.data(), out.size()); }
    size_t nonfinite = 0;
    for (size_t i = 0; i < out.size() / 4; i++) { float v; memcpy(&v, out.data() + 4 * i, 4); if (!std::isfinite(v)) nonfinite++; }
    int inputs_unchanged = 1;
    for (size_t k = 0; k < ins.size(); k++) {
        std::vector<char> back(host_in[k].size());
        ggml_backend_tensor_get(ins[k].t, back.data(), 0, back.size());
        if (memcmp(back.data(), host_in[k].data(), back.size()) != 0) { inputs_unchanged = 0; printf("INPUT_CHANGED role=%s\n", ins[k].role.c_str()); }
    }

    std::vector<double> sw, so, sb, sm;
    int nops_min = 1 << 30, nops_max = 0;
    for (size_t i = 0; i < wall.size(); i++) {
        const iter_prof & p = g_prof[i];
        const bool timed = (int) i >= warmup;
        printf("%s tag=%s op=%s i=%zu wall_us=%.1f op_us=%.0f batch_us=%.0f mhz=%.1f n_ops=%d desc=%s\n", timed ? "SAMPLE" : "WARMUP",
               tag.c_str(), op.c_str(), i, wall[i], p.n_ops ? p.op_us : NAN, p.batch_us, p.mhz, p.n_ops, p.desc.c_str());
        if (!timed) continue;
        sw.push_back(wall[i]);
        if (p.n_ops) { so.push_back(p.op_us); sm.push_back(p.mhz); }
        sb.push_back(p.batch_us);
        nops_min = std::min(nops_min, p.n_ops); nops_max = std::max(nops_max, p.n_ops);
    }
    printf("RESULT tag=%s op=%s rc=%d warmup=%d samples=%zu wall_median_us=%.1f wall_min_us=%.1f op_median_us=%.1f op_min_us=%.1f batch_median_us=%.1f op_samples=%zu mhz_median=%.1f mhz_min=%.1f n_ops_min=%d n_ops_max=%d nonfinite=%zu inputs_unchanged=%d w_plain=%d out=%s\n",
           tag.c_str(), op.c_str(), rc, warmup, sw.size(), median(sw), vmin(sw), median(so), vmin(so), median(sb),
           so.size(), median(sm), vmin(sm), nops_min, nops_max, nonfinite, inputs_unchanged, (int) w_plain, opath.c_str());
    if (!wall.empty()) printf("KERNEL %s\n", g_prof[wall.size() - 1].desc.c_str());
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    if (buf_w) ggml_backend_buffer_free(buf_w);
    ggml_free(ctx); ggml_free(ctx_w);
    ggml_backend_free(be);
    printf("TEARDOWN_DONE rc=%d\n", rc);
    fflush(stdout);
    return rc;
}
