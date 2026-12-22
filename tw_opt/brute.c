/* Independent reference for joint.py: every block size, every order, every delay vector, every slot vector.
   The makespan is the longest path in the explicit instance graph, found by relaxation (no engine simulation). */
#include <math.h>
#include <string.h>
#define MX 400
static int n, L, nd, nb, *eng, *dp, *dx, *dd, *dk, *bw, *bs, *bu, *bmax;
static double makespan(int N, const double *dur, const double *sub, const int *ord, const int *lag, const int *sl) {
  /* instances in main-thread order */
  int id[8][16], item[MX], ins[MX], cnt = 0;
  memset(id, -1, sizeof id);
  for (int c = 0; c < N + L; c++) for (int s = 0; s < n; s++) {
    int x = ord[s], i = c - lag[x];
    if (i >= 0 && i < N && dur[x * N + i] >= 0) { item[cnt] = x; ins[cnt] = i; id[x][i] = cnt++; }
  }
  /* m[k]: time the main thread is through with event k; f[k]: time the block has ended */
  static double m[MX], f[MX];
  for (int k = 0; k < cnt; k++) m[k] = f[k] = 0;
  for (int round = 0, moved = 1; moved; round++) {
    moved = 0;
    if (round > cnt + 2) return NAN;
    for (int k = cnt - 1; k >= 0; k--) {        /* deliberately against the natural order */
      int x = item[k], i = ins[k];
      double g = k ? m[k - 1] : 0;
      for (int q = 0; q < nd; q++) if (dx[q] == x && !dk[q] && i >= dd[q] && id[dp[q]][i - dd[q]] >= 0 && !(eng[x] && eng[dp[q]] == eng[x]))
        g = fmax(g, f[id[dp[q]][i - dd[q]]]);
      for (int b = 0; b < nb; b++) if (bw[b] == x && i >= sl[b]) for (int u = bs[b]; u < bs[b + 1]; u++)
        if (id[bu[u]][i - sl[b]] >= 0 && !(eng[x] && eng[bu[u]] == eng[x])) g = fmax(g, f[id[bu[u]][i - sl[b]]]);
      double mm = g + sub[x * N + i] + (eng[x] ? 0 : dur[x * N + i]), ff = mm;
      if (eng[x]) {
        double q = mm;
        for (int j = k - 1; j >= 0; j--) if (eng[item[j]] == eng[x]) { q = fmax(q, f[j]); break; }
        ff = q + dur[x * N + i];
      }
      if (mm != m[k] || ff != f[k]) { m[k] = mm; f[k] = ff; moved = 1; }
    }
  }
  double t = 0;
  for (int k = 0; k < cnt; k++) t = fmax(t, fmax(m[k], f[k]));
  return t;
}
static double bestv; static int bestopt;
static int O; static const int *P, *Ns; static const double *cnts, *durs, *subs, *bytes, *fixed, *offset; static double cap;
static void slots_(int b, int *sl, const int *ord, const int *lag, const int *pos) {
  if (b < nb) {
    int lo = 1;
    for (int u = bs[b]; u < bs[b + 1]; u++) { int k = lag[bu[u]] - lag[bw[b]] + (pos[bu[u]] < pos[bw[b]] ? 0 : 1); if (k > lo) lo = k; }
    for (sl[b] = lo; sl[b] <= bmax[b]; sl[b]++) slots_(b + 1, sl, ord, lag, pos);
    return;
  }
  long at = 0, ph = 0;
  for (int o = 0; o < O; o++) {
    double mem = fixed[o], v = offset[o];
    for (int k = 0; k < nb; k++) mem += sl[k] * bytes[o * nb + k];
    for (int q = 0; q < P[o]; q++, ph++) {
      if (mem <= cap) v += cnts[ph] * makespan(Ns[ph], durs + at, subs + at, ord, lag, sl);
      at += (long)n * Ns[ph];
    }
    if (mem <= cap && v < bestv) { bestv = v; bestopt = o; }
  }
}
static void lags_(int x, int *lag, const int *ord, const int *pos) {
  if (x < n) { for (lag[x] = 0; lag[x] <= L; lag[x]++) lags_(x + 1, lag, ord, pos); return; }
  for (int q = 0; q < nd; q++) { int g = lag[dx[q]] - lag[dp[q]] + dd[q]; if (g < 0 || (g == 0 && pos[dp[q]] > pos[dx[q]]) ) return; }
  for (int q = 0; q < nd; q++) if (dp[q] == dx[q] && dd[q] == 0) return;
  int sl[8];
  slots_(0, sl, ord, lag, pos);
}
static void orders_(int k, int *ord, int used) {
  if (k == n) { int pos[8], lag[8]; for (int s = 0; s < n; s++) pos[ord[s]] = s; lags_(0, lag, ord, pos); return; }
  for (int x = 0; x < n; x++) if (!(used >> x & 1)) { ord[k] = x; orders_(k + 1, ord, used | 1 << x); }
}
double brute(int n_, int L_, int *eng_, int nd_, int *dp_, int *dx_, int *dd_, int *dk_, int nb_, int *bw_, int *bs_, int *bu_, int *bmax_,
             int O_, int *P_, int *Ns_, double *cnts_, double *durs_, double *subs_, double *bytes_, double *fixed_, double *offset_, double cap_, int *opt) {
  n = n_; L = L_; eng = eng_; nd = nd_; dp = dp_; dx = dx_; dd = dd_; dk = dk_; nb = nb_; bw = bw_; bs = bs_; bu = bu_; bmax = bmax_;
  O = O_; P = P_; Ns = Ns_; cnts = cnts_; durs = durs_; subs = subs_; bytes = bytes_; fixed = fixed_; offset = offset_; cap = cap_;
  bestv = INFINITY; bestopt = -1;
  int ord[8];
  orders_(0, ord, 0);
  *opt = bestopt;
  return bestv;
}
