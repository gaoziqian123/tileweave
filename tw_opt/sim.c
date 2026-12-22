/* Self-timed execution of a periodic schedule on one serial main thread and FIFO engines.  Used by joint.py.
   items 0..n-1; eng[x] = 0: runs on the main thread, 1..E-1: queue.  dur[x*N+i] < 0: instance absent.
   dep k: instance i of dx[k] waits for instance i - dd[k] of dp[k]; dk[k] = 0 completion, 1 order only (no wait).
   buffer b: instance i of bw[b] waits for the users (bu, range bs[b]..bs[b+1]) of instance i - slots[b]. */
#include <math.h>
#define MAXI 32
#define MAXN 4096
static __thread double end_[MAXI][MAXN];
double run(int n, const int *eng, int N, const double *dur, const double *sub, int nd, const int *dp, const int *dx,
           const int *dd, const int *dk, int nb, const int *bw, const int *bs, const int *bu, const int *slots,
           const int *seq, const int *lag, double cut, const double *rest) {
  double t = 0, freeq[8] = {0}, left = rest ? rest[0] : 0;
  int maxlag = 0;
  for (int k = 0; k < n; k++) if (lag[k] > maxlag) maxlag = lag[k];
  for (int c = 0; c < N + maxlag; c++)
    for (int s = 0; s < n; s++) {
      int x = seq[s], i = c - lag[x];
      if (i < 0 || i >= N || dur[x * N + i] < 0) continue;
      double r = t;
      for (int k = 0; k < nd; k++) if (dx[k] == x && !dk[k]) {
        int j = i - dd[k], p = dp[k];
        if (j < 0 || dur[p * N + j] < 0 || (eng[x] && eng[p] == eng[x])) continue;
        if (end_[p][j] > r) r = end_[p][j];
      }
      for (int b = 0; b < nb; b++) if (bw[b] == x && i >= slots[b]) {
        int j = i - slots[b];
        for (int u = bs[b]; u < bs[b + 1]; u++) {
          int p = bu[u];
          if (dur[p * N + j] < 0 || (eng[x] && eng[p] == eng[x])) continue;
          if (end_[p][j] > r) r = end_[p][j];
        }
      }
      double m = sub[x * N + i];
      if (eng[x]) {
        t = r + m;
        double q = freeq[eng[x]] > t ? freeq[eng[x]] : t;
        freeq[eng[x]] = end_[x][i] = q + dur[x * N + i];
        left -= m;
      } else {
        t = r + m + dur[x * N + i];
        end_[x][i] = t;
        left -= m + dur[x * N + i];
      }
      if (t + left > cut) return INFINITY;
    }
  for (int e = 1; e < 8; e++) if (freeq[e] > t) t = freeq[e];
  return t;
}
/* best of M schedules on P phases: value = sum count[p] * run(p).  need[m*nb+b] <= slots[b] or the schedule is skipped. */
long best(long M, int n, const int *eng, int P, const int *N, const double *count, const double *dur, const double *sub,
          const double *rest, int nd, const int *dp, const int *dx, const int *dd, const int *dk, int nb, const int *bw,
          const int *bs, const int *bu, const int *slots, const int *seqs, const int *lags, const int *need,
          double *value, double stop, long *ran) {
  long at = -1;
  for (long m = 0; m < M; m++) {
    int ok = 1;
    for (int b = 0; b < nb; b++) if (need[m * nb + b] > slots[b]) ok = 0;
    if (!ok) continue;
    (*ran)++;
    double total = 0, ahead = 0;
    for (int p = 0; p < P; p++) ahead += count[p] * rest[p];
    long off = 0;
    for (int p = 0; p < P; p++) {
      ahead -= count[p] * rest[p];
      double cut = (*value - total - ahead) / count[p];
      double v = run(n, eng, N[p], dur + off, sub + off, nd, dp, dx, dd, dk, nb, bw, bs, bu, slots, seqs + m * n, lags + m * n,
                     cut, rest + p);
      total += count[p] * v;
      off += (long)n * N[p];
      if (total + ahead >= *value) { total = INFINITY; break; }
    }
    if (total < *value) { *value = total; at = m; if (total <= stop) return at; }
  }
  return at;
}
