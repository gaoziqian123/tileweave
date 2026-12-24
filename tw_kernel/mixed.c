/* Cost of one schedule when the phases have different dependence distances (a different number of blocks in the inner loop).  Simulation: run() of tw_opt/sim.c, unchanged.
   Phase p: N[p] instances, its arrays start at off[p]; its dependences are db[p] .. db[p+1]. */
#include SIM
double total(int n, const int *eng, int P, const int *N, const long *off, const double *count, const double *dur, const double *sub, const double *rest, const int *db, const int *dp,
             const int *dx, const int *dd, const int *dk, int nb, const int *bw, const int *bs, const int *bu, const int *slots, const int *seq, const int *lag, double cut) {
  double sum = 0, ahead = 0;
  for (int p = 0; p < P; p++) ahead += count[p] * rest[p];
  for (int p = 0; p < P; p++) {
    int k = db[p];
    ahead -= count[p] * rest[p];
    sum += count[p] * run(n, eng, N[p], dur + off[p], sub + off[p], db[p + 1] - k, dp + k, dx + k, dd + k, dk + k, nb, bw, bs, bu, slots, seq, lag, (cut - sum - ahead) / count[p], rest + p);
    if (sum + ahead >= cut) return INFINITY;
  }
  return sum;
}
long best_mixed(long M, int n, const int *eng, int P, const int *N, const long *off, const double *count, const double *dur, const double *sub, const double *rest, const int *db,
                const int *dp, const int *dx, const int *dd, const int *dk, int nb, const int *bw, const int *bs, const int *bu, const int *slots, const int *seqs, const int *lags,
                const int *need, double *value) {
  long at = -1;
  for (long m = 0; m < M; m++) {
    int ok = 1;
    for (int b = 0; b < nb; b++) if (need[m * nb + b] > slots[b]) ok = 0;
    if (!ok) continue;
    double v = total(n, eng, P, N, off, count, dur, sub, rest, db, dp, dx, dd, dk, nb, bw, bs, bu, slots, seqs + m * n, lags + m * n, *value);
    if (v < *value) { *value = v; at = m; }
  }
  return at;
}
