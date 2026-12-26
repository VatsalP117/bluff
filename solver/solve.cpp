// Exact tools for two-player Liar's Dice.
//   solve cfr N0 N1 ITERS OUT   run CFR+, write the average policy, print its exploitability
//   solve br  N0 N1 POLICY      exact best responses against a policy file
//   solve vs  N0 N1 POL0 POL1   exact expected payoff to player 0 when POL0 plays POL1
// Player 0 (N0 dice) bids first. Payoffs are +1/-1. Policy layout: see game.policy_layout.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace std;
constexpr int F = 6, MAXH = 56;
typedef array<double, MAXH> Vec;

int B, H[2], N[2];
vector<array<int, F>> hand[2];
vector<double> prior[2];
vector<int64_t> off;
vector<float> regret, avg, pol;

void build(int p, int n) {
  array<int, F> c{};
  auto rec = [&](auto&& self, int f, int left) -> void {
    if (f == F - 1) {
      c[f] = left;
      double w = 1;
      int k = 0;
      for (int x : c) for (int i = 1; i <= x; i++) w *= double(++k) / i;
      for (int i = 0; i < n; i++) w /= F;
      hand[p].push_back(c); prior[p].push_back(w);
      return;
    }
    // Descending count on the lowest face = lexicographic order of sorted hands.
    for (c[f] = left; c[f] >= 0; c[f]--) self(self, f + 1, left - c[f]);
    c[f] = 0;
  };
  rec(rec, 0, n);
  H[p] = hand[p].size(); N[p] = n;
}
inline int nact(int last) { return B - 1 - last + (last >= 0); }

// Value to player `me` when `caller` calls bid b, weighted by the other player's reach.
void showdown(int me, int caller, int b, const Vec& opp, Vec& out) {
  int q = b / F + 1, f = b % F, o = 1 - me;
  double byCount[4] = {0, 0, 0, 0}, total = 0;
  for (int h = 0; h < H[o]; h++) { byCount[hand[o][h][f]] += opp[h]; total += opp[h]; }
  for (int h = 0; h < H[me]; h++) {
    double truth = 0;
    for (int k = 0; k <= N[o]; k++) if (hand[me][h][f] + k >= q) truth += byCount[k];
    double bidderEV = 2 * truth - total;
    out[h] = me == caller ? -bidderEV : bidderEV;
  }
}

// CFR+ for player `me`; returns counterfactual values per hand of `me`.
void cfr(uint32_t mask, int last, int pl, int me, const Vec& mine, const Vec& opp, double w, Vec& out) {
  int A = nact(last), n = H[pl];
  float* R = &regret[off[mask]];
  static thread_local vector<double> pool;
  double sig[MAXH][37];
  for (int h = 0; h < n; h++) {
    double s = 0;
    for (int a = 0; a < A; a++) s += R[h * A + a];
    for (int a = 0; a < A; a++) sig[h][a] = s > 0 ? R[h * A + a] / s : 1.0 / A;
  }
  for (int h = 0; h < H[me]; h++) out[h] = 0;
  if (pl == me) {
    float* S = &avg[off[mask]];
    double q[MAXH][37];
    Vec v, nx;
    for (int a = 0; a < A; a++) {
      if (last >= 0 && a == A - 1) showdown(me, me, last, opp, v);
      else {
        int b = last + 1 + a;
        for (int h = 0; h < n; h++) nx[h] = mine[h] * sig[h][a];
        cfr(mask | (1u << b), b, 1 - pl, me, nx, opp, w, v);
      }
      for (int h = 0; h < n; h++) { q[h][a] = v[h]; out[h] += sig[h][a] * v[h]; }
    }
    for (int h = 0; h < n; h++) for (int a = 0; a < A; a++) {
      R[h * A + a] = max(0.0, R[h * A + a] + q[h][a] - out[h]);
      S[h * A + a] += w * mine[h] * sig[h][a];
    }
  } else {
    Vec v, nx;
    for (int a = 0; a < A; a++) {
      for (int h = 0; h < n; h++) nx[h] = opp[h] * sig[h][a];
      if (last >= 0 && a == A - 1) showdown(me, pl, last, nx, v);
      else { int b = last + 1 + a; cfr(mask | (1u << b), b, 1 - pl, me, mine, nx, w, v); }
      for (int h = 0; h < H[me]; h++) out[h] += v[h];
    }
  }
}

void best(uint32_t mask, int last, int pl, int me, const Vec& opp, Vec& out) {
  int A = nact(last), n = H[pl];
  Vec v, nx;
  for (int h = 0; h < H[me]; h++) out[h] = pl == me ? -1e18 : 0;
  const float* P = &pol[off[mask]];
  for (int a = 0; a < A; a++) {
    bool liar = last >= 0 && a == A - 1;
    int b = last + 1 + a;
    if (pl == me) {
      if (liar) showdown(me, me, last, opp, v); else best(mask | (1u << b), b, 1 - pl, me, opp, v);
      for (int h = 0; h < n; h++) out[h] = max(out[h], v[h]);
    } else {
      double s = 0;
      for (int h = 0; h < n; h++) s += nx[h] = opp[h] * P[h * A + a];
      if (s == 0) continue;
      if (liar) showdown(me, pl, last, nx, v); else best(mask | (1u << b), b, 1 - pl, me, nx, v);
      for (int h = 0; h < H[me]; h++) out[h] += v[h];
    }
  }
}

// Expected payoff to player 0 when `pol` plays seat 0 and `avg` plays seat 1.
double versus(uint32_t mask, int last, int pl, const Vec& r0, const Vec& r1) {
  int A = nact(last), n = H[pl];
  const float* P = &(pl == 0 ? pol : avg)[off[mask]];
  double ev = 0;
  Vec nx, v;
  for (int a = 0; a < A; a++) {
    double s = 0;
    for (int h = 0; h < n; h++) s += nx[h] = (pl == 0 ? r0 : r1)[h] * P[h * A + a];
    if (s == 0) continue;
    const Vec &x = pl == 0 ? nx : r0, &y = pl == 0 ? r1 : nx;
    if (last >= 0 && a == A - 1) {
      showdown(0, pl, last, y, v);
      for (int h = 0; h < H[0]; h++) ev += x[h] * v[h];
    } else ev += versus(mask | (1u << (last + 1 + a)), last + 1 + a, 1 - pl, x, y);
  }
  return ev;
}

void report() {
  double br[2];
  for (int me = 0; me < 2; me++) {
    Vec opp, out;
    for (int h = 0; h < H[1 - me]; h++) opp[h] = prior[1 - me][h];
    best(0, -1, 0, me, opp, out);
    br[me] = 0;
    for (int h = 0; h < H[me]; h++) br[me] += prior[me][h] * out[h];
  }
  printf("{\"br0\": %.6f, \"br1\": %.6f, \"exploitability\": %.6f}\n", br[0], br[1], (br[0] + br[1]) / 2);
}

int main(int c, char** v) {
  if (c < 5) { fprintf(stderr, "usage: solve cfr N0 N1 ITERS OUT | solve br N0 N1 POLICY\n"); return 2; }
  string cmd = v[1];
  build(0, atoi(v[2])); build(1, atoi(v[3]));
  B = (N[0] + N[1]) * F;
  if (B > 24) { fprintf(stderr, "too large to enumerate\n"); return 2; }
  off.resize((1ull << B) + 1);
  for (uint32_t m = 0; m < (1u << B); m++) {
    int last = m ? 31 - __builtin_clz(m) : -1;
    off[m + 1] = off[m] + int64_t(nact(last)) * H[__builtin_popcount(m) & 1];
  }
  int64_t size = off.back();
  auto read = [&](vector<float>& to, const char* path) {
    to.resize(size);
    FILE* f = fopen(path, "rb");
    if (!f || (int64_t)fread(to.data(), 4, size, f) != size) { fprintf(stderr, "bad policy file\n"); exit(1); }
    fclose(f);
  };
  if (cmd == "br") { read(pol, v[4]); report(); return 0; }
  if (cmd == "vs" && c >= 6) {
    read(pol, v[4]); read(avg, v[5]);
    Vec r0, r1;
    for (int h = 0; h < H[0]; h++) r0[h] = prior[0][h];
    for (int h = 0; h < H[1]; h++) r1[h] = prior[1][h];
    printf("{\"value\": %.6f}\n", versus(0, -1, 0, r0, r1));
    return 0;
  }
  if (c < 6) return 2;
  regret.assign(size, 0); avg.assign(size, 0);
  int T = atoi(v[4]);
  Vec p[2], out;
  for (int i = 0; i < 2; i++) for (int h = 0; h < H[i]; h++) p[i][h] = prior[i][h];
  for (int t = 1; t <= T; t++) for (int me = 0; me < 2; me++) cfr(0, -1, 0, me, p[me], p[1 - me], t, out);
  pol = avg;
  for (uint32_t m = 0; m < (1u << B); m++) {
    int last = m ? 31 - __builtin_clz(m) : -1, A = nact(last), n = H[__builtin_popcount(m) & 1];
    for (int h = 0; h < n; h++) {
      float* x = &pol[off[m] + int64_t(h) * A];
      double s = 0;
      for (int a = 0; a < A; a++) s += x[a];
      for (int a = 0; a < A; a++) x[a] = s > 0 ? x[a] / s : 1.0 / A;
    }
  }
  FILE* f = fopen(v[5], "wb");
  if (!f || (int64_t)fwrite(pol.data(), 4, size, f) != size) return 1;
  fclose(f);
  report();
}
