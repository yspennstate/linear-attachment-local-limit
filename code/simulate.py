"""Simulate preferential attachment with fixed out-degree m and attachment function
f(k) = k + sqrt(k + 1) (in-degree k), whose slope f(k)/k tends to a = 1, and compare
the empirical degree counts with the limits of the paper.

Usage:  python simulate.py [n] [seed] [--frozen] [--out FILE]

Defaults: n = 1000000, seed = 1, in-degrees updated after every edge.
With --frozen the m targets of a new vertex are drawn with the in-degrees of the
moment before its birth.  One process, one thread; about ten seconds for n = 10^6.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import sys
import time

import numpy as np

M = 2            # out-degree
A = 1.0          # lim f(k)/k
C_ENV = 1.25     # max_k f(k)/(k+1), attained at k = 3


def f(k):
    return k + np.sqrt(k + 1.0)


# ----------------------------------------------------------------------------
# Limits.  With d > 0,  R_k(d) = prod_{j<k} m f(j)/(d + m f(j)),  M(d) = sum_{k>=1} R_k(d).
# Here M(m a) = infinity (f(k) - k grows), so c_f is the root of M(d) = m with d > m a.
# ----------------------------------------------------------------------------
J = 4_000_000
_fj = f(np.arange(J, dtype=np.float64))


def log_R(d):
    """log R_k(d) for k = 0..J."""
    out = np.empty(J + 1)
    out[0] = 0.0
    np.cumsum(-np.log1p(d / (M * _fj)), out=out[1:])
    return out


def M_of(d):
    lr = log_R(d)
    r = np.exp(lr)
    head = r[1:].sum()
    # tail beyond J: R_k decays like k^{-beta} with local exponent beta
    beta = J * math.log1p(d / (M * _fj[-1]))
    tail = r[-1] * J / (beta - 1.0)
    return head + tail


def solve_cf():
    lo, hi = M * A * (1 + 1e-9) + 1e-6, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if M_of(mid) > M:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def limits(kmax=8):
    cf = solve_cf()
    r = np.exp(log_R(cf)[: kmax + 2])
    p = r[:-1] - r[1:]                       # p_k(c_f) = R_k - R_{k+1}
    fk = f(np.arange(kmax + 1, dtype=np.float64))
    # arc pattern u -> w with in-degrees (0, k): equation (eq:arc) of the paper, the one-arc case of (eq:rec),
    # (1 + m(f(0)+f(k))/c) c(0,k) = (m/c) f(k-1) c(0,k-1) + m f(k-1)/c * p_{k-1}
    arc = np.zeros(kmax + 1)
    for k in range(1, kmax + 1):
        arc[k] = (M * fk[k - 1] / cf * (arc[k - 1] + p[k - 1])) / (1 + M * (fk[0] + fk[k]) / cf)
    rr = np.exp(log_R(cf)[:1002])
    pp = rr[:-1] - rr[1:]
    ks = np.arange(1001)
    low = {K: float((ks[:K + 1] * pp[:K + 1]).sum()) for K in (10, 100, 1000)}
    return cf, p, arc, low


# ----------------------------------------------------------------------------
# Simulation.  A target is proposed with probability proportional to 1 + D_i
# (a uniform vertex or the head of a uniform arc) and accepted with probability
# f(D_i)/(C_ENV (1 + D_i)); the accepted target has law proportional to f(D_i).
# ----------------------------------------------------------------------------
def simulate(n, seed, frozen=False):
    rng = np.random.default_rng(seed)
    deg = [0] * n                    # in-degrees; vertex 0 is the seed
    heads = []                       # heads[(v-1)*M + s] = target of slot s of vertex v
    acc = (f(np.arange(M * n + 1, dtype=np.float64)) /
           (C_ENV * (np.arange(M * n + 1) + 1.0))).tolist()
    buf, pos = [], 0

    def unif():
        nonlocal buf, pos
        if pos >= len(buf):
            buf, pos = rng.random(1 << 20).tolist(), 0
        pos += 1
        return buf[pos - 1]

    for v in range(1, n):
        nv = v                       # eligible vertices 0..v-1
        if frozen:
            na = len(heads)
            hits = []
            for _ in range(M):
                while True:
                    x = int(unif() * (nv + na))
                    i = x if x < nv else heads[x - nv]
                    if unif() < acc[deg[i]]:
                        break
                hits.append(i)
            for i in hits:
                deg[i] += 1
                heads.append(i)
        else:
            for _ in range(M):
                while True:
                    x = int(unif() * (nv + len(heads)))
                    i = x if x < nv else heads[x - nv]
                    if unif() < acc[deg[i]]:
                        break
                deg[i] += 1
                heads.append(i)
    return np.array(deg, dtype=np.int64), np.array(heads, dtype=np.int64)


def main():
    argv = sys.argv[1:]
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        del argv[i:i + 2]
    frozen = "--frozen" in argv
    args = [a for a in argv if not a.startswith("--")]
    n = int(args[0]) if len(args) > 0 else 1_000_000
    seed = int(args[1]) if len(args) > 1 else 1

    t0 = time.time()
    cf, p, arc, low = limits()
    t1 = time.time()
    deg, heads = simulate(n, seed, frozen)
    t2 = time.time()

    kmax = len(p) - 1
    counts = np.bincount(deg, minlength=kmax + 1)
    emp_p = counts[: kmax + 1] / n
    S_over_n = float(f(deg.astype(np.float64)).sum() / n)
    # arc pattern: distinct pairs (u, w) with an arc u -> w, D_u = 0, D_w = k
    src = np.repeat(np.arange(1, n, dtype=np.int64), M)
    key = np.unique(src * n + heads)
    u, w = key // n, key % n
    sel = deg[u] == 0
    emp_arc = np.bincount(deg[w[sel]], minlength=kmax + 1)[: kmax + 1] / n
    mean_lowK = {K: float((deg * (deg <= K)).sum() / n) for K in (10, 100, 1000)}

    res = {
        "f": "k + sqrt(k+1)", "m": M, "n": n, "seed": seed,
        "convention": "frozen" if frozen else "updated after every edge",
        "c_f": cf, "S_n/n": S_over_n,
        "p_limit": p.tolist(), "p_empirical": emp_p.tolist(),
        "arc_limit": arc.tolist(), "arc_empirical": emp_arc.tolist(),
        "sum_{k<=K} k N_k/n": mean_lowK, "sum_{k<=K} k p_k": low,
        "max in-degree / n": float(deg.max() / n),
        "seconds_theory": round(t1 - t0, 1), "seconds_simulation": round(t2 - t1, 1),
    }
    print(f"f(k) = k + sqrt(k+1), m = {M}, n = {n}, seed = {seed}, {res['convention']}")
    print(f"c_f = {cf:.5f}   S_n/n = {S_over_n:.5f}")
    print(" k   p_k(c_f)   N_k/n     c(0,k)    arcs(0,k)/n")
    for k in range(kmax + 1):
        print(f"{k:2d}  {p[k]:.5f}   {emp_p[k]:.5f}   {arc[k]:.5f}   {emp_arc[k]:.5f}")
    for K in (10, 100, 1000):
        print(f"K = {K:4d}: sum_(k<=K) k N_k/n = {mean_lowK[K]:.4f},  limit sum_(k<=K) k p_k = {low[K]:.4f}")
    print(f"max in-degree / n = {res['max in-degree / n']:.5f}")
    print(f"time: theory {res['seconds_theory']} s, simulation {res['seconds_simulation']} s")
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
