"""Affine case f(k) = k + beta: compare the limit of the paper with the Polya point tree.

Checks, for m = 2 and several beta > 0:
  1. the sequential model of Berger, Borgs, Chayes and Saberi chooses vertex k with probability
     proportional to deg'(k) + 2mu (exact algebra, checked on random degree vectors);
  2. M(d) = beta / (d/m - 1) for d > m, so c_f = m + beta;
  3. the one-arc frequencies c(i,k), computed from the recursion of the paper (two-vertex case of
     eq:rec), equal m * P(D_root = i, D_child = k) for an O-child of the root of the Polya point
     tree, computed (a) by quadrature in the age variables and (b) by Monte Carlo from the literal
     construction of the random Polya point tree with fixed out-degree m and delta = beta - m.
One process, one thread, under one minute.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import math

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

m = 2
KMAX = 6


def nb(r, t, j):
    """P(Z_t = j) for the pure birth process with rates j + r started at 0 (negative binomial)."""
    if t <= 0:
        return 1.0 if j == 0 else 0.0
    return math.exp(gammaln(j + r) - gammaln(r) - gammaln(j + 1) - r * t + j * math.log1p(-math.exp(-t)))


def check_sequential(rng):
    """BBCS sequential model, step i of a birth: compare the stated probabilities with (deg'+2mu)/norm."""
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(5, 40))
        alpha = float(rng.uniform(0, 0.95))
        u = alpha / (1 - alpha)
        i = int(rng.integers(1, m + 1))
        # random degree vector of G_{n-1}: sums to 2m(n-2); add the i-1 edges already sent
        deg = rng.multinomial(2 * m * (n - 2) - (n - 1), np.ones(n - 1) / (n - 1)) + 1.0
        extra = rng.multinomial(i - 1, np.ones(n - 1) / (n - 1))
        degp = deg + extra
        Zp = 2 * m * (n - 2) + i - 1
        at = alpha * 2 * m * (n - 1) / (2 * m * (n - 2) + 2 * m * alpha + (1 - alpha) * (i - 1))
        p_bbcs = at / (n - 1) + (1 - at) * degp / Zp
        p_ours = (degp + 2 * m * u) / (degp + 2 * m * u).sum()
        worst = max(worst, float(np.abs(p_bbcs - p_ours).max()))
    return worst


def M_series(d, beta, K=200000):
    j = np.arange(K, dtype=np.float64)
    logR = np.cumsum(np.log(m * (j + beta)) - np.log(d + m * (j + beta)))
    s = d / m                                   # R_k(d) ~ C k^{-s}; add the tail sum_{k>K} by an integral
    return float(np.exp(logR).sum() + np.exp(logR[-1]) * K / (s - 1))


def arc_recursion(beta):
    cf = m + beta
    th = cf / m
    f = lambda k: k + beta
    p = [th / (th + f(0))]
    for k in range(1, KMAX + 1):
        p.append(f(k - 1) * p[k - 1] / (th + f(k)))
    c = np.zeros((KMAX + 1, KMAX + 1))
    for s in range(1, 2 * KMAX + 1):
        for i in range(0, KMAX + 1):
            k = s - i
            if k < 1 or k > KMAX:
                continue
            rhs = f(k - 1) * c[i, k - 1] + (f(i - 1) * c[i - 1, k] if i >= 1 else 0.0)
            if i == 0:
                rhs += f(k - 1) * p[k - 1]
            c[i, k] = rhs / (th + f(i) + f(k))
    return c, np.array(p)


def arc_ppt_quadrature(beta, i, k):
    th = (m + beta) / m
    lam = beta / m                      # rate of the extra age E of an O-child

    def inner(A):
        g = lambda E: lam * math.exp(-lam * E) * (nb(beta + 1, A + E, k - 1) if k >= 1 else 0.0)
        return quad(g, 0, math.inf, limit=200)[0]

    h = lambda A: th * math.exp(-th * A) * nb(beta, A, i) * inner(A)
    return m * quad(h, 0, math.inf, limit=200)[0]


def arc_ppt_montecarlo(beta, rng, N=2_000_000):
    """Literal RPPT(m, delta) of Garavaglia-Hazra-van der Hofstad-Ray, delta = beta - m, ages in [0,1]."""
    delta = beta - m
    chi = (m + delta) / (2 * m + delta)
    y0 = rng.random(N)
    g0 = rng.gamma(m + delta, 1.0, N)                        # strength of the root: Gamma(m + delta)
    d0 = rng.poisson(np.minimum(g0 * (y0 ** (chi - 1) - 1), 1e9))              # Y-children of the root
    yc = rng.random(N) ** (1 / chi) * y0                      # age of the first O-child
    gc = rng.gamma(m + delta + 1, 1.0, N)                     # O-type strength: Gamma(m + delta + 1)
    dc = 1 + rng.poisson(np.minimum(gc * (yc ** (chi - 1) - 1), 1e9))          # its in-degree: parent + its Y-children
    tab = np.zeros((KMAX + 1, KMAX + 1))
    ok = (d0 <= KMAX) & (dc <= KMAX)
    np.add.at(tab, (d0[ok], dc[ok]), 1.0)
    return m * tab / N, m * np.sqrt(tab / N * (1 - tab / N) / N)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    print(f"1. sequential model: max |P_BBCS - (deg'+2mu)/norm| = {check_sequential(rng):.2e}")
    for beta in (0.6, 2.0, 3.5):
        cf = m + beta
        print(f"\nbeta = {beta}  (delta = {beta - m:+.1f}),  c_f = m + beta = {cf}")
        for d in (cf, cf + 1.0):
            print(f"2. M({d}) series = {M_series(d, beta):.5f},  beta/(d/m-1) = {beta / (d / m - 1):.5f}")
        c, p = arc_recursion(beta)
        mc, se = arc_ppt_montecarlo(beta, rng)
        worst_q = 0.0
        worst_z = 0.0
        for (i, k) in [(0, 1), (0, 2), (1, 1), (2, 1), (1, 3), (3, 4)]:
            q = arc_ppt_quadrature(beta, i, k)
            worst_q = max(worst_q, abs(q - c[i, k]) / c[i, k])
            worst_z = max(worst_z, abs(mc[i, k] - c[i, k]) / se[i, k])
            print(f"3. c({i},{k}): recursion {c[i, k]:.10f}  quadrature {q:.10f}  Monte Carlo {mc[i, k]:.5f}")
        print(f"   max relative difference recursion/quadrature = {worst_q:.1e};"
              f" max |Monte Carlo - recursion| = {worst_z:.2f} standard errors")
