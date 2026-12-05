"""c_f for the example f_ell of Proposition 6.3 with ell = 3, m = 2: the root of M(d) = 2.

M(d) is summed exactly up to K, and the tail is estimated by C * sum_{k>K} k^{-d/2} H_k^{-d}
(the asymptotic form of R_k(d) for these functions), with C fitted at k = K.
One process, one thread, 8 to 20 seconds of wall time.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import math

import numpy as np
from scipy.integrate import quad

ell, m = 3, 2
G = 0.5772156649015329   # Euler's constant


def harmonic(h):
    return np.log(h) + G + 1 / (2 * h) - 1 / (12 * h * h) + 1 / (120 * h ** 4)


def partial(d, K, chunk=2_000_000):
    """Return log R_K(d) and sum_{k=1}^{K} R_k(d)."""
    f0 = 12 * ell / (137 - 12 * ell)
    logR = -math.log1p(d / (m * f0))           # log R_1
    total = math.exp(logR)
    start = 1
    while start < K:
        j = np.arange(start, min(start + chunk, K), dtype=np.float64)
        H = harmonic(j + 3)
        fj = (j + 4) * H / (H + 2 + 1 / (j + 4))
        lr = logR + np.cumsum(-np.log1p(d / (m * fj)))   # log R_{j+1}
        total += np.exp(lr).sum()
        logR = lr[-1]
        start += chunk
    return logR, total


def M(d, K):
    logRK, s = partial(d, K)
    beta = d / 2
    C = math.exp(logRK) * K ** beta * (math.log(K) + G) ** d
    tail, _ = quad(lambda y: C * math.exp((1 - beta) * y) * (y + G) ** (-d),
                   math.log(K), math.inf, limit=200)
    return s + tail


if __name__ == "__main__":
    for K in (10 ** 6, 4 * 10 ** 6, 10 ** 7):
        lo, hi = 2.10, 2.20
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if M(mid, K) > m else (lo, mid)
        print(f"K = {K:>9d}:  c_f = {(lo + hi) / 2:.4f}", flush=True)
