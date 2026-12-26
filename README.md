# The local limit of preferential attachment graphs with fixed out-degree and an asymptotically linear attachment function

Yitzchak Shmalo, December 2026. Zenodo: https://doi.org/10.5281/zenodo.24860197

Every new vertex sends m >= 1 edges to older vertices. Each endpoint is chosen with probability proportional to
f(in-degree), where f > 0 and f(k)/k -> a in [0, infinity). In-degrees are either updated after every edge or frozen
during a birth. Put R_k(d) = prod_{j<k} m f(j)/(d + m f(j)) and M(d) = sum_{k>=1} R_k(d).

The paper proves that

- S_n/n converges almost surely to c_f. If M(ma) >= m, c_f is the root of M(c_f) = m with c_f >= ma; otherwise
  c_f = ma;
- the in-degree distribution converges almost surely in l^1 to p_k(c_f) = R_k(c_f) - R_{k+1}(c_f), the law of a pure
  birth process with rates f(k) at an independent exponential time with mean m/c_f;
- if M(ma) >= m, the graphs converge locally almost surely to an infinite random tree, and the probability of every
  finite ball is given by a finite recursion for degree-labelled pattern frequencies;
- if M(ma) < m, for every L at least a fraction 1 - M(ma)/m of the vertices have more than L vertices within
  distance two, so there is no locally finite local limit;
- for m = 2 there are three attachment functions that differ only at 0 and have M(ma) = 1, 2, 3.

This is the sequel to the sublinear case f(k)/k -> 0
(https://github.com/yspennstate/sublinear-attachment-local-limit, https://doi.org/10.5281/zenodo.24298547). It
concerns Open Problem 24 (Deijfen, van der Hofstad) of Aletti et al., "Open problems in stochastic reinforcement
models".

## Files

- `main.tex`, [`main.pdf`](main.pdf): the paper (amsart).
- `code/simulate.py`: simulates the process for f(k) = k + sqrt(k+1), m = 2. It compares S_n/n, the degree counts
  N_k/n, the truncated first moments and the frequencies of the one-arc patterns with their limits. Usage:
  `python simulate.py [n] [seed] [--frozen] [--out FILE]`. Defaults: n = 10^6, seed = 1, in-degrees updated after
  every edge. Needs Python 3 and NumPy. One process, one thread, about ten seconds for n = 10^6.
- `data/*.json`: outputs of the four runs in Table 1 of the paper (seeds 1 and 2 with updated in-degrees, seeds 3
  and 4 with frozen in-degrees).
- `tools/cf_example.py`: computes c_f = 2.142... for the example of Proposition 6.3 with ell = 3 (NumPy and SciPy,
  one thread, 8 to 20 seconds).
- `tools/affine_check.py`: for affine f(k) = k + beta, checks numerically the comparison of Remark 6.4 with the
  Polya point tree (NumPy and SciPy, one thread, under a minute).

To reproduce Table 1:

```
cd code
python simulate.py 1000000 1 --out ../data/updated_seed1.json
python simulate.py 1000000 2 --out ../data/updated_seed2.json
python simulate.py 1000000 3 --frozen --out ../data/frozen_seed3.json
python simulate.py 1000000 4 --frozen --out ../data/frozen_seed4.json
```

## License

MIT, see `LICENSE`.
