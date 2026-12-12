import itertools
import numpy as np
from scipy import stats


def paired_summary(baseline, variant):
    a, b = np.asarray(baseline, float), np.asarray(variant, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError('Need at least two matched seed-level observations.')
    d = b - a
    n = len(d)
    sd = float(d.std(ddof=1))
    half = float(stats.t.ppf(.975, n-1) * sd / np.sqrt(n))
    pvalue = (1.0 if d.mean() == 0 else 0.0) if sd == 0 else float(stats.ttest_1samp(d, 0).pvalue)
    if n <= 18:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        sign_p = float(np.mean(np.abs(signs @ d / n) >= abs(d.mean()) - 1e-15))
    else:
        signs = np.random.default_rng(225).choice([-1, 1], size=(50000, n))
        sign_p = float((1 + np.sum(np.abs(signs @ d/n) >= abs(d.mean()))) / 50001)
    return dict(n=n, baseline_mean=float(a.mean()), baseline_sd=float(a.std(ddof=1)),
                variant_mean=float(b.mean()), variant_sd=float(b.std(ddof=1)),
                mean_difference=float(d.mean()), difference_sd=sd,
                ci_low=float(d.mean()-half), ci_high=float(d.mean()+half),
                paired_t_p=pvalue, sign_flip_p=sign_p)
