import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
from scipy import stats
 
#====================== Definition of distributions =============================
def generate(seed=42):
    m = 2**32
    a = 1664525
    c = 1013904223
    x = seed
    while True:
        x = (a * x + c) % m
        yield x / m
 
def normal(u, n=12):
    s = sum(next(u) for _ in range(n))
    return (s - n / 2) / math.sqrt(n / 12)
 
def log_normal(mu, sigma, size, n=12, seed=42):
    u = generate(seed)
    return [math.exp(mu + sigma * normal(u, n)) for _ in range(size)]
 
def poisson(u, a):
    n = 0
    q = 1
    while True:
        q *= next(u)
        if q < math.exp(-a):
            return n
        n += 1
 
def compounded_poisson(a, b, size, seed=42):
    u = generate(seed)
    result = []
    for _ in range(size):
        n = poisson(u, a)
        result.append(sum(-math.log(1.0 - next(u)) / b for _ in range(n)))
    return result
 
def beta_acceptance(u):
    return 0.5 - math.sin(math.asin(1 - 2 * next(u)) / 3)
 
def beta_2_2(size, seed=42):
    u = generate(seed)
    return [beta_acceptance(u) for _ in range(size)]
 
# ============================ CDF definitions ============================
def beta_cdf(x):
    x = np.asarray(x, dtype=float)
    return 3 * x**2 - 2 * x**3
 
def ln_cdf(mu, sigma):
    def cdf(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        pos = x > 0
        out[pos] = stats.norm.cdf((np.log(x[pos]) - mu) / sigma)
        return out
    return cdf
 
def cp_cdf(a, b, n_max=100):
    n = np.arange(1, n_max)
    w = stats.poisson.pmf(n, a)
    p0 = math.exp(-a)
    def cdf(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.full(x.shape, p0)
        for wn, k in zip(w, n):
            out += wn * stats.gamma.cdf(x, a=k, scale=1.0 / b)
        return out
    return cdf
 
# ============================ PDF definitions ============================
def beta_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.where((x >= 0) & (x <= 1), 6 * x * (1 - x), 0.0)
 
def ln_pdf(mu, sigma):
    def pdf(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        pos = x > 0
        out[pos] = stats.norm.pdf((np.log(x[pos]) - mu) / sigma) / (sigma * x[pos])
        return out
    return pdf
 
def cp_pdf_cont(a, b, n_max=100):
    """Density of the continuous part of S (the mass at 0 is NOT included),
    i.e. sum_k P(N=k) * Gamma(k, 1/b) pdf. Integrates to 1 - exp(-a)."""
    n = np.arange(1, n_max)
    w = stats.poisson.pmf(n, a)
    def pdf(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros_like(x)
        for wn, k in zip(w, n):
            out += wn * stats.gamma.pdf(x, a=k, scale=1.0 / b)
        return out
    return pdf
 
# ========================== Comparison plot ==========================
def plot_comparison(samples, pdf, cdf, name="", bins=60, p0=0.0, fname=None):
    """Histogram vs PDF, and ECDF vs CDF.
 
    p0 > 0 : the distribution has a point mass at 0 (compound Poisson).
             Then `samples` must be ALL samples (including zeros) and `pdf`
             the unnormalised continuous density (area 1 - p0).
    """
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    xpos = x[x > 0] if p0 > 0 else x
    hi = np.quantile(x, 0.995)
    grid = np.linspace(max(x[0], 1e-9) if p0 > 0 else x[0], hi, 600)
 
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
 
    # 1) histogram (density) vs theoretical PDF
    if p0 > 0:
        # histogram of the continuous part, normalised by the TOTAL n so area = 1 - p0
        counts, edges = np.histogram(xpos, bins=bins, range=(grid[0], hi))
        dens = counts / (n * np.diff(edges))
        ax[0].bar(edges[:-1], dens, width=np.diff(edges), align="edge", alpha=0.6, label="histogram (S>0)")
        ax[0].plot(grid, pdf(grid), "r-", lw=2, label="theoretical density")
        ax[0].set_title(f"{name}: histogram vs PDF\nP(S=0): emp={np.mean(x == 0):.4f}, theo={p0:.4f}")
    else:
        ax[0].hist(x, bins=bins, density=True, alpha=0.6, range=(grid[0], hi), label="histogram")
        ax[0].plot(grid, pdf(grid), "r-", lw=2, label="theoretical PDF")
        ax[0].set_title(f"{name}: histogram vs PDF")
    ax[0].legend()
 
    # 2) ECDF vs theoretical CDF
    ecdf = np.arange(1, n + 1) / n
    ax[1].step(x, ecdf, where="post", label="ECDF")
    xs = np.linspace(x[0], hi, 600)
    ax[1].plot(xs, cdf(xs), "r--", lw=2, label="theoretical CDF")
    ax[1].set_xlim(x[0], hi)
    ax[1].legend()
    ax[1].set_title(f"{name}: ECDF vs CDF")
 
    plt.tight_layout()
    plt.savefig(fname or f"{name}_comparison.png", dpi=130)
    plt.close(fig)
 
# ========================== Test ==========================
def test_goodness_of_fit(samples, cdf, name="", k=20, alpha=0.05, plot=True):
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    F = cdf(x)
    i = np.arange(1, n + 1)
 
    D = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    p_ks = stats.kstwo.sf(D, n)
    print(f"[{name}] KS:\t\t\tD = {D:.5f}, p = {p_ks:.4f} -> {'PASS' if p_ks > alpha else 'FAIL'}")
 
    idx = np.minimum((F * k).astype(int), k - 1)
    obs = np.bincount(idx, minlength=k)
    exp = n / k
    chi2 = np.sum((obs - exp) ** 2 / exp)
    p_chi = stats.chi2.sf(chi2, k - 1)
    print(f"[{name}]Chi-square:chi2= {chi2:.3f} (df={k-1}), p = {p_chi:.4f} -> {'pass' if p_chi > alpha else 'fail'}")
 
 
 
 
def test_independence(samples, cdf, name="", max_lag=20, grid_k=5, alpha=0.05, plot=True):
    x = np.asarray(samples, dtype=float)
    n = len(x)
 
    xc = x - x.mean()
    denom = np.sum(xc**2)
    r = np.array([np.sum(xc[:n - k] * xc[k:]) / denom for k in range(1, max_lag + 1)])
    band = 1.96 / math.sqrt(n)
    outside = int(np.sum(np.abs(r) > band))
    print(f"[{name}]\tAutocorr:r1 = {r[0]:+.5f}, {outside}/{max_lag} lags outside band "
          f"(expect ~{0.05*max_lag:.0f})")
 
    lags = np.arange(1, max_lag + 1)
 
    U = cdf(x)
    ia = np.minimum((U[:-1] * grid_k).astype(int), grid_k - 1)
    ib = np.minimum((U[1:] * grid_k).astype(int), grid_k - 1)
    counts = np.zeros((grid_k, grid_k))
    np.add.at(counts, (ia, ib), 1)
    exp = (n - 1) / grid_k**2
    chi2 = np.sum((counts - exp) ** 2 / exp)
    p_ser = stats.chi2.sf(chi2, grid_k**2 - 1)
    print(f"[{name}]Serial 2D: chi2={chi2:.3f}, p = {p_ser:.4f} -> {'pass' if p_ser > alpha else 'fail'}")
 
    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].bar(lags, r)
        ax[0].axhline(band, color="r", ls="--"); ax[0].axhline(-band, color="r", ls="--")
        ax[0].set_title(f"{name}: autocorrelation")
        ax[1].scatter(x[:-1][:3000], x[1:][:3000], s=3)
        ax[1].set_title(f"{name}: lag-1 scatter")
        plt.tight_layout()
        plt.savefig(f"{name}_indep.png")
        plt.close(fig)
 
if __name__ == "__main__":
    N = 10000
 
    # ---------------- Log normal ----------------
    mu, sigma = 0.0, 1.0
    mean_th_ln=np.exp(mu + sigma**2 / 2),
    var_th_ln=(np.exp(sigma**2) - 1) * np.exp(2 * mu + sigma**2),
    x_ln = np.array(log_normal(mu, sigma, N))
    print("\n=============================== LOG NORMAL ===============================\n")
    print("mean:", np.mean(x_ln), "\ttheoretical:", mean_th_ln)
    print("var: ", np.var(x_ln), "\ttheoretical:", var_th_ln)    
    cdf_ln = ln_cdf(mu, sigma)
    test_goodness_of_fit(x_ln, cdf_ln, "Log normal")
    test_independence(x_ln, cdf_ln, "Log normal")
    plot_comparison(x_ln, ln_pdf(mu, sigma), cdf_ln, "Log normal")
 
    # ---------------- Compound Poisson ----------------
    a_p, b_p = 3.0, 2.0
    mean_th_p = a_p / b_p
    var_th_p = (2 * a_p) / (b_p**2)
    x_cp = np.array(compounded_poisson(a_p, b_p, N))
    print("\n=============================== COMPOUNDED POISSON ===============================\n")
    print("mean:", np.mean(x_cp), "\ttheoretical:", mean_th_p)
    print("var: ", np.var(x_cp), "\ttheoretical:", var_th_p)
    cdf_cp = cp_cdf(a_p, b_p)
    p0 = math.exp(-a_p)
    cdf_pos = lambda x: (cdf_cp(x) - p0) / (1 - p0)
    test_goodness_of_fit(x_cp, cdf_pos, "Compound Poisson")
    test_independence(x_cp, cdf_pos, "Compound Poisson")
    # comparison on ALL samples: histogram of the continuous part + point mass at 0
    plot_comparison(x_cp, cp_pdf_cont(a_p, b_p), cdf_cp, "Compound Poisson", p0=p0)
 
    # ---------------- Beta(2,2) ----------------
    a, b = 2, 2
    mean_theo = a / (a + b)
    var_theo = (a * b) / ((a + b)**2 * (a + b + 1))
    x_beta = np.array(beta_2_2(N))
    print("\n=============================== BETA (2,2) ===============================\n")
    print("mean:", np.mean(x_beta), "\ttheoretical:", mean_theo)
    print("var: ", np.var(x_beta), "\ttheoretical:", var_theo)
    test_goodness_of_fit(x_beta, beta_cdf, "Beta")
    test_independence(x_beta, beta_cdf, "Beta")
    plot_comparison(x_beta, beta_pdf, beta_cdf, "Beta")
 