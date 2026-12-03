
from dataclasses import replace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab7 import (MallSim, Params, Dist, run_replications, sweep_param,
                  t_half_width, mean_time_series, plot_time_series,
                  replications_ci)


#======================= Christmas parameters =============================
def christmas_params() -> Params:
# Distributions reference to lab5 
    return replace(
        Params(),
        # demand
        arrival_rate    = 25.0,         # Christmas peak: 67 % more than base
        mean_group_size = 3.0,          # increase the amount of mean group

        # extended evening profile stays high until 22:00, closes at 23:00
        hourly_profile  = tuple([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,   # 00-07
            0.4, 0.7, 1.1, 1.4,                          # 08-11
            1.6, 1.8, 1.7, 1.6,                          # 12-15
            1.5, 1.7, 1.9, 1.8,                          # 16-19
            1.5, 1.2, 0.5, 0.0,                          # 20-23
        ]),

        # routing: more gift shopping, less food court
        p_supermarket       = 0.30,
        p_gallery           = 0.55,
        p_foodcourt         = 0.15,
        p_second_activity   = 0.45,     # more people do a second zone
        mean_shops_visited  = 6.0,      # visit more shop per trip

        # concourse walk
        concourse_walk = Dist("uniform", 3.5, 0.1),

        # checkout: compound Poisson with MORE items per basket (a=6, cv2 almost  0.33)
        # E[S]=4.5 min
        checkout_service = Dist("compound_poisson", 4.5, 1.0 / 3.0),

        # shop dwell: compound Poisson with more items per shop (a=5, cv2=0.4)
        # E[S]=10 min 
        shop_dwell = Dist("compound_poisson", 10.0, 0.4),

        # gate: uniform, slightly longer
        gate_service = Dist("uniform", 1.0, 0.1),

        # more cashiers: mall opens extra registers for christmas
        n_cashiers = 40,
    )


# =============== Simulation simulator =================
class QueueSim(MallSim):

    def __init__(self, p: Params):
        super().__init__(p)
        self._sm_q_since: dict = {}
        self.sm_entry_waits: list = []
        self.outside_waits:  list = []

    def enter_supermarket(self, v):
        full = not self.supermarket.has_room(v.n_people)
        super().enter_supermarket(v)
        if full:
            self._sm_q_since[v.id] = self.t

    def on_checkout_done(self, ev):
        before = {x.id for x in self.supermarket.queue}
        super().on_checkout_done(ev)
        after  = {x.id for x in self.supermarket.queue}
        for vid in before - after:
            self.sm_entry_waits.append(self.t - self._sm_q_since.pop(vid, self.t))

    def _release_parking(self):
        before = [x for x in self.outside_queue if not x.done]
        super()._release_parking()
        for x in before:
            if x.zone.name == "parking_walk" and x.t_parked == self.t:
                self.outside_waits.append(self.t - x.t_arrival)


def critical_kpis(sim: QueueSim) -> dict:
    p, ts, st = sim.p, sim.stats.ts_occ, sim.stats
    park  = np.asarray(ts.get("parking",        [0]))
    smq   = np.asarray(ts.get("sm_entry_queue", [0]))
    outq  = np.asarray(ts.get("outside_queue",  [0]))
    cq    = np.asarray(ts.get("cashier_queue",  [0]))
    n_arr = max(1, st.n_arrivals_total)
    n_out_wait = len(sim.outside_waits) + st.n_reneged_outside
    return {
        "peak cashier queue":        float(cq.max()),
        "peak sm entry queue":       float(smq.max()),
        "peak outside queue":        float(outq.max()),
        "minutes parking full":      float((park >= p.parking_capacity).sum() * p.sample_period),
        "P(car waits outside)":      n_out_wait / n_arr,
        "mean outside wait":         float(np.mean(sim.outside_waits)) if sim.outside_waits else 0.0,
        "p balk":                    st.n_balked / n_arr,
        "peak parking":              float(park.max()),
        "mean sojourn":              sim.stats.summary()["mean sojourn"],
        "cashier utilization":       sim.stats.summary()["cashier utilization"],
        "n_censored":                st.n_censored,
    }


def replicate(p: Params, n_reps: int, seed0: int = 1000) -> pd.DataFrame:
    rows = []
    for i in range(n_reps):
        sim = QueueSim(replace(p, seed=seed0 + i))
        sim.run()
        rows.append(critical_kpis(sim))
    return pd.DataFrame(rows)


# ================== grid experiment ====================
def grid_experiment(base: Params, sm_caps, park_caps, n_reps: int = 10) -> pd.DataFrame:
    rows = []
    for sc in sm_caps:
        for pc in park_caps:
            df  = replicate(replace(base, supermarket_capacity=sc,
                                    parking_capacity=pc), n_reps)
            row = {"supermarket_capacity": sc, "parking_capacity": pc}
            for k in df.columns:
                v = df[k].values
                row[k]       = v.mean()
                row[k + " hw"] = t_half_width(v.std(ddof=1), len(v)) if len(v) > 1 else 0.0
            rows.append(row)
            print(f"  sm_cap={sc:5d}  park_cap={pc:5d}  "
                  f"peak smq={row['peak sm entry queue']:7.1f}  "
                  f"peak outq={row['peak outside queue']:6.1f}  "
                  f"P(wait out)={row['P(car waits outside)']:.3f}")
    return pd.DataFrame(rows)



# ========================= plot ==================================

def plot_heatmaps(df: pd.DataFrame, fname="exp_queues_heatmaps.png"):
    panels = [
        ("peak sm entry queue",   "Peak supermarket entry queue (groups)"),
        ("mean outside wait",     "Mean outside wait (min)"),
        ("minutes parking full",  "Minutes with parking full"),
        ("P(car waits outside)",  "P(car waits outside or reneges)"),
    ]
    sm = sorted(df["supermarket_capacity"].unique())
    pk = sorted(df["parking_capacity"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (k, title) in zip(axes.flat, panels):
        if k not in df.columns:
            ax.set_visible(False); continue
        M = (df.pivot(index="supermarket_capacity", columns="parking_capacity", values=k)
               .loc[sm, pk].values)
        im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(pk)), pk)
        ax.set_yticks(range(len(sm)), sm)
        ax.set_xlabel("parking_capacity (cars)")
        ax.set_ylabel("supermarket_capacity (people)")
        ax.set_title(title)
        for i in range(len(sm)):
            for j in range(len(pk)):
                ax.text(j, i, f"{M[i, j]:.3g}", ha="center", va="center",
                        color="w" if M[i, j] < np.nanmax(M) * 0.6 else "k", fontsize=8)
        fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")


def plot_scenario_series(scenarios: dict, n_reps: int = 10,
                         fname="exp_queues_time_series.png"):
    keys = [("cashier_queue",  "Cashier queue (groups)"),
            ("sm_entry_queue", "Supermarket entry queue (groups)"),
            ("parking",        "Parking occupancy (cars)"),
            ("outside_queue",  "Outside queue (cars)")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for label, p in scenarios.items():
        runs = {k: [] for k, _ in keys}
        t    = None
        for i in range(n_reps):
            sim = QueueSim(replace(p, seed=1000 + i))
            sim.run()
            t = np.asarray(sim.stats.ts_t)
            for k, _ in keys:
                runs[k].append(sim.stats.ts_occ.get(k, [0] * len(t)))
        n    = min(len(r) for k, _ in keys for r in runs[k])
        hour = p.t_start_hour + t[:n] / 60.0
        for ax, (k, title) in zip(axes.flat, keys):
            mat = np.array([r[:n] for r in runs[k]], dtype=float)
            mu, sd = mat.mean(0), mat.std(0, ddof=1)
            line, = ax.plot(hour, mu, lw=1.6, label=label)
            ax.fill_between(hour, mu - sd, mu + sd, alpha=0.15, color=line.get_color())
            ax.set_title(title)
            ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("clock hour")
    axes[0, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")

# base vs christmas  comparison
def plot_base_vs_christmas(ci_base: pd.DataFrame, ci_xmas: pd.DataFrame,
                           fname: str = "christmas_comparison.png"):
    panels = [
        ("mean sojourn",         "Mean sojourn (min)"),
        ("cashier utilization",  "Cashier utilization"),
        ("counter utilization",  "Counter utilization"),
        ("peak cashier queue",   "Peak cashier queue (groups)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    colors = ["steelblue", "crimson"]
    labels = ["Base (λ=15)", "Christmas (λ=25)"]
    for ax, (kpi, title) in zip(axes.flat, panels):
        for i, (ci, col) in enumerate(zip([ci_base, ci_xmas], colors)):
            if kpi not in ci.index:
                continue
            m  = ci.loc[kpi, "mean"]
            hw = ci.loc[kpi, "half_width"]
            ax.bar(i, m, 0.5, yerr=hw, capsize=6, color=col, alpha=0.85, label=labels[i])
        ax.set_title(title)
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    plt.suptitle("Base vs Christmas scenario", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")

# sweep n cashier for base and cristmas 
def plot_cashier_sweep_christmas(base: Params, xmas: Params, fname: str):
    cashier_vals = [20, 25, 30, 35, 40, 50, 60]
    kpis = ["peak cashier queue", "P(car waits)", "mean sojourn"]
    rows_base, rows_xmas = [], []
    for n_c in cashier_vals:
        for rows, p_ref in [(rows_base, base), (rows_xmas, xmas)]:
            p_c    = replace(p_ref, n_cashiers=n_c)
            df_rep = run_replications(p_c, n_reps=7)
            row    = {"n_cashiers": n_c}
            for k in kpis:
                vals      = df_rep[k].dropna().values
                row[k]    = float(np.mean(vals))
                row[k+" hw"] = t_half_width(float(np.std(vals, ddof=1)), len(vals)) if len(vals) > 1 else 0.0
            rows.append(row)
        print(f"  n_cashiers={n_c} done")
    df_b = pd.DataFrame(rows_base)
    df_x = pd.DataFrame(rows_xmas)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kpi, ylabel in zip(axes, kpis, ["groups", "probability", "minutes"]):
        for df, lbl, color in [(df_b, "Base (λ=15)", "steelblue"),
                               (df_x, "Christmas (λ=25)", "crimson")]:
            hw_col = kpi + " hw"
            ax.errorbar(df["n_cashiers"], df[kpi],
                        yerr=df[hw_col] if hw_col in df.columns else None,
                        marker="o", capsize=4, color=color, label=lbl)
        ax.set_xlabel("n_cashiers")
        ax.set_ylabel(ylabel)
        ax.set_title(kpi)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")


# ======================= Evaluation ===============================
if __name__ == "__main__":
    pd.set_option("display.width", 200)
    base = Params()
    xmas = christmas_params()

    # 1 original grid: supermarket_capacity x parking_capacity (base params)
    print("\n1. grid supermarket_capacity × parking_capacity (base params)")
    sm_caps   = [3000, 1500, 1000, 800, 600]
    park_caps = [4700, 2500, 2000, 1800, 1700]
    df_grid   = grid_experiment(base, sm_caps, park_caps, n_reps=8)
    df_grid.to_csv("exp_queues_grid.csv", index=False)
    cols = ["supermarket_capacity", "parking_capacity", "peak sm entry queue",
            "peak outside queue", "minutes parking full", "P(car waits outside)", "p balk"]
    print(df_grid[cols].round(3).to_string(index=False))
    plot_heatmaps(df_grid)

    # 2 Time series representative scenarios (base params)
    print("\n2. time series of representative scenarios")
    scenarios = {
        "base (3000 ppl, 4700 cars)":   base,
        "entry queue (800 ppl, 4700)":  replace(base, supermarket_capacity=800),
        "both queues (800 ppl, 1800)":  replace(base, supermarket_capacity=800,
                                                 parking_capacity=1800),
    }
    plot_scenario_series(scenarios, n_reps=8)

    # 3. Base vs Christmas: CI comparison (new distributions)
    print("\n3. base vs Christmas CI comparison (new distributions)")
    ci_base = replications_ci(base, n_reps=15)
    ci_xmas = replications_ci(xmas, n_reps=15)
    print("\n   KPI comparison (mean ± half-width):")
    for k in ["mean sojourn", "cashier utilization", "counter utilization",
              "peak cashier queue", "P(car waits)", "minutes parking full",
              "n_censored", "p balk"]:
        if k in ci_base.index and k in ci_xmas.index:
            mb = ci_base.loc[k, "mean"];  hwb = ci_base.loc[k, "half_width"]
            mx = ci_xmas.loc[k, "mean"];  hwx = ci_xmas.loc[k, "half_width"]
            print(f"   {k:28s}  base={mb:8.2f}±{hwb:.2f}  xmas={mx:8.2f}±{hwx:.2f}")
    plot_base_vs_christmas(ci_base, ci_xmas, "christmas_comparison.png")

    # 4. Time series: base vs Christmas day occupancy
    print("\n4. time series: base vs Christmas occupancy")
    xmas_scenarios = {
        "Base (λ=15, 30 cashiers)":        base,
        "Christmas (λ=25, 40 cashiers)":   xmas,
        "Christmas + tight parking (1800)": replace(xmas, parking_capacity=1800),
    }
    plot_scenario_series(xmas_scenarios, n_reps=8, fname="christmas_time_series.png")

    # 5. Cashier sweep how many cashiers does Christmas need ?
    print("\n5. cashier sweep: base vs Christmas (compound_poisson checkout)")
    plot_cashier_sweep_christmas(base, xmas, "christmas_cashier_sweep.png")
