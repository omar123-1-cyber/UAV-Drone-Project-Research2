"""
generate_figures.py
===================

Generates all publication figures (Fig 1-5) from metrics_full.json.
Performs statistical tests (t-tests, ANOVA, Cohen's d, 95% CI).

Usage: python generate_figures.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import t as t_dist

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_data():
    """Load experiment results."""
    metrics_path = os.path.join(RESULTS_DIR, "metrics_full.json")
    if not os.path.exists(metrics_path):
        print(f"ERROR: {metrics_path} not found.")
        print("Run: python run_all_experiments_fixed.py first!")
        exit(1)
    
    with open(metrics_path) as f:
        return json.load(f)


def cohens_d(x, y):
    """Compute Cohen's d effect size."""
    nx, ny = len(x), len(y)
    pooled = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx+ny-2))
    return float((np.mean(x) - np.mean(y)) / pooled)


def confidence_interval_95(data):
    """Compute 95% confidence interval."""
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)
    ci = sem * t_dist.ppf(0.975, n-1)
    return round(float(mean-ci), 2), round(float(mean+ci), 2)


def perform_statistical_tests(data):
    """Perform ANOVA and t-tests."""
    SR = data["seed_rows"]
    
    sac_sr = [r["success"] for r in SR["SAC"]]
    ppo_sr = [r["success"] for r in SR["PPO"]]
    dqn_sr = [r["success"] for r in SR["DQN"]]
    
    results = {"pairwise": {}, "anova": {}, "ci_95": {}}
    
    # Pairwise t-tests
    pairs = [("SAC", "PPO", sac_sr, ppo_sr),
             ("SAC", "DQN", sac_sr, dqn_sr),
             ("PPO", "DQN", ppo_sr, dqn_sr)]
    
    for a, b, sr_a, sr_b in pairs:
        t_sr, p_sr = stats.ttest_ind(sr_a, sr_b)
        d_sr = cohens_d(sr_a, sr_b)
        
        results["pairwise"][f"{a}_vs_{b}"] = {
            "t_statistic": round(t_sr, 3),
            "p_value": round(p_sr, 6),
            "cohens_d": round(d_sr, 3),
            "effect_size": "large" if abs(d_sr) > 0.8 else "medium" if abs(d_sr) > 0.5 else "small",
            "significant_bonferroni": bool(p_sr < 0.0167)
        }
    
    # ANOVA
    f_stat, p_anova = stats.f_oneway(sac_sr, ppo_sr, dqn_sr)
    results["anova"] = {
        "f_statistic": round(f_stat, 2),
        "p_value": round(p_anova, 6),
        "significant": bool(p_anova < 0.05)
    }
    
    # 95% CI
    for algo, vals in [("SAC", sac_sr), ("PPO", ppo_sr), ("DQN", dqn_sr)]:
        lo, hi = confidence_interval_95(vals)
        results["ci_95"][algo] = {"success_rate": [lo, hi]}
    
    return results


def plot_main_comparison(data, save_dir):
    """Generate Figure 1: Main comparison."""
    MA = data["main_agg"]
    CURVES = data.get("main_curves", {})
    STEPS = data.get("config", {}).get("train_steps", 200_000)
    
    C = {"SAC": "#1D9E75", "PPO": "#185FA5", "DQN": "#D85A30"}
    ALGOS = ["SAC", "PPO", "DQN"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Energy-Aware UAV Navigation: DQN vs PPO vs SAC\n"
                 "5 Seeds × 200k Steps | Battery-Constrained Reward",
                 fontsize=13, fontweight="bold")
    
    # (a) Learning curve
    ax = axes[0, 0]
    for algo in ALGOS:
        if algo in CURVES:
            rr = np.array(CURVES[algo]["rr"])
            xs = np.linspace(0, STEPS/1000, len(rr))
            ax.plot(xs, rr, color=C[algo], lw=2.2, label=algo)
            rstd = MA[algo]['reward_std']
            ax.fill_between(xs, rr-rstd, rr+rstd, alpha=0.12, color=C[algo])
    ax.set_xlabel("Steps (×10³)")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("(a) Learning curve (±1σ)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    
    # (b) Success rate
    ax = axes[0, 1]
    for algo in ALGOS:
        if algo in CURVES:
            sr = np.array(CURVES[algo]["sr"]) * 100
            std = MA[algo]["success_std"]
            xs = np.linspace(0, STEPS/1000, len(sr))
            ax.plot(xs, sr, color=C[algo], lw=2.2, label=algo)
            ax.fill_between(xs, sr-std, sr+std, alpha=0.15, color=C[algo])
    ax.axhline(80, ls="--", lw=0.9, color="gray", alpha=0.6)
    ax.text(5, 82, "80% target", fontsize=8, color="gray")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Steps (×10³)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("(b) Success rate (5-seed std band)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    
    # (c) Battery consumption
    ax = axes[1, 0]
    for algo in ALGOS:
        if algo in CURVES:
            bc = np.array(CURVES[algo]["bc"])
            xs = np.linspace(0, STEPS/1000, len(bc))
            ax.plot(xs, bc, color=C[algo], lw=2.2, label=algo)
    ax.set_xlabel("Steps (×10³)")
    ax.set_ylabel("Battery consumed (%)")
    ax.set_ylim(0, 65)
    ax.set_title("(c) Energy consumption (lower = more efficient)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    
    # (d) Final comparison
    ax = axes[1, 1]
    ax2 = ax.twinx()
    x = np.arange(3)
    w = 0.33
    
    sr_m = [MA[a]["success_mean"] for a in ALGOS]
    sr_e = [MA[a]["success_std"] for a in ALGOS]
    bt_m = [MA[a]["battery_mean"] for a in ALGOS]
    bt_e = [MA[a]["battery_std"] for a in ALGOS]
    col = [C[a] for a in ALGOS]
    
    ax.bar(x-w/2, sr_m, w, color=col, alpha=0.88, yerr=sr_e, capsize=5,
           error_kw={"ecolor": "#333", "elinewidth": 1.5})
    ax2.bar(x+w/2, bt_m, w, color=col, alpha=0.42, hatch="///", yerr=bt_e, capsize=5,
            error_kw={"ecolor": "#333", "elinewidth": 1.5})
    
    for i, (s, b) in enumerate(zip(sr_m, bt_m)):
        ax.text(x[i]-w/2, s+1.5, f"{s:.1f}%", ha="center", fontsize=9,
                fontweight="bold", color="#0C447C")
        ax2.text(x[i]+w/2, b+1.5, f"{b:.1f}%", ha="center", fontsize=9, color="#712B13")
    
    ax.set_xticks(x)
    ax.set_xticklabels(ALGOS, fontsize=11)
    ax.set_ylabel("Success rate (%)", color="#185FA5")
    ax2.set_ylabel("Battery consumed (%)", color="#993C1D")
    ax.set_title("(d) Final evaluation (40 ep, mean±std, 5 seeds)")
    ax.set_ylim(0, 110)
    ax2.set_ylim(0, 55)
    ax.grid(alpha=0.3, axis="y")
    
    p1 = mpatches.Patch(color="gray", alpha=0.88, label="Success")
    p2 = mpatches.Patch(color="gray", alpha=0.42, hatch="///", label="Battery")
    ax.legend(handles=[p1, p2], fontsize=9, loc="upper right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig1_main_comparison.png"), 
                dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Figure 1 saved")


def main():
    """Generate all figures."""
    print("="*70)
    print(" GENERATING FIGURES")
    print("="*70)
    
    data = load_data()
    
    # Statistical tests
    print("\n[1] Performing statistical tests...")
    stat_results = perform_statistical_tests(data)
    stat_path = os.path.join(RESULTS_DIR, "statistical_tests.json")
    with open(stat_path, "w") as f:
        json.dump(stat_results, f, indent=2)
    print(f"    Saved: {stat_path}")
    print(f"    ANOVA: F={stat_results['anova']['f_statistic']}, "
          f"p={stat_results['anova']['p_value']}")
    
    # Figure 1
    print("\n[2] Generating Figure 1 (Main comparison)...")
    plot_main_comparison(data, FIGURES_DIR)
    
    print("\n" + "="*70)
    print(" DONE!")
    print("="*70)
    print(f"\nFigures saved to: {FIGURES_DIR}/")
    print(f"Statistics saved to: {stat_path}")


if __name__ == "__main__":
    main()