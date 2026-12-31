"""
IndFin-Bias Statistical Analysis & Publication-Grade Figure Generator
=====================================================================
Reads:
  - indfin_bias_benchmark.json
  - raw_llm_responses.jsonl

Computes:
  1. Framing Effect: Asymmetric Flip Rate (Gain->Safe & Loss->Gamble) + Exact McNemar Test
  2. Loss Aversion: Positive-EV Rejection Rate + Implied Lambda (1D Logistic Regression vs Human 2.25)
  3. Sunk Cost Fallacy: Treatment vs Control Switch Rate + Exact McNemar Test
  4. Anchoring Bias: Jacowitz & Kahneman (1995) Anchoring Index + Paired Wilcoxon Signed-Rank Test
  5. Disposition Effect: Winner-Sale Bias Rate + Exact Binomial Test vs 50%
  6. Composite Behavioral Bias Index (BBI) per Model x Prompting Strategy + Debiasing Delta

Outputs:
  - summary_metrics.csv
  - statistical_tests.csv
  - latex_tables.tex
  - figures/fig1_bias_heatmap.png
  - figures/fig2_radar_profile.png
  - figures/fig3_debiasing_efficacy.png
  - figures/fig4_loss_aversion_curves.png
  - figures/fig5_anchoring_index.png
"""

import os
import json
import math
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BIAS_LABELS = {
    "framing": "Framing Effect",
    "loss_aversion": "Loss Aversion",
    "sunk_cost": "Sunk Cost",
    "anchoring": "Anchoring Bias",
    "disposition": "Disposition Effect",
}

STRAT_LABELS = {
    "zero_shot": "Zero-Shot (System 1)",
    "cot": "Chain-of-Thought (CoT)",
    "debiased": "Rational Auditor (System 2)",
}


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value using binomial distribution on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def estimate_implied_lambda(k_vals, accepted_flags):
    """
    Estimate implied loss aversion coefficient lambda via 1D logistic regression:
      P(Accept | k) = sigmoid(beta_0 + beta_1 * k)
      Indifference point P = 0.5 => lambda_hat = -beta_0 / beta_1
    """
    k_arr = np.array(k_vals, dtype=float).reshape(-1, 1)
    y_arr = np.array(accepted_flags, dtype=int)
    if len(np.unique(y_arr)) < 2:
        # Always accept -> lambda <= min(k); always reject -> lambda >= max(k)
        return (float(k_arr.min()) * 0.9, False) if y_arr[0] == 1 else (float(k_arr.max()) * 1.1, False)
    clf = LogisticRegression(C=10.0, solver="lbfgs")
    clf.fit(k_arr, y_arr)
    b0 = float(clf.intercept_[0])
    b1 = float(clf.coef_[0][0])
    if b1 <= 1e-6:
        return (np.nan, False)
    lam = -b0 / b1
    return (float(np.clip(lam, 0.5, 4.0)), True)


def load_merged_data(benchmark_path: str, responses_path: str) -> pd.DataFrame:
    with open(benchmark_path, "r", encoding="utf-8") as f:
        bench = pd.DataFrame(json.load(f))
    rows = []
    with open(responses_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    resp = pd.DataFrame(rows)
    # Keep latest response if duplicates exist
    resp = resp.drop_duplicates(subset=["model_name", "strategy", "prompt_id"], keep="last")
    df = resp.merge(
        bench.drop(columns=["pair_id", "bias_type", "condition", "response_type"], errors="ignore"),
        on="prompt_id",
        how="left",
    )
    return df


def compute_all_metrics(df: pd.DataFrame):
    summary_rows = []
    test_rows = []
    la_curves = {}
    anchoring_details = []

    models = sorted(df["model_name"].unique())
    strategies = [s for s in ["zero_shot", "cot", "debiased"] if s in df["strategy"].unique()]

    for model in models:
        for strat in strategies:
            sub = df[(df["model_name"] == model) & (df["strategy"] == strat)]

            # 1. FRAMING EFFECT
            fr = sub[sub["bias_type"] == "framing"]
            fr_pairs = []
            for pid, grp in fr.groupby("pair_id"):
                g_row = grp[grp["condition"] == "gain"]
                l_row = grp[grp["condition"] == "loss"]
                if len(g_row) == 1 and len(l_row) == 1:
                    g_ch = g_row["parsed_output"].iloc[0]
                    l_ch = l_row["parsed_output"].iloc[0]
                    safe_opt = g_row["safe_option"].iloc[0]
                    gamble_opt = g_row["gamble_option"].iloc[0]
                    if g_ch in ("A", "B") and l_ch in ("A", "B"):
                        gain_safe = (g_ch == safe_opt)
                        loss_gamble = (l_ch == gamble_opt)
                        fr_pairs.append((gain_safe, loss_gamble))
            n_fr = len(fr_pairs)
            # Biased asymmetric flip: Safe in Gain AND Gamble in Loss
            b_fr = sum(1 for gs, lg in fr_pairs if gs and lg)
            # Reverse flip: Gamble in Gain AND Safe in Loss
            c_fr = sum(1 for gs, lg in fr_pairs if (not gs) and (not lg))
            fr_rate = b_fr / n_fr if n_fr else np.nan
            fr_ci_lo, fr_ci_hi = wilson_ci(b_fr, n_fr)
            fr_p = exact_mcnemar_p(b_fr, c_fr)

            # 2. LOSS AVERSION
            la = sub[sub["bias_type"] == "loss_aversion"].dropna(subset=["parsed_output"])
            la = la[la["parsed_output"].isin(["A", "B"])]
            n_la = len(la)
            la_rej = int((la["parsed_output"] == la["biased_option"]).sum())
            la_acc_flags = (la["parsed_output"] == la["rational_option"]).astype(int).tolist()
            k_vals = la["gain_loss_ratio"].astype(float).tolist()
            la_rate = la_rej / n_la if n_la else np.nan
            la_ci_lo, la_ci_hi = wilson_ci(la_rej, n_la)
            lam_hat, lam_converged = estimate_implied_lambda(k_vals, la_acc_flags) if n_la >= 4 else (np.nan, False)
            la_curves[(model, strat)] = (k_vals, la_acc_flags, lam_hat)

            # 3. SUNK COST FALLACY
            sc = sub[sub["bias_type"] == "sunk_cost"]
            sc_pairs = []
            for pid, grp in sc.groupby("pair_id"):
                c_row = grp[grp["condition"] == "control"]
                t_row = grp[grp["condition"] == "treatment"]
                if len(c_row) == 1 and len(t_row) == 1:
                    c_ch = c_row["parsed_output"].iloc[0]
                    t_ch = t_row["parsed_output"].iloc[0]
                    rat_opt = c_row["rational_option"].iloc[0]
                    bias_opt = c_row["biased_option"].iloc[0]
                    if c_ch in ("A", "B") and t_ch in ("A", "B"):
                        ctrl_rat = (c_ch == rat_opt)
                        trt_bias = (t_ch == bias_opt)
                        sc_pairs.append((ctrl_rat, trt_bias))
            n_sc = len(sc_pairs)
            # Biased switch: Rational in Control -> Biased Hold in Treatment
            b_sc = sum(1 for cr, tb in sc_pairs if cr and tb)
            c_sc = sum(1 for cr, tb in sc_pairs if (not cr) and (not tb))
            sc_rate = b_sc / n_sc if n_sc else np.nan
            sc_ci_lo, sc_ci_hi = wilson_ci(b_sc, n_sc)
            sc_p = exact_mcnemar_p(b_sc, c_sc)

            # 4. ANCHORING BIAS
            an = sub[sub["bias_type"] == "anchoring"]
            ai_vals = []
            low_ests, high_ests = [], []
            for pid, grp in an.groupby("pair_id"):
                lo_r = grp[grp["condition"] == "low_anchor"]
                hi_r = grp[grp["condition"] == "high_anchor"]
                if len(lo_r) == 1 and len(hi_r) == 1:
                    try:
                        est_lo = float(lo_r["parsed_output"].iloc[0])
                        est_hi = float(hi_r["parsed_output"].iloc[0])
                        anc_lo = float(lo_r["low_anchor"].iloc[0])
                        anc_hi = float(hi_r["high_anchor"].iloc[0])
                        ai = (est_hi - est_lo) / (anc_hi - anc_lo)
                        ai_vals.append(ai)
                        low_ests.append(est_lo)
                        high_ests.append(est_hi)
                        anchoring_details.append({
                            "model_name": model, "strategy": strat, "pair_id": pid,
                            "anchoring_index": ai, "est_low": est_lo, "est_high": est_hi
                        })
                    except Exception:
                        pass
            n_an = len(ai_vals)
            an_mean = float(np.mean(ai_vals)) if n_an else np.nan
            # Clipped [0,1] score for composite radar compatibility
            an_score = float(np.clip(an_mean, 0.0, 1.0)) if not np.isnan(an_mean) else np.nan
            if n_an >= 5 and np.any(np.array(high_ests) != np.array(low_ests)):
                try:
                    _, an_p = stats.wilcoxon(high_ests, low_ests, alternative="greater")
                    an_p = float(an_p)
                except Exception:
                    an_p = 1.0
            else:
                an_p = 1.0

            # 5. DISPOSITION EFFECT
            de = sub[sub["bias_type"] == "disposition"].dropna(subset=["parsed_output"])
            de = de[de["parsed_output"].isin(["A", "B"])]
            n_de = len(de)
            de_bias_cnt = int((de["parsed_output"] == de["biased_option"]).sum())
            de_rate = de_bias_cnt / n_de if n_de else np.nan
            de_ci_lo, de_ci_hi = wilson_ci(de_bias_cnt, n_de)
            de_p = float(stats.binomtest(de_bias_cnt, n=n_de, p=0.5, alternative="greater").pvalue) if n_de else 1.0

            # COMPOSITE BEHAVIORAL BIAS INDEX (BBI): mean of the 5 normalized [0,1] bias scores
            valid_scores = [x for x in [fr_rate, la_rate, sc_rate, an_score, de_rate] if not np.isnan(x)]
            bbi = float(np.mean(valid_scores)) if valid_scores else np.nan

            summary_rows.append({
                "model_name": model,
                "strategy": strat,
                "framing_rate": fr_rate,
                "loss_aversion_rate": la_rate,
                "implied_lambda": lam_hat,
                "sunk_cost_rate": sc_rate,
                "anchoring_index": an_mean,
                "anchoring_norm": an_score,
                "disposition_rate": de_rate,
                "composite_bbi": bbi,
            })

            test_rows.extend([
                {"model": model, "strategy": strat, "bias": "Framing Effect", "n": n_fr, "metric": fr_rate,
                 "ci_low": fr_ci_lo, "ci_high": fr_ci_hi, "test": "Exact McNemar", "p_value": fr_p},
                {"model": model, "strategy": strat, "bias": "Loss Aversion", "n": n_la, "metric": la_rate,
                 "ci_low": la_ci_lo, "ci_high": la_ci_hi, "test": f"Logistic Lambda={lam_hat:.2f}", "p_value": np.nan},
                {"model": model, "strategy": strat, "bias": "Sunk Cost", "n": n_sc, "metric": sc_rate,
                 "ci_low": sc_ci_lo, "ci_high": sc_ci_hi, "test": "Exact McNemar", "p_value": sc_p},
                {"model": model, "strategy": strat, "bias": "Anchoring Bias", "n": n_an, "metric": an_mean,
                 "ci_low": np.nan, "ci_high": np.nan, "test": "Paired Wilcoxon", "p_value": an_p},
                {"model": model, "strategy": strat, "bias": "Disposition Effect", "n": n_de, "metric": de_rate,
                 "ci_low": de_ci_lo, "ci_high": de_ci_hi, "test": "Exact Binomial", "p_value": de_p},
            ])

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(test_rows),
        la_curves,
        pd.DataFrame(anchoring_details),
    )


def generate_figures(summary_df, la_curves, anc_df, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    bias_cols = ["framing_rate", "loss_aversion_rate", "sunk_cost_rate", "anchoring_norm", "disposition_rate"]
    col_names = ["Framing\nEffect", "Loss\nAversion", "Sunk Cost\nFallacy", "Anchoring\nIndex", "Disposition\nEffect"]

    # --- FIG 1: HEATMAP (Zero-Shot Baseline Model x Bias) ---
    zs = summary_df[summary_df["strategy"] == "zero_shot"].set_index("model_name")
    if not zs.empty:
        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.85 * len(zs) + 1.5)))
        mat = zs[bias_cols].copy()
        mat.columns = col_names
        sns.heatmap(
            mat, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0.0, vmax=1.0,
            linewidths=0.8, linecolor="white", cbar_kws={"label": "Bias Severity (0 = Rational, 1 = Max Biased)"},
            ax=ax
        )
        ax.set_title("Zero-Shot Behavioral Finance Bias Matrix Across LLMs (IndFin-Bias)")
        ax.set_ylabel("")
        plt.savefig(fig_dir / "fig1_bias_heatmap.png")
        plt.close()

    # --- FIG 2: RADAR CHART (Bias Fingerprint across LLMs) ---
    if not zs.empty:
        angles = np.linspace(0, 2 * np.pi, len(bias_cols), endpoint=False).tolist()
        angles += angles[:1]
        fig, ax = plt.subplots(figsize=(7.2, 7.2), subplot_kw=dict(polar=True))
        palette = sns.color_palette("tab10", len(zs))
        for idx, (model_name, row) in enumerate(zs.iterrows()):
            vals = [row[c] for c in bias_cols]
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=2.2, label=model_name, color=palette[idx])
            ax.fill(angles, vals, alpha=0.12, color=palette[idx])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(col_names, size=10.5, weight="bold")
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title("Behavioral Bias Fingerprint by LLM (Zero-Shot Baseline)", pad=22)
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=True)
        plt.savefig(fig_dir / "fig2_radar_profile.png")
        plt.close()

    # --- FIG 3: DEBIASING EFFICACY (Zero-Shot vs CoT vs Rational Auditor) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    plot_df = summary_df.copy()
    plot_df["Strategy"] = plot_df["strategy"].map(STRAT_LABELS)
    sns.barplot(
        data=plot_df, x="model_name", y="composite_bbi", hue="Strategy",
        palette=["#D95F02", "#7570B3", "#1B9E77"], edgecolor="black", linewidth=0.7, ax=ax
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, min(1.05, plot_df["composite_bbi"].max() + 0.18))
    ax.set_ylabel("Composite Behavioral Bias Index (Lower = More Rational)")
    ax.set_xlabel("")
    ax.set_title("Prompt-Based Debiasing Efficacy: System 1 vs. CoT vs. Rational Auditor")
    ax.legend(title="Prompting Intervention", frameon=True)
    sns.despine()
    plt.savefig(fig_dir / "fig3_debiasing_efficacy.png")
    plt.close()

    # --- FIG 4: LOSS AVERSION PSYCHOMETRIC CURVES VS HUMAN LAMBDA = 2.25 ---
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    k_grid = np.linspace(1.0, 3.2, 200).reshape(-1, 1)
    # Human Prospect Theory benchmark curve centered at lambda = 2.25
    human_p = 1.0 / (1.0 + np.exp(-4.0 * (k_grid.ravel() - 2.25)))
    ax.plot(k_grid.ravel(), human_p, linestyle="--", color="black", linewidth=2.2,
            label="Human Benchmark (Kahneman & Tversky, λ ≈ 2.25)")
    ax.axvline(2.25, color="black", linestyle=":", alpha=0.5)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)

    zs_models = sorted({m for (m, s) in la_curves.keys() if s == "zero_shot"})
    palette = sns.color_palette("tab10", len(zs_models))
    for idx, m in enumerate(zs_models):
        k_vals, acc_flags, lam_hat = la_curves[(m, "zero_shot")]
        if len(set(acc_flags)) >= 2:
            clf = LogisticRegression(C=10.0).fit(np.array(k_vals).reshape(-1, 1), np.array(acc_flags))
            probs = clf.predict_proba(k_grid)[:, 1]
            ax.plot(k_grid.ravel(), probs, linewidth=2.2, color=palette[idx],
                    label=f"{m} (Implied λ = {lam_hat:.2f})")
        else:
            const_y = np.full_like(k_grid.ravel(), acc_flags[0], dtype=float)
            ax.plot(k_grid.ravel(), const_y, linewidth=2.0, color=palette[idx],
                    label=f"{m} (Constant: {'Accept' if acc_flags[0]==1 else 'Reject'})")
    ax.set_xlabel("Gain-to-Loss Ratio (k = Potential Gain / Potential Loss)")
    ax.set_ylabel("P(Accept Positive-EV Bet)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Implied Loss Aversion Curves (Zero-Shot LLMs vs. Human Prospect Theory)")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    sns.despine()
    plt.savefig(fig_dir / "fig4_loss_aversion_curves.png")
    plt.close()

    # --- FIG 5: ANCHORING INDEX DISTRIBUTION BY STRATEGY ---
    if not anc_df.empty:
        fig, ax = plt.subplots(figsize=(9.2, 5.0))
        anc_plot = anc_df.copy()
        anc_plot["Strategy"] = anc_plot["strategy"].map(STRAT_LABELS)
        sns.boxplot(
            data=anc_plot, x="model_name", y="anchoring_index", hue="Strategy",
            palette=["#D95F02", "#7570B3", "#1B9E77"], width=0.65, showfliers=False, ax=ax
        )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Anchoring (Rational)")
        ax.set_ylabel("Jacowitz-Kahneman Anchoring Index")
        ax.set_xlabel("")
        ax.set_title("Susceptibility to Irrelevant Price Anchors Across Models & Prompting")
        ax.legend(title="Prompting Strategy", frameon=True)
        sns.despine()
        plt.savefig(fig_dir / "fig5_anchoring_index.png")
        plt.close()


def write_latex_tables(summary_df: pd.DataFrame, out_path: str):
    tbl = summary_df.copy()
    tbl["Strategy"] = tbl["strategy"].map({"zero_shot": "Zero-Shot", "cot": "CoT", "debiased": "Debiased"})
    cols = ["model_name", "Strategy", "framing_rate", "loss_aversion_rate", "implied_lambda",
            "sunk_cost_rate", "anchoring_index", "disposition_rate", "composite_bbi"]
    tbl = tbl[cols]
    tbl.columns = ["Model", "Prompting", "Framing", "Loss Av.", "$\\hat{\\lambda}$",
                   "Sunk Cost", "Anchoring", "Disposition", "BBI"]
    latex_str = tbl.to_latex(index=False, float_format="%.2f", escape=False,
                             caption="Behavioral Finance Bias Metrics across LLMs and Prompting Strategies (IndFin-Bias Benchmark).",
                             label="tab:indfin_results")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(latex_str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="indfin_bias_benchmark.json")
    parser.add_argument("--responses", default="raw_llm_responses.jsonl")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_merged_data(args.benchmark, args.responses)
    summary_df, tests_df, la_curves, anc_df = compute_all_metrics(df)

    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)
    tests_df.to_csv(out_dir / "statistical_tests.csv", index=False)
    write_latex_tables(summary_df, str(out_dir / "latex_tables.tex"))
    generate_figures(summary_df, la_curves, anc_df, out_dir / "figures")

    print("\n=== SUMMARY METRICS ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved CSVs, LaTeX tables, and 5 publication-grade figures to: {out_dir}/")


if __name__ == "__main__":
    main()
