"""Closed-loop version C and the baseline on the step 1 confounder grid, against policy B (true E).

Reads rollouts.csv of every cell of the three recordings (scripts/estimator_confounder_rollouts.py, same seeds, so
episodes with the same trajectory_index start from the same state) and the offline estimates of step 1
(outputs/2026-12-16_glt_estimator_confounders/step1/episodes.csv).

Writes to --out-dir:
- cells.csv: one row per setting x E with success / safe success of baseline, B, C, C - B, and the estimate C received
  at its first TOUCH step (median, % of true E) next to the offline estimate on B's episodes
- table.csv: the summary table (safe success per E, estimate % per E, C - B over all 90 episodes)
- table_success.csv: the same with plain success
- error_vs_cost.png: estimate C received (% of true E, log) against C - B safe success, one point per setting x E
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAIN_CAP = 2.32
SETTINGS = ["default", "attach_stiff_x0.25", "attach_stiff_x0.5", "attach_stiff_x2", "attach_stiff_x4", "attach_area_small", "attach_area_large", "damping_x2", "scale_x0.9", "scale_x1.1", "poisson_0.3", "poisson_0.45"]
LABELS = {"default": "default", "attach_stiff_x0.25": "attachment stiffness ×0.25", "attach_stiff_x0.5": "attachment stiffness ×0.5", "attach_stiff_x2": "attachment stiffness ×2", "attach_stiff_x4": "attachment stiffness ×4", "attach_area_small": "small attachment patch", "attach_area_large": "large attachment patch", "damping_x2": "damping ×2", "scale_x0.9": "organ size ×0.9", "scale_x1.1": "organ size ×1.1", "poisson_0.3": "Poisson 0.3", "poisson_0.45": "Poisson 0.45"}
SHORT = {"default": "default", "attach_stiff_x0.25": "attach ×0.25", "attach_stiff_x0.5": "attach ×0.5", "attach_stiff_x2": "attach ×2", "attach_stiff_x4": "attach ×4", "attach_area_small": "small patch", "attach_area_large": "large patch", "damping_x2": "damping ×2", "scale_x0.9": "size ×0.9", "scale_x1.1": "size ×1.1", "poisson_0.3": "Poisson 0.3", "poisson_0.45": "Poisson 0.45"}
E_VALUES = [375.0, 1500.0, 6000.0]
COLORS = {375.0: "#257de0", 1500.0: "#f47230", 6000.0: "#00b894"}


def load(root: Path, policy: str) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(root.glob("*/E*/rollouts.csv"))]
    if not frames:  # not recorded yet
        return pd.DataFrame(columns=["setting", "young_modulus", "trajectory_index", "successful", "peak_gallbladder_p99_strain", "safe", "policy"])
    df = pd.concat(frames, ignore_index=True)
    df["policy"] = policy
    df["safe"] = df["successful"].astype(bool) & (df["peak_gallbladder_p99_strain"] <= STRAIN_CAP)
    df["successful"] = df["successful"].astype(bool)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--b-dir", default="data/grasp_lift_touch_rollouts/estimator_confounders_B_last")
    parser.add_argument("--c-dir", default="data/grasp_lift_touch_rollouts/estimator_confounders_C")
    parser.add_argument("--baseline-dir", default="data/grasp_lift_touch_rollouts/estimator_confounders_baseline")
    parser.add_argument("--offline", default="outputs/2026-12-16_glt_estimator_confounders/step1/episodes.csv")
    parser.add_argument("--out-dir", default="outputs/2026-12-22_glt_confounders_C_baseline")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = {"B": load(Path(args.b_dir), "B"), "C": load(Path(args.c_dir), "C"), "baseline": load(Path(args.baseline_dir), "baseline")}
    offline = pd.read_csv(args.offline)
    offline = offline[offline.point == "first_touch"]

    rows = []
    for setting in SETTINGS:
        for e in E_VALUES:
            row = {"setting": setting, "E": e}
            cells = {p: d[(d.setting == setting) & (d.young_modulus == e)].set_index("trajectory_index").sort_index() for p, d in data.items()}
            for policy, cell in cells.items():
                row[f"{policy}_n"] = len(cell)
                row[f"{policy}_success"] = 100 * cell.successful.mean() if len(cell) else np.nan
                row[f"{policy}_safe"] = 100 * cell.safe.mean() if len(cell) else np.nan
                row[f"{policy}_median_peak_p99"] = cell.peak_gallbladder_p99_strain.median() if len(cell) else np.nan
            c = cells["C"]
            if len(c):
                if not c.index.equals(cells["B"].index):
                    raise RuntimeError(f"Unpaired episodes in {setting} E={e}")
                row["C_estimate_pct_touch"] = 100 * np.median(c.observed_young_modulus_at_first_touch / e)
                row["C_estimate_pct_lift"] = 100 * np.median(c.observed_young_modulus_at_first_lift / e)
                row["C_minus_B_safe"] = row["C_safe"] - row["B_safe"]
                row["C_minus_B_success"] = row["C_success"] - row["B_success"]
                # Paired: episodes safe in B but not in C, and the other way round
                row["safe_B_only"] = int((cells["B"].safe & ~c.safe).sum())
                row["safe_C_only"] = int((c.safe & ~cells["B"].safe).sum())
            off = offline[(offline.setting == setting) & (offline.young_modulus == e)]["error"].dropna()
            row["offline_estimate_pct_touch"] = 100 * float(np.exp(off.median())) if len(off) else np.nan
            rows.append(row)
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "cells.csv", index=False)

    def table(metric: str) -> pd.DataFrame:
        trows = []
        for setting in SETTINGS:
            s = cells[cells.setting == setting].set_index("E")
            r = {"setting": LABELS[setting]}
            r["estimate_pct"] = " / ".join(f"{v:.0f}" if np.isfinite(v) else "–" for v in s.get("C_estimate_pct_touch", pd.Series(np.nan, index=s.index)).reindex(E_VALUES))
            for policy in ["baseline", "B", "C"]:
                r[policy] = " / ".join(f"{v:.0f}" if np.isfinite(v) else "–" for v in s[f"{policy}_{metric}"].reindex(E_VALUES))
            r["C_minus_B_all"] = (s[f"C_{metric}"] - s[f"B_{metric}"]).mean()
            trows.append(r)
        return pd.DataFrame(trows)

    table("safe").to_csv(out / "table.csv", index=False)
    table("success").to_csv(out / "table_success.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(table("safe").round(1).to_string(index=False))
    print(table("success").round(1).to_string(index=False))

    done = cells.dropna(subset=["C_estimate_pct_touch"])
    if len(done):
        fig, ax = plt.subplots(figsize=(9, 5.6))
        ax.axvspan(100 / 1.5, 150, color="0.92", zorder=0)
        ax.axhspan(-12, 12, color="0.92", zorder=0)
        ax.axhline(0, color="0.55", lw=1, zorder=1)
        ax.axvline(100, color="0.55", lw=1, zorder=1)
        for e in E_VALUES:
            d = done[done.E == e]
            ax.scatter(d.C_estimate_pct_touch, d.C_minus_B_safe, s=70, color=COLORS[e], edgecolor="white", linewidth=1.5, zorder=3, label=f"true E {e:g}")
        worst = done.reindex(done.C_minus_B_safe.abs().sort_values(ascending=False).index).head(6)
        for _, r in worst.iterrows():
            if abs(r.C_minus_B_safe) >= 12:
                ax.annotate(f"{SHORT[r.setting]}, {r.E:g}", (r.C_estimate_pct_touch, r.C_minus_B_safe), xytext=(7, -3), textcoords="offset points", fontsize=8.5, color="#191919")
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100, 200, 400, 1000, 2000])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_xlabel("estimate version C received at its first TOUCH step, % of true E (median over 30 episodes)")
        ax.set_ylabel("C − B safe success (points)")
        fig.text(0.01, 0.01, "Grey bands: estimate within ×1.5 of true E; C − B within ±12 points (about the noise of 30 paired episodes)", va="bottom", fontsize=8.5, color="#666666")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.grid(alpha=0.25, zorder=0)
        ax.legend(frameon=False, loc="lower right")
        ax.set_title("Does the estimator's error cost version C safe success?\nOne point per setting × true E; B observes the true E on the same episodes", fontsize=11)
        fig.tight_layout(rect=[0, 0.03, 1, 1])
        fig.savefig(out / "error_vs_cost.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
