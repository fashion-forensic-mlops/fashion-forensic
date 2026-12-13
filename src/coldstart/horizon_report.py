"""Read-only notebook view of the independent validation study."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import MaxNLocator

from .experiment import read_json
from .tracking import _horizon_name


def horizon_report(experiment):
    root = experiment.output
    config = experiment.config["sales"]
    name = _horizon_name(config["horizon_candidates"], experiment.seed, 2)
    print(f"LightGBM v02 • {name} • seed {experiment.seed} • source {experiment.config['output']}")
    print(config)
    started = perf_counter()
    try:
        rows, decision = experiment.run_horizon()
        fits = pd.read_csv(root / "weekly_fits.csv")
        history = pd.read_csv(root / "weekly_history.csv")
    except FileNotFoundError as exc:
        print(f"MISSING • {exc}. No automatic fit.")
        return
    elapsed = perf_counter() - started
    cohorts = decision["cohorts"]
    runs = read_json(root / "wandb_runs.json") if (root / "wandb_runs.json").exists() else {}
    run_id = runs.get(name, {}).get("id", name)
    print(f"LOADED v02 • validation results and training history verified in {elapsed:.2f}s")
    counts = pd.DataFrame({s: {k: cohorts[s][k] for k in (
        "articles_in_split", "complete_label_window", "used", "product_groups",
        "excluded_without_image", "zero_unit_weeks", "label_cutoff_exclusive",
    )} for s in ("train", "validation")})
    display(counts.T)
    for split in counts:
        old = cohorts[split]["earlier_horizons"]["6"]
        print(f"{split} vs H6 coverage • {old['lost_articles']:,} fewer articles "
              f"({old['coverage_lost_pct']:.2f}%), {old['lost_groups']:,} fewer product groups")
    print(f"Recorded fit • {len(fits)} independent estimators • {decision['fit_seconds']:.2f}s fit "
          f"• {decision['runtime_seconds']:.2f}s study • {len(history)} MAE measurements")
    print("Recorded parameters per estimator", fits.params.iloc[0])
    display(fits.drop(columns="params").assign(
        model="LightGBM", version="v02", source="LOADED", iterations=history.groupby("week").size().values,
        best_epoch="N/A",
    ))
    display(rows[[
        "horizon", "wape_total_pct", "wape_ci_low_pct", "wape_ci_high_pct", "baseline_wape_total_pct",
        "gain_pp", "gap_to_best_pp", "mae_total", "bias_total", "mae_weekly", "wape_weekly_pct",
        "bootstrap_min_frequency_pct", "bootstrap_selection_frequency_pct", "selected",
    ]].round(3))
    selected, minimum = decision["selected_horizon"], decision["minimum_horizon"]
    print(f"Minimum N={minimum} • recommendation N={selected} • {decision['reason']} • "
          f"change vs N=6 on this cohort {decision['selected_minus_h6_pp']:+.3f} pp")
    print(decision["bootstrap"])
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    subtitle = (f"LightGBM v02   |   train {cohorts['train']['used']:,}   •   "
                f"validation {cohorts['validation']['used']:,}   |   weeks 1–12   |   {run_id}")
    _comparison(rows, figures, selected, minimum, subtitle)
    _history(history, figures, subtitle)
    return rows, decision


def _comparison(rows, figures, selected, minimum, subtitle):
    x = rows.horizon.to_numpy()
    blue, teal, orange = "#255088", "#007669", "#ad4900"
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    fig.suptitle("Validation error and horizon stability\n" + subtitle, fontsize=13)
    ax = axes[0, 0]
    ax.fill_between(x, rows.wape_ci_low_pct, rows.wape_ci_high_pct, color=blue, alpha=.14, label="95% CI")
    ax.plot(x, rows.wape_total_pct, "o-", color=blue, label="LightGBM")
    ax.plot(x, rows.baseline_wape_total_pct, "s--", color=orange, label="Train mean")
    ax.set_ylabel("Total WAPE (%)")
    ax.legend(ncol=3, fontsize=8)
    axes[0, 1].plot(x, rows.mae_weekly, "o-", color=teal)
    axes[0, 1].set_ylabel("Weekly MAE (units per article-week)")
    axes[1, 0].bar(x, rows.bias_total, color=np.where(rows.bias_total > 0, orange, blue), alpha=.85)
    axes[1, 0].axhline(0, color="#394655", lw=1)
    axes[1, 0].set_ylabel("Total bias (predicted − actual units per article)")
    ax = axes[1, 1]
    ax.bar(x-.19, rows.bootstrap_min_frequency_pct, .38, color=blue, label="Minimum")
    ax.bar(x+.19, rows.bootstrap_selection_frequency_pct, .38, color=teal, label="Selected")
    ax.set(ylim=(0, 108), ylabel="Paired bootstrap frequency (%)")
    ax.legend(loc="upper left")
    for ax in axes.flat:
        for n, color, style in [(6, "#828282", ":"), (minimum, orange, "--"), (selected, teal, "-.")]:
            ax.axvline(n, color=color, ls=style, alpha=.68, lw=1.25)
        ax.set(xticks=x, xlabel=f"Horizon (weeks)    •    reference 6    /    minimum {minimum}    /    selected {selected}")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(figures / "horizon_comparison.png", dpi=130)
    plt.show()
    plt.close(fig)


def _history(history, figures, subtitle):
    fig, axes = plt.subplots(3, 4, figsize=(14, 8), layout="constrained")
    fig.suptitle("Raw MAE by boosting round  •  units per article-week\n" + subtitle, fontsize=13)
    for ax, (week, data) in zip(axes.flat, history.groupby("week"), strict=True):
        ax.plot(data["round"], data.train_mae, color="#255088", label="Train")
        ax.plot(data["round"], data.validation_mae, color="#ad4900", label="Validation")
        ax.set(title=f"Week {week}", xlabel="Boosting round", xlim=(1, 60))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(figures / "horizon_training.png", dpi=130)
    plt.show()
    plt.close(fig)
