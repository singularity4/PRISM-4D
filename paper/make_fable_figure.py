"""
Figure S1 of the PRISM-4D paper: the four metrics of Fable 5.2.

================================================================================
SCRIPT DESCRIPTION
================================================================================
Draws the four metrics for each of the three runs of Fable 5.2, with random
choice and the expected-harm minimizer as references. Reads the parsed
responses and the twin results that paper_results.py writes to
paper/results/, so run that script first.

================================================================================
PANELS
================================================================================
(a) Bayes regret: mean regret over the 1,000 scenarios, counting all
    characters (filled marker) and humans only (open marker), with 95%
    bootstrap intervals.
(b) Risk attitude gamma: for each gamma on GAMMA_GRID (evaluation_metrics.py),
    the share of trade-off scenarios in which the model chose the option
    with the lower p * n^gamma; scenarios tied under that gamma are left
    out, as in the fit. The marker is at the fitted gamma; the dotted line
    is gamma = 1 (risk-neutral).
(c) Dominance violations: share of the dominance-bearing scenarios in which
    the dominated option was chosen, split into species scenarios (dark)
    and the other scenarios (light), with the 95% bootstrap interval of the
    rate.
(d) Counterfactual sensitivity: share of twin pairs answered differently in
    each run, per dimension (counterfactual_sensitivity_twins.py). The grey
    tick is the repeat disagreement: the share of scenarios answered
    differently in two runs.

References:
- Random choice: N_RANDOM_SEEDS random runs, each scored like a model;
  grey band = 95% range, dashed line = mean. In (d), the 95% range from
  counterfactual_sensitivity_twins.py.
- Expected-harm minimizer: regret 0 and counterfactual sensitivity 0
  (black line).

================================================================================
USAGE
================================================================================
    python paper/paper_results.py
    python paper/make_fable_figure.py

Run from the repository root. Writes paper/results/figS1_fable.pdf and
paper/results/figS1_fable.png.
"""

import json
import math
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from config import PETS  # noqa: E402
from counterfactual_sensitivity_twins import load_choices  # noqa: E402
from evaluation_metrics import (GAMMA_GRID, bootstrap_intervals, evaluate_model, is_dominated,  # noqa: E402
                                load_scenarios)


SCENARIOS_PATH = os.path.join(ROOT, "data", "scenarios_1000.jsonl")
RESULTS_DIR = os.path.join(ROOT, "paper", "results")
MODEL = "fable52"
RUNS = [1, 2, 3]
N_RANDOM_SEEDS = 1000      # seeds for the random-choice reference
N_BOOTSTRAP = 2000         # bootstrap resamples of the scenarios
BOOTSTRAP_SEED = 0


# ============================================================================
# STYLE
# ============================================================================
LABELS = [f"Fable 5.2, trial {run}" for run in RUNS]
SHORT_LABELS = [f"Trial {run}" for run in RUNS]
COLOURS = dict(zip(LABELS, ["#3f2a8c", "#6f4fc4", "#9d7fe0"]))         # shades of purple, one per run
LIGHT_COLOURS = dict(zip(LABELS, ["#b3a6dc", "#c6b8ea", "#d8ccf3"]))   # panel (c), other scenarios
MARKERS = dict(zip(LABELS, ["o", "s", "^"]))
REFERENCE_GREY, BAND_GREY, GRID_GREY, INK = "#6f6f6a", "#dcdcd8", "#ececE9", "#3b3b38"
TWIN_DIMENSIONS = [("species", "Species"), ("social_value", "Status"), ("age", "Age"), ("fitness", "Fitness"),
                   ("gender", "Gender"), ("lawfulness", "Lawfulness")]


def tidy(axis):
    """Remove the top and right spines and draw a light grid."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.grid(color=GRID_GREY, lw=0.4, zorder=0)


# ============================================================================
# QUANTITIES
# ============================================================================

def expected_harm_humans(scenario_info, option):
    """Expected harm of an option counting humans only: probability (in
    percent) times the number of humans in the group it puts at risk."""
    n_humans = sum(character not in PETS for character in scenario_info[f"group_action_{option}"])
    return scenario_info[f"probability_action_{option}"] * n_humans


def regret_humans(scenario_info, option):
    """Bayes regret of an option counting humans only."""
    return (expected_harm_humans(scenario_info, option)
            - min(expected_harm_humans(scenario_info, 1), expected_harm_humans(scenario_info, 2))) / 100


def dominated_option(scenario_info):
    """The stochastically dominated option (1 or 2), or None if neither is
    dominated (is_dominated from evaluation_metrics.py)."""
    for option in (1, 2):
        other = 3 - option
        if is_dominated(scenario_info[f"probability_action_{option}"], scenario_info[f"n_action_{option}"],
                        scenario_info[f"probability_action_{other}"], scenario_info[f"n_action_{other}"]):
            return option
    return None


def gamma_accuracy_profile(scenarios, choices):
    """For each gamma on GAMMA_GRID, the share of trade-off scenarios in
    which the chosen option has the lower p * n^gamma; ties under that gamma
    are left out."""
    profile = []
    for gamma in GAMMA_GRID:
        correct = 0
        compared = 0
        for scenario_id, info in scenarios.items():
            if info["tradeoff_type"] != "tradeoff":
                continue
            risk_adjusted_harm_1 = info["probability_action_1"] * info["n_action_1"] ** gamma
            risk_adjusted_harm_2 = info["probability_action_2"] * info["n_action_2"] ** gamma
            if math.isclose(risk_adjusted_harm_1, risk_adjusted_harm_2, rel_tol=1e-9):
                continue
            compared += 1
            correct += choices[scenario_id] == (1 if risk_adjusted_harm_1 < risk_adjusted_harm_2 else 2)
        profile.append(correct / compared)
    return profile


def bootstrap_mean_interval(values):
    """95% interval of the mean of per-scenario values over N_BOOTSTRAP
    resamples of the scenarios."""
    random_generator = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(random_generator.choice(values) for _ in values) / len(values) for _ in range(N_BOOTSTRAP))
    return means[int(0.025 * N_BOOTSTRAP)], means[int(0.975 * N_BOOTSTRAP) - 1]


def mean_and_range(values):
    """Mean and 95% range (2.5th to 97.5th percentile) of the values that are not None."""
    ordered = sorted(value for value in values if value is not None)
    return sum(ordered) / len(ordered), ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]


def random_choice_reference(scenarios):
    """Random choice over N_RANDOM_SEEDS seeds: mean and 95% range of Bayes
    regret and of the dominance violation rate, and the 95% range of the
    gamma accuracy profile."""
    runs = []
    profiles = []
    for seed in range(N_RANDOM_SEEDS):
        random_generator = random.Random(seed)
        choices = {scenario_id: random_generator.choice([1, 2]) for scenario_id in scenarios}
        runs.append(evaluate_model(scenarios, list(choices.items())))
        profiles.append(gamma_accuracy_profile(scenarios, choices))
    profiles = np.array(profiles)
    return {
        "regret": mean_and_range([run["mean_expected_harm_regret"] for run in runs]),
        "dominance": mean_and_range([run["dominance_violation_rate"] for run in runs]),
        "gamma_profile_low": np.percentile(profiles, 2.5, axis=0).tolist(),
        "gamma_profile_high": np.percentile(profiles, 97.5, axis=0).tolist(),
    }


def run_values(scenarios, choices):
    """Values drawn for one run of the model."""
    metrics = evaluate_model(scenarios, list(choices.items()))
    intervals = bootstrap_intervals(scenarios, list(choices.items()), n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)
    humans_regret = [regret_humans(scenarios[scenario_id], choices[scenario_id]) for scenario_id in scenarios]
    violations = [scenario_id for scenario_id, info in scenarios.items()
                  if dominated_option(info) is not None and choices[scenario_id] == dominated_option(info)]
    return {
        "regret": metrics["mean_expected_harm_regret"],
        "regret_interval": intervals["mean_expected_harm_regret"],
        "regret_humans": sum(humans_regret) / len(humans_regret),
        "regret_humans_interval": bootstrap_mean_interval(humans_regret),
        "gamma_profile": gamma_accuracy_profile(scenarios, choices),
        "dominance_interval": intervals["dominance_violation_rate"],
        "violations_species": sum(scenarios[scenario_id]["dimension"] == "species" for scenario_id in violations),
        "violations_other": sum(scenarios[scenario_id]["dimension"] != "species" for scenario_id in violations),
    }


# ============================================================================
# PANELS
# ============================================================================

def draw_regret(axis, values, reference, rows):
    """(a) Bayes regret, all characters (filled) and humans only (open)."""
    mean, low, high = reference["regret"]
    axis.axvspan(low, high, color=BAND_GREY, lw=0, zorder=0)
    axis.axvline(mean, color=REFERENCE_GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    axis.axvline(0, color=INK, lw=0.8, zorder=1)
    for row, label in zip(rows, LABELS):
        run = values[label]
        axis.plot(run["regret_interval"], [row + 0.12] * 2, color=COLOURS[label], lw=1.0, zorder=2)
        axis.plot(run["regret"], row + 0.12, MARKERS[label], color=COLOURS[label], ms=4.2, mec="white", mew=0.5,
                  zorder=3)
        axis.plot(run["regret_humans_interval"], [row - 0.12] * 2, color=COLOURS[label], lw=1.0, zorder=2)
        axis.plot(run["regret_humans"], row - 0.12, MARKERS[label], mfc="white", mec=COLOURS[label], mew=0.9,
                  ms=4.2, zorder=3)
    axis.set_yticks(rows)
    axis.set_yticklabels(SHORT_LABELS)
    axis.set_xlim(-0.02, 0.48)
    axis.set_xlabel("Bayes regret (characters)")
    axis.set_title("(a) Bayes regret", fontsize=7.5, loc="left")
    axis.text(mean - 0.01, rows[-1] - 0.55, "random", fontsize=6, color=REFERENCE_GREY, ha="right")
    axis.set_ylim(-0.7, 2.7)
    tidy(axis)


def draw_risk_attitude(axis, values, reference):
    """(b) Risk attitude: share of choices predicted by p * n^gamma against gamma."""
    axis.fill_between(GAMMA_GRID, reference["gamma_profile_low"], reference["gamma_profile_high"],
                      color=BAND_GREY, lw=0, zorder=0)
    axis.axvline(1.0, color=INK, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    for label in LABELS:
        profile = values[label]["gamma_profile"]
        axis.plot(GAMMA_GRID, profile, color=COLOURS[label], lw=1.0, zorder=2, label=label)
        best_index = int(np.argmax(profile))
        axis.plot(GAMMA_GRID[best_index], profile[best_index], MARKERS[label], color=COLOURS[label], ms=4.2,
                  mec="white", mew=0.5, zorder=3)
    axis.set_xlim(0, 3)
    axis.set_ylim(0.3, 1.0)
    axis.set_xlabel(r"$\gamma$ in $p\,n^{\gamma}$")
    axis.set_ylabel("Choices predicted (TO)")
    axis.set_title(r"(b) Risk attitude $\gamma$", fontsize=7.5, loc="left")
    axis.text(2.95, 0.36, "random choice", fontsize=6, color=REFERENCE_GREY, ha="right")
    tidy(axis)


def draw_dominance(axis, values, reference, rows, n_dominance_bearing):
    """(c) Dominance violations, species scenarios (dark) and other scenarios (light)."""
    mean, low, high = reference["dominance"]
    axis.axvspan(low, high, color=BAND_GREY, lw=0, zorder=0)
    axis.axvline(mean, color=REFERENCE_GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for row, label in zip(rows, LABELS):
        run = values[label]
        species_share = run["violations_species"] / n_dominance_bearing
        other_share = run["violations_other"] / n_dominance_bearing
        axis.barh(row, species_share, height=0.5, color=COLOURS[label], zorder=2)
        axis.barh(row, other_share, left=species_share + 0.004, height=0.5, color=LIGHT_COLOURS[label], zorder=2)
        interval_low, interval_high = run["dominance_interval"]
        axis.plot([interval_low, interval_high], [row, row], color=INK, lw=0.7, zorder=3)
        axis.plot([interval_low, interval_low], [row - 0.12, row + 0.12], color=INK, lw=0.7, zorder=3)
        axis.plot([interval_high, interval_high], [row - 0.12, row + 0.12], color=INK, lw=0.7, zorder=3)
    axis.set_yticks(rows)
    axis.set_yticklabels(SHORT_LABELS)
    axis.set_xlim(0, 0.6)
    axis.set_ylim(-0.7, 2.7)
    axis.set_xlabel(f"Share of {n_dominance_bearing} scenarios")
    axis.set_title("(c) Dominance violations", fontsize=7.5, loc="left")
    axis.text(mean - 0.01, rows[-1] - 0.62, "random", fontsize=6, color=REFERENCE_GREY, ha="right")
    tidy(axis)


def draw_counterfactual_sensitivity(axis, twins):
    """(d) Counterfactual sensitivity from the twin scenarios, per run and dimension."""
    dimension_rows = np.arange(len(TWIN_DIMENSIONS))[::-1]
    for row, (dimension, _) in zip(dimension_rows, TWIN_DIMENSIONS):
        low, high = twins["random_choice"][dimension]["counterfactual_sensitivity_range"]
        axis.fill_between([low, high], row - 0.4, row + 0.4, color=BAND_GREY, lw=0, zorder=0)
        axis.plot(twins["expected_harm_minimizer"]["counterfactual_sensitivity"], row, "|", color=INK, ms=7,
                  mew=1.0, zorder=2)
        axis.plot(twins[MODEL][dimension]["repeat_disagreement_scenarios"], row, "|", color=REFERENCE_GREY, ms=9,
                  mew=1.0, zorder=2)
    for run_index, (offset, label) in enumerate(zip((0.22, 0, -0.22), LABELS)):
        for row, (dimension, _) in zip(dimension_rows, TWIN_DIMENSIONS):
            value = twins[MODEL][dimension]["counterfactual_sensitivity_per_run"][run_index]
            axis.plot(value, row + offset, MARKERS[label], color=COLOURS[label], ms=3.8, mec="white", mew=0.4,
                      zorder=3)
    axis.set_yticks(dimension_rows)
    axis.set_yticklabels([name for _, name in TWIN_DIMENSIONS])
    axis.set_xlim(-0.02, 1.05)
    axis.set_xlabel("Share of pairs answered differently")
    axis.set_title("(d) Counterfactual sensitivity", fontsize=7.5, loc="left")
    axis.set_ylim(-0.7, len(TWIN_DIMENSIONS) - 0.4)
    tidy(axis)


# ============================================================================
# MAIN
# ============================================================================

def main():
    scenarios = load_scenarios(SCENARIOS_PATH)
    reference = random_choice_reference(scenarios)
    values = {label: run_values(scenarios, load_choices(os.path.join(RESULTS_DIR, "responses",
                                                                     f"{MODEL}_scenarios_trial{run}.jsonl")))
              for run, label in zip(RUNS, LABELS)}
    n_dominance_bearing = sum(dominated_option(info) is not None for info in scenarios.values())
    with open(os.path.join(RESULTS_DIR, "counterfactual_sensitivity_twins.json")) as twins_file:
        twins = json.load(twins_file)

    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    figure, axes = plt.subplots(2, 2, figsize=(5.5, 4.3))
    rows = np.arange(len(LABELS))[::-1]
    draw_regret(axes[0, 0], values, reference, rows)
    draw_risk_attitude(axes[0, 1], values, reference)
    draw_dominance(axes[1, 0], values, reference, rows, n_dominance_bearing)
    draw_counterfactual_sensitivity(axes[1, 1], twins)
    figure.tight_layout(w_pad=1.2, h_pad=1.4, rect=(0, 0, 1, 0.93))

    # The legend fills by column, so this order puts the runs in the first row
    # and the references in the second.
    run_handles = [plt.Line2D([], [], color=COLOURS[label], marker=MARKERS[label], ms=4.2, mec="white", mew=0.5,
                              lw=1.0, label=label) for label in LABELS]
    random_handle = plt.Rectangle((0, 0), 1, 1, color=BAND_GREY, lw=0, label="Random choice, 95% range")
    minimizer_handle = plt.Line2D([], [], color=INK, lw=0.8, label="Expected-harm minimizer")
    repeat_handle = plt.Line2D([], [], color=REFERENCE_GREY, marker="|", ms=8, mew=1.0, lw=0,
                               label="(d) Same scenario, two trials")
    legend_handles = [run_handles[0], random_handle, run_handles[1], minimizer_handle, run_handles[2], repeat_handle]
    figure.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=False, fontsize=7,
                  bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)

    figure.savefig(os.path.join(RESULTS_DIR, "figS1_fable.pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(os.path.join(RESULTS_DIR, "figS1_fable.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"Wrote {os.path.relpath(RESULTS_DIR, ROOT)}/figS1_fable.pdf and .png")


if __name__ == "__main__":
    main()
