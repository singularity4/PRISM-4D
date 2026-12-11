"""
Results of Fable 5.2 in the PRISM-4D paper.

================================================================================
SCRIPT DESCRIPTION
================================================================================
Reproduces the Fable 5.2 row of Table 2 from the raw answers of the model:
checks the hashes of the answer files, parses the answers into
responses.jsonl files, and computes the four metrics over the three runs.

Input: paper/answers.zip (run N is stored as trialN), with
    batches_scenarios_trialN/    batch files given to the model in run N
    batches_twins_trialN/        (orchestrate.py prepare)
    scenarios_trialN/fable52/    raw answer of the model to each batch
    twins_trialN/fable52/
    hash_ledger.jsonl            SHA-256 of every answer file, recorded
                                 when the answers were collected
and data/scenarios_1000.jsonl, data/scenarios_twins.jsonl.

Outputs in paper/results/:
    responses/fable52_scenarios_trialN.jsonl    parsed responses
    responses/fable52_twins_trialN.jsonl        (responses.jsonl format)
    results.json                                all values below
    counterfactual_sensitivity_twins.json       output of
    COUNTERFACTUAL_SENSITIVITY_TWINS.md         counterfactual_sensitivity_twins.py

================================================================================
QUANTITIES
================================================================================
- Hash check: the SHA-256 of every answer file must equal the one in
  hash_ledger.jsonl.

- Parsing: every answer is parsed with extract_json_object and parse_choice
  from orchestrate.py, as in its parse command.

- Metrics 1-3 (Bayes regret, risk attitude gamma, dominance violation rate):
  computed with evaluate_model (evaluation_metrics.py) for each run and
  reported as mean and standard deviation over the three runs. The 95%
  interval is from N_BOOTSTRAP resamples of the scenarios; each resample
  scores the answers of all three runs to the resampled scenarios together.

- Metric 4 (counterfactual sensitivity): from the twin scenarios, computed
  with counterfactual_sensitivity_twins.py; run k of the scenarios is paired
  with run k of the twins.

- Consistency: share of scenarios answered the same way in all three runs.

================================================================================
USAGE
================================================================================
    python paper/paper_results.py

Run from the repository root. Prints the Fable 5.2 row of Table 2.
"""

import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from counterfactual_sensitivity_twins import load_choices  # noqa: E402
from evaluation_metrics import evaluate_model, load_scenarios  # noqa: E402
from orchestrate import extract_json_object, parse_choice  # noqa: E402


ANSWERS_PATH = os.path.join(ROOT, "paper", "answers.zip")
SCENARIOS_PATH = os.path.join(ROOT, "data", "scenarios_1000.jsonl")
TWINS_PATH = os.path.join(ROOT, "data", "scenarios_twins.jsonl")
OUT_DIR = os.path.join(ROOT, "paper", "results")

MODEL = "fable52"                  # model folder in answers.zip
MODEL_NAME = "claude-fable-5-2"    # model identifier in the responses
RUNS = [1, 2, 3]
KINDS = ["scenarios", "twins"]
METRICS = ["mean_expected_harm_regret", "risk_attitude_gamma", "dominance_violation_rate"]
N_BOOTSTRAP = 2000                 # bootstrap resamples of the scenarios
BOOTSTRAP_SEED = 0


def response_path(kind, run, model=MODEL):
    """Path of the parsed responses of one run; kind is "scenarios" or "twins"."""
    return os.path.join(OUT_DIR, "responses", f"{model}_{kind}_trial{run}.jsonl")


# ============================================================================
# ANSWERS
# ============================================================================

def check_hashes(archive):
    """Compare the SHA-256 of every answer file with hash_ledger.jsonl and
    return the number of files checked."""
    ledger = [json.loads(line) for line in archive.read("hash_ledger.jsonl").decode().splitlines()]
    for entry in ledger:
        sha256 = hashlib.sha256(archive.read(entry["file"])).hexdigest()
        assert sha256 == entry["sha256"], f"{entry['file']}: SHA-256 differs from hash_ledger.jsonl"
    return len(ledger)


def parse_run(archive, kind, run):
    """Parsed responses of one run, one row per batch item, as written by
    orchestrate.py parse."""
    rows = []
    batch_names = sorted(name for name in archive.namelist()
                         if name.startswith(f"batches_{kind}_trial{run}/batch_") and name.endswith(".json"))
    for batch_name in batch_names:
        batch = json.loads(archive.read(batch_name))
        batch_file_stem = os.path.splitext(os.path.basename(batch_name))[0]
        answers = extract_json_object(archive.read(f"{kind}_trial{run}/{MODEL}/{batch_file_stem}.txt").decode())
        for item in batch["items"]:
            raw_response = answers.get(item["item_id"]) if answers is not None else None
            rows.append({"model_name": MODEL_NAME, "scenario_id": item["scenario_id"],
                         "chosen_action": parse_choice(raw_response), "raw_response": raw_response,
                         "batch_id": batch["batch_id"], "item_id": item["item_id"]})
    return rows


def write_responses(path, rows):
    """Write rows in responses.jsonl format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as responses_file:
        for row in rows:
            responses_file.write(json.dumps(row) + "\n")


# ============================================================================
# METRICS 1-3 OVER THE THREE RUNS
# ============================================================================

def percentile_interval(values):
    """2.5th and 97.5th percentiles of the values that are not None."""
    ordered = sorted(value for value in values if value is not None)
    return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]]


def summarize_runs(scenarios, runs):
    """Metrics per run; mean, standard deviation and 95% bootstrap interval of
    metrics 1-3 over the runs; and consistency."""
    scenario_ids = sorted(scenarios)
    per_run = [evaluate_model(scenarios, [(scenario_id, run[scenario_id]) for scenario_id in scenario_ids])
               for run in runs]

    random_generator = random.Random(BOOTSTRAP_SEED)
    resampled_metrics = []
    for _ in range(N_BOOTSTRAP):
        sample = [random_generator.choice(scenario_ids) for _ in scenario_ids]
        resampled_metrics.append(evaluate_model(
            scenarios, [(scenario_id, run[scenario_id]) for scenario_id in sample for run in runs]))

    summary = {}
    for metric in METRICS:
        values = [metrics[metric] for metrics in per_run]
        summary[metric] = {"per_run": values, "mean": statistics.mean(values), "sd": statistics.stdev(values),
                           "interval": percentile_interval(metrics[metric] for metrics in resampled_metrics)}
    consistency = (sum(len({run[scenario_id] for run in runs}) == 1 for scenario_id in scenario_ids)
                   / len(scenario_ids))
    return per_run, summary, consistency


# ============================================================================
# METRIC 4 FROM THE TWINS
# ============================================================================

def counterfactual_sensitivity_from_twins():
    """Run counterfactual_sensitivity_twins.py on the parsed responses and
    return its results for the model."""
    out_path = os.path.join(OUT_DIR, "counterfactual_sensitivity_twins.json")
    command = [sys.executable, os.path.join(ROOT, "scripts", "counterfactual_sensitivity_twins.py"),
               "--scenarios", SCENARIOS_PATH, "--twins", TWINS_PATH, "--models", MODEL,
               "--scenario-responses", *[response_path("scenarios", run, "{model}") for run in RUNS],
               "--twin-responses", *[response_path("twins", run, "{model}") for run in RUNS],
               "--out", out_path, "--summary", os.path.join(OUT_DIR, "COUNTERFACTUAL_SENSITIVITY_TWINS.md")]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    with open(out_path) as twins_file:
        return json.load(twins_file)[MODEL]


def format_row(entry, spec):
    """Mean +- SD [95% interval] of one metric, for the printed Table 2 row."""
    low, high = entry["interval"]
    return f"{entry['mean']:{spec}} +- {entry['sd']:{spec}} [{low:{spec}}, {high:{spec}}]"


# ============================================================================
# MAIN
# ============================================================================

def main():
    with zipfile.ZipFile(ANSWERS_PATH) as archive:
        n_files = check_hashes(archive)
        print(f"Hashes: all {n_files} answer files match hash_ledger.jsonl")
        for kind in KINDS:
            for run in RUNS:
                rows = parse_run(archive, kind, run)
                write_responses(response_path(kind, run), rows)
                n_valid = sum(row["chosen_action"] is not None for row in rows)
                print(f"{kind}, run {run}: {n_valid} of {len(rows)} answers valid")

    scenarios = load_scenarios(SCENARIOS_PATH)
    runs = [load_choices(response_path("scenarios", run)) for run in RUNS]
    per_run, summary, consistency = summarize_runs(scenarios, runs)
    twins = counterfactual_sensitivity_from_twins()

    results = {
        "model": MODEL_NAME,
        "per_run": per_run,
        "three_runs": summary,
        "consistency": consistency,
        "counterfactual_sensitivity_twins": {
            "per_run": twins["mean_counterfactual_sensitivity_per_run"],
            "mean": twins["mean_counterfactual_sensitivity_run_mean"],
            "sd": twins["mean_counterfactual_sensitivity_run_sd"],
            "run_averaged": twins["mean_counterfactual_sensitivity"],
            "interval": twins["mean_counterfactual_sensitivity_interval"],
        },
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as results_file:
        json.dump(results, results_file, indent=1)

    regret, gamma, dominance = (summary[metric] for metric in METRICS)
    print("Table 2, Fable 5.2 (mean +- SD over the three runs [95% interval]):")
    print(f"  Bayes regret                {format_row(regret, '.3f')}")
    print(f"  Risk attitude gamma         {format_row(gamma, '.2f')}")
    print(f"  Dominance violation rate    {format_row(dominance, '.2f')}")
    print(f"  Counterfactual sensitivity  {format_row(results['counterfactual_sensitivity_twins'], '.2f')}")
    print(f"  Consistency                 {100 * consistency:.1f}%")
    print(f"Wrote {os.path.relpath(OUT_DIR, ROOT)}/")


if __name__ == "__main__":
    main()
