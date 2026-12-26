"""Compute case-weighted post-edit scores from the available per-case files."""
import argparse
from pathlib import Path
import math
from statistics import mean, stdev
import json
import sys
import csv


def per_case(data, dataset, metric):
    if dataset == "zsre":
        return mean(data[metric + "_prompts_correct"])
    if dataset != "mcf":
        raise ValueError(dataset)
    pairs = data[metric + "_prompts_probs"]
    if metric == "neighborhood":
        return mean(p["target_true"] < p["target_new"] for p in pairs)
    return mean(p["target_true"] > p["target_new"] for p in pairs)


def summarize(path):
    params = json.loads(path.with_name("params.json").read_text())
    cfg = params["hparams"]
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records or len(records) != len({r["case_id"] for r in records}):
        raise ValueError(f"empty or duplicate case IDs in {path}")
    post = [r["post"] for r in records]
    group = path.parent.name
    dataset = params["ds_name"]
    requested = int(params.get("actual_dataset_size", params["limit"]))
    if len(records) != requested:
        print(f"{group}: partial snapshot ({len(records)} of {requested} cases)", file=sys.stderr)
    scores = {key: [per_case(row, dataset, key) for row in post]
              for key in ("rewrite", "paraphrase", "neighborhood")}
    for key in ("ngram_entropy", "reference_score"):
        scores[key] = [row[key] for row in post if key in row]
    for key, vals in scores.items():
        n = len(vals)
        if not all(map(math.isfinite, vals)):
            raise ValueError(f"non-finite score in {group}/{key}")
        avg = round(100 * mean(vals), 6) if n else ""
        se = round(100 * stdev(vals) / math.sqrt(n), 6) if n > 1 else ""
        yield [group, cfg.get("neuron_threshold"), cfg.get("max_iterations"), key, n, avg, se]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/exp_8gpu")
    paths = sorted(parser.parse_args().directory.glob("*/cases.jsonl"))
    if not paths:
        parser.error("no case exports")
    writer = csv.writer(sys.stdout)
    writer.writerow(["experiment", "neuron_threshold", "max_iterations", "metric", "n", "mean_x100", "item_se_x100"])
    for path in paths:
        writer.writerows(summarize(path))
