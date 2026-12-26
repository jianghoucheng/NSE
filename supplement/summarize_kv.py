"""Read complete eight-shard cache-preparation runs. No editing scores are inferred."""
import argparse
import csv
import re
import sys
from pathlib import Path

FINISH = re.compile(r"\[KV gpu=(\d+) ds=(\w+)\] FINISHED computed=(\d+) skipped=(\d+) total_s=(\d+(?:\.\d+)?)")


def summarize(folder):
    for dataset in ("mcf", "zsre"):
        expected = [folder / f"kv_{dataset}_gpu{i}.log" for i in range(8)]
        if set(expected) != set(folder.glob(f"kv_{dataset}_gpu*.log")):
            raise ValueError(f"{dataset} needs one log for each GPU 0 through 7")
        for i, path in enumerate(expected):
            lines = path.read_text(encoding="utf8", errors="replace").rstrip().splitlines()
            final = [m for line in lines if (m := FINISH.fullmatch(line))]
            if len(final) != 1 or final[0][0] != lines[-1]:
                raise ValueError(f"{path} is incomplete or contains multiple runs")
            gpu, ds, n, skipped, seconds = final[0].groups()
            if (ds, int(gpu)) != (dataset, i):
                raise ValueError(f"run identity mismatch in {path}")
            vectors = sum(t.startswith("Computing right vector") for t in lines)
            norms = sum(t.startswith("Init norm ") for t in lines)
            if vectors != int(n) or norms != int(n) or int(n)+int(skipped) != 250:
                raise ValueError(f"expected 250 assigned items and complete vector records in {path}")
            yield (ds, i, n, skipped, vectors, seconds)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path,
                   default=Path(__file__).resolve().parents[1]/"logs"/"kv_8gpu")
    rows = list(summarize(p.parse_args().folder))
    out = csv.writer(sys.stdout)
    out.writerow(("dataset", "gpu", "computed", "skipped", "vectors", "elapsed_s"))
    out.writerows(rows)
