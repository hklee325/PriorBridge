"""Export the training prior and its fixed row-normalized graph in label order."""
import argparse
import csv
from pathlib import Path

import numpy as np
from priorbridge.data import CLASS_ORDER, read_prior


def matrices(matrix):
    p = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(p, 0.0)
    fixed = np.eye(len(p)) + p
    return p, fixed / fixed.sum(axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, values in zip(("prior_off.csv","static_adjacency.csv"), matrices(read_prior(args.prepared))):
        with (args.out/filename).open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["row_label", *CLASS_ORDER])
            for label, row in zip(CLASS_ORDER, values):
                writer.writerow([label, *row])


if __name__ == "__main__":
    main()
