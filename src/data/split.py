"""Subject-disjoint dev/test split (spec section 6.1: split by subject, freeze the held-out test split).

Every subject is in exactly one side, across all portals, days and cameras. dev may be used for tuning,
detector calibration and fine-tuning; test is held out for B0 and every later comparison.
Deterministic for a given seed; the output records the method, seed and SHA-256 of the input.

Usage: python -m data.split --passages data/manifests/passages_candidates_v1.csv --seed 20261020 \
           --test-fraction 0.4 --out data/manifests/split_v1.json
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


def make_split(subject_portals, seed, test_fraction):
    """Stratify by portal coverage (both portals vs Portal 2 only), then sample test subjects per stratum."""
    rng = random.Random(seed)
    strata = {}
    for subject, portals in sorted(subject_portals.items()):
        strata.setdefault("+".join(sorted(portals)), []).append(subject)
    test = []
    for key in sorted(strata):
        members = sorted(strata[key])
        rng.shuffle(members)
        test += members[:round(len(members) * test_fraction)]
    test = sorted(test)
    dev = sorted(s for s in subject_portals if s not in set(test))
    return dev, test, {k: len(v) for k, v in strata.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passages", required=True, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--test-fraction", type=float, default=0.4)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    raw = args.passages.read_bytes()
    subject_portals = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        subject_portals.setdefault(r["subject_id"], set()).add(r["portal"])
    dev, test, strata = make_split(subject_portals, args.seed, args.test_fraction)
    assert not set(dev) & set(test) and set(dev) | set(test) == set(subject_portals)
    out = {"split_id": args.out.stem, "method": "subject-disjoint, stratified by portal coverage", "seed": args.seed,
           "test_fraction": args.test_fraction, "input": str(args.passages),
           "input_sha256": hashlib.sha256(raw).hexdigest(), "strata_sizes": strata,
           "dev_subjects": dev, "test_subjects": test,
           "rules": "dev: tuning, detector INT8 calibration, fine-tuning. test: held out (B0 + all comparisons); "
                    "no test subject or test annotation may be used for training/calibration/tuning."}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"dev {len(dev)} subjects, test {len(test)} subjects (strata {strata}) -> {args.out}")


if __name__ == "__main__":
    main()
