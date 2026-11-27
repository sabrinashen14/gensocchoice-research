"""Reproducible small-election comparisons using only the Python standard library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

from .core import Profile, elect, evaluate


RULES = ("av", "seq_pav", "pav")
FAMILIES = ("independent", "party_list", "noisy_blocs", "spatial")


def generate(family, seed, seats, voters=24, candidates=8):
    rng = random.Random(seed)
    ballots = []
    probability = rng.choice([.2, .35, .5, .65])
    for _ in range(voters):
        if family == "independent":
            ballot = {c for c in range(candidates) if rng.random() < probability}
        elif family in {"party_list", "noisy_blocs"}:
            party = rng.choices(range(3), weights=[.6, .3, .1])[0]
            ballot = {c for c in range(candidates) if c % 3 == party}
            if family == "noisy_blocs":
                ballot = {c for c in range(candidates)
                          if (c in ballot) != (rng.random() < .08)}
        elif family == "spatial":
            position = rng.random()
            ballot = {c for c in range(candidates) if abs(position - c / (candidates - 1)) <= .22}
        else:
            raise ValueError(f"Unknown preference family {family!r}")
        ballots.append(frozenset(ballot))
    return Profile(tuple(ballots), candidates, seats)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output, repetitions):
    if repetitions < 1:
        raise ValueError("Require at least one repetition")
    # A run is an immutable directory, preventing stale mixtures after a rerun.
    output.mkdir(parents=True, exist_ok=False)
    records, trials = [], []
    for family in FAMILIES:
        for seats in [3, 4]:
            for seed in range(repetitions):
                profile = generate(family, seed, seats)
                instance = {"family": family, "seed": seed, "seats": seats,
                            "candidates": profile.candidates,
                            "ballots": [sorted(ballot) for ballot in profile.ballots], "results": {}}
                for rule in RULES:
                    result = evaluate(profile, elect(profile, rule))
                    instance["results"][rule] = result
                    trials.append({
                        "family": family, "seed": seed, "seats": seats, "rule": rule,
                        "committee": json.dumps(result["committee"]),
                        "mean_utility": result["mean_utility"],
                        "total_utility": result["total_utility"],
                        "minimum_utility": result["minimum_utility"],
                        "represented_fraction": result["represented_fraction"],
                        **{name: result["axioms"][name]["satisfied"] for name in ["jr", "pjr", "ejr"]},
                    })
                records.append(instance)
    summary = []
    for family in FAMILIES:
        for seats in [3, 4]:
            for rule in RULES:
                group = [row for row in trials if (row["family"], row["seats"], row["rule"]) == (family, seats, rule)]
                summary.append({"family": family, "seats": seats, "rule": rule, "elections": len(group),
                                **{name: sum(row[name] for row in group) / len(group)
                                   for name in ["mean_utility", "represented_fraction", "jr", "pjr", "ejr"]}})
    demo_profile = Profile(tuple([frozenset([0, 1, 2])] * 8 + [frozenset([3, 4, 5])] * 4), 6, 3)
    demo = {"ballots": [sorted(ballot) for ballot in demo_profile.ballots],
            "candidates": 6, "seats": 3,
            "results": {rule: evaluate(demo_profile, elect(demo_profile, rule)) for rule in RULES}}
    write_csv(output / "trials.csv", trials)
    write_csv(output / "summary.csv", summary)
    for name, value in [("elections.json", records), ("demonstration.json", demo)]:
        (output / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    manifest = {"repetitions_per_family_and_seat_count": repetitions, "families": FAMILIES,
                "elections": len(records), "committees_evaluated": len(trials),
                "voters": 24, "candidates": 8, "seat_counts": [3, 4],
                "seeds": list(range(repetitions)), "python": sys.version,
                "tie_break": "increasing candidate ID; lexicographic committees for exact PAV",
                "utility": "number of approved elected candidates",
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob("*.py"))},
                "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"elections": len(records), "committees_evaluated": len(trials),
                      "output": str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("multiwinner_sim/results"))
    parser.add_argument("--repetitions", type=int, default=50)
    args = parser.parse_args()
    run(args.output, args.repetitions)
