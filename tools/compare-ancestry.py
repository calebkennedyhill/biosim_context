#!/usr/bin/env python3
"""Compare the gene ancestry of several winners, within one run and between runs.

Usage: python3 tools/compare-ancestry.py out.json NEUTRAL_LOG LOG [LOG ...]

Each log is a logs/lineage-log.csv; all of them must cover the same number of
generations. The first LOG is the run whose winners are compared with one another.
NEUTRAL_LOG comes from a run in which every creature is equally likely to be a
parent, which shows the structure that reproduction creates without selection:

  challenge = 7
  chooseParentsByFitness = false

The ancestry graph of a creature has one node for each ancestor that carried at
least one of its genes, and one edge for each parent and child that passed one or
more of them on. Its width is the number of such ancestors in one generation.
"""

import json
import sys

import numpy as np

from lineage import gene_sources, load

DRAWN_GENERATIONS = 31  # number of generations saved for drawing each graph
SAMPLE = 300            # number of creatures sampled for averages over graphs
PAIRS = 3000            # number of pairs sampled for shared ancestry


def trace_back(source):
    """carrier[generation, individual, position]: who carried each final individual's gene."""
    generations, population, length = source.shape
    carrier = np.empty(source.shape, dtype=np.int32)
    carrier[-1] = np.arange(population)[:, None]
    position = np.arange(length)
    for g in range(generations - 1, 0, -1):
        carrier[g - 1] = source[g][carrier[g], position]
    return carrier


def widths(carrier):
    """width[generation, individual]: distinct ancestors carrying the individual's genes."""
    return (np.diff(np.sort(carrier, axis=-1), axis=-1) != 0).sum(axis=-1) + 1


def loops(carrier, width, individual):
    """Independent loops in one ancestry graph; 0 if it is a tree."""
    nodes = int(width[:, individual].sum())
    edges = sum(len(set(zip(parent.tolist(), child.tolist())))
                for parent, child in zip(carrier[:-1, individual], carrier[1:, individual]))
    return edges - nodes + 1


def summarize_run(columns, carrier, width, rng):
    generations, population, length = carrier.shape
    wins = columns["reproduces"][-1] == 1
    result = {"winners": int(wins.sum())}
    for name, group in (("win", np.flatnonzero(wins)), ("lose", np.flatnonzero(~wins))):
        if len(group) == 0:
            continue
        sample = rng.choice(group, min(SAMPLE, len(group)), replace=False)
        result[name] = {
            "width": width[::-1, group].mean(axis=1).round(3).tolist(),
            "low": np.percentile(width[::-1, group], 5, axis=1).round(2).tolist(),
            "high": np.percentile(width[::-1, group], 95, axis=1).round(2).tolist(),
            "loops": round(float(np.mean([loops(carrier, width, i) for i in sample])), 1),
        }
    a, b = rng.choice(np.flatnonzero(wins), (2, PAIRS))
    a, b = a[a != b], b[a != b]
    result["shared"] = [round(float((c[a] == c[b]).mean()), 4) for c in carrier[::-1]]
    result["ancestorsPerPosition"] = [
        round(float(np.mean([len(np.unique(c[:, i])) for i in range(length)])), 2)
        for c in carrier[::-1]]
    result["foundersPerPosition"] = [len(np.unique(carrier[0, :, i])) for i in range(length)]
    return result


def describe_winner(columns, genes, carrier, width, individual):
    generations, _, length = carrier.shape
    position = np.arange(length)
    line = genes[np.arange(generations)[:, None], carrier[:, individual], position]
    return {
        "id": individual + 1,
        "x": int(columns["x"][-1, individual]),
        "y": int(columns["y"][-1, individual]),
        "score": round(float(columns["score"][-1, individual]), 4),
        "width": width[::-1, individual].tolist(),
        "loops": loops(carrier, width, individual),
        "mutations": int((line[1:] != line[:-1]).sum()),
        "carrier": (carrier[-DRAWN_GENERATIONS:, individual] + 1).tolist(),
    }


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    rng = np.random.default_rng(0)
    result = {"runs": [], "winners": []}
    for number, filename in enumerate(sys.argv[2:]):
        columns, genes = load(filename)
        carrier = trace_back(gene_sources(columns, genes.shape[2]))
        width = widths(carrier)
        run = summarize_run(columns, carrier, width, rng)
        if number == 0:
            result["neutral"] = run
            continue
        result["runs"].append(run)
        ranked = np.argsort(-columns["score"][-1], kind="stable")
        chosen = ranked[:4] if number == 1 else ranked[:1]
        for individual in chosen:
            winner = describe_winner(columns, genes, carrier, width, int(individual))
            result["winners"].append({"run": number, **winner})
        if number == 1:
            # How many separate lines the four winners' genes still form, for
            # each generation (oldest first) and position
            result["lines"] = [[len(set(carrier[g, chosen, i])) for i in range(genes.shape[2])]
                               for g in range(genes.shape[0])]
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
