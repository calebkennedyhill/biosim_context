#!/usr/bin/env python3
"""Build the family tree of genomes from runs without sexual reproduction.

Usage: python3 tools/clone-tree.py out.json GENERATIONS LOG [LOG ...]

Each log is a logs/lineage-log.csv from a run with sexualReproduction = false. Only
its first GENERATIONS generations are used. A child then has one parent, and its
genome is either an exact copy or a mutant. All the creatures that descend from one
founder or mutant through exact copies form a clone. The clones are the nodes of the
tree and the mutations are its edges.

For each run the output holds the clones worth drawing: those that reached at least
MIN_PEAK creatures, those alive at the end with at least MIN_FINAL, and all their
ancestors. It also holds the steps that led to the largest clones at the end.
"""

import json
import sys

import numpy as np

from lineage import load

MIN_PEAK = 90    # creatures, at the clone's largest
MIN_FINAL = 30   # creatures, at the end
LARGEST = 5      # number of final clones whose steps are reported

# These must match src/sensors-actions.h and the maxNumberNeurons parameter
NUM_SENSES, NUM_ACTIONS, MAX_NEURONS = 21, 16, 5


def wiring(genome):
    """The connections that Indiv::createWiringFromGenome() keeps, with their weights."""
    connections = []
    for gene in map(int, genome):
        from_sensor, source = gene & 1, gene >> 1 & 0x7f
        to_action, sink = gene >> 8 & 1, gene >> 9 & 0x7f
        connections.append((from_sensor, source % (NUM_SENSES if from_sensor else MAX_NEURONS),
                            to_action, sink % (NUM_ACTIONS if to_action else MAX_NEURONS),
                            gene >> 16))
    while True:
        # A neuron is useful only if it feeds an action or another neuron
        useful = {c[1] for c in connections if not c[0] and (c[2] or c[3] != c[1])}
        kept = [c for c in connections if c[2] or c[3] in useful]
        if len(kept) == len(connections):
            return sorted(kept)
        connections = kept


def effect(before, after):
    """How a mutation changed the brain: none, weight, or wiring."""
    before, after = wiring(before), wiring(after)
    if before == after:
        return "none"
    if [c[:4] for c in before] == [c[:4] for c in after]:
        return "weight"
    return "wiring"


class Clones:
    def __init__(self, columns, genes):
        generations, population, _ = genes.shape
        parent = columns["baseParent"].astype(int) - 1
        if (columns["sliceParent"] != columns["baseParent"]).any():
            sys.exit("This run used sexual reproduction.")
        self.genome = list(genes[0])
        self.parent = [-1] * population
        self.born = [0] * population
        self.member = np.empty((generations, population), dtype=int)
        self.member[0] = np.arange(population)
        for g in range(1, generations):
            self.member[g] = self.member[g - 1][parent[g]]
            for i in np.flatnonzero((genes[g] != genes[g - 1][parent[g]]).any(axis=1)):
                self.parent.append(int(self.member[g][i]))
                self.born.append(g)
                self.genome.append(genes[g][i])
                self.member[g][i] = len(self.parent) - 1
        total = len(self.parent)
        self.count = np.stack([np.bincount(m, minlength=total) for m in self.member])
        self.wins = np.stack([np.bincount(m, weights=w, minlength=total)
                              for m, w in zip(self.member, columns["reproduces"])])

    def line(self, clone):
        """The clone and its ancestors, founder first."""
        line = [int(clone)]
        while self.parent[line[0]] >= 0:
            line.insert(0, self.parent[line[0]])
        return line

    def gain(self, clone):
        """Success rates of a clone and of its parent clone in the generations they shared,
        weighted by the size of the clone; and the number of creatures that rests on."""
        n, p = self.count[:, clone], self.count[:, self.parent[clone]]
        both = (n > 0) & (p > 0)
        if not both.any():
            return None
        size = int(n[both].sum())
        own = self.wins[both, clone].sum() / size
        rate = self.wins[both, self.parent[clone]] / p[both]
        return [round(float(own), 3), round(float((rate * n[both]).sum() / size), 3), size]


def summarize(filename, limit):
    columns, genes = load(filename)
    if len(genes) < limit:
        sys.exit(f"{filename} has only {len(genes)} generations.")
    columns = {name: values[:limit] for name, values in columns.items()}
    genes = genes[:limit]
    clones = Clones(columns, genes)
    population = genes.shape[1]
    count = clones.count
    final = count[-1]
    peak = count.max(axis=0)
    total = len(clones.parent)

    has_living = np.zeros(total, dtype=bool)
    depth = np.zeros(total, dtype=int)
    founder = np.arange(total)
    for clone in range(population, total):
        depth[clone] = depth[clones.parent[clone]] + 1
        founder[clone] = founder[clones.parent[clone]]
    for clone in np.flatnonzero(final):
        has_living[clones.line(clone)] = True

    largest = np.argsort(-final, kind="stable")[:LARGEST]
    drawn = set()
    for clone in np.flatnonzero((peak >= MIN_PEAK) | (final >= MIN_FINAL)):
        drawn.update(clones.line(clone))

    def describe(clone):
        alive = np.flatnonzero(count[:, clone])
        first, last = int(alive[0]), int(alive[-1])
        parent = clones.parent[clone]
        result = {
            "id": int(clone), "parent": parent, "born": first, "last": last,
            "depth": int(depth[clone]), "peak": int(peak[clone]), "final": int(final[clone]),
            "living": bool(has_living[clone]),
            "count": count[first:last + 1, clone].tolist(),
        }
        if parent >= 0:
            result["effect"] = effect(clones.genome[parent], clones.genome[clone])
            result["gain"] = clones.gain(clone)
        return result

    mutants = np.arange(population, total)
    effects = [effect(clones.genome[clones.parent[m]], clones.genome[m])
               for m in np.random.default_rng(0).choice(mutants, min(2000, len(mutants)), replace=False)]
    founders = founder[clones.member]
    return {
        "population": population,
        "mutants": total - population,
        "mutantsReaching": {str(k): int((peak[mutants] >= k).sum()) for k in (2, 10, 30, 90, 300)},
        "mutantsWithLiving": int(has_living[mutants].sum()),
        "mutantEffects": {e: round(effects.count(e) / len(effects), 3)
                          for e in ("none", "weight", "wiring")},
        "reproduce": columns["reproduces"].sum(axis=1).astype(int).tolist(),
        "clonesAlive": (count > 0).sum(axis=1).tolist(),
        "foundersAlive": [len(np.unique(f)) for f in founders],
        "finalDepth": np.bincount(depth[clones.member[-1]]).tolist(),
        "foundersFinal": sorted(np.unique(founders[-1], return_counts=True)[1].tolist(), reverse=True),
        "largest": [clones.line(clone) for clone in largest],
        "clones": [describe(clone) for clone in sorted(drawn)],
    }


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    runs = [summarize(filename, int(sys.argv[2])) for filename in sys.argv[3:]]
    with open(sys.argv[1], "w") as f:
        json.dump(runs, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
