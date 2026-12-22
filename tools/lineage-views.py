#!/usr/bin/env python3
"""Summarize logs/lineage-log.csv as the data behind several views of the search.

Usage: python3 tools/lineage-views.py logs/lineage-log.csv views.json

Requires numpy. Every genome in the log must have the same length, so run the
simulator with geneInsertionDeletionRate = 0. See src/lineageLog.cpp for the
input format. The output holds:

  footprint  per generation: distinct genomes, how many had never appeared before,
             how many individuals reproduce, how many are exact copies of a parent
  flow       per gene position: the share of the population whose gene descends
             from each of the most successful generation 0 founders
  path       for one final individual: which ancestor carried each of its genes
             in every generation
  map        for sampled individuals: position in a 2D projection of genome
             space, position in the world, and whether they reproduce
"""

import json
import sys

import numpy as np

MAP_FRAMES = 60        # number of generations shown on the map
MAP_INDIVIDUALS = 600  # number of individuals sampled in each of them
FLOW_FOUNDERS = 7      # founders named per gene position; the rest are pooled


def load(filename):
    """Returns columns[generation, individual] and genes[generation, individual, position]."""
    numbers, genomes = [], []
    with open(filename) as f:
        header = f.readline().strip().split(",")
        for line in f:
            row, genome = line.rstrip("\n").rsplit(",", 1)
            numbers.append(row)
            genomes.append(genome)
    values = np.array(",".join(numbers).split(","), dtype=np.float32)
    values = values.reshape(len(numbers), len(header) - 1)
    population = int(values[:, 1].max())
    generations = len(numbers) // population
    if len(set(map(len, genomes))) != 1:
        sys.exit("The genomes are not all the same length.")
    genes = np.frombuffer(bytes.fromhex("".join(genomes)), dtype=">u4").astype(np.uint32)
    genes = genes.reshape(generations, population, -1)
    columns = {name: values[:, i].reshape(generations, population)
               for i, name in enumerate(header[:-1])}
    return columns, genes


def gene_sources(columns, length):
    """For each gene of each individual, the offset of the parent that provided it."""
    position = np.arange(length)
    in_slice = ((position >= columns["sliceBegin"][..., None])
                & (position < columns["sliceEnd"][..., None]))
    source = np.where(in_slice, columns["sliceParent"][..., None], columns["baseParent"][..., None])
    return source.astype(np.int32) - 1


def footprint(columns, genes, source):
    seen = set()
    result = {"distinct": [], "new": [], "reproduce": [], "copies": []}
    for g, generation in enumerate(genes):
        distinct = set(map(bytes, generation))
        result["distinct"].append(len(distinct))
        result["new"].append(len(distinct - seen))
        result["reproduce"].append(int(columns["reproduces"][g].sum()))
        copies = 0
        if g > 0:
            for name in ("baseParent", "sliceParent"):
                parent = genes[g - 1][columns[name][g].astype(int) - 1]
                same = (generation == parent).all(axis=1)
                copies = same if name == "baseParent" else copies | same
            copies = int(copies.sum())
        result["copies"].append(copies)
        seen |= distinct
    result["totalDistinct"] = len(seen)
    return result


def trace_founders(source):
    """founder[generation, individual, position]: who carried that gene in generation 0."""
    generations, population, length = source.shape
    founder = np.empty(source.shape, dtype=np.int32)
    founder[0] = np.arange(population)[:, None]
    position = np.arange(length)
    for g in range(1, generations):
        founder[g] = founder[g - 1][source[g], position]
    return founder


def flow(founder):
    generations, population, length = founder.shape
    result = []
    for position in range(length):
        counts = np.stack([np.bincount(row, minlength=population)
                           for row in founder[:, :, position]])
        # Rank by the share held over the whole run, so that founders that
        # flourished and then vanished are named too
        top = np.argsort(-counts.sum(axis=0), kind="stable")[:FLOW_FOUNDERS]
        result.append({
            "founders": (top + 1).tolist(),
            "share": np.round(counts[:, top].T / population, 4).tolist(),
            "alive": (counts > 0).sum(axis=1).tolist(),
        })
    return result


def path(columns, genes, source):
    """Follows each gene of the highest scoring final individual back to generation 0."""
    generations, _, length = genes.shape
    individual = int(np.argmax(columns["score"][-1]))
    position = np.arange(length)
    carrier = np.empty((generations, length), dtype=int)
    carrier[-1] = individual
    mutations = []
    for g in range(generations - 1, 0, -1):
        carrier[g - 1] = source[g][carrier[g], position]
        changed = genes[g][carrier[g], position] != genes[g - 1][carrier[g - 1], position]
        mutations += [[g, int(i)] for i in np.flatnonzero(changed)]
    return {"individual": individual + 1, "carrier": (carrier + 1).tolist(), "mutations": mutations}


def genome_map(columns, genes):
    generations, population, _ = genes.shape
    rng = np.random.default_rng(0)
    frames = np.unique(np.linspace(0, generations - 1, MAP_FRAMES).round().astype(int))
    count = min(MAP_INDIVIDUALS, population)
    picks = [np.sort(rng.choice(population, count, replace=False)) for _ in frames]
    sample = np.stack([genes[g][pick] for g, pick in zip(frames, picks)])
    bits = np.unpackbits(sample.astype(">u4").view(np.uint8), axis=-1).astype(np.float32)
    bits = bits.reshape(len(frames) * count, -1)
    bits -= bits.mean(axis=0)
    variance, axes = np.linalg.eigh(bits.T @ bits)
    xy = bits @ axes[:, [-1, -2]]
    return {
        "generations": frames.tolist(),
        "explained": (variance[[-1, -2]] / variance.sum()).round(4).tolist(),
        "genome": xy.round(2).reshape(len(frames), count, 2).tolist(),
        "world": [[[int(columns["x"][g][i]), int(columns["y"][g][i])] for i in pick]
                  for g, pick in zip(frames, picks)],
        "reproduces": [columns["reproduces"][g][pick].astype(int).tolist()
                       for g, pick in zip(frames, picks)],
    }


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    columns, genes = load(sys.argv[1])
    source = gene_sources(columns, genes.shape[2])
    founder = trace_founders(source)
    views = {
        "generations": genes.shape[0],
        "population": genes.shape[1],
        "genomeLength": genes.shape[2],
        "footprint": footprint(columns, genes, source),
        "flow": flow(founder),
        "path": path(columns, genes, source),
        "map": genome_map(columns, genes),
    }
    with open(sys.argv[2], "w") as f:
        json.dump(views, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
