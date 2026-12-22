"""Reads the lineage log written by the simulator. See src/lineageLog.cpp for its format."""

import sys

import numpy as np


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
