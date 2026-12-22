// lineageLog.cpp -- records who descended from whom

// If p.saveLineageLog is true, logs/lineage-log.csv gets one line for each
// individual at the end of each generation, before the next generation
// replaces it. The columns are:
//
//    generation   generation number
//    id           index in peeps, 1..population
//    baseParent   id, in the previous generation, of the parent whose genome was copied
//    sliceParent  id, in the previous generation, of the parent whose genes overwrote
//                 part of the copy; same as baseParent when reproduction is asexual
//    sliceBegin   the overwritten genes are sliceBegin..sliceEnd-1; the slice is
//    sliceEnd     empty when the two are equal
//    reproduces   1 if the individual was a candidate parent for the next generation
//    score        survival score 0.0..1.0
//    x,y          location at the end of the generation
//    genome       eight hex digits per gene, same encoding as Indiv::printGenome()
//
// Generation 0 has no parents, so its parent and slice columns are 0. Mutations
// are not flagged; they are the differences between a child and the genes that
// its parents provided. When genome lengths vary, a child may also be cropped,
// so gene positions no longer line up between parent and child.
//
// The log doesn't draw any random numbers, so turning it on does not change the
// outcome of a deterministic run.

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include "simulator.h"
#include "lineageLog.h"

namespace BS {

namespace {
    std::vector<uint16_t> parentIndexes;    // peeps indexes, in parentGenomes order
    std::vector<ChildOrigin> childOrigins;  // indexed by peeps index
}


void appendLineageLog(unsigned generation, const std::vector<std::pair<uint16_t, float>> &parents)
{
    if (!p.saveLineageLog) {
        return;
    }

    std::vector<bool> reproduces(p.population + 1, false);
    std::vector<float> scores(p.population + 1, 0.0);
    parentIndexes.clear();
    for (const auto &parent : parents) {
        reproduces[parent.first] = true;
        scores[parent.first] = parent.second;
        parentIndexes.push_back(parent.first);
    }
    childOrigins.resize(p.population + 1);

    // Like the epoch log, start a new file whenever the simulation starts over
    std::ofstream foutput(p.logDir + "/lineage-log.csv",
                          generation == 0 ? std::ios::trunc : std::ios::app);
    assert(foutput.is_open());
    if (generation == 0) {
        foutput << "generation,id,baseParent,sliceParent,sliceBegin,sliceEnd,"
                   "reproduces,score,x,y,genome\n";
    }

    std::string genomeHex;
    for (unsigned index = 1; index <= p.population; ++index) {
        const Indiv &indiv = peeps[index];
        const ChildOrigin &origin = childOrigins[index];

        genomeHex.clear();
        for (const Gene &gene : indiv.genome) {
            uint32_t n;
            static_assert(sizeof(n) == sizeof(gene), "a gene must be 32 bits");
            std::memcpy(&n, &gene, sizeof(n));
            char hex[9];
            std::snprintf(hex, sizeof(hex), "%08x", n);
            genomeHex += hex;
        }

        foutput << generation << ',' << index
                << ',' << origin.baseParent << ',' << origin.sliceParent
                << ',' << origin.sliceBegin << ',' << origin.sliceEnd
                << ',' << reproduces[index] << ',' << scores[index]
                << ',' << indiv.loc.x << ',' << indiv.loc.y
                << ',' << genomeHex << '\n';
    }
}


// Called when a population is created without parents
void clearChildOrigins()
{
    childOrigins.assign(p.population + 1, {});
}


void recordChildOrigin(uint16_t childIndex, const ChildOrigin &origin)
{
    if (!p.saveLineageLog) {
        return;
    }
    // The parameter could have been turned on after appendLineageLog() was called
    if (origin.baseParent >= parentIndexes.size() || origin.sliceParent >= parentIndexes.size()) {
        return;
    }

    ChildOrigin &saved = childOrigins[childIndex];
    saved = origin;
    saved.baseParent = parentIndexes[origin.baseParent];
    saved.sliceParent = parentIndexes[origin.sliceParent];
}

} // end namespace BS
