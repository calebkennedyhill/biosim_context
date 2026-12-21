#ifndef LINEAGELOG_H_INCLUDED
#define LINEAGELOG_H_INCLUDED

// Records every individual's genome, parentage, and fate, one line per
// individual per generation. See lineageLog.cpp for the file format.

#include <cstdint>
#include <utility>
#include <vector>

namespace BS {

// Describes how generateChildGenome() assembled one child genome. The parent
// members are offsets into the parentGenomes container until
// recordChildOrigin() converts them to peeps indexes.
struct ChildOrigin {
    uint16_t baseParent = 0;    // provided the genome that was copied
    uint16_t sliceParent = 0;   // provided the slice that overwrote part of the copy
    uint16_t sliceBegin = 0;    // the slice covers genes [sliceBegin, sliceEnd)
    uint16_t sliceEnd = 0;
};

// These must be called in single-thread mode between generations.
extern void appendLineageLog(unsigned generation, const std::vector<std::pair<uint16_t, float>> &parents);
extern void clearChildOrigins();
extern void recordChildOrigin(uint16_t childIndex, const ChildOrigin &origin);

} // end namespace BS

#endif // LINEAGELOG_H_INCLUDED
