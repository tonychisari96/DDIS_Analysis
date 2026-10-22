// ==============================================================================
// PODIO - Plain Old Data I/O Framework
//
// Description:
//   This header defines the ObjectID structure used by the PODIO and EDM4hep
//   event data models. An ObjectID provides a unique, lightweight identifier
//   for any data object within an event store by combining a collection ID
//   with an in-collection index. This mechanism enables relational references
//   across different collections (e.g. linking reconstructed particles with
//   calorimeter clusters, tracking hits, or Monte Carlo truth particles).
// ==============================================================================

#ifndef PODIO_OBJECTID_H
#define PODIO_OBJECTID_H

#include <cstdint>
#include <ostream>

namespace podio {

// ------------------------------------------------------------------------------
// ObjectID Data Structure
// ------------------------------------------------------------------------------

// Unique object identifier within an EDM4hep/PODIO event store
struct ObjectID {
    int index{index_clear};        // Zero-based index within the collection
    int collectionID{untracked};   // Unique identifier of the parent collection

    // Sentinel constants for object tracking and validity states
    static constexpr int index_clear = -2;   // Default uninitialized/cleared state
    static constexpr int index_none  = -1;   // Explicit invalid/null reference
    static constexpr int untracked   = -100; // Object not registered in any collection

    // Check whether this ObjectID represents an invalid / null reference
    bool isInvalid() const { return index == index_none; }
};

// ------------------------------------------------------------------------------
// Relational Comparison Operators
// ------------------------------------------------------------------------------

// Check for equality between two ObjectIDs (both collection ID and index must match)
inline bool operator==(const ObjectID& lhs, const ObjectID& rhs) {
    return lhs.index == rhs.index && lhs.collectionID == rhs.collectionID;
}

// Check for inequality between two ObjectIDs
inline bool operator!=(const ObjectID& lhs, const ObjectID& rhs) {
    return !(lhs == rhs);
}

} // namespace podio

#endif // PODIO_OBJECTID_H
