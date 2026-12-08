//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/LevelStateAccessor.hh
// NOTE: this file is used by SCALE ORANGE; leave it public
//---------------------------------------------------------------------------//
#pragma once

#include "corecel/Types.hh"

#include "OrangeData.hh"
#include "OrangeTypes.hh"

namespace celeritas
{
//---------------------------------------------------------------------------//
/*!
 * Access the 2D fields (i.e., {track slot, ulev}) of OrangeStateData.
 */
class LevelStateAccessor
{
  public:
    //!@{
    //! Type aliases
    using StateRef = NativeRef<OrangeStateData>;
    using LVolId = LocalVolumeId;
    //!@}

  public:
    // Construct from states and indices
    inline CELER_FUNCTION LevelStateAccessor(OrangeParamsScalars const& scalars,
                                             StateRef const* states,
                                             TrackSlotId tid,
                                             UnivLevelId ulev_id);

    // Copy data from another LSA
    inline CELER_FUNCTION LevelStateAccessor& operator=(
        LevelStateAccessor const& other);

    // Default construct
    LevelStateAccessor(LevelStateAccessor const&) = default;
    LevelStateAccessor(LevelStateAccessor&&) = default;
    ~LevelStateAccessor() = default;

    //// ACCESSORS ////

    CELER_FIF LVolId& vol() { return this->get(s_.vol); }
    CELER_FIF Real3& pos() { return this->get(s_.pos); }
    CELER_FIF Real3& dir() { return this->get(s_.dir); }
    CELER_FIF UnivId& univ() { return this->get(s_.univ); }

    //// CONST ACCESSORS ////

    CELER_FIF LVolId const& vol() const { return this->get(s_.vol); }
    CELER_FIF Real3 const& pos() const { return this->get(s_.pos); }
    CELER_FIF Real3 const& dir() const { return this->get(s_.dir); }
    CELER_FIF UnivId const& univ() const { return this->get(s_.univ); }

  private:
    //// TYPES ////

    template<class T>
    using Items = Collection<T, Ownership::reference, MemSpace::native>;

    //// DATA ////

    StateRef const& s_;
    size_type index_;

    //// HELPER FUNCTIONS ////
    template<class T>
    CELER_FIF T& get(Items<T> const& items)
    {
        return items[OpaqueId<T>{index_}];
    }

    template<class T>
    CELER_FIF T const& get(Items<T> const& items) const
    {
        return items[OpaqueId<T>{index_}];
    }
};

//---------------------------------------------------------------------------//
// INLINE DEFINITIONS
//---------------------------------------------------------------------------//
/*!
 * Construct from states and indices.
 *
 * The per-level fields are stored level-major, \c {ulev}{track}: index =
 * ulev * num_tracks + track. Neighboring threads (neighboring track slots)
 * that access the same level then read contiguous memory, so a warp's
 * position/direction loads touch far fewer memory sectors than with the
 * track-major index (track * num_univ_levels + ulev), where neighbors are
 * \c num_univ_levels elements apart. Only the address changes: every value
 * and every computation is the same.
 *
 * Found by CDES.
 */
CELER_FUNCTION LevelStateAccessor::LevelStateAccessor(
    OrangeParamsScalars const& scalars,
    StateRef const* states,
    TrackSlotId tid,
    UnivLevelId ulev_id)
    : s_(*states), index_(ulev_id.get() * states->size() + tid.get())
{
    CELER_EXPECT(tid < states->size());
    CELER_EXPECT(ulev_id < scalars.num_univ_levels);
    CELER_DISCARD(scalars);
}

//---------------------------------------------------------------------------//
/*!
 * Copy data from another LSA.
 */
CELER_FIF LevelStateAccessor& LevelStateAccessor::operator=(
    LevelStateAccessor const& other)
{
    CELER_EXPECT(index_ != other.index_);

    this->vol() = other.vol();
    this->pos() = other.pos();
    this->dir() = other.dir();
    this->univ() = other.univ();

    return *this;
}

//---------------------------------------------------------------------------//
}  // namespace celeritas
