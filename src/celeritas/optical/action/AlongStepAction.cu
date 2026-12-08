//------------------------------ -*- cuda -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/action/AlongStepAction.cu
//---------------------------------------------------------------------------//
#include "AlongStepAction.hh"

#include <cstdint>
#include <thrust/sort.h>

#include "corecel/data/DeviceAlgorithms.device.hh"
#include "corecel/io/Logger.hh"
#include "corecel/math/Algorithms.hh"
#include "corecel/sys/Thrust.device.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"

#include "ActionLauncher.device.hh"
#include "TrackSlotExecutor.hh"

#include "detail/AlongStepExecutor.hh"
#include "detail/PropagateExecutor.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
/*!
 * Write each slot's geometry depth as a sort key, and the identity mapping.
 *
 * Photons that will not propagate (inactive or crossing a boundary) get the
 * largest key so that they are grouped at the end.
 */
struct DepthKeyCalculator
{
    CoreParamsPtr<MemSpace::native> params;
    CoreStatePtr<MemSpace::native> state;

    CELER_FUNCTION void operator()(ThreadId thread) const
    {
        TrackSlotId slot{thread.unchecked_get()};
        CoreTrackView track(*params, *state, slot);
        std::uint8_t key = 255;
        if (AppliesValidVolumetric{}(track) && !track.geometry().is_outside())
        {
            key = static_cast<std::uint8_t>(celeritas::min<size_type>(
                track.geometry().volume_level().unchecked_get(), 254));
        }
        state->thread_keys[slot] = key;
        state->thread_slots[slot] = slot;
    }
};

//! Map thread \c t to slot \c slots[t] of a full thread-to-slot permutation
template<class T>
struct PermutedThreadExecutor
{
    using Applier = typename T::Applier;

    ObserverPtr<TrackSlotId const, MemSpace::device> slots;
    T execute_slot;

    CELER_FUNCTION void operator()(ThreadId thread)
    {
        execute_slot(slots[thread.unchecked_get()]);
    }
};

template<class T>
CELER_CTAD_FUNCTION PermutedThreadExecutor(
    ObserverPtr<TrackSlotId, MemSpace::device>, T)
    -> PermutedThreadExecutor<T>;
//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Launch the along-step action on device.
 *
 * Photons at different depths of the geometry search different trees, so
 * neighbouring threads diverge. Before propagation, the threads are mapped
 * to slots stably sorted by depth (a one-byte key: a single radix pass), so
 * that a warp mostly holds photons at the same depth while keeping slot order
 * (and memory coalescing) within a depth. Each photon touches only its own
 * slot and RNG state, so the thread order does not change results.
 */
void AlongStepAction::step(CoreParams const& params,
                           CoreStateDevice& state) const
{
    {
        // Group threads by geometry depth
        DepthKeyCalculator calc_keys{params.ptr<MemSpace::native>(),
                                     state.ptr()};
        static ActionLauncher<decltype(calc_keys)> const launch_keys(
            *this, "propagate-keys");
        launch_keys(state, calc_keys);
        auto& ref = state.ref();
        auto keys = device_pointer_cast(ref.thread_keys.data());
        thrust::stable_sort_by_key(
            thrust_execute_on(state.stream_id()),
            keys,
            keys + state.size(),
            device_pointer_cast(ref.thread_slots.data()));

        // Propagate
        PermutedThreadExecutor execute{ref.thread_slots.data(),
                                       make_active_volumetric_thread_executor(
                                           params.ptr<MemSpace::native>(),
                                           state.ptr(),
                                           detail::PropagateExecutor{})};

        static ActionLauncher<decltype(execute)> const launch_kernel(
            *this, "propagate");
        launch_kernel(state, execute);
    }
    {
        // Update state
        auto execute
            = make_active_thread_executor(params.ptr<MemSpace::native>(),
                                          state.ptr(),
                                          detail::AlongStepExecutor{});

        static ActionLauncher<decltype(execute)> const launch_kernel(*this);
        launch_kernel(state, execute);
    }
}

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
