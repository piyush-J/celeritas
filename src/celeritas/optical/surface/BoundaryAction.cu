//------------------------------ -*- cuda -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/optical/surface/BoundaryAction.cu
//---------------------------------------------------------------------------//
#include "BoundaryAction.hh"

#include <type_traits>

#include "corecel/data/DeviceAlgorithms.device.hh"
#include "geocel/SurfaceParams.hh"
#include "celeritas/optical/CoreParams.hh"
#include "celeritas/optical/CoreState.hh"
#include "celeritas/optical/action/ActionLauncher.device.hh"
#include "celeritas/optical/action/TrackSlotExecutor.hh"

#include "detail/InitBoundaryExecutor.hh"
#include "detail/PostBoundaryExecutor.hh"

namespace celeritas
{
namespace optical
{
namespace
{
//---------------------------------------------------------------------------//
struct HasStepAction
{
    ObserverPtr<ActionId const> post_step_action;
    ActionId action;

    CELER_FUNCTION bool operator()(TrackSlotId slot) const
    {
        return post_step_action[slot.unchecked_get()] == action;
    }
};

//---------------------------------------------------------------------------//
/*!
 * Map thread \c t to the \c t-th slot of a compacted slot list.
 *
 * Threads past the (device-side) list length do nothing.
 */
template<class T>
struct CompactedThreadExecutor
{
    //! Keep the launch bounds of the wrapped executor
    using Applier = typename T::Applier;

    ObserverPtr<TrackSlotId const, MemSpace::device> slots;
    ObserverPtr<size_type const, MemSpace::device> num_slots;
    T execute_slot;

    CELER_FUNCTION void operator()(ThreadId thread)
    {
        if (thread.unchecked_get() < *num_slots)
        {
            execute_slot(slots[thread.unchecked_get()]);
        }
    }
};

template<class T>
CELER_CTAD_FUNCTION CompactedThreadExecutor(
    ObserverPtr<TrackSlotId, MemSpace::device>,
    ObserverPtr<size_type, MemSpace::device>,
    T) -> CompactedThreadExecutor<T>;
//---------------------------------------------------------------------------//
}  // namespace

//---------------------------------------------------------------------------//
/*!
 * Launch kernel with device data.
 *
 * Only the photons that hit a boundary this step have boundary-crossing work,
 * and they are scattered over all warps. For the expensive initialization
 * kernel (a geometry boundary crossing), the slots with this action are first
 * stably compacted so that they fill whole warps; the kernel still checks the
 * action for each slot. Each photon touches only its own slot (including its
 * RNG state), so the thread order does not change results.
 *
 * The compaction walks the slots in this step's propagation order (sorted by
 * geometry depth, slot order within a depth) rather than in slot order. A
 * warp of crossing photons then mostly holds photons at the same depth,
 * which run the same tracker code, at no cost beyond one indirect read: the
 * selected set is the same, only the thread order changes.
 */
template<class E>
void BoundaryAction<E>::step(CoreParams const& params,
                             CoreStateDevice& state) const
{
    auto execute = make_action_thread_executor(
        params.ptr<MemSpace::native>(), state.ptr(), this->action_id(), E{});

    if constexpr (std::is_same_v<E, detail::InitBoundaryExecutor>)
    {
        auto slots = state.ref().boundary_slots.data();
        auto num_slots = state.ref().num_thread_slots.data();
        copy_if_async(state.ref().thread_slots.data().get(),
                      slots,
                      state.size(),
                      num_slots,
                      HasStepAction{state.ref().sim.post_step_action.data(),
                                    this->action_id()},
                      state.stream_id());

        CompactedThreadExecutor execute_compacted{slots, num_slots, execute};
        static ActionLauncher<decltype(execute_compacted)> const launch_kernel(
            *this);
        launch_kernel(state, execute_compacted);
    }
    else
    {
        static ActionLauncher<decltype(execute)> const launch_kernel(*this);
        launch_kernel(state, execute);
    }
}

//---------------------------------------------------------------------------//
// EXPLICIT INSTANTIATION
//---------------------------------------------------------------------------//

template class BoundaryAction<detail::InitBoundaryExecutor>;
template class BoundaryAction<detail::PostBoundaryExecutor>;

//---------------------------------------------------------------------------//
}  // namespace optical
}  // namespace celeritas
