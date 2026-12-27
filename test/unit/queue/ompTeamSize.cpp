/* Copyright 2026 Jiří Vyskočil
 * SPDX-License-Identifier: MPL-2.0
 */

/** @file
 *
 * The OpenMP executor opens no more threads than a launch has blocks.
 * A team of one runs all blocks on the calling thread without a parallel region.
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_test_macros.hpp>

#if ALPAKA_OMP
#    include <omp.h>

using namespace alpaka;

namespace
{
    /// Each block writes the size of the team that runs it, and whether a parallel region runs it.
    struct RecordTeam
    {
        ALPAKA_FN_ACC void operator()(auto const& acc, auto teamSizes, auto inRegion) const
        {
            static_assert(ALPAKA_TYPEOF(acc[object::exec]){} == exec::cpuOmpBlocks);
            for(auto block : onAcc::makeIdxMap(acc, onAcc::worker::blocksInGrid, IdxRange{teamSizes.getExtents()}))
            {
                teamSizes[block] = static_cast<uint32_t>(::omp_get_num_threads());
                inRegion[block] = static_cast<uint32_t>(::omp_in_parallel());
            }
        }
    };

    void requireTeam(uint32_t blocks, int requestedTeam)
    {
        // The runtime can limit the team to fewer threads than the launch requests.
        uint32_t expectedTeam = 0u;
#    pragma omp parallel num_threads(requestedTeam)
        {
#    pragma omp single
            expectedTeam = static_cast<uint32_t>(::omp_get_num_threads());
        }

        auto device = onHost::makeDeviceSelector(onHost::DeviceSpec{api::host, deviceKind::cpu}).makeDevice(0);
        auto queue = device.makeQueue(queueKind::blocking);
        auto teamSizes = onHost::alloc<uint32_t>(device, Vec{blocks});
        auto inRegion = onHost::alloc<uint32_t>(device, Vec{blocks});
        queue.enqueue(
            onHost::FrameSpec{Vec{blocks}, Vec{1u}, exec::cpuOmpBlocks},
            KernelBundle{RecordTeam{}, teamSizes, inRegion});
        onHost::wait(queue);
        meta::ndLoopIncIdx(
            Vec{blocks},
            [&](auto idx)
            {
                CHECK(teamSizes[idx] == expectedTeam);
                CHECK(inRegion[idx] == static_cast<uint32_t>(expectedTeam > 1u));
            });
    }
} // namespace

TEST_CASE("the OpenMP executor opens a team of no more threads than a launch has blocks", "[queue][omp]")
{
    int const threads = ::omp_get_max_threads();
    int const dynamic = ::omp_get_dynamic();
    ::omp_set_dynamic(0);
    ::omp_set_num_threads(1);
    requireTeam(64u, 1);
    ::omp_set_num_threads(4);
    // One block runs on the calling thread, with no region.
    requireTeam(1u, 1);
    // Two blocks request two threads, not four.
    requireTeam(2u, 2);
    // More blocks than threads request the whole team.
    requireTeam(64u, 4);
    ::omp_set_num_threads(threads);
    ::omp_set_dynamic(dynamic);
}
#endif
