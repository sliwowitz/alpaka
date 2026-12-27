/* Copyright 2026 Jiří Vyskočil
 * SPDX-License-Identifier: MPL-2.0
 */

#include "utils.hpp"

#include <alpaka/onAcc/warp.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <type_traits>

using namespace alpaka;
using alpaka::test::warp::warpCheck;
using alpaka::test::warp::WarpTestBackends;

namespace
{
    /// Full warps give the same votes and shuffles with and without the promise.
    struct WholeWarpKernel
    {
        template<typename T_Acc>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, concepts::IMdSpan<bool> auto success) const
        {
            namespace warp = onAcc::warp;
            auto const whole = warp::assumeWholeWarp(acc);
            auto const lane = static_cast<std::int32_t>(warp::getLaneIdx(acc));
            warpCheck(success, warp::all(whole, 1) == warp::all(acc, 1));
            warpCheck(success, warp::any(whole, lane == 0) == warp::any(acc, lane == 0));
            warpCheck(success, warp::ballot(whole, lane % 2) == warp::ballot(acc, lane % 2));
            warpCheck(success, warp::shfl(whole, lane, 0u) == warp::shfl(acc, lane, 0u));
            warpCheck(success, warp::shflXor(whole, lane, 1u) == warp::shflXor(acc, lane, 1u));
            warpCheck(success, warp::shflDown(whole, lane, 1u) == warp::shflDown(acc, lane, 1u));
            warpCheck(success, warp::shflUp(whole, lane, 1u) == warp::shflUp(acc, lane, 1u));
            warpCheck(
                success,
                warp::shflXor(whole, 4.0f - static_cast<float>(lane), 1u)
                    == warp::shflXor(acc, 4.0f - static_cast<float>(lane), 1u));
        }
    };
} // namespace

TEMPLATE_LIST_TEST_CASE(
    "warp functions under the promise of the whole warp",
    "[warp][participation]",
    WarpTestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    auto deviceProperties = device.getDeviceProperties();
    auto const warpExtent = deviceProperties.warpSize;
    auto queue = device.makeQueue(queueKind::blocking);

    auto successHost = onHost::allocHost<bool>(1u);
    auto successDev = onHost::allocLike(device, successHost);
    auto const blocks = Vec<std::uint32_t, 1u>{2u};
    auto const threads = Vec<std::uint32_t, 1u>{2u * warpExtent};
    onHost::memset(queue, successDev, static_cast<std::uint8_t>(true));
    queue.enqueue(onHost::FrameSpec{blocks, threads, exec}, KernelBundle{WholeWarpKernel{}, successDev});
    onHost::memcpy(queue, successHost, successDev);
    onHost::wait(queue);
    CHECK(successHost[0]);
}
