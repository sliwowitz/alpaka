/* Copyright 2026 Jiri Vyskocil
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{
    template<typename T>
    constexpr auto lanes = alpaka::getArchSimdWidth<T>(alpaka::api::host, alpaka::deviceKind::cpu);
} // namespace

TEST_CASE("the CPU register width follows the configuration or the native float width", "[simd][host]")
{
#if defined(ALPAKA_CPU_SIMD_BITS) && ALPAKA_CPU_SIMD_BITS != 0
    STATIC_REQUIRE(lanes<std::uint8_t> == std::max<std::size_t>(1u, ALPAKA_CPU_SIMD_BITS / 8u));
#elif ALPAKA_HAS_STD_SIMD
    STATIC_REQUIRE(lanes<std::uint8_t> == alpakaStdSimd::native_simd<float>::size() * sizeof(float));
#else
    STATIC_REQUIRE(lanes<std::uint8_t> >= 1u);
#endif
}

TEMPLATE_TEST_CASE(
    "arithmetic types share the CPU register width and have at least one lane",
    "[simd][host]",
    float,
    double,
    std::int8_t,
    std::int16_t,
    std::uint16_t,
    std::int32_t,
    std::uint32_t,
    std::int64_t,
    std::uint64_t)
{
    constexpr std::size_t bytes = lanes<std::uint8_t>;
    STATIC_REQUIRE(lanes<TestType> == std::max<std::size_t>(1u, bytes / sizeof(TestType)));
}

TEST_CASE("bool and a record of the same size use the same CPU width", "[simd][host]")
{
    struct Flag
    {
        bool value;
    };

    STATIC_REQUIRE(lanes<bool> >= 1u);
    STATIC_REQUIRE(lanes<bool> == lanes<Flag>);
}
