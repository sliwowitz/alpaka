/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/simd/simdConfig.hpp"
#include "alpaka/utility.hpp"

#include <cstdint>
#include <type_traits>

namespace alpaka::onHost::internal
{

    /** SIMD  width in bytes defined by std::simd
     *
     * @return 0 if std::simd is not supported or the T_Type is unsupported, else the SIMD width in bytes
     */
    template<typename T_Type>
    constexpr size_t stdSimdWidth()
    {
        return 0;
    }
#if ALPAKA_HAS_STD_SIMD
    template<typename T_Type>
    requires requires { alpakaStdSimd::native_simd<T_Type>::size(); }
    constexpr size_t stdSimdWidth()
    {
        return alpakaStdSimd::native_simd<T_Type>::size() * sizeof(T_Type);
    }
#endif

    /// The target architecture supplies the fallback width. A scalar target uses one element.
    template<typename T_Type>
    constexpr size_t targetSimdBytes()
    {
        constexpr size_t possibleSimdWidthBytes =
#if defined(__AVX512BW__) || defined(__AVX512F__) || defined(__AVX512DQ__) || defined(__AVX512VL__)
            64u;
#elif defined(__riscv_vector)
            64u;
#elif defined(__riscv)
            // do not use vectors if the vector extension is not set
            sizeof(T_Type);
#elif defined(__AVX2__)
            32u;
#elif defined(__SSE__) || defined(__SSE2__) || defined(__SSE4_1__) || defined(__SSE4_2__)
            16u;
// Macro to be define by the user to enable SVE backend and specify SVE size
#elif defined(SVE_VECTOR_BITS)
            SVE_VECTOR_BITS / 8;
// If user has specified SVE vector length using the flag -msve-vector-bits
#elif defined(__ARM_FEATURE_SVE_BITS)
            __ARM_FEATURE_SVE_BITS / 8;
// ARM e.g. nvidia grace hopper
#elif defined(__ARM_FEATURE_SVE2_AES)
            16u;
// ARM e.g AWS Graviton 3
#elif defined(__ARM_FEATURE_SVE)
            32u;
#elif defined(__ARM_NEON)
            16u;
#elif defined(__ALTIVEC__)
            16u;
#else
            sizeof(T_Type);
#endif
        return possibleSimdWidthBytes;
    }

    template<typename T_Type>
    constexpr uint32_t getCPUSimdWidth()
    {
        /** Allow the user to enfore the SIMD width for the current CPU architecture.
         *
         * If the user defining ALPAKA_CPU_SIMD_BITS we force use it for the SIMD with and do not use into any
         * autocorrection.
         */
#if defined(ALPAKA_CPU_SIMD_BITS) && ALPAKA_CPU_SIMD_BITS != 0
        constexpr size_t simdWidthInByte = ALPAKA_CPU_SIMD_BITS / 8u;
#else
        // we assume that the standard is maintaining the vector length better than we, therefore take it if vector
        // types are supported
        /* CLANG-QUIRK(cuda-simd-width): A probe for each element type instantiates native_simd<uint64_t>.
         * Clang 22 spends minutes on that type in the CUDA device pass with libstdc++ 15.
         * One float probe gives the register width for all arithmetic lanes.
         */
        constexpr size_t registerBytes = stdSimdWidth<float>();
        constexpr bool isLane = std::is_arithmetic_v<T_Type> && !std::is_same_v<std::remove_cv_t<T_Type>, bool>;
        constexpr size_t simdWidthInByte = isLane && registerBytes != 0u ? registerBytes : targetSimdBytes<T_Type>();
#endif
        return alpaka::divExZero(simdWidthInByte, sizeof(T_Type));
    }

    constexpr uint32_t getCPUNumPipelines()
    {
        /* INTEL can issue 4 commands and AMD typically 2, since we can not distinguish between both we use
         * the higher value.
         * ARM SVE can typically issue 4 commands too.
         *
         * Therefore we use at the moment as default 4.
         */
        constexpr uint32_t numPipes = 4u;
        return numPipes;
    }

    constexpr uint32_t getCPUCachelineSize()
    {
        constexpr uint32_t cachlineBytes =
#ifdef __cpp_lib_hardware_interference_size
            std::hardware_constructive_interference_size;

#else
            // Fallback value, typically 64 bytes
            64;
#endif
        return cachlineBytes;
    }

} // namespace alpaka::onHost::internal
