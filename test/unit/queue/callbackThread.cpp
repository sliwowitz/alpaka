/* Copyright 2027 Jiri Vyskocil
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/core/CallbackThread.hpp>

#include <catch2/catch_test_macros.hpp>

#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

TEST_CASE("A callback owns its captures until it finishes, including on failure", "[queue]")
{
    alpaka::core::CallbackThread worker;
    auto owner = std::make_shared<int>(42);
    std::weak_ptr<int> const observed = owner;
    auto failed = worker.submit(
        [capture = std::move(owner), value = std::make_unique<int>(42)]
        {
            if(*capture == *value)
                throw std::runtime_error("callback failure");
        });

    REQUIRE_THROWS_AS(failed.get(), std::runtime_error);
    CHECK(observed.expired());
    CHECK_NOTHROW(worker.submit([] {}).get());
}

TEST_CASE("The worker drains pending callbacks when a capture releases the last owner", "[queue]")
{
    auto worker = std::make_shared<alpaka::core::CallbackThread>();
    std::weak_ptr const observed = worker;
    std::promise<void> release;
    auto first = worker->submit([keepAlive = worker, gate = release.get_future()] { gate.wait(); });
    auto last = worker->submit([] {});

    worker.reset();
    release.set_value();
    first.get();
    CHECK(observed.expired());
    CHECK_NOTHROW(last.get());
}
