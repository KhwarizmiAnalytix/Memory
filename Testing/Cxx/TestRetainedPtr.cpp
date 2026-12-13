// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "MemoryTest.h"
#include "common/cleanup_diagnostic.h"
#include "common/execution_context.h"
#include "common/retained_ptr.h"
#include "common/shared_storage.h"
#include "common/storage_element.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

using namespace memory;

// Helper: allocate raw heap memory and return via retained_ptr with a
// simple delete[] deleter.
template <typename T> static retained_ptr<T> make_retained(size_t count)
{
    T* data = new T[count]{};
    return retained_ptr<T>::adopt(data,
        count,
        execution_context::cpu(),
        [](T* p, size_t /*n*/, execution_context const&) { delete[] p; });
}

MEMORYTEST(RetainedPtr, default_is_null)
{
    retained_ptr<int> rp;
    EXPECT_TRUE(rp.empty());
    EXPECT_EQ(rp.data(), nullptr);
    EXPECT_EQ(rp.size(), 0U);
    EXPECT_EQ(rp.use_count(), 0);
    EXPECT_EQ(rp.provenance(), storage_provenance::adopted);  // conservative default
    END_TEST();
}

// Vectorization design plan §6: the overlap classifier proves two `allocated`
// storages with different allocation ids disjoint without an address test;
// `adopted` storage still needs the address-range/lattice test.
MEMORYTEST(RetainedPtr, adopt_provenance_is_adopted)
{
    auto rp = make_retained<int>(4);
    EXPECT_EQ(rp.provenance(), storage_provenance::adopted);
    END_TEST();
}

MEMORYTEST(RetainedPtr, make_retained_provenance_is_allocated)
{
    auto rp = memory::make_retained<float>(4, execution_context::cpu());
    EXPECT_EQ(rp.provenance(), storage_provenance::allocated);
    END_TEST();
}

MEMORYTEST(RetainedPtr, slice_and_copy_preserve_provenance)
{
    auto rp = memory::make_retained<float>(8, execution_context::cpu());
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) -- testing copy semantics
    auto copy  = rp;
    auto slice = rp.slice(2, 4);
    EXPECT_EQ(copy.provenance(), storage_provenance::allocated);
    EXPECT_EQ(slice.provenance(), storage_provenance::allocated);
    END_TEST();
}

MEMORYTEST(RetainedPtr, adopt_single_owner)
{
    auto rp = make_retained<int>(4);
    EXPECT_FALSE(rp.empty());
    EXPECT_NE(rp.data(), nullptr);
    EXPECT_EQ(rp.size(), 4U);
    EXPECT_EQ(rp.use_count(), 1);
    EXPECT_TRUE(rp.identity().valid());
    END_TEST();
}

// Task 1.8: a null base with zero capacity is the only "empty" adoption; the
// deleter is discarded unused.
MEMORYTEST(RetainedPtr, adopt_null_with_zero_capacity_yields_empty)
{
    int               calls = 0;
    retained_ptr<int> rp    = retained_ptr<int>::adopt(nullptr,
        0,
        execution_context::cpu(),
        [&calls](int*, size_t, execution_context const&) { ++calls; });
    EXPECT_TRUE(rp.empty());
    rp = {};
    EXPECT_EQ(calls, 0);
    END_TEST();
}

MEMORYTEST(RetainedPtr, copy_increments_ref_count)
{
    auto a = make_retained<int>(2);
    auto b = a;  // NOLINT(performance-unnecessary-copy-initialization) -- testing copy semantics
    EXPECT_EQ(a.use_count(), 2);
    EXPECT_EQ(b.use_count(), 2);
    EXPECT_EQ(a.data(), b.data());
    END_TEST();
}

MEMORYTEST(RetainedPtr, move_transfers_ownership)
{
    auto a = make_retained<int>(3);
    int* p = a.data();
    auto b = std::move(a);
    EXPECT_TRUE(a.empty());  // NOLINT(bugprone-use-after-move) -- testing moved-from state
    EXPECT_EQ(b.data(), p);
    EXPECT_EQ(b.use_count(), 1);
    END_TEST();
}

MEMORYTEST(RetainedPtr, last_owner_calls_deleter)
{
    bool deleted = false;
    {
        int*              raw = new int[5]{};
        retained_ptr<int> rp  = retained_ptr<int>::adopt(raw,
            5,
            execution_context::cpu(),
            [&deleted](int* p, size_t, execution_context const&)
            {
                delete[] p;
                deleted = true;
            });
    }
    EXPECT_TRUE(deleted);
    END_TEST();
}

MEMORYTEST(RetainedPtr, slice_shares_control_block)
{
    auto original      = make_retained<int>(10);
    original.data()[3] = 99;

    auto slice = original.slice(2, 4);
    EXPECT_EQ(slice.size(), 4U);
    EXPECT_EQ(slice.data()[1], 99);  // original[3] == slice[1]
    EXPECT_EQ(original.use_count(), 2);
    EXPECT_EQ(slice.identity().alloc_id, original.identity().alloc_id);
    EXPECT_EQ(slice.base(), original.base());  // same allocation base
    END_TEST();
}

MEMORYTEST(RetainedPtr, slice_out_of_range_yields_empty)
{
    auto rp = make_retained<int>(5);
    auto s1 = rp.slice(10, 1);   // offset >= size
    auto s2 = rp.slice(3, 100);  // count clamped
    EXPECT_TRUE(s1.empty());
    EXPECT_EQ(s2.size(), 2U);  // 5 - 3 = 2
    END_TEST();
}

MEMORYTEST(RetainedPtr, deleter_called_after_last_slice_released)
{
    bool deleted = false;
    {
        int*              raw = new int[8]{};
        retained_ptr<int> rp  = retained_ptr<int>::adopt(raw,
            8,
            execution_context::cpu(),
            [&deleted](int* p, size_t, execution_context const&)
            {
                delete[] p;
                deleted = true;
            });
        auto              s   = rp.slice(0, 4);
        rp                    = {};  // release original; count goes to 1 (slice holds it)
        EXPECT_FALSE(deleted);
    }  // slice destroyed here; count goes to 0 → deleter fires
    EXPECT_TRUE(deleted);
    END_TEST();
}

MEMORYTEST(RetainedPtr, ctx_is_preserved)
{
    auto ctx = execution_context::cuda(3, nullptr);
    int* raw = new int[2]{};
    auto rp  = retained_ptr<int>::adopt(
        raw, 2, ctx, [](int* p, size_t, execution_context const&) { delete[] p; });
    EXPECT_EQ(rp.ctx().device_type(), device_enum::CUDA);
    EXPECT_EQ(rp.ctx().device_index(), 3);
    END_TEST();
}

MEMORYTEST(RetainedPtr, assign_copy_and_move)
{
    auto              a = make_retained<int>(3);
    retained_ptr<int> b;
    b = a;
    EXPECT_EQ(b.use_count(), 2);
    retained_ptr<int> c;
    c = std::move(b);
    EXPECT_TRUE(b.empty());  // NOLINT(bugprone-use-after-move) -- testing moved-from state
    EXPECT_EQ(c.use_count(), 2);
    END_TEST();
}

// Task 1.3: a deleter that throws during the last release must not escape the
// destructor; it is counted instead.
MEMORYTEST(RetainedPtr, throwing_deleter_is_counted_not_thrown)
{
    auto const before = cleanup_diagnostic::failure_count(cleanup_source::retained_ptr);
    EXPECT_NO_THROW({
        int*              raw = new int[4]{};
        retained_ptr<int> rp  = retained_ptr<int>::adopt(raw,
            4,
            execution_context::cpu(),
            [](int* p, size_t, execution_context const&)
            {
                delete[] p;
                throw std::runtime_error("injected deleter failure");
            });
    });
    EXPECT_EQ(before + 1, cleanup_diagnostic::failure_count(cleanup_source::retained_ptr));
    END_TEST();
}

// Task 1.8: every rejected adoption leaves the caller owning the pointer and
// never runs the deleter.
MEMORYTEST(RetainedPtr, adopt_rejects_null_base_with_capacity)
{
    int calls = 0;
    EXPECT_THROW(retained_ptr<int>::adopt(nullptr,
                     4,
                     execution_context::cpu(),
                     [&calls](int*, size_t, execution_context const&) { ++calls; }),
        std::invalid_argument);
    EXPECT_EQ(calls, 0);
    END_TEST();
}

MEMORYTEST(RetainedPtr, adopt_rejects_empty_deleter_and_caller_keeps_ownership)
{
    int* raw = new int[4]{};
    EXPECT_THROW(retained_ptr<int>::adopt(raw,
                     4,
                     execution_context::cpu(),
                     std::function<void(int*, size_t, execution_context const&)>{}),
        std::invalid_argument);
    EXPECT_THROW(retained_ptr<int>::adopt(nullptr,
                     0,
                     execution_context::cpu(),
                     std::function<void(int*, size_t, execution_context const&)>{}),
        std::invalid_argument);
    raw[0] = 7;  // still ours and still valid
    delete[] raw;
    END_TEST();
}

MEMORYTEST(RetainedPtr, adopt_rejects_non_null_zero_capacity_and_caller_keeps_ownership)
{
    int  calls = 0;
    int* raw   = new int[4]{};
    EXPECT_THROW(retained_ptr<int>::adopt(raw,
                     0,
                     execution_context::cpu(),
                     [&calls](int* p, size_t, execution_context const&)
                     {
                         ++calls;
                         delete[] p;
                     }),
        std::invalid_argument);
    EXPECT_EQ(calls, 0);  // not freed behind the caller's back
    delete[] raw;         // caller frees exactly once
    END_TEST();
}

MEMORYTEST(RetainedPtr, adopt_rejects_byte_count_overflow)
{
    int calls = 0;
    int value = 0;
    EXPECT_THROW(retained_ptr<int>::adopt(&value,
                     std::numeric_limits<size_t>::max() / 2,
                     execution_context::cpu(),
                     [&calls](int*, size_t, execution_context const&) { ++calls; }),
        std::overflow_error);
    EXPECT_EQ(calls, 0);
    END_TEST();
}

MEMORYTEST(RetainedPtr, adopted_deleter_runs_exactly_once_across_copies_and_slices)
{
    int calls = 0;
    {
        int*              raw   = new int[8]{};
        retained_ptr<int> rp    = retained_ptr<int>::adopt(raw,
            8,
            execution_context::cpu(),
            [&calls](int* p, size_t n, execution_context const&)
            {
                EXPECT_EQ(n, 8U);
                ++calls;
                delete[] p;
            });
        auto              copy  = rp;
        auto              slice = rp.slice(2, 3);
        rp                      = {};
        copy                    = {};
        EXPECT_EQ(calls, 0);
    }
    EXPECT_EQ(calls, 1);
    END_TEST();
}

// Task 2.4: shared_storage core, function-pointer adoption, make_retained.
namespace
{
struct free_probe
{
    int         calls{0};
    void*       seen_ptr{nullptr};
    std::size_t seen_nbytes{0};
};

void probe_deleter(void* ctx, void* ptr, std::size_t nbytes) noexcept
{
    auto* p = static_cast<free_probe*>(ctx);
    ++p->calls;
    p->seen_ptr    = ptr;
    p->seen_nbytes = nbytes;
    delete[] static_cast<int*>(ptr);
}
}  // namespace

MEMORYTEST(RetainedPtr, function_pointer_deleter_runs_once_after_last_owner)
{
    free_probe probe;
    int*       raw = new int[8]{};
    {
        auto rp =
            retained_ptr<int>::adopt(raw, 8, execution_context::cpu(), &probe_deleter, &probe);
        auto copy  = rp;
        auto slice = rp.slice(2, 3);
        rp         = retained_ptr<int>{};
        copy       = retained_ptr<int>{};
        EXPECT_EQ(probe.calls, 0);  // the slice still owns the allocation
        EXPECT_EQ(slice.size(), 3U);
    }
    EXPECT_EQ(probe.calls, 1);
    EXPECT_EQ(probe.seen_ptr, static_cast<void*>(raw));
    EXPECT_EQ(probe.seen_nbytes, 8 * sizeof(int));
    END_TEST();
}

MEMORYTEST(RetainedPtr, function_pointer_adopt_rejects_null_deleter_and_keeps_ownership)
{
    free_probe probe;
    int*       raw = new int[4]{};
    EXPECT_THROW((void)retained_ptr<int>::adopt(raw, 4, execution_context::cpu(), nullptr, &probe),
        std::invalid_argument);
    EXPECT_EQ(probe.calls, 0);
    delete[] raw;
    END_TEST();
}

MEMORYTEST(RetainedPtr, make_retained_allocates_shared_cpu_storage)
{
    auto rp = memory::make_retained<float>(16, execution_context::cpu());
    ASSERT_FALSE(rp.empty());
    EXPECT_EQ(rp.size(), 16U);
    EXPECT_EQ(rp.use_count(), 1);
    EXPECT_TRUE(rp.identity().valid());
    EXPECT_EQ(rp.identity().capacity, 16 * sizeof(float));
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) -- testing copy semantics
    auto second = rp;
    EXPECT_EQ(rp.use_count(), 2);
    EXPECT_EQ(second.base(), rp.base());
    END_TEST();
}

MEMORYTEST(RetainedPtr, make_retained_zero_count_is_empty_and_overflow_throws)
{
    EXPECT_TRUE(memory::make_retained<int>(0, execution_context::cpu()).empty());
    EXPECT_THROW((void)memory::make_retained<std::uint64_t>(
                     std::numeric_limits<std::size_t>::max() / 4, execution_context::cpu()),
        std::overflow_error);
    END_TEST();
}

MEMORYTEST(RetainedPtr, from_storage_wraps_a_handle_without_reallocating)
{
    auto        handle = allocate_bytes(64, 64, execution_context::cpu());
    void* const raw    = handle.get();
    auto rp = retained_ptr<std::byte>::from_storage(std::move(handle), execution_context::cpu());
    EXPECT_TRUE(handle.empty());  // NOLINT(bugprone-use-after-move) -- testing moved-from state
    EXPECT_EQ(rp.data(), static_cast<std::byte*>(raw));
    EXPECT_EQ(rp.size(), 64U);
    END_TEST();
}

// Vectorization design plan U1: sized CPU storage is one allocation holding the
// control block and the payload (std::make_shared layout).
MEMORYTEST(RetainedPtr, inline_cpu_storage_places_payload_after_control_block)
{
    auto* const storage =
        shared_storage::allocate_inline_cpu(96, storage_max_alignment, execution_context::cpu());
    EXPECT_TRUE(storage->is_inline());
    auto const* const block = reinterpret_cast<std::byte const*>(storage);
    EXPECT_EQ(static_cast<std::byte const*>(storage->base()),
        block + shared_storage::inline_header_bytes(storage_max_alignment));
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(storage->base()) % storage_max_alignment, 0U);
    EXPECT_EQ(storage->nbytes(), 96U);
    EXPECT_EQ(storage->provenance(), storage_provenance::allocated);
    EXPECT_TRUE(storage->handle().id().valid());
    EXPECT_EQ(storage->use_count(), 1);
    shared_storage::release(storage);  // frees control block and payload together

    EXPECT_THROW((void)shared_storage::allocate_inline_cpu(0, 64, execution_context::cpu()),
        std::invalid_argument);
    EXPECT_THROW((void)shared_storage::allocate_inline_cpu(
                     std::numeric_limits<std::size_t>::max() - 8, 64, execution_context::cpu()),
        std::overflow_error);
    EXPECT_EQ(shared_storage::inline_header_bytes(1) % alignof(shared_storage), 0U);
    END_TEST();
}

MEMORYTEST(RetainedPtr, make_retained_cpu_storage_is_inline_and_outlives_owner_through_slices)
{
    retained_ptr<double> slice;
    std::uint64_t        first_id = 0;
    {
        auto owner = memory::make_retained<double>(1000, execution_context::cpu());
        EXPECT_EQ(owner.base(), owner.data());
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(owner.data()) % storage_max_alignment, 0U);
        EXPECT_EQ(owner.identity().capacity, 1000 * sizeof(double));
        for (std::size_t i = 0; i < owner.size(); ++i)
        {
            owner.data()[i] = static_cast<double>(i);
        }
        slice    = owner.slice(10, 5);
        first_id = owner.identity().alloc_id;
        EXPECT_EQ(owner.use_count(), 2);
    }
    // The slice keeps the whole single-block allocation alive.
    EXPECT_EQ(slice.use_count(), 1);
    EXPECT_EQ(slice.size(), 5U);
    EXPECT_EQ(slice.data()[0], 10.0);
    EXPECT_EQ(slice.data()[4], 14.0);
    EXPECT_EQ(slice.identity().alloc_id, first_id);
    auto other = memory::make_retained<double>(1000, execution_context::cpu());
    EXPECT_NE(other.identity().alloc_id, first_id);
    EXPECT_EQ(other.provenance(), storage_provenance::allocated);
    END_TEST();
}
