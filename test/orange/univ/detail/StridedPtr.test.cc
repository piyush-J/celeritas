//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file orange/univ/detail/StridedPtr.test.cc
//---------------------------------------------------------------------------//
#include <vector>

#include "corecel/math/Algorithms.hh"
#include "orange/univ/detail/Types.hh"

#include "celeritas_test.hh"

namespace celeritas
{
namespace detail
{
namespace test
{
//---------------------------------------------------------------------------//

TEST(StridedPtrTest, contiguous)
{
    std::vector<int> data{10, 11, 12};
    StridedPtr<int> p{data.data()};
    EXPECT_TRUE(p);
    EXPECT_EQ(10, *p);
    EXPECT_EQ(12, p[2]);
    EXPECT_EQ(2, (p + 2) - p);
    EXPECT_FALSE(StridedPtr<int>{});
}

TEST(StridedPtrTest, strided)
{
    // Two tracks with three intersections each, stored {intersection}{track}
    std::vector<int> data{0, 100, 1, 101, 2, 102};
    StridedPtr<int> first{data.data(), 2};
    StridedPtr<int> second{data.data() + 1, 2};

    EXPECT_EQ(2, first[2]);
    EXPECT_EQ(101, second[1]);

    auto p = second;
    ++p;
    EXPECT_EQ(101, *p);
    p += 1;
    EXPECT_EQ(102, *p);
    --p;
    EXPECT_EQ(101, *p);
    EXPECT_EQ(1, p - second);
    EXPECT_TRUE(p == second + 1);
    EXPECT_TRUE(p != second);

    // Writes go to the track's own elements only
    second[0] = 200;
    EXPECT_EQ(0, data[0]);
    EXPECT_EQ(200, data[1]);
}

TEST(StridedPtrTest, sort)
{
    // Sort one track's elements in place without touching the other track
    std::vector<int> data{5, -1, 3, -2, 4, -3, 1, -4};
    StridedPtr<int> first{data.data(), 2};
    celeritas::sort(first, first + 4, [](int a, int b) { return a < b; });

    std::vector<int> const expected{1, -1, 3, -2, 4, -3, 5, -4};
    EXPECT_VEC_EQ(expected, data);
}

//---------------------------------------------------------------------------//
}  // namespace test
}  // namespace detail
}  // namespace celeritas
