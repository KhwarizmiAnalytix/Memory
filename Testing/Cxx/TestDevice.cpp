// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include <sstream>

#include "MemoryTest.h"
#include "common/device.h"

using namespace memory;

MEMORYTEST(Device, FactoriesSetTypeAndIndex)
{
    EXPECT_EQ(device::cuda(2).type, device_enum::CUDA);
    EXPECT_EQ(device::cuda(2).index, 2);
    EXPECT_EQ(device::cpu().type, device_enum::CPU);
    EXPECT_EQ(device::hip(1).type, device_enum::HIP);
    EXPECT_EQ(device::metal(3).type, device_enum::METAL);
    END_TEST();
}

MEMORYTEST(Device, EqualityOperator)
{
    EXPECT_TRUE(device::cpu() == device::cpu());
    EXPECT_FALSE(device::cpu() == (device{device_enum::CPU, 1}));
    EXPECT_TRUE(device::cpu() != device::cuda(0));
    END_TEST();
}

MEMORYTEST(Device, IsGpuCoversAllGpuBackends)
{
    EXPECT_FALSE(device::cpu().is_gpu());
    EXPECT_TRUE(device::cuda().is_gpu());
    EXPECT_TRUE(device::hip().is_gpu());
    EXPECT_TRUE(device::metal().is_gpu());
    EXPECT_FALSE((device{device_enum::PrivateUse1, 0}).is_gpu());
    END_TEST();
}

MEMORYTEST(Device, StreamInsertionDeviceEnum)
{
    std::ostringstream oss;
    oss << device_enum::CUDA;
    EXPECT_NE(oss.str().find("device type"), std::string::npos);
    END_TEST();
}

MEMORYTEST(Device, StreamInsertionDevice)
{
    std::ostringstream oss;
    oss << device::metal(5);
    EXPECT_NE(oss.str().find("index 5"), std::string::npos);
    END_TEST();
}
