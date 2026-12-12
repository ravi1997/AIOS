#include "aios/kernel/arch/x86_64/cpu_block.hpp"

#include <cstddef>

#include <doctest/doctest.h>

using aios::kernel::arch::CpuBlock;

TEST_CASE("the per-CPU block layout matches the offsets the entry assembly uses") {
    CHECK(offsetof(CpuBlock, syscall_stack_top) == CpuBlock::kSyscallStackTop);
    CHECK(offsetof(CpuBlock, user_rsp) == CpuBlock::kUserRsp);
    CHECK(offsetof(CpuBlock, index) == CpuBlock::kIndex);
    CHECK(offsetof(CpuBlock, kernel_fs_base) == CpuBlock::kKernelFsBase);
    CHECK(sizeof(CpuBlock) % 64 == 0);  // one cache line each, so CPUs do not share lines
}
