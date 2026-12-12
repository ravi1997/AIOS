#pragma once

#include "aios/core/sha256.hpp"

namespace aios::test {

/// A fixed, public secret for MemoryService in tests only, so test runs are reproducible.
/// Production secrets come from boot entropy and are never public.
inline const core::Digest kMemorySecret = core::Sha256::hash("aios.test.memory-secret");

}  // namespace aios::test
