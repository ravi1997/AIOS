add_library(aios_core
  src/audit.cpp
  src/cap_table.cpp
  src/governor.cpp
  src/plan.cpp
  src/service_contract.cpp
  src/sha256.cpp
  src/sha512.cpp
  src/ed25519.cpp)
add_library(aios::core ALIAS aios_core)

target_include_directories(aios_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(aios_core PUBLIC cxx_std_23)
aios_set_warnings(aios_core)

# Decided 2026-12-12: exceptions and RTTI stay enabled everywhere, kernel included.
# Core still reports expected failures through std::expected; exceptions are for the exceptional.
