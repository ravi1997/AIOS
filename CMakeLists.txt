cmake_minimum_required(VERSION 3.28)

project(aios
  VERSION 0.0.1
  DESCRIPTION "AIOS: an AI-first operating system (research)"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(AIOS_FREESTANDING "Build the freestanding x86-64 kernel stub instead of the hosted targets" OFF)
option(AIOS_BUILD_TESTS "Build unit tests and experiments" ON)
option(AIOS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(AIOS_ENABLE_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

include(CompilerWarnings)
include(Determinism)
include(Sanitizers)

if(AIOS_FREESTANDING)
  # The kernel is a separate world: no hosted runtime, no tests, no simulator.
  add_subdirectory(kernel)
  return()
endif()

add_subdirectory(core)
add_subdirectory(nn)
add_subdirectory(sim)
add_subdirectory(services)
add_subdirectory(planning)
add_subdirectory(shell)

if(AIOS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
