# Native intelligence stack (roadmap M5). Depends on nothing but the C++ standard library so it can
# later build freestanding. Numerics follow cmake/Determinism.cmake: no FMA contraction, no fast-math.
add_library(aios_nn
  src/tensor.cpp
  src/reference_ops.cpp
  src/reduce.cpp
  src/mlp.cpp)
add_library(aios::nn ALIAS aios_nn)
target_include_directories(aios_nn PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(aios_nn PUBLIC cxx_std_23)
aios_set_warnings(aios_nn)
