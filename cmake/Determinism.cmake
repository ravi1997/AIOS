# Bit-exact replay across backends (decided 2026-12-12, design doc Q1).
#  - No FMA contraction: a*b+c must round twice on every backend.
#  - No -ffast-math or any flag that lets the compiler reassociate floating point.
# Numeric kernels must also use a fixed reduction order and in-house transcendentals (roadmap M5).

foreach(flags_var CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE
                  CMAKE_CXX_FLAGS_RELWITHDEBINFO CMAKE_CXX_FLAGS_MINSIZEREL)
  if("${${flags_var}}" MATCHES "-ffast-math|-Ofast|-funsafe-math-optimizations|-fassociative-math")
    message(FATAL_ERROR "${flags_var} contains a flag that breaks bit-exact replay: ${${flags_var}}")
  endif()
endforeach()

add_compile_options(-ffp-contract=off -fno-fast-math)
