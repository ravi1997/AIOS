# aios_set_warnings(<target>): strict warnings for every first-party target.
function(aios_set_warnings target)
  set(gcc_clang_warnings
    -Wall -Wextra -Wpedantic
    -Wconversion -Wsign-conversion
    -Wshadow -Wnon-virtual-dtor -Wold-style-cast -Wcast-align
    -Woverloaded-virtual -Wnull-dereference -Wdouble-promotion
    -Wimplicit-fallthrough -Wformat=2)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND gcc_clang_warnings -Wmisleading-indentation -Wduplicated-cond -Wlogical-op -Wuseless-cast)
  endif()
  if(AIOS_WARNINGS_AS_ERRORS)
    list(APPEND gcc_clang_warnings -Werror)
  endif()
  target_compile_options(${target} PRIVATE ${gcc_clang_warnings})
endfunction()
