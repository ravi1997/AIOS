# Freestanding x86-64 kernel build using the host GCC/Clang with no hosted runtime.
# TODO(boot): switch to a proper x86_64-elf cross toolchain once the boot path is designed.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(AIOS_FREESTANDING ON CACHE BOOL "" FORCE)
set(AIOS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
