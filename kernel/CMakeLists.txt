# Freestanding x86-64 kernel stub. Builds an ELF with no hosted runtime to keep the
# freestanding toolchain path green in CI. It is NOT bootable yet.
# Exceptions and RTTI stay ON in every build, kernel included (decided 2026-12-12).
# TODO(roadmap M6): freestanding unwinder + libsupc++ port so `throw` works in the kernel.
# TODO(roadmap M6): boot protocol (Limine or Multiboot2), long-mode entry, QEMU smoke test.

add_executable(aios-kernel src/kmain.cpp src/serial.cpp)
target_include_directories(aios-kernel PRIVATE include)
target_compile_options(aios-kernel PRIVATE
  -ffreestanding -fno-stack-protector -fno-pic
  -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mcmodel=kernel -nostdlib)
target_link_options(aios-kernel PRIVATE
  -nostdlib -static -no-pie -Wl,--build-id=none
  -T ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld)
set_target_properties(aios-kernel PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld SUFFIX ".elf")
aios_set_warnings(aios-kernel)
