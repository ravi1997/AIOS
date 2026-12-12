# Freestanding x86-64 kernel, booted by Limine (boot/limine.conf). Build an ISO with
# boot/make-iso.sh and check it with boot/qemu-smoke.sh.
# Exceptions and RTTI stay ON in every build, kernel included (decided 2026-12-12).
# TODO(roadmap M6): freestanding unwinder + libsupc++ port so `throw` works in the kernel.

add_executable(aios-kernel
  src/kmain.cpp src/limine_requests.cpp src/qemu.cpp src/serial.cpp src/traps.cpp
  src/arch/x86_64/gdt.cpp src/arch/x86_64/idt.cpp src/arch/x86_64/isr_stubs.cpp)
target_include_directories(aios-kernel PRIVATE include)
target_compile_options(aios-kernel PRIVATE
  -ffreestanding -fno-stack-protector -fno-pic
  -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mcmodel=kernel -nostdlib)
target_link_options(aios-kernel PRIVATE
  -nostdlib -static -no-pie -Wl,--build-id=none -Wl,-z,max-page-size=0x1000
  -T ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld)
set_target_properties(aios-kernel PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld SUFFIX ".elf")
aios_set_warnings(aios-kernel)
