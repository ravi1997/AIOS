# Freestanding x86-64 kernel, booted by Limine (boot/limine.conf). Build an ISO with
# boot/make-iso.sh and run the QEMU scenarios with boot/kernel-tests.sh.
# Exceptions and RTTI stay ON in every build, kernel included (decided 2026-12-12): the kernel links
# GCC's libsupc++ and libgcc_eh over a small in-kernel libc (src/rt).

add_executable(aios-kernel
  src/kmain.cpp src/limine_requests.cpp src/qemu.cpp src/serial.cpp src/traps.cpp
  src/arch/x86_64/gdt.cpp src/arch/x86_64/idt.cpp src/arch/x86_64/isr_stubs.cpp src/arch/x86_64/lapic.cpp src/arch/x86_64/usermode.cpp
  src/domain.cpp src/user/init_image.cpp src/user/ipc_images.cpp
  src/cap/kernel_caps.cpp src/mm/kernel_memory.cpp
  src/rt/cxxrt.cpp src/rt/heap.cpp src/rt/libc.cpp src/rt/selftest.cpp)
target_include_directories(aios-kernel PRIVATE include)
# -fno-tree-loop-distribute-patterns stops GCC turning rt/libc.cpp's memcpy loop into a memcpy call.
target_compile_options(aios-kernel PRIVATE
  -ffreestanding -fno-stack-protector -fno-pic -fno-tree-loop-distribute-patterns
  -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mcmodel=kernel -nostdlib)

foreach(lib libsupc++.a libgcc_eh.a libgcc.a)
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${lib}
                  OUTPUT_VARIABLE path OUTPUT_STRIP_TRAILING_WHITESPACE)
  list(APPEND aios_kernel_runtime ${path})
endforeach()

target_link_options(aios-kernel PRIVATE
  -nostdlib -static -no-pie -Wl,--build-id=none -Wl,-z,max-page-size=0x1000 -Wl,--eh-frame-hdr
  -T ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld)
target_link_libraries(aios-kernel PRIVATE -Wl,--start-group ${aios_kernel_runtime} -Wl,--end-group)
set_target_properties(aios-kernel PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld SUFFIX ".elf")
aios_set_warnings(aios-kernel)
