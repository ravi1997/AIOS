# Freestanding x86-64 kernel, booted by Limine (boot/limine.conf). Build an ISO with
# boot/make-iso.sh and run the QEMU scenarios with boot/kernel-tests.sh.
# Exceptions and RTTI stay ON in every build, kernel included (decided 2026-12-12): the kernel links
# GCC's libsupc++ and libgcc_eh over a small in-kernel libc (src/rt).

set(aios_kernel_sources
  src/kmain.cpp src/limine_requests.cpp src/qemu.cpp src/serial.cpp src/traps.cpp
  src/arch/x86_64/gdt.cpp src/arch/x86_64/idt.cpp src/arch/x86_64/isr_stubs.cpp src/arch/x86_64/lapic.cpp src/arch/x86_64/smp.cpp src/arch/x86_64/usermode.cpp
  src/domain.cpp src/user/init_image.cpp src/user/ipc_images.cpp src/user/device_images.cpp src/user/cxx_images.cpp
  src/cap/kernel_caps.cpp src/mm/kernel_memory.cpp
  src/rt/cxxrt.cpp src/rt/heap.cpp src/rt/libc.cpp src/rt/selftest.cpp)
# -fno-tree-loop-distribute-patterns stops GCC turning rt/libc.cpp's memcpy loop into a memcpy call.
set(aios_kernel_flags
  -ffreestanding -fno-stack-protector -fno-pic $<$<CXX_COMPILER_ID:GNU>:-fno-tree-loop-distribute-patterns>
  -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mcmodel=kernel -nostdlib)

foreach(lib libstdc++.a libsupc++.a libgcc_eh.a libgcc.a)
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${lib}
                  OUTPUT_VARIABLE path OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(aios_${lib}_path ${path})
endforeach()

# aios_kernel_image(<name> [hosted objects...]): one bootable kernel ELF.
function(aios_kernel_image name)
  add_executable(${name} ${aios_kernel_sources} ${ARGN})
  target_include_directories(${name} PRIVATE include)
  target_compile_options(${name} PRIVATE ${aios_kernel_flags})
  target_link_options(${name} PRIVATE
    -nostdlib -static -no-pie -Wl,--build-id=none -Wl,-z,max-page-size=0x1000 -Wl,--eh-frame-hdr
    -Wl,--gc-sections -T ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld)
  target_link_libraries(${name} PRIVATE -Wl,--start-group ${aios_libstdc++.a_path} ${aios_libsupc++.a_path}
                        ${aios_libgcc_eh.a_path} ${aios_libgcc.a_path} -Wl,--end-group)
  set_target_properties(${name} PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld SUFFIX ".elf")
  aios_set_warnings(${name})
endfunction()

aios_kernel_image(aios-kernel)

# The core Governor test suite, compiled for the kernel and run at boot (roadmap M6.11). Core code
# uses the hosted standard library headers (vector, string, map), so these objects are built without
# -ffreestanding but with the kernel's code model; libstdc++.a supplies what the headers don't.
set(aios_core_dir ${PROJECT_SOURCE_DIR}/core)
# Every core source is compiled in, so new core files (e.g. plan.cpp) need no kernel change.
file(GLOB aios_core_sources CONFIGURE_DEPENDS ${aios_core_dir}/src/*.cpp)
add_library(aios-kernel-governor-suite OBJECT ${aios_core_sources}
  ${PROJECT_SOURCE_DIR}/tests/unit/governor_test.cpp
  testing/src/runner.cpp testing/src/suite.cpp)
target_include_directories(aios-kernel-governor-suite BEFORE PRIVATE testing/include)
target_include_directories(aios-kernel-governor-suite PRIVATE include ${aios_core_dir}/include)
target_compile_options(aios-kernel-governor-suite PRIVATE
  -fno-stack-protector -fno-pic $<$<CXX_COMPILER_ID:GNU>:-fno-tree-loop-distribute-patterns> -mno-red-zone
  -mcmodel=kernel)
aios_kernel_image(aios-kernel-governor-tests $<TARGET_OBJECTS:aios-kernel-governor-suite>)

# User programs in C++ (roadmap M6.14): freestanding flat images linked at the user code address
# by user/link.ld and embedded in the kernel with .incbin (src/user/cxx_images.cpp).
# aios_user_image(<name> sources...) builds <name>.bin.
function(aios_user_image name)
  add_executable(${name} user/crt0.cpp ${ARGN})
  target_include_directories(${name} PRIVATE user/include include)
  target_compile_options(${name} PRIVATE -ffreestanding -fno-stack-protector -fno-pic -fno-pie -O2
                         $<$<CXX_COMPILER_ID:GNU>:-fno-tree-loop-distribute-patterns>)
  target_link_options(${name} PRIVATE -nostdlib -static -no-pie -Wl,--build-id=none -Wl,--gc-sections
                      -T ${CMAKE_CURRENT_SOURCE_DIR}/user/link.ld)
  set_target_properties(${name} PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/user/link.ld SUFFIX ".elf")
  aios_set_warnings(${name})
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${name}.bin
                     COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:${name}> ${CMAKE_CURRENT_BINARY_DIR}/${name}.bin
                     DEPENDS ${name} VERBATIM)
  add_custom_target(${name}-bin DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${name}.bin)
endfunction()

aios_user_image(aios-user-hello user/hello.cpp)
aios_user_image(aios-user-ports user/ports.cpp)
aios_user_image(aios-user-keyboard user/keyboard.cpp)
aios_user_image(aios-user-virtio-blk user/virtio_blk.cpp)
aios_user_image(aios-user-nvme user/nvme.cpp)
aios_user_image(aios-user-nvme-client user/nvme_client.cpp)
aios_user_image(aios-user-pingpong user/pingpong.cpp)
aios_user_image(aios-user-beside-lock user/beside_lock.cpp)
aios_user_image(aios-user-stack user/stack.cpp)
aios_user_image(aios-user-clock user/clock.cpp)
aios_user_image(aios-user-timeout user/timeout.cpp)
aios_user_image(aios-user-blkclient user/blkclient.cpp)
# The native intent classifier (roadmap M5.24c): user domains save SSE state but not AVX state.
aios_user_image(aios-user-classify user/classify.cpp)
target_include_directories(aios-user-classify PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
target_compile_options(aios-user-classify PRIVATE -mno-avx -mno-avx2)
# Classifier and slot tagger together (roadmap M5.35).
aios_user_image(aios-user-intent user/intent.cpp)
target_include_directories(aios-user-intent PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
target_compile_options(aios-user-intent PRIVATE -mno-avx -mno-avx2)
# Its client over IPC (roadmap M5.51).
aios_user_image(aios-user-intent-client user/intent_client.cpp)
target_include_directories(aios-user-intent-client PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
target_compile_options(aios-user-intent-client PRIVATE -mno-avx -mno-avx2)
# The command completer (roadmap M5.43).
aios_user_image(aios-user-complete user/complete.cpp)
target_include_directories(aios-user-complete PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
target_compile_options(aios-user-complete PRIVATE -mno-avx -mno-avx2)
# Its client over IPC (roadmap M5.45).
aios_user_image(aios-user-complete-client user/complete_client.cpp)
target_include_directories(aios-user-complete-client PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
target_compile_options(aios-user-complete-client PRIVATE -mno-avx -mno-avx2)
set_source_files_properties(src/user/cxx_images.cpp PROPERTIES
  COMPILE_DEFINITIONS "AIOS_USER_IMAGE_DIR=\"${CMAKE_CURRENT_BINARY_DIR}\"")
# Every embedded user image, one per line so that adding one touches one line.
set(aios_user_images
  aios-user-hello
  aios-user-ports
  aios-user-keyboard
  aios-user-virtio-blk
  aios-user-nvme
  aios-user-nvme-client
  aios-user-pingpong
  aios-user-beside-lock
  aios-user-stack
  aios-user-clock
  aios-user-timeout
  aios-user-blkclient
  aios-user-classify
  aios-user-intent
  aios-user-complete
  aios-user-complete-client
  aios-user-intent-client
)
set(aios_user_image_bins "")
set(aios_user_image_targets "")
foreach(img ${aios_user_images})
  list(APPEND aios_user_image_bins "${CMAKE_CURRENT_BINARY_DIR}/${img}.bin")
  list(APPEND aios_user_image_targets ${img}-bin)
endforeach()
set_property(SOURCE src/user/cxx_images.cpp APPEND PROPERTY OBJECT_DEPENDS ${aios_user_image_bins})
foreach(image aios-kernel aios-kernel-governor-tests)
  add_dependencies(${image} ${aios_user_image_targets})
endforeach()
