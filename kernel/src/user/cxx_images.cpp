// C++ user programs, built by kernel/CMakeLists.txt (aios_user_image) as flat images and embedded
// here byte for byte.

#define AIOS_USER_IMAGE(name, file)                           \
    asm(".section .rodata.aios_user_images, \"a\"\n"          \
        ".balign 16\n"                                        \
        ".global " name                                       \
        "_start\n"                                            \
        ".global " name "_end\n" name                         \
        "_start:\n"                                           \
        ".incbin \"" AIOS_USER_IMAGE_DIR "/" file "\"\n" name \
        "_end:\n"                                             \
        ".text\n")

AIOS_USER_IMAGE("aios_hello_image", "aios-user-hello.bin");
AIOS_USER_IMAGE("aios_ports_image", "aios-user-ports.bin");
AIOS_USER_IMAGE("aios_keyboard_image", "aios-user-keyboard.bin");
AIOS_USER_IMAGE("aios_stack_image", "aios-user-stack.bin");
AIOS_USER_IMAGE("aios_clock_image", "aios-user-clock.bin");
AIOS_USER_IMAGE("aios_timeout_image", "aios-user-timeout.bin");
AIOS_USER_IMAGE("aios_virtio_blk_image", "aios-user-virtio-blk.bin");
AIOS_USER_IMAGE("aios_nvme_image", "aios-user-nvme.bin");
AIOS_USER_IMAGE("aios_nvme_client_image", "aios-user-nvme-client.bin");
AIOS_USER_IMAGE("aios_pingpong_image", "aios-user-pingpong.bin");
AIOS_USER_IMAGE("aios_beside_lock_image", "aios-user-beside-lock.bin");
AIOS_USER_IMAGE("aios_blkclient_image", "aios-user-blkclient.bin");
AIOS_USER_IMAGE("aios_classify_image", "aios-user-classify.bin");
AIOS_USER_IMAGE("aios_intent_image", "aios-user-intent.bin");
AIOS_USER_IMAGE("aios_complete_image", "aios-user-complete.bin");
AIOS_USER_IMAGE("aios_complete_client_image", "aios-user-complete-client.bin");
AIOS_USER_IMAGE("aios_intent_client_image", "aios-user-intent-client.bin");
