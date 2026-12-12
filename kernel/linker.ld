/* Higher-half x86-64 kernel loaded by Limine. One PT_LOAD per permission set. */
OUTPUT_FORMAT(elf64-x86-64)
ENTRY(kmain)

PHDRS
{
    limine_requests PT_LOAD;
    text            PT_LOAD;
    rodata          PT_LOAD;
    data            PT_LOAD;
}

SECTIONS
{
    . = 0xffffffff80000000;

    .limine_requests : {
        KEEP(*(.limine_requests_start))
        KEEP(*(.limine_requests))
        KEEP(*(.limine_requests_end))
    } :limine_requests

    . = ALIGN(4K);
    .text : { *(.text .text.*) } :text

    . = ALIGN(4K);
    .rodata : { *(.rodata .rodata.*) } :rodata

    . = ALIGN(4K);
    .data : { *(.data .data.*) } :data
    .bss  : { *(COMMON) *(.bss .bss.*) } :data

    /* TODO(roadmap M6.4): keep .eh_frame and .eh_frame_hdr for the freestanding unwinder. */
    /DISCARD/ : { *(.eh_frame*) *(.note .note.*) *(.comment) }
}
