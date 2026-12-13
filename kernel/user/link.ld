/* User programs: flat images loaded at the user code address (domain.cpp kUserCode), mapped
   read-only and executable. They have no writable globals yet: state lives on the stack.
   TODO(roadmap M7.1): ELF images with separate RX and RW segments. */
OUTPUT_FORMAT(elf64-x86-64)
ENTRY(_start)

SECTIONS
{
    . = 0x400000;
    .text : { KEEP(*(.text._start)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .data : { *(.data .data.* .got .got.plt) }
    .bss : { *(.bss .bss.* COMMON) }
    /DISCARD/ : { *(.eh_frame .eh_frame_hdr .comment .note .note.*) }
}

ASSERT(SIZEOF(.data) == 0 && SIZEOF(.bss) == 0, "user images cannot have writable globals yet")
ASSERT(SIZEOF(.text) + SIZEOF(.rodata) <= 16 * 4096, "user images are at most 16 pages")
