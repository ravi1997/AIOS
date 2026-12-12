/* Higher-half x86-64 kernel layout. Entry is kmain until a boot stub exists. */
ENTRY(kmain)

SECTIONS
{
    . = 0xffffffff80000000 + 1M;

    .text   : ALIGN(4K) { *(.text .text.*) }
    .rodata : ALIGN(4K) { *(.rodata .rodata.*) }
    .data   : ALIGN(4K) { *(.data .data.*) }
    .bss    : ALIGN(4K) { *(COMMON) *(.bss .bss.*) }

    /DISCARD/ : { *(.eh_frame) *(.note .note.*) *(.comment) }
}
