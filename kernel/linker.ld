/* Higher-half x86-64 kernel loaded by Limine. One PT_LOAD per permission set. */
OUTPUT_FORMAT(elf64-x86-64)
ENTRY(kmain)

PHDRS
{
    limine_requests PT_LOAD;
    text            PT_LOAD;
    rodata          PT_LOAD;
    data            PT_LOAD;
    tls             PT_TLS;
    eh_frame        PT_GNU_EH_FRAME;
}

SECTIONS
{
    . = 0xffffffff80000000;
    __kernel_start = .;

    .limine_requests : {
        KEEP(*(.limine_requests_start))
        KEEP(*(.limine_requests))
        KEEP(*(.limine_requests_end))
    } :limine_requests

    . = ALIGN(4K);
    __text_start = .;
    .text : { *(.text .text.*) } :text
    __text_end = .;

    . = ALIGN(4K);
    __rodata_start = .;
    .rodata : { *(.rodata .rodata.*) } :rodata
    /* Unwind tables for the C++ runtime (rt/cxxrt.cpp finds them through __eh_frame_hdr_start). */
    .eh_frame_hdr : { __eh_frame_hdr_start = .; *(.eh_frame_hdr) } :rodata :eh_frame
    .eh_frame : { KEEP(*(.eh_frame)) } :rodata
    .gcc_except_table : { *(.gcc_except_table .gcc_except_table.*) } :rodata
    __rodata_end = .;

    . = ALIGN(4K);
    __data_start = .;
    .init_array : {
        __init_array_start = .;
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*)))
        KEEP(*(.init_array))
        __init_array_end = .;
    } :data
    .data : { *(.data .data.*) } :data
    /* Initial image of thread-local storage; rt::init copies it into the boot CPU's TLS block. */
    .tdata : { __tdata_start = .; *(.tdata .tdata.*) __tdata_end = .; } :data :tls
    .tbss  : { *(.tbss .tbss.*) *(.tcommon) } :data :tls
    __tbss_end = ADDR(.tbss) + SIZEOF(.tbss);
    __tls_align = MAX(ALIGNOF(.tdata), ALIGNOF(.tbss));
    .bss  : { *(COMMON) *(.bss .bss.*) } :data
    . = ALIGN(4K);
    __kernel_end = .;

    /DISCARD/ : { *(.note .note.*) *(.comment) }
}
