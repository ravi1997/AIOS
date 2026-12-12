#include "aios/kernel/serial.hpp"

// Entered from the (future) boot stub in 64-bit long mode with a valid stack.
extern "C" [[noreturn]] void kmain() {
    aios::kernel::serial::init();
    aios::kernel::serial::write("AIOS kernel stub: hello from long mode\n");
    for (;;) {
        asm volatile("cli; hlt");
    }
}
