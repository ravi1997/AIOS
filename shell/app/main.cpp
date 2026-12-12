// aios-shell: the v0.1 text shell over the simulator. Reads commands from stdin.

#include <iostream>
#include <string>

#include "aios/shell/shell.hpp"

int main() {
    aios::shell::Shell sh;
    std::cout << "AIOS shell (simulator). Type help.\n";
    std::string line;
    while (!sh.done() && (std::cout << "> " << std::flush) && std::getline(std::cin, line)) {
        std::cout << sh.handle(line);
    }
    return 0;
}
