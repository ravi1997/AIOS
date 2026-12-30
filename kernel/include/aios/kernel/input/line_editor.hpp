#pragma once

// Line editing for the console (roadmap M14.1c1): characters from the keyboard become one line,
// with what to echo for each key. Printable ASCII is added (and ignored once the line is full),
// Backspace or Delete erases the last character, Ctrl+U erases the whole line, Enter finishes it.
// Every other key is ignored. Hardware-free, so it is tested hosted.

#include <array>
#include <cstddef>
#include <string_view>

namespace aios::kernel::input {

template <std::size_t N>
class LineEditor {
public:
    struct Step {
        std::string_view echo;  ///< what to write to the terminal for this key
        bool done = false;      ///< Enter: line() holds the finished line
    };

    /// Takes one character (KeyEvent::ascii). The returned echo stays valid until the next feed.
    Step feed(char c) noexcept {
        if (done_) {
            length_ = 0;
            done_ = false;
        }
        static constexpr std::string_view kErase = "\b \b";
        switch (c) {
            case '\n': done_ = true; return Step{.echo = "\n", .done = true};
            case '\b':
            case '\x7f':
                if (length_ == 0) {
                    return {};
                }
                --length_;
                return Step{.echo = kErase};
            case '\x15': {  // Ctrl+U
                std::size_t at = 0;
                for (; length_ > 0; --length_) {
                    for (const char e : kErase) {
                        echo_[at++] = e;
                    }
                }
                return Step{.echo = std::string_view(echo_.data(), at)};
            }
            default: break;
        }
        const auto byte = static_cast<unsigned char>(c);
        if (byte < 0x20 || byte > 0x7E || length_ == N) {
            return {};
        }
        line_[length_++] = c;
        echo_[0] = c;
        return Step{.echo = std::string_view(echo_.data(), 1)};
    }

    /// The line so far, or the finished one after Enter until the next key.
    [[nodiscard]] std::string_view line() const noexcept { return {line_.data(), length_}; }

private:
    std::array<char, N> line_{};
    std::array<char, 3 * N> echo_{};
    std::size_t length_ = 0;
    bool done_ = false;
};

}  // namespace aios::kernel::input
