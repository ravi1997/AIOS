#pragma once

// Decodes the bytes a PS/2 keyboard sends through the i8042 controller (scan code set 1, which the
// controller's translation produces by default) into key events with US-layout characters
// (roadmap M14.1a). Hardware-free, so it is tested hosted; the driver domain feeds it port 0x60.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace aios::kernel::input {

struct KeyEvent {
    std::uint8_t code = 0;  ///< set 1 make code (0x01-0x7F), or ScancodeDecoder::kPause
    bool extended = false;  ///< sent after an 0xE0 prefix (arrows, right Ctrl/Alt, keypad Enter...)
    bool pressed = false;   ///< false for a release
    char ascii = 0;         ///< the character a press types, 0 for none and for every release
};

class ScancodeDecoder {
public:
    static constexpr std::uint8_t kPause = 0xE1;

    /// Takes one byte from the keyboard. Returns an event once the byte completes one, nullopt for
    /// prefixes, controller replies (ACK 0xFA, resend 0xFE, errors 0x00/0xFF) and fake shifts.
    std::optional<KeyEvent> feed(std::uint8_t byte) noexcept {
        if (pause_seen_ > 0) {
            if (controller_reply(byte)) {
                return std::nullopt;
            }
            if (byte == kPauseTail[pause_seen_ - 1]) {
                if (++pause_seen_ == kPauseTail.size() + 1) {
                    pause_seen_ = 0;
                    return KeyEvent{.code = kPause, .extended = false, .pressed = true, .ascii = 0};
                }
                return std::nullopt;
            }
            pause_seen_ = 0;  // not a pause after all: decode this byte on its own
        }
        if (byte == 0xE0) {
            extended_ = true;
            return std::nullopt;
        }
        if (byte == 0xE1) {
            pause_seen_ = 1;
            extended_ = false;
            return std::nullopt;
        }
        if (controller_reply(byte)) {
            return std::nullopt;
        }
        const bool extended = extended_;
        extended_ = false;
        const bool pressed = (byte & 0x80) == 0;
        const auto code = static_cast<std::uint8_t>(byte & 0x7F);
        if (extended && (code == kLeftShift || code == kRightShift)) {
            return std::nullopt;  // the fake shifts some keyboards send around extended keys
        }
        track_modifier(code, extended, pressed);
        KeyEvent event{.code = code, .extended = extended, .pressed = pressed, .ascii = 0};
        if (pressed) {
            event.ascii = character(code, extended);
        }
        return event;
    }

private:
    static constexpr std::uint8_t kLeftShift = 0x2A;
    static constexpr std::uint8_t kRightShift = 0x36;
    static constexpr std::uint8_t kCtrl = 0x1D;
    static constexpr std::uint8_t kCapsLock = 0x3A;
    static constexpr std::uint8_t kEnter = 0x1C;
    static constexpr std::uint8_t kDelete = 0x53;  ///< after 0xE0
    // What follows 0xE1 when Pause is pressed (it has no release).
    static constexpr std::array<std::uint8_t, 5> kPauseTail = {0x1D, 0x45, 0xE1, 0x9D, 0xC5};

    static constexpr bool controller_reply(std::uint8_t byte) noexcept {
        return byte == 0x00 || byte == 0xFF || byte == 0xFA || byte == 0xFE;
    }

    // US layout, set 1 codes 0x00-0x39, unshifted then shifted. 0 = no character.
    static constexpr std::array<char, 0x3A> kPlain = {
        0,    0x1B, '1', '2',  '3', '4', '5', '6', '7',  '8', '9', '0', '-', '=', '\b', '\t', 'q', 'w', 'e', 'r',
        't',  'y',  'u', 'i',  'o', 'p', '[', ']', '\n', 0,   'a', 's', 'd', 'f', 'g',  'h',  'j', 'k', 'l', ';',
        '\'', '`',  0,   '\\', 'z', 'x', 'c', 'v', 'b',  'n', 'm', ',', '.', '/', 0,    '*',  0,   ' '};
    static constexpr std::array<char, 0x3A> kShifted = {
        0,   0x1B, '!', '@', '#', '$', '%', '^', '&',  '*', '(', ')', '_', '+', '\b', '\t', 'Q', 'W', 'E', 'R',
        'T', 'Y',  'U', 'I', 'O', 'P', '{', '}', '\n', 0,   'A', 'S', 'D', 'F', 'G',  'H',  'J', 'K', 'L', ':',
        '"', '~',  0,   '|', 'Z', 'X', 'C', 'V', 'B',  'N', 'M', '<', '>', '?', 0,    '*',  0,   ' '};

    void track_modifier(std::uint8_t code, bool extended, bool pressed) noexcept {
        if (code == kLeftShift) {
            left_shift_ = pressed;
        } else if (code == kRightShift && !extended) {
            right_shift_ = pressed;
        } else if (code == kCtrl) {
            (extended ? right_ctrl_ : left_ctrl_) = pressed;
        } else if (code == kCapsLock && !extended && pressed) {
            caps_lock_ = !caps_lock_;
        }
    }

    [[nodiscard]] char character(std::uint8_t code, bool extended) const noexcept {
        if (extended) {
            // Keypad Enter and divide; Delete is ASCII DEL, which the line editor erases with.
            return code == kEnter ? '\n' : code == 0x35 ? '/' : code == kDelete ? '\x7f' : '\0';
        }
        if (code >= kPlain.size()) {
            return 0;
        }
        const char plain = kPlain[code];
        const bool letter = plain >= 'a' && plain <= 'z';
        if ((left_ctrl_ || right_ctrl_) && letter) {
            return static_cast<char>(plain - 'a' + 1);
        }
        const bool shift = left_shift_ || right_shift_;
        return (letter ? shift != caps_lock_ : shift) ? kShifted[code] : plain;
    }

    bool extended_ = false;
    std::size_t pause_seen_ = 0;  // bytes of the pause sequence seen so far, 0 outside it
    bool left_shift_ = false;
    bool right_shift_ = false;
    bool left_ctrl_ = false;
    bool right_ctrl_ = false;
    bool caps_lock_ = false;
};

}  // namespace aios::kernel::input
