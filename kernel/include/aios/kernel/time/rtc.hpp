#pragma once

// The CMOS real-time clock (index port 0x70, data port 0x71): reading it outside an update, decoding
// BCD and 12-hour modes, and converting the result to Unix seconds. Hardware-free behind a Ports
// type (inb, outb, pause), so it is tested hosted.

#include <cstdint>
#include <expected>

namespace aios::kernel::time {

enum class RtcError : std::uint8_t {
    Busy,      // the clock never left its update cycle, or two reads never agreed
    BadValue,  // a field is not valid BCD or out of range
};

/// The raw time registers, as the clock holds them.
struct RtcRegisters {
    std::uint8_t second = 0;
    std::uint8_t minute = 0;
    std::uint8_t hour = 0;
    std::uint8_t day = 0;
    std::uint8_t month = 0;
    std::uint8_t year = 0;
    std::uint8_t status_b = 0;  // bit 1: 24-hour mode; bit 2: binary (not BCD)
    friend constexpr bool operator==(const RtcRegisters&, const RtcRegisters&) = default;
};

/// A UTC date and time.
struct DateTime {
    std::uint16_t year = 1970;
    std::uint8_t month = 1;
    std::uint8_t day = 1;
    std::uint8_t hour = 0;
    std::uint8_t minute = 0;
    std::uint8_t second = 0;
};

namespace detail {

constexpr bool leap(unsigned year) noexcept {
    return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
}

constexpr unsigned days_in_month(unsigned year, unsigned month) noexcept {
    constexpr unsigned kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return month == 2 && leap(year) ? 29 : kDays[month - 1];
}

}  // namespace detail

/// Decodes the registers. The year is taken as 2000 + the two-digit year.
// TODO(roadmap M14.2): the century, from the FADT's CENTURY register index when it has one.
constexpr std::expected<DateTime, RtcError> decode_rtc(const RtcRegisters& r) noexcept {
    const bool binary = (r.status_b & 0x04U) != 0;
    const bool hours24 = (r.status_b & 0x02U) != 0;
    bool ok = true;
    auto field = [&](std::uint8_t v) -> unsigned {
        if (binary) {
            return v;
        }
        if ((v & 0x0FU) > 9 || (v >> 4U) > 9) {
            ok = false;
        }
        return (v >> 4U) * 10U + (v & 0x0FU);
    };
    const bool pm = !hours24 && (r.hour & 0x80U) != 0;
    unsigned hour = field(static_cast<std::uint8_t>(r.hour & 0x7FU));
    if (!hours24) {
        if (hour < 1 || hour > 12) {
            return std::unexpected(RtcError::BadValue);
        }
        hour = hour % 12 + (pm ? 12 : 0);
    }
    const unsigned second = field(r.second);
    const unsigned minute = field(r.minute);
    const unsigned day = field(r.day);
    const unsigned month = field(r.month);
    const unsigned year = 2000 + field(r.year);
    if (!ok || second > 59 || minute > 59 || hour > 23 || month < 1 || month > 12 || year > 2099 || day < 1 ||
        day > detail::days_in_month(year, month)) {
        return std::unexpected(RtcError::BadValue);
    }
    return DateTime{.year = static_cast<std::uint16_t>(year),
                    .month = static_cast<std::uint8_t>(month),
                    .day = static_cast<std::uint8_t>(day),
                    .hour = static_cast<std::uint8_t>(hour),
                    .minute = static_cast<std::uint8_t>(minute),
                    .second = static_cast<std::uint8_t>(second)};
}

/// Reads the clock through `ports`: waits (bounded) until no update is in progress (status A
/// bit 7), then reads every register, and repeats until two reads in a row agree, since an update
/// can start between the check and the reads.
template <class Ports>
std::expected<DateTime, RtcError> read_rtc(Ports& ports) {
    constexpr std::uint16_t kIndex = 0x70;
    constexpr std::uint16_t kData = 0x71;
    // Bit 7 of the index port masks NMIs on PC chipsets and stays set until the next index
    // write, so every index written here leaves it clear: NMIs stay enabled, as an OS wants them.
    auto read = [&](std::uint8_t reg) {
        ports.outb(kIndex, static_cast<std::uint8_t>(reg & 0x7FU));
        return ports.inb(kData);
    };
    auto settled = [&] {
        for (int i = 0; i < 1'000'000; ++i) {
            if ((read(0x0A) & 0x80U) == 0) {
                return true;
            }
            ports.pause();
        }
        return false;
    };
    auto snapshot = [&] {
        return RtcRegisters{.second = read(0x00),
                            .minute = read(0x02),
                            .hour = read(0x04),
                            .day = read(0x07),
                            .month = read(0x08),
                            .year = read(0x09),
                            .status_b = read(0x0B)};
    };
    if (!settled()) {
        return std::unexpected(RtcError::Busy);
    }
    RtcRegisters last = snapshot();
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (!settled()) {
            return std::unexpected(RtcError::Busy);
        }
        const RtcRegisters now = snapshot();
        if (now == last) {
            return decode_rtc(now);
        }
        last = now;
    }
    return std::unexpected(RtcError::Busy);
}

/// Seconds since 1970-01-01 00:00:00 UTC (days-from-civil, proleptic Gregorian).
constexpr std::int64_t unix_seconds(const DateTime& t) noexcept {
    const int y = static_cast<int>(t.year) - (t.month <= 2 ? 1 : 0);
    const int era = (y >= 0 ? y : y - 399) / 400;
    const int yoe = y - era * 400;
    const int m = t.month;
    const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + t.day - 1;
    const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const std::int64_t days = std::int64_t{era} * 146'097 + doe - 719'468;
    return days * 86'400 + t.hour * 3'600 + t.minute * 60 + t.second;
}

}  // namespace aios::kernel::time
