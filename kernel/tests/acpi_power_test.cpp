#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/acpi/power.hpp"
#include "fake_firmware.hpp"

using namespace aios::kernel::acpi;
using aios::kernel::testing::Firmware;

namespace {

// AML for `Name (\_S5, Package (4) { 0x05, Zero, Zero, Zero })` with some bytes around it.
std::vector<std::byte> s5_aml(std::initializer_list<std::uint8_t> elements, bool root_prefix = true) {
    std::vector<std::uint8_t> raw{0x10, 0x20, 0x08};  // unrelated bytes, then NameOp
    if (root_prefix) {
        raw.push_back(0x5C);
    }
    for (char c : {'_', 'S', '5', '_'}) {
        raw.push_back(static_cast<std::uint8_t>(c));
    }
    raw.push_back(0x12);  // PackageOp
    raw.push_back(static_cast<std::uint8_t>(elements.size() + 2));
    raw.push_back(4);  // NumElements
    raw.insert(raw.end(), elements);
    std::vector<std::byte> out;
    for (auto b : raw) {
        out.push_back(std::byte{b});
    }
    return out;
}

// A FADT at 0x3000 naming PM1a/PM1b control ports, SMI command data and a DSDT at 0x4000.
void fadt(Firmware& fw, std::uint32_t pm1b, const std::vector<std::byte>& aml) {
    fw.table(0x3000, "FACP", 244 - 36);
    fw.put<std::uint32_t>(0x3000 + 40, 0x4000);
    fw.put<std::uint32_t>(0x3000 + 48, 0xB2);  // SMI_CMD
    fw.memory[0x3000 + 52] = std::byte{0xF1};  // ACPI_ENABLE
    fw.put<std::uint32_t>(0x3000 + 64, 0x604);
    fw.put<std::uint32_t>(0x3000 + 68, pm1b);
    fw.seal(0x3000);
    const std::uint64_t body = fw.table(0x4000, "DSDT", static_cast<std::uint32_t>(aml.size()));
    for (std::size_t i = 0; i < aml.size(); ++i) {
        fw.memory[body + i] = aml[i];
    }
    fw.seal(0x4000);
}

}  // namespace

TEST_CASE("the FADT gives the PM1 control ports, the SMI command and the DSDT") {
    Firmware fw;
    fadt(fw, 0x608, s5_aml({0x0A, 5, 0, 0, 0}));
    fw.rsdp_v2({0x3000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    const Fadt f = read_fadt(tables).value();
    CHECK(f.pm1a_control == 0x604);
    CHECK(f.pm1b_control == 0x608);
    CHECK(f.smi_command == 0xB2);
    CHECK(f.acpi_enable == 0xF1);
    CHECK(f.dsdt == 0x4000);
}

TEST_CASE("the S5 sleep types come from the DSDT's \\_S5 package") {
    Firmware fw;
    fadt(fw, 0, s5_aml({0x0A, 5, 0x01, 0, 0}));
    fw.rsdp_v2({0x3000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    const PowerOff p = power_off_plan(tables).value();
    CHECK(p.pm1a_control == 0x604);
    CHECK(p.pm1b_control == 0);
    CHECK(p.sleep_type_a == 5);
    CHECK(p.sleep_type_b == 1);
    CHECK(pm1_sleep_value(p.sleep_type_a) == ((5U << 10) | (1U << 13)));
}

TEST_CASE("an \\_S5 name without the root prefix and with Zero elements is found too") {
    const auto aml = s5_aml({0x00, 0x00, 0, 0}, false);
    const SleepType s = s5_sleep_type(aml.data(), aml.size()).value();
    CHECK(s.a == 0);
    CHECK(s.b == 0);
}

TEST_CASE("a missing, cut-off or out-of-range \\_S5 package is refused") {
    const std::array<std::byte, 4> nothing{};
    CHECK(s5_sleep_type(nothing.data(), nothing.size()).error() == AcpiError::NotFound);
    auto cut = s5_aml({0x0A, 5, 0, 0, 0});
    cut.resize(cut.size() - 4);  // ends inside the first element
    CHECK(s5_sleep_type(cut.data(), cut.size()).error() == AcpiError::BadTable);
    const auto wide = s5_aml({0x0A, 9, 0, 0, 0});  // SLP_TYP has three bits
    CHECK(s5_sleep_type(wide.data(), wide.size()).error() == AcpiError::BadTable);
    const auto unknown = s5_aml({0x0D, 0, 0, 0});  // a string is not a sleep type
    CHECK(s5_sleep_type(unknown.data(), unknown.size()).error() == AcpiError::BadTable);
}

TEST_CASE("a FADT without PM1a control or a DSDT that is not a DSDT gives no power-off plan") {
    Firmware fw;
    fadt(fw, 0, s5_aml({0x0A, 5, 0, 0, 0}));
    fw.put<std::uint32_t>(0x3000 + 64, 0);
    fw.seal(0x3000);
    fw.rsdp_v2({0x3000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(power_off_plan(tables).error() == AcpiError::BadTable);

    Firmware other;
    fadt(other, 0, s5_aml({0x0A, 5, 0, 0, 0}));
    other.put_sig(0x4000, "SSDT");
    other.seal(0x4000);
    other.rsdp_v2({0x3000});
    auto t2 = Tables<Firmware::Env>::open(other.env(), 0x100).value();
    CHECK(power_off_plan(t2).error() == AcpiError::BadTable);
}
