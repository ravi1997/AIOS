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
    // An unrelated `Name (FOO_, One)`, then the NameOp.
    std::vector<std::uint8_t> raw{0x08, 'F', 'O', 'O', '_', 0x01, 0x08};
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
    const std::array<std::byte, 6> nothing{std::byte{0x08}, std::byte{'F'}, std::byte{'O'},
                                           std::byte{'O'},  std::byte{'_'}, std::byte{0x01}};  // Name (FOO_, One)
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

namespace {

std::vector<std::byte> bytes(std::initializer_list<std::uint8_t> raw) {
    std::vector<std::byte> out;
    for (auto b : raw) {
        out.push_back(std::byte{b});
    }
    return out;
}

// Records port I/O. SCI_EN reads as `sci` (in the block at `sci_port`) until an ACPI-enable write,
// then as `sci_after_enable`. Both blocks also read back `kOtherBits`, which writes must keep.
constexpr std::uint16_t kOtherBits = 0x0202;  // BM_RLD and bit 9

struct FakePorts {
    FakePorts(bool sci_now, bool sci_after, std::uint16_t sci_at = 0x604)
        : sci(sci_now), sci_after_enable(sci_after), sci_port(sci_at) {}
    bool sci = false;
    bool sci_after_enable = true;
    std::uint16_t sci_port = 0x604;
    std::vector<std::pair<std::uint16_t, std::uint16_t>> writes;
    std::uint16_t inw(std::uint16_t port) const {
        return static_cast<std::uint16_t>(kOtherBits | (sci && port == sci_port ? kSciEnable : 0));
    }
    void outw(std::uint16_t port, std::uint16_t v) { writes.emplace_back(port, v); }
    void outb(std::uint16_t port, std::uint8_t v) {
        writes.emplace_back(port, v);
        sci = sci_after_enable;
    }
    void pause() {}
};

constexpr PowerOff kPlan{.pm1a_control = 0x604,
                         .pm1b_control = 0x608,
                         .sleep_type_a = 5,
                         .sleep_type_b = 1,
                         .smi_command = 0xB2,
                         .acpi_enable = 0xF1};

}  // namespace

TEST_CASE("an \\_S5 package is read only within its declared length and element count") {
    // An empty package (length 2, no elements) followed by bytes that look like sleep types.
    const auto empty = bytes({0x08, 0x5C, '_', 'S', '5', '_', 0x12, 0x02, 0x00, 0x01, 0x00});
    CHECK(s5_sleep_type(empty.data(), empty.size()).error() == AcpiError::BadTable);
    // One element only.
    const auto one = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x04, 0x01, 0x0A, 0x05, 0x01});
    CHECK(s5_sleep_type(one.data(), one.size()).error() == AcpiError::BadTable);
    // A declared length past the end of the AML.
    const auto overlong = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x30, 0x02, 0x00, 0x00});
    CHECK(s5_sleep_type(overlong.data(), overlong.size()).error() == AcpiError::BadTable);
    // A BytePrefix whose byte lies past the package end.
    const auto split = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x04, 0x02, 0x00, 0x0A, 0x05});
    CHECK(s5_sleep_type(split.data(), split.size()).error() == AcpiError::BadTable);
    // A two-byte PkgLength (0x40 | low nibble, then the next 8 bits): 6 bytes from its own start.
    const auto wide = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x46, 0x00, 0x02, 0x0A, 0x05, 0x00});
    const SleepType s = s5_sleep_type(wide.data(), wide.size()).value();
    CHECK(s.a == 5);
    CHECK(s.b == 0);
}

TEST_CASE("power-off writes PM1a and PM1b only once the machine is in ACPI mode") {
    FakePorts already{true, true};
    CHECK(power_off(kPlan, already) == PowerOffResult::Written);
    REQUIRE(already.writes.size() == 2);
    // Each block keeps its own other bits (SCI_EN only where it reads set) and gets its sleep type.
    CHECK(already.writes[0] ==
          std::pair<std::uint16_t, std::uint16_t>{0x604, kOtherBits | kSciEnable | pm1_sleep_value(5)});
    CHECK(already.writes[1] == std::pair<std::uint16_t, std::uint16_t>{0x608, kOtherBits | pm1_sleep_value(1)});

    FakePorts enabled{false, true};
    CHECK(power_off(kPlan, enabled) == PowerOffResult::Written);
    REQUIRE(enabled.writes.size() == 3);
    CHECK(enabled.writes[0] == std::pair<std::uint16_t, std::uint16_t>{0xB2, 0xF1});
}

TEST_CASE("SCI_EN set in PM1b alone means the machine is in ACPI mode") {
    FakePorts in_b{true, true, 0x608};
    CHECK(power_off(kPlan, in_b) == PowerOffResult::Written);
    REQUIRE(in_b.writes.size() == 2);  // no ACPI-enable write
    CHECK(in_b.writes[0].first == 0x604);
}

TEST_CASE("a sleep type may use a wider integer prefix") {
    const auto word =
        bytes({0x08, '_', 'S', '5', '_', 0x12, 0x0A, 0x02, 0x0B, 0x05, 0x00, 0x0C, 0x01, 0x00, 0x00, 0x00});
    const SleepType s = s5_sleep_type(word.data(), word.size()).value();
    CHECK(s.a == 5);
    CHECK(s.b == 1);
    const auto qword = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x0C, 0x02, 0x0E, 0x07, 0, 0, 0, 0, 0, 0, 0, 0x00});
    CHECK(s5_sleep_type(qword.data(), qword.size()).value().a == 7);
    const auto big = bytes({0x08, '_', 'S', '5', '_', 0x12, 0x06, 0x02, 0x0B, 0x05, 0x01, 0x00});
    CHECK(s5_sleep_type(big.data(), big.size()).error() == AcpiError::BadTable);  // 0x0105 > 7
}

TEST_CASE("bytes inside a Buffer that look like an \\_S5 declaration are skipped") {
    // A Buffer whose bytes look like an \_S5 declaration, followed by the real one.
    const auto two =
        bytes({0x11, 0x11, 0x0A, 0x0E, 0x08, 0x5C, '_', 'S', '5',  '_',  0x12, 0x07, 0x04, 0x0A, 0x01, 0x00,
               0x00, 0x00, 0x08, 0x5C, '_',  'S',  '5', '_', 0x12, 0x07, 0x04, 0x0A, 0x05, 0x00, 0x00, 0x00});
    CHECK(s5_sleep_type(two.data(), two.size()).value().a == 5);
}

TEST_CASE("two root \\_S5 declarations are refused rather than guessed between") {
    const auto two = bytes({0x08, 0x5C, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x01, 0x00,
                            0x08, 0x5C, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(two.data(), two.size()).error() == AcpiError::BadTable);
}

TEST_CASE("\\_S5 is found by scope: Scope (\\) counts, a relative name inside Scope (\\_SB) does not") {
    // Scope (\) { Name (_S5, Package { 5, 0 }) }
    const auto in_root = bytes({0x10, 0x0E, 0x5C, 0x00, 0x08, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(in_root.data(), in_root.size()).value().a == 5);
    // Scope (\_SB) { Name (_S5, Package { 5, 0 }) } declares \_SB._S5, not \_S5.
    const auto in_sb =
        bytes({0x10, 0x11, 0x5C, '_', 'S', 'B', '_', 0x08, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(in_sb.data(), in_sb.size()).error() == AcpiError::NotFound);
    // Scope (\_SB) { Name (\_S5, Package { 5, 0 }) } declares \_S5 through its root prefix.
    const auto rooted = bytes(
        {0x10, 0x12, 0x5C, '_', 'S', 'B', '_', 0x08, 0x5C, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(rooted.data(), rooted.size()).value().a == 5);
}

TEST_CASE("Methods, Devices, regions, mutexes and externals before \\_S5 are stepped over") {
    const auto aml = bytes({// Method (FOO_) { Name (_S5, ...) look-alike in its body }
                            0x14, 0x0C, 'F', 'O', 'O', '_', 0x00, 0x08, '_', 'S', '5', '_', 0x01,
                            // OperationRegion (REG_, SystemIO, 0x604, 0x04)
                            0x5B, 0x80, 'R', 'E', 'G', '_', 0x01, 0x0B, 0x04, 0x06, 0x0A, 0x04,
                            // Field (REG_, ...) with a PkgLength body
                            0x5B, 0x81, 0x06, 'R', 'E', 'G', '_', 0x01,
                            // Mutex (MUT_, 0) and External (\EXT_, MethodObj, 0)
                            0x5B, 0x01, 'M', 'U', 'T', '_', 0x00, 0x15, 0x5C, 'E', 'X', 'T', '_', 0x08, 0x00,
                            // Device (DEV_) { Name (_S5, Zero) }: that declares \DEV_._S5, not \_S5
                            0x5B, 0x82, 0x0B, 'D', 'E', 'V', '_', 0x08, '_', 'S', '5', '_', 0x00,
                            // Name (_S5, Package { 3, 3 })
                            0x08, '_', 'S', '5', '_', 0x12, 0x06, 0x02, 0x0A, 0x03, 0x0A, 0x03});
    const SleepType s = s5_sleep_type(aml.data(), aml.size()).value();
    CHECK(s.a == 3);
    CHECK(s.b == 3);
}

TEST_CASE("Scope names resolve against the scope that holds them") {
    // Scope () (NullName: the current scope, here the root) { Name (_S5, Package { 5, 0 }) }
    const auto null_name = bytes({0x10, 0x0D, 0x00, 0x08, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(null_name.data(), null_name.size()).value().a == 5);
    // Scope (\_SB) { Scope (^) { Name (_S5, ...) } }: ^ from \_SB is the root.
    const auto parent = bytes({0x10, 0x15, 0x5C, '_', 'S', 'B',  '_',  0x10, 0x0E, '^',  0x00,
                               0x08, '_',  'S',  '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(parent.data(), parent.size()).value().a == 5);
    // Scope (\_SB) { Name (^_S5, ...) } declares \_S5 too.
    const auto caret = bytes(
        {0x10, 0x12, 0x5C, '_', 'S', 'B', '_', 0x08, '^', '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(caret.data(), caret.size()).value().a == 5);
}

TEST_CASE("an OperationRegion whose offset or length names an object is stepped over") {
    // Name (BASE, 0x60); OperationRegion (REG_, SystemIO, BASE, \LEN_); Name (\_S5, Package { 5, 0 })
    const auto aml =
        bytes({0x08, 'B', 'A', 'S', 'E', 0x0A, 0x60, 0x5B, 0x80, 'R', 'E', 'G',  '_',  0x01, 'B',  'A',  'S', 'E',
               0x5C, 'L', 'E', 'N', '_', 0x08, 0x5C, '_',  'S',  '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(aml.data(), aml.size()).value().a == 5);
}

TEST_CASE("an \\_S5 package that runs past its enclosing Scope is refused") {
    // Scope (\) { Name (_S5, Package ...) } where the Scope ends two bytes before the package does.
    const auto aml = bytes({0x10, 0x0C, 0x5C, 0x00, 0x08, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(aml.data(), aml.size()).error() == AcpiError::BadTable);
}

TEST_CASE("an \\_S5 the walk could not reach makes the one it found ambiguous") {
    // Name (\_S5, ...); Store (One, Local0); Name (\_S5, ...): the walk stops at Store.
    const auto split = bytes({0x08, 0x5C, '_',  'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x01, 0x00, 0x70, 0x01,
                              0x60, 0x08, 0x5C, '_', 'S', '5', '_',  0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(split.data(), split.size()).error() == AcpiError::BadTable);
    // Name (\_S5, ...); Scope (\_SB) { Store (One, Local0); Name (\_S5, ...) }: a nested stop.
    const auto nested =
        bytes({0x08, 0x5C, '_',  'S',  '5',  '_',  0x12, 0x05, 0x02, 0x0A, 0x01, 0x00, 0x10, 0x15, 0x5C, '_',  'S',
               'B',  '_',  0x70, 0x01, 0x60, 0x08, 0x5C, '_',  'S',  '5',  '_',  0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(nested.data(), nested.size()).error() == AcpiError::BadTable);
    // A nested stop over bytes that cannot hide an \_S5 leaves the one found standing.
    const auto harmless = bytes({0x08, 0x5C, '_',  'S',  '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x01,
                                 0x00, 0x10, 0x09, 0x5C, '_', 'S', 'B',  '_',  0x70, 0x01, 0x60});
    CHECK(s5_sleep_type(harmless.data(), harmless.size()).value().a == 1);
}

TEST_CASE("AML the walk cannot step over, or a scope that runs past the table, is refused") {
    // An opcode the walk does not know (StoreOp) before \_S5: it cannot tell where the term ends.
    const auto unknown = bytes({0x70, 0x01, 0x60, 0x08, '_', 'S', '5', '_', 0x12, 0x05, 0x02, 0x0A, 0x05, 0x00});
    CHECK(s5_sleep_type(unknown.data(), unknown.size()).error() == AcpiError::BadTable);
    // A Scope whose PkgLength claims more bytes than the table has.
    const auto overrun = bytes({0x10, 0x30, 0x5C, 0x00, 0x08, '_', 'S', '5', '_'});
    CHECK(s5_sleep_type(overrun.data(), overrun.size()).error() == AcpiError::BadTable);
}

TEST_CASE("power-off writes no sleep control when ACPI mode cannot be entered") {
    FakePorts stuck{false, false};
    CHECK(power_off(kPlan, stuck) == PowerOffResult::NotInAcpiMode);
    REQUIRE(stuck.writes.size() == 1);  // only the enable attempt
    CHECK(stuck.writes[0].first == 0xB2);

    PowerOff no_smi = kPlan;
    no_smi.smi_command = 0;
    FakePorts legacy{false, true};
    CHECK(power_off(no_smi, legacy) == PowerOffResult::NotInAcpiMode);
    CHECK(legacy.writes.empty());
}
