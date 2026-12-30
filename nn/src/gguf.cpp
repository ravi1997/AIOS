#include "aios/nn/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace aios::nn {

static_assert(std::endian::native == std::endian::little, "GGUF reader assumes a little-endian host");

namespace {

constexpr std::uint32_t kMagic = 0x46554747U;  // "GGUF" read little-endian
constexpr std::uint64_t kDefaultAlignment = 32;

enum class VType : std::uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

/// A cursor that never reads past the end: every read checks the remaining length first.
class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::uint64_t pos() const noexcept { return pos_; }

    template <class T>
    std::expected<T, GgufError> num() {
        if (bytes_.size() - pos_ < sizeof(T)) {
            return std::unexpected(GgufError::Truncated);
        }
        T v{};
        std::memcpy(&v, bytes_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::expected<std::string, GgufError> str() {
        auto n = num<std::uint64_t>();
        if (!n) {
            return std::unexpected(n.error());
        }
        if (bytes_.size() - pos_ < *n) {  // checked before any allocation
            return std::unexpected(GgufError::Truncated);
        }
        std::string s(static_cast<std::size_t>(*n), '\0');
        std::memcpy(s.data(), bytes_.data() + pos_, s.size());
        pos_ += *n;
        return s;
    }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t pos_{0};
};

std::expected<GgufScalar, GgufError> scalar(Reader& r, VType t) {
    auto widen = [](auto e) -> std::expected<GgufScalar, GgufError> {
        if (!e) {
            return std::unexpected(e.error());
        }
        using V = std::remove_cvref_t<decltype(*e)>;
        if constexpr (std::is_floating_point_v<V>) {
            return GgufScalar{static_cast<double>(*e)};
        } else if constexpr (std::is_signed_v<V>) {
            return GgufScalar{static_cast<std::int64_t>(*e)};
        } else {
            return GgufScalar{static_cast<std::uint64_t>(*e)};
        }
    };
    switch (t) {
        case VType::U8: return widen(r.num<std::uint8_t>());
        case VType::I8: return widen(r.num<std::int8_t>());
        case VType::U16: return widen(r.num<std::uint16_t>());
        case VType::I16: return widen(r.num<std::int16_t>());
        case VType::U32: return widen(r.num<std::uint32_t>());
        case VType::I32: return widen(r.num<std::int32_t>());
        case VType::U64: return widen(r.num<std::uint64_t>());
        case VType::I64: return widen(r.num<std::int64_t>());
        case VType::F32: return widen(r.num<float>());
        case VType::F64: return widen(r.num<double>());
        case VType::Bool: {
            auto b = r.num<std::uint8_t>();
            if (!b) {
                return std::unexpected(b.error());
            }
            if (*b > 1) {
                return std::unexpected(GgufError::BadValueType);
            }
            return GgufScalar{*b == 1};
        }
        case VType::String: {
            auto s = r.str();
            if (!s) {
                return std::unexpected(s.error());
            }
            return GgufScalar{std::move(*s)};
        }
        case VType::Array: break;
    }
    return std::unexpected(GgufError::BadValueType);
}

std::expected<GgufValue, GgufError> value(Reader& r) {
    auto raw = r.num<std::uint32_t>();
    if (!raw) {
        return std::unexpected(raw.error());
    }
    if (*raw > static_cast<std::uint32_t>(VType::F64)) {
        return std::unexpected(GgufError::BadValueType);
    }
    const auto t = static_cast<VType>(*raw);
    if (t != VType::Array) {
        auto s = scalar(r, t);
        if (!s) {
            return std::unexpected(s.error());
        }
        return std::visit([](auto&& v) { return GgufValue{std::forward<decltype(v)>(v)}; }, std::move(*s));
    }
    auto et = r.num<std::uint32_t>();
    if (!et) {
        return std::unexpected(et.error());
    }
    auto n = r.num<std::uint64_t>();
    if (!n) {
        return std::unexpected(n.error());
    }
    if (*et > static_cast<std::uint32_t>(VType::F64) || static_cast<VType>(*et) == VType::Array) {
        return std::unexpected(GgufError::BadValueType);  // nested arrays are not supported
    }
    if (*n > kGgufMaxEntries) {
        return std::unexpected(GgufError::TooLarge);
    }
    GgufArray out;
    out.reserve(static_cast<std::size_t>(*n));
    for (std::uint64_t i = 0; i < *n; ++i) {
        auto s = scalar(r, static_cast<VType>(*et));
        if (!s) {
            return std::unexpected(s.error());
        }
        out.push_back(std::move(*s));
    }
    return GgufValue{std::move(out)};
}

constexpr std::uint64_t kBlock = 32;  // elements per Q4_0 / Q8_0 block

/// Bytes for `numel` elements of `t`, or nullopt for an unknown type.
std::optional<std::uint64_t> storage_bytes(std::uint32_t t, std::uint64_t numel) noexcept {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: return numel * 4;
        case GgmlType::F16: return numel * 2;
        case GgmlType::Q8_0: return numel / kBlock * (2 + kBlock);
        case GgmlType::Q4_0: return numel / kBlock * (2 + (kBlock / 2));
    }
    return std::nullopt;
}

bool is_block_type(GgmlType t) noexcept {
    return t == GgmlType::Q8_0 || t == GgmlType::Q4_0;
}

std::uint16_t load_u16(const std::uint8_t* p) noexcept {
    std::uint16_t v = 0;
    std::memcpy(&v, p, sizeof v);
    return v;
}

}  // namespace

float f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (std::uint32_t{h} & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    std::uint32_t mant = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13U);  // infinity or NaN, payload kept
    } else if (exp != 0) {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);  // rebias 15 -> 127
    } else if (mant == 0) {
        bits = sign;  // signed zero
    } else {
        // Subnormal half: normalise. Value = mant * 2^-24.
        std::uint32_t e = 113;  // exponent of 2^-14 in float bias, before shifting
        while ((mant & 0x400U) == 0) {
            mant <<= 1U;
            --e;
        }
        bits = sign | (e << 23U) | ((mant & 0x3FFU) << 13U);
    }
    return std::bit_cast<float>(bits);
}

std::uint16_t f32_to_f16(float f) noexcept {
    const auto x = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    const std::uint32_t ax = x & 0x7FFF'FFFFU;
    if (ax > 0x7F80'0000U) {
        return static_cast<std::uint16_t>(sign | 0x7E00U | ((ax >> 13U) & 0x3FFU));
    }
    if (ax >= 0x477F'F000U) {  // 65520 and above (and infinity) round to infinity
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    std::uint32_t mant = 0;
    std::uint32_t shift = 0;
    std::uint32_t h = 0;
    if (ax >= 0x3880'0000U) {  // a normal half: 2^-14 and above
        mant = ax & 0x7F'FFFFU;
        shift = 13;
        h = ((((ax >> 23U) - 127U) + 15U) << 10U) | (mant >> shift);
    } else {
        if (ax <= 0x3300'0000U) {  // 2^-25 or less: rounds to zero (2^-25 is a tie, zero is even)
            return static_cast<std::uint16_t>(sign);
        }
        mant = (ax & 0x7F'FFFFU) | 0x80'0000U;
        shift = 126U - (ax >> 23U);  // 14..24: units of 2^-24
        h = mant >> shift;
    }
    const std::uint32_t rem = mant & ((1U << shift) - 1U);
    const std::uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (h & 1U) != 0)) {
        ++h;  // a carry into the exponent is the correct next value
    }
    return static_cast<std::uint16_t>(sign | h);
}

const GgufValue* GgufFile::find(std::string_view key) const noexcept {
    const auto it = std::ranges::find_if(metadata, [&](const auto& kv) { return kv.first == key; });
    return it == metadata.end() ? nullptr : &it->second;
}

const GgufTensorInfo* GgufFile::tensor(std::string_view name) const noexcept {
    const auto it = std::ranges::find_if(tensors, [&](const GgufTensorInfo& t) { return t.name == name; });
    return it == tensors.end() ? nullptr : &*it;
}

std::expected<GgufFile, GgufError> parse_gguf(std::span<const std::uint8_t> bytes) {
    Reader r(bytes);
    auto magic = r.num<std::uint32_t>();
    if (!magic) {
        return std::unexpected(magic.error());
    }
    if (*magic != kMagic) {
        return std::unexpected(GgufError::BadMagic);
    }
    auto version = r.num<std::uint32_t>();
    if (!version) {
        return std::unexpected(version.error());
    }
    if (*version != 3) {
        return std::unexpected(GgufError::UnsupportedVersion);
    }
    auto n_tensors = r.num<std::uint64_t>();
    if (!n_tensors) {
        return std::unexpected(n_tensors.error());
    }
    auto n_kv = r.num<std::uint64_t>();
    if (!n_kv) {
        return std::unexpected(n_kv.error());
    }
    if (*n_tensors > kGgufMaxEntries || *n_kv > kGgufMaxEntries) {
        return std::unexpected(GgufError::TooLarge);
    }

    GgufFile f;
    f.version = *version;
    // Names seen so far, so each duplicate check is one lookup rather than a scan of every earlier entry
    // (M5.77 review: 2^20 unique keys would otherwise cost ~10^11 comparisons). Membership only; the
    // file's own order is kept in metadata and tensors.
    std::unordered_set<std::string> seen;
    for (std::uint64_t i = 0; i < *n_kv; ++i) {
        auto key = r.str();
        if (!key) {
            return std::unexpected(key.error());
        }
        auto v = value(r);
        if (!v) {
            return std::unexpected(v.error());
        }
        if (!seen.insert(*key).second) {
            return std::unexpected(GgufError::DuplicateKey);
        }
        f.metadata.emplace_back(std::move(*key), std::move(*v));
    }

    seen.clear();
    for (std::uint64_t i = 0; i < *n_tensors; ++i) {
        GgufTensorInfo t;
        auto name = r.str();
        if (!name) {
            return std::unexpected(name.error());
        }
        auto rank = r.num<std::uint32_t>();
        if (!rank) {
            return std::unexpected(rank.error());
        }
        if (*rank == 0 || *rank > kGgufMaxDims) {
            return std::unexpected(GgufError::TooLarge);
        }
        t.name = std::move(*name);
        std::uint64_t numel = 1;
        for (std::uint32_t d = 0; d < *rank; ++d) {
            auto dim = r.num<std::uint64_t>();
            if (!dim) {
                return std::unexpected(dim.error());
            }
            if (*dim != 0 && numel > std::numeric_limits<std::uint64_t>::max() / 8 / *dim) {
                return std::unexpected(GgufError::TooLarge);
            }
            numel *= *dim;
            t.dims.push_back(*dim);
        }
        auto type = r.num<std::uint32_t>();
        if (!type) {
            return std::unexpected(type.error());
        }
        auto offset = r.num<std::uint64_t>();
        if (!offset) {
            return std::unexpected(offset.error());
        }
        const auto size = storage_bytes(*type, numel);
        if (!size) {
            return std::unexpected(GgufError::UnsupportedTensorType);  // TODO(roadmap M5.11): K-quants
        }
        t.type = static_cast<GgmlType>(*type);
        if (is_block_type(t.type) && t.dims.front() % kBlock != 0) {
            return std::unexpected(GgufError::BadTensorShape);
        }
        t.offset = *offset;
        t.bytes = *size;
        if (!seen.insert(t.name).second) {
            return std::unexpected(GgufError::DuplicateTensor);
        }
        f.tensors.push_back(std::move(t));
    }

    std::uint64_t align = kDefaultAlignment;
    if (const auto* a = f.find("general.alignment"); a != nullptr) {
        const auto* u = std::get_if<std::uint64_t>(a);
        if (u == nullptr || *u == 0 || !std::has_single_bit(*u) || *u > (1U << 16)) {
            return std::unexpected(GgufError::BadAlignment);
        }
        align = *u;
    }
    const std::uint64_t data = (r.pos() + align - 1) / align * align;
    if (data > bytes.size()) {
        return std::unexpected(GgufError::Truncated);
    }
    f.data_offset = data;
    const std::uint64_t section = bytes.size() - data;
    for (const auto& t : f.tensors) {
        if (t.offset % align != 0 || t.offset > section || t.bytes > section - t.offset) {
            return std::unexpected(GgufError::TensorOutOfRange);
        }
    }
    return f;
}

std::expected<Tensor, GgufError> read_f32_tensor(const GgufFile& file, std::span<const std::uint8_t> bytes,
                                                 std::string_view name) {
    const GgufTensorInfo* t = file.tensor(name);
    if (t == nullptr) {
        return std::unexpected(GgufError::NoSuchTensor);
    }
    if (t->dims.size() > 2) {
        return std::unexpected(GgufError::UnsupportedRank);
    }
    // Recheck against this buffer: it might not be the one `file` was parsed from.
    if (file.data_offset > bytes.size() || t->offset > bytes.size() - file.data_offset ||
        t->bytes > bytes.size() - file.data_offset - t->offset) {
        return std::unexpected(GgufError::TensorOutOfRange);
    }
    const Shape shape = t->dims.size() == 1
                            ? Shape{static_cast<std::size_t>(t->dims[0])}
                            : Shape{static_cast<std::size_t>(t->dims[1]), static_cast<std::size_t>(t->dims[0])};
    Tensor out(shape);
    const std::uint8_t* src = bytes.data() + file.data_offset + t->offset;
    auto dst = out.data();
    switch (t->type) {
        case GgmlType::F32: std::memcpy(dst.data(), src, static_cast<std::size_t>(t->bytes)); break;
        case GgmlType::F16:
            for (std::size_t i = 0; i < dst.size(); ++i) {
                dst[i] = f16_to_f32(load_u16(src + (2 * i)));
            }
            break;
        case GgmlType::Q8_0:
            for (std::size_t b = 0; b < dst.size() / kBlock; ++b) {
                const std::uint8_t* blk = src + (b * (2 + kBlock));
                const float d = f16_to_f32(load_u16(blk));
                for (std::size_t j = 0; j < kBlock; ++j) {
                    const auto q = static_cast<std::int8_t>(blk[2 + j]);
                    dst[(b * kBlock) + j] = d * static_cast<float>(q);  // exact: 11-bit d times 8-bit q
                }
            }
            break;
        case GgmlType::Q4_0:
            for (std::size_t b = 0; b < dst.size() / kBlock; ++b) {
                const std::uint8_t* blk = src + (b * (2 + (kBlock / 2)));
                const float d = f16_to_f32(load_u16(blk));
                for (std::size_t j = 0; j < kBlock / 2; ++j) {
                    const auto lo = static_cast<int>(blk[2 + j] & 0x0FU) - 8;
                    const int hi = (blk[2 + j] >> 4U) - 8;
                    dst[(b * kBlock) + j] = d * static_cast<float>(lo);
                    dst[(b * kBlock) + j + (kBlock / 2)] = d * static_cast<float>(hi);
                }
            }
            break;
    }
    return out;
}

}  // namespace aios::nn
