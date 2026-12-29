// M5.86: compiles the header `aios-nn-export-intent completer-q8 <file>` baked from a completer whose
// position embedding differs from completer_model.hpp (tests/fixtures/variant_completer_gguf.cpp), and checks
// that it carries its own arrays, keeps the changed floats bit for bit, and that its hashes are the ones the
// kernel recomputes from the baked arrays. Exits 0 when all hold.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/gguf_hash.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "completer_q8_variant.hpp"  // generated in the build tree

int main() {
    namespace fs = aios::nn::fs;
    constexpr fs::Q8TransformerRef m = fs::completer_q8_model();
    static_assert(fs::q8_shapes_ok(m));
    int failures = 0;
    const auto check = [&failures](bool ok, const char* what) {
        if (!ok) {
            std::cerr << "variant_blob_check: " << what << "\n";
            ++failures;
        }
    };
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    check(m.tok_emb == fs::kCompleterQ8TokEmb && m.pos_emb == fs::kCompleterQ8PosEmb &&
              m.final_gain == fs::kCompleterQ8FinalGain,
          "the header shares completer_model.hpp's arrays instead of writing its own");
    const std::size_t last = (m.max_seq - 1) * m.d_model;
    check(std::bit_cast<std::uint32_t>(m.pos_emb[last]) ==
                  std::bit_cast<std::uint32_t>(fs::kCompleterPosEmb[last]) + 1U ||
              std::bit_cast<std::uint32_t>(m.pos_emb[last]) + 1U ==
                  std::bit_cast<std::uint32_t>(fs::kCompleterPosEmb[last]),
          "the changed position float is not one ulp from the F32 blob's");
    check(std::bit_cast<std::uint32_t>(m.pos_emb[last + 1]) == 0x80000000U, "-0.0F did not survive the header");
    check(m.tok_emb[0] == fs::kCompleterTokEmb[0], "the token embedding changed");
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    check(fs::q8_param_hash(m) == fs::kCompleterQ8ParamHash, "q8_param_hash differs from kCompleterQ8ParamHash");
    check(fs::gguf_q8_file_hash(m) == fs::kCompleterQ8FileHash, "gguf_q8_file_hash differs from kCompleterQ8FileHash");
    // The variant file is save_gguf's own layout, so its bytes are the canonical file (M5.92).
    check(fs::kCompleterQ8SourceHash == fs::kCompleterQ8FileHash, "a canonical file's source hash differs");
    return failures == 0 ? 0 : 1;
}
