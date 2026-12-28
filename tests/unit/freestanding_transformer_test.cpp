// M5.42a: the freestanding transformer step and greedy completion are bit-identical to the hosted
// TinyTransformer::step and CommandCompleter::complete.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/transformer.hpp"

namespace nn = aios::nn;
namespace fs = aios::nn::fs;

namespace {

const nn::CommandCompleter& completer() {
    static const nn::CommandCompleter c = nn::CommandCompleter::train_default();
    return c;
}

/// Views a hosted model's parameters (TinyTransformer::parameters() order) as a TransformerRef.
struct Ref {
    std::vector<fs::LayerRef> layers;
    fs::TransformerRef model{};

    explicit Ref(const nn::TinyTransformer& t) {
        const auto p = t.parameters();
        const auto& c = t.config();
        for (std::size_t l = 0; l < c.n_layers; ++l) {
            const std::size_t b = 2 + (8 * l);
            layers.push_back(fs::LayerRef{p[b]->data().data(), p[b + 1]->data().data(), p[b + 2]->data().data(),
                                          p[b + 3]->data().data(), p[b + 4]->data().data(), p[b + 5]->data().data(),
                                          p[b + 6]->data().data(), p[b + 7]->data().data()});
        }
        const std::size_t tail = 2 + (8 * c.n_layers);
        model = fs::TransformerRef{c.vocab,
                                   c.d_model,
                                   c.n_heads,
                                   c.d_ff,
                                   c.n_layers,
                                   c.max_seq,
                                   p[0]->data().data(),
                                   p[1]->data().data(),
                                   layers.data(),
                                   p[tail]->data().data(),
                                   p[tail + 1]->data().data()};
    }
};

}  // namespace

TEST_CASE("every freestanding step's logits are the hosted step's, bit for bit") {
    const nn::TinyTransformer& t = completer().model();
    const Ref ref(t);
    std::vector<float> kv(fs::kv_floats(ref.model));
    std::vector<float> work(fs::step_floats(ref.model));
    std::vector<float> logits(ref.model.vocab);
    nn::KvCache cache = t.make_cache();
    const std::vector<std::uint32_t> tokens{0, 5, 12, 3, 30, 1, 0, 7};
    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
        const nn::Tensor hosted = t.step(cache, tokens[pos]);
        fs::step(ref.model, kv.data(), pos, tokens[pos], work.data(), logits.data());
        for (std::size_t j = 0; j < ref.model.vocab; ++j) {
            CAPTURE(pos);
            CAPTURE(j);
            CHECK(std::bit_cast<std::uint32_t>(logits[j]) == std::bit_cast<std::uint32_t>(hosted.at(0, j)));
        }
    }
}

TEST_CASE("freestanding completion matches the hosted completer, text and confidence bits") {
    const Ref ref(completer().model());
    std::vector<float> kv(fs::kv_floats(ref.model));
    std::vector<float> work(fs::complete_floats(ref.model));
    for (const std::string_view prefix :
         {"hist", "appr", "do r", "say f", "a", "do archive 7", "", "say cancel goal", "q", "explain"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete(prefix);
        REQUIRE(hosted.has_value());
        std::string out(32, '?');
        float confidence = 0.0F;
        const long n = fs::complete(ref.model, nn::kCommandAlphabet.data(), nn::kCommandAlphabet.size(), prefix.data(),
                                    prefix.size(), kv.data(), work.data(), out.data(), out.size(), &confidence);
        REQUIRE(n >= 0);
        out.resize(static_cast<std::size_t>(n));
        CHECK(out == hosted->text);  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(std::bit_cast<std::uint32_t>(confidence) ==
              std::bit_cast<std::uint32_t>(hosted->confidence));  // NOLINT(bugprone-unchecked-optional-access)
    }
}

TEST_CASE("freestanding completion refuses what the hosted completer refuses") {
    const Ref ref(completer().model());
    std::vector<float> kv(fs::kv_floats(ref.model));
    std::vector<float> work(fs::complete_floats(ref.model));
    std::string out(32, '?');
    float confidence = 0.0F;
    const auto run = [&](std::string_view prefix, std::size_t cap) {
        return fs::complete(ref.model, nn::kCommandAlphabet.data(), nn::kCommandAlphabet.size(), prefix.data(),
                            prefix.size(), kv.data(), work.data(), out.data(), cap, &confidence);
    };
    CHECK(run("DO", out.size()) == -1);  // outside the alphabet, like the hosted nullopt
    CHECK_FALSE(completer().complete("DO").has_value());
    CHECK(run("a\nb", out.size()) == -1);
    const std::string too_long(completer().max_prefix() + 1, 'a');
    CHECK(run(too_long, out.size()) == -1);
    CHECK(run("hist", 1) == -1);  // "ory" does not fit in one char
}

TEST_CASE("the baked completer (completer_model.hpp) is the trained default, bit for bit (M5.42b)") {
    CHECK(fs::kCompleterModelHash == completer().model_hash());
    CHECK(std::string_view(static_cast<const char*>(fs::kCompleterAlphabet)) == nn::kCommandAlphabet);
    constexpr fs::TransformerRef baked = fs::completer_model();
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    for (const std::string_view prefix : {"hist", "do r", "say f", "outb", "c"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete(prefix);
        REQUIRE(hosted.has_value());
        std::string out(32, '?');
        float confidence = 0.0F;
        const long n =
            fs::complete(baked, static_cast<const char*>(fs::kCompleterAlphabet), sizeof fs::kCompleterAlphabet - 1,
                         prefix.data(), prefix.size(), kv.data(), work.data(), out.data(), out.size(), &confidence);
        REQUIRE(n >= 0);
        out.resize(static_cast<std::size_t>(n));
        CHECK(out == hosted->text);  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(std::bit_cast<std::uint32_t>(confidence) ==
              std::bit_cast<std::uint32_t>(hosted->confidence));  // NOLINT(bugprone-unchecked-optional-access)
    }
}

TEST_CASE("a shortened context completes lines that fit it exactly like the full model (M5.43)") {
    constexpr fs::TransformerRef full = fs::completer_model();
    constexpr fs::TransformerRef small = fs::with_context(full, 9);
    static_assert(small.max_seq == 9 && fs::with_context(full, 99).max_seq == full.max_seq);
    static_assert(fs::kv_floats(small) < fs::kv_floats(full));
    std::vector<float> kv(fs::kv_floats(small));
    std::vector<float> work(fs::complete_floats(small));
    int fitted = 0;
    for (const std::string_view prefix : {"hist", "do r", "say f", "outb", "c", "help", "mod", "statu"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete(prefix);
        REQUIRE(hosted.has_value());
        std::string out(32, '?');
        float confidence = 0.0F;
        const long n =
            fs::complete(small, static_cast<const char*>(fs::kCompleterAlphabet), sizeof fs::kCompleterAlphabet - 1,
                         prefix.data(), prefix.size(), kv.data(), work.data(), out.data(), out.size(), &confidence);
        REQUIRE(n >= 0);
        out.resize(static_cast<std::size_t>(n));
        // '\n', the prefix and every chosen character but the last each take a position.
        if (1 + prefix.size() + hosted->text.size() <= small.max_seq) {  // NOLINT(bugprone-unchecked-optional-access)
            ++fitted;
            CHECK(out == hosted->text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(std::bit_cast<std::uint32_t>(confidence) ==
                  std::bit_cast<std::uint32_t>(hosted->confidence));  // NOLINT(bugprone-unchecked-optional-access)
        } else {
            CHECK(out.size() == small.max_seq - prefix.size());  // cut off at the window, like the full model
        }
    }
    CHECK(fitted >= 4);
}

TEST_CASE("fs::model_file_hash is the hosted model file hash, without std or heap (M5.48)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    CHECK(fs::model_file_hash(baked) == fs::kCompleterModelHash);
    CHECK(fs::model_file_hash(baked) == completer().model_hash());
    // Any change to the weights, the shape or the window changes the hash.
    CHECK(fs::model_file_hash(fs::with_context(baked, 9)) != fs::kCompleterModelHash);
    std::vector<float> w_out(baked.w_out, baked.w_out + (baked.d_model * baked.vocab));
    w_out.back() = std::nextafter(w_out.back(), 1.0F);
    fs::TransformerRef tweaked = baked;
    tweaked.w_out = w_out.data();
    CHECK(fs::model_file_hash(tweaked) != fs::kCompleterModelHash);
}

TEST_CASE("the completion service answers requests like the hosted completer (M5.45)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    static_assert(sizeof(svc::Request) <= 112 && sizeof(svc::Reply) <= 112, "each fits one IPC message");
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const auto ask = [&](std::string_view prefix, std::uint32_t length) {
        svc::Request req;
        for (std::size_t i = 0; i < prefix.size() && i < svc::kMaxText; ++i) {
            req.prefix[i] = prefix[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.length = length;
        return svc::answer(baked, static_cast<const char*>(fs::kCompleterAlphabet), sizeof fs::kCompleterAlphabet - 1,
                           req, kv.data(), work.data());
    };
    for (const std::string_view prefix : {"hist", "appr", "do r", "say f", "", "explain"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete(prefix);
        REQUIRE(hosted.has_value());
        const svc::Reply r = ask(prefix, static_cast<std::uint32_t>(prefix.size()));
        REQUIRE(r.status == svc::kOk);
        CHECK(std::string_view(static_cast<const char*>(r.rest), r.length) ==
              hosted->text);  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(r.confidence_bits ==
              std::bit_cast<std::uint32_t>(hosted->confidence));  // NOLINT(bugprone-unchecked-optional-access)
    }
    CHECK(ask("DO", 2).status == svc::kRefused);  // outside the alphabet
    CHECK(ask(std::string(completer().max_prefix() + 1, 'a'), static_cast<std::uint32_t>(completer().max_prefix() + 1))
              .status == svc::kRefused);                               // longer than the window allows
    CHECK(ask("hist", svc::kMaxText + 1).status == svc::kBadRequest);  // a length past the buffer is never read
    CHECK(svc::Reply{}.status == svc::kBadRequest);
}

TEST_CASE("the completion service names its model and eval set (M5.50)") {
    namespace svc = fs::completion;
    static_assert(sizeof(svc::Info) <= 112, "fits one IPC message");
    const svc::Info info = svc::info(fs::completer_model());
    CHECK(info.model_hash == fs::kCompleterModelHash);
    CHECK(info.model_hash == completer().model_hash());
    CHECK(info.eval_set_hash == nn::completer_eval_set_hash());
    CHECK(info.eval_floor ==
          nn::evaluate_completer([](std::string_view) { return std::optional<std::string>{}; }).floor);
    CHECK(info.max_prefix == completer().max_prefix());
    // A shortened window is a different model: its hash and its prefix limit say so.
    const svc::Info small = svc::info(fs::with_context(fs::completer_model(), 9));
    CHECK(small.model_hash != fs::kCompleterModelHash);
    CHECK(small.max_prefix == 7);
}

TEST_CASE("the completion service handles any request like the hosted completer, never past the buffer (M5.53)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const std::string_view alphabet(static_cast<const char*>(fs::kCompleterAlphabet),
                                    sizeof fs::kCompleterAlphabet - 1);
    nn::SplitMix64 rng(0x5e41ce);
    std::size_t answered = 0;
    std::size_t refused = 0;
    for (int i = 0; i < 1500; ++i) {
        // On the heap at its exact size, so ASan reports any read past the request.
        auto req = std::make_unique<svc::Request>();
        req->length = static_cast<std::uint32_t>(rng.next() % (2 * svc::kMaxText + 1));
        const bool in_alphabet = rng.next() % 4 != 0;
        for (char& c : req->prefix) {
            const std::uint64_t r = rng.next();
            c = in_alphabet ? alphabet[1 + (r % (alphabet.size() - 1))] : static_cast<char>(r & 0xffU);
        }
        const svc::Reply r = svc::answer(baked, alphabet.data(), alphabet.size(), *req, kv.data(), work.data());
        CAPTURE(i);
        if (req->length > svc::kMaxText) {
            CHECK(r.status == svc::kBadRequest);
            continue;
        }
        const auto hosted = completer().complete(std::string_view(static_cast<const char*>(req->prefix), req->length));
        if (r.status == svc::kOk) {
            ++answered;
            REQUIRE(hosted.has_value());
            CHECK(r.length <= svc::kMaxText);
            CHECK(std::string_view(static_cast<const char*>(r.rest), r.length) ==
                  hosted->text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(r.confidence_bits ==
                  std::bit_cast<std::uint32_t>(hosted->confidence));  // NOLINT(bugprone-unchecked-optional-access)
        } else {
            ++refused;
            CHECK(r.status == svc::kRefused);
            CHECK_FALSE(hosted.has_value());
        }
    }
    CHECK(answered >= 100);  // the property covered both outcomes
    CHECK(refused >= 100);
}

TEST_CASE("freestanding complete_k matches the hosted complete_k, text and confidence bits (M5.52)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    constexpr std::size_t kStride = 32;
    for (const std::string_view prefix : {"hist", "appr", "do r", "", "say cancel g", "explain"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete_k(prefix, 3);
        REQUIRE(hosted.has_value());
        std::string out(3 * kStride, '?');
        std::array<long, 3> lengths{};
        std::array<float, 3> confidences{};
        const long n = fs::complete_k(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                                      sizeof fs::kCompleterAlphabet - 1, prefix.data(), prefix.size(), kv.data(),
                                      work.data(), 3, out.data(), kStride, lengths.data(), confidences.data());
        REQUIRE(n == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(out.substr(i * kStride, static_cast<std::size_t>(lengths.at(i))) ==
                  (*hosted)[i].text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(std::bit_cast<std::uint32_t>(confidences.at(i)) ==
                  std::bit_cast<std::uint32_t>((*hosted)[i].confidence));  // NOLINT(bugprone-unchecked-optional-access)
        }
    }
    std::string out(3 * kStride, '?');
    std::array<long, fs::kMaxTop + 1> lengths{};
    std::array<float, fs::kMaxTop + 1> confidences{};
    const auto run = [&](std::string_view prefix, std::size_t k, std::size_t stride) {
        return fs::complete_k(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                              sizeof fs::kCompleterAlphabet - 1, prefix.data(), prefix.size(), kv.data(), work.data(),
                              k, out.data(), stride, lengths.data(), confidences.data());
    };
    CHECK(run("DO", 3, kStride) == -1);            // refused like the hosted completer
    CHECK(run("hist", fs::kMaxTop + 1, 1) == -1);  // more than the fixed pick storage
    CHECK(run("hist", 3, 1) == -1);                // "ory" does not fit a 1-char slot
    CHECK(run("hist", 0, kStride) == 0);
    // k == 0 still refuses what the hosted complete_k refuses, without running the model.
    CHECK(run("DO", 0, kStride) == -1);
    CHECK_FALSE(completer().complete_k("DO", 0).has_value());
    const std::string too_long(completer().max_prefix() + 1, 'a');
    CHECK(run(too_long, 0, kStride) == -1);
    CHECK_FALSE(completer().complete_k(too_long, 0).has_value());
}

TEST_CASE("complete_k reads the prefix once for all alternatives, bit for bit as before (M5.57)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    constexpr std::size_t kStride = 32;
    const std::size_t max_seq = baked.max_seq;
    for (const std::string_view prefix : {"hist", "say cancel g", "", "explain", "do r"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete_k(prefix, 3);
        REQUIRE(hosted.has_value());
        std::string out(3 * kStride, '?');
        std::array<long, 3> lengths{};
        std::array<float, 3> confidences{};
        std::size_t steps = 0;
        const long n = fs::complete_k(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                                      sizeof fs::kCompleterAlphabet - 1, prefix.data(), prefix.size(), kv.data(),
                                      work.data(), 3, out.data(), kStride, lengths.data(), confidences.data(), &steps);
        REQUIRE(n == 3);
        // One prompt pass ('\n' plus the prefix), then each alternative's own continuation steps.
        std::size_t expected = prefix.size() + 1;
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(out.substr(i * kStride, static_cast<std::size_t>(lengths.at(i))) ==
                  (*hosted)[i].text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(std::bit_cast<std::uint32_t>(confidences.at(i)) ==
                  std::bit_cast<std::uint32_t>((*hosted)[i].confidence));  // NOLINT(bugprone-unchecked-optional-access)
            expected += std::min(static_cast<std::size_t>(lengths.at(i)), max_seq - (prefix.size() + 1));
        }
        CHECK(steps == expected);
        CHECK(steps < 3 * (prefix.size() + 1) + static_cast<std::size_t>(lengths[0] + lengths[1] + lengths[2]));
    }
}

TEST_CASE("the completion service answers top-3 requests like the hosted complete_k (M5.52b)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    static_assert(sizeof(svc::TopReply) <= 112, "fits one IPC message");
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const auto ask = [&](std::string_view prefix, std::uint32_t length) {
        svc::TopRequest req;  // k defaults to kTop
        for (std::size_t i = 0; i < prefix.size() && i < svc::kMaxText; ++i) {
            req.request.prefix[i] = prefix[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.request.length = length;
        return svc::answer_top(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                               sizeof fs::kCompleterAlphabet - 1, req, kv.data(), work.data());
    };
    for (const std::string_view prefix : {"hist", "appr", "do r", "", "say cancel g"}) {
        CAPTURE(prefix);
        const auto hosted = completer().complete_k(prefix, svc::kTop);
        REQUIRE(hosted.has_value());
        const svc::TopReply r = ask(prefix, static_cast<std::uint32_t>(prefix.size()));
        REQUIRE(r.status == svc::kOk);
        REQUIRE(r.count == svc::kTop);
        for (std::size_t i = 0; i < svc::kTop; ++i) {
            const svc::Alternative& a = r.alternatives[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
            CHECK(std::string_view(static_cast<const char*>(a.rest), a.length) ==
                  (*hosted)[i].text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(a.confidence_bits ==
                  std::bit_cast<std::uint32_t>((*hosted)[i].confidence));  // NOLINT(bugprone-unchecked-optional-access)
        }
    }
    CHECK(ask("DO", 2).status == svc::kRefused);
    CHECK(ask("hist", svc::kMaxText + 1).status == svc::kBadRequest);
    CHECK(svc::TopReply{}.status == svc::kBadRequest);
    CHECK(svc::TopReply{}.count == 0);
}

TEST_CASE("a top-k request names k, and k outside 1..kTop is malformed (M5.58)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    static_assert(sizeof(svc::TopRequest) <= 112, "fits one IPC message");
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const auto ask = [&](std::string_view prefix, std::uint32_t k) {
        svc::TopRequest req;
        req.k = k;
        for (std::size_t i = 0; i < prefix.size() && i < svc::kMaxText; ++i) {
            req.request.prefix[i] = prefix[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.request.length = static_cast<std::uint32_t>(prefix.size());
        return svc::answer_top(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                               sizeof fs::kCompleterAlphabet - 1, req, kv.data(), work.data());
    };
    CHECK(svc::TopRequest{}.k == svc::kTop);
    for (const std::string_view prefix : {"hist", "say cancel g", ""}) {
        for (std::uint32_t k = 1; k <= svc::kTop; ++k) {
            CAPTURE(prefix);
            CAPTURE(k);
            const auto hosted = completer().complete_k(prefix, k);
            REQUIRE(hosted.has_value());
            const svc::TopReply r = ask(prefix, k);
            REQUIRE(r.status == svc::kOk);
            REQUIRE(r.count == k);
            CHECK(svc::valid(r));
            for (std::size_t i = 0; i < k; ++i) {
                const svc::Alternative& a =
                    r.alternatives[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
                CHECK(std::string_view(static_cast<const char*>(a.rest), a.length) ==
                      (*hosted)[i].text);  // NOLINT(bugprone-unchecked-optional-access)
                CHECK(a.confidence_bits == std::bit_cast<std::uint32_t>(
                                               (*hosted)[i].confidence));  // NOLINT(bugprone-unchecked-optional-access)
            }
            for (std::size_t i = k; i < svc::kTop; ++i) {
                CHECK(r.alternatives[i].length == 0);  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
            }
        }
    }
    CHECK(ask("hist", 0).status == svc::kBadRequest);
    CHECK(ask("hist", svc::kTop + 1).status == svc::kBadRequest);
    CHECK(ask("hist", 0xFFFF'FFFFU).status == svc::kBadRequest);
    CHECK(ask("DO", 1).status == svc::kRefused);  // a valid k still refuses what complete refuses
}

TEST_CASE("a client accepts only completion replies whose lengths fit their buffers (M5.52b review)") {
    namespace svc = fs::completion;
    svc::Reply one;
    CHECK_FALSE(svc::valid(one));  // the default is kBadRequest: not an answer
    one.status = svc::kOk;
    one.length = svc::kMaxText;  // boundary: fills the buffer exactly
    CHECK(svc::valid(one));
    one.length = svc::kMaxText + 1;
    CHECK_FALSE(svc::valid(one));
    one.length = 0xFFFF'FFFFU;
    CHECK_FALSE(svc::valid(one));

    svc::TopReply top;
    top.status = svc::kOk;
    top.count = svc::kTop;
    top.alternatives[2].length = svc::kTopText;  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
    CHECK(svc::valid(top));
    top.alternatives[2].length = svc::kTopText + 1;  // an oversized last alternative
    CHECK_FALSE(svc::valid(top));
    top.alternatives[2].length = 0;
    top.count = svc::kTop + 1;
    CHECK_FALSE(svc::valid(top));
    top.count = 1;
    top.alternatives[2].length = 0xFFFF'FFFFU;  // past count: never read, so harmless
    CHECK(svc::valid(top));
    CHECK_FALSE(svc::valid(svc::TopReply{}));
}

TEST_CASE("the step counters report every call, refusals included (M5.59 review)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    std::array<char, 96> out{};
    std::array<long, 3> lengths{};
    std::array<float, 3> confidences{};
    float confidence = 0.0F;
    const auto steps_of_complete = [&](const char* prefix, std::size_t n, std::size_t a = 0) {
        std::size_t steps = 99;  // a sentinel the call must overwrite
        (void)fs::complete(baked, alphabet, a == 0 ? alen : a, prefix, n, kv.data(), work.data(), out.data(),
                           out.size(), &confidence, &steps);
        return steps;
    };
    const auto steps_of_top = [&](const char* prefix, std::size_t n, std::size_t k) {
        std::size_t steps = 99;
        (void)fs::complete_k(baked, alphabet, alen, prefix, n, kv.data(), work.data(), k, out.data(), 24,
                             lengths.data(), confidences.data(), &steps);
        return steps;
    };
    CHECK(steps_of_complete("DO", 2) == 1);              // the start step ran, then 'D' was refused
    CHECK(steps_of_complete("hiD", 3) == 3);             // start, 'h', 'i', then 'D' refused
    CHECK(steps_of_complete("hist", 4, alen - 1) == 0);  // refused before any step: wrong alphabet
    std::array<char, 64> long_prefix{};
    long_prefix.fill('a');
    CHECK(steps_of_complete(long_prefix.data(), long_prefix.size()) == 0);  // longer than max_seq - 2
    CHECK(steps_of_top("DO", 2, 2) == 0);                                   // the whole prefix is checked first
    CHECK(steps_of_top("hist", 4, fs::kMaxTop + 1) == 0);
    CHECK(steps_of_complete("hist", 4) > 4);
    CHECK(steps_of_top("hist", 4, 0) == 0);
}

TEST_CASE("completer replies carry the model steps they took (M5.63)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    static_assert(sizeof(svc::Reply) <= 112 && sizeof(svc::TopReply) <= 112, "each fits one IPC message");
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    const auto request = [](std::string_view prefix) {
        svc::Request req;
        for (std::size_t i = 0; i < prefix.size() && i < svc::kMaxText; ++i) {
            req.prefix[i] = prefix[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.length = static_cast<std::uint32_t>(prefix.size());
        return req;
    };
    for (const std::string_view prefix : {"hist", "say cancel g", ""}) {
        CAPTURE(prefix);
        std::array<char, 96> out{};
        float confidence = 0.0F;
        std::size_t steps = 0;
        REQUIRE(fs::complete(baked, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(), out.data(),
                             out.size(), &confidence, &steps) >= 0);
        const svc::Reply one = svc::answer(baked, alphabet, alen, request(prefix), kv.data(), work.data());
        REQUIRE(one.status == svc::kOk);
        CHECK(one.steps == steps);
        for (std::uint32_t k = 1; k <= svc::kTop; ++k) {
            CAPTURE(k);
            std::array<char, svc::kTop * svc::kTopText> text{};
            std::array<long, svc::kTop> lengths{};
            std::array<float, svc::kTop> confidences{};
            std::size_t top_steps = 0;
            REQUIRE(fs::complete_k(baked, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(), k,
                                   text.data(), svc::kTopText, lengths.data(), confidences.data(), &top_steps) >= 0);
            const svc::TopReply top = svc::answer_top(
                baked, alphabet, alen, svc::TopRequest{.k = k, .request = request(prefix)}, kv.data(), work.data());
            REQUIRE(top.status == svc::kOk);
            CHECK(top.steps == top_steps);
            CHECK(top.steps <= k * one.steps);
        }
    }
    // A refusal reports what it cost: complete() stops at the first character outside the alphabet,
    // complete_k() checks the whole prefix first, and a malformed request runs nothing.
    std::array<char, 96> out{};
    float confidence = 0.0F;
    std::size_t refused_steps = 0;
    REQUIRE(fs::complete(baked, alphabet, alen, "DO", 2, kv.data(), work.data(), out.data(), out.size(), &confidence,
                         &refused_steps) < 0);
    const svc::Reply refused = svc::answer(baked, alphabet, alen, request("DO"), kv.data(), work.data());
    CHECK(refused.status == svc::kRefused);
    CHECK(refused.steps == refused_steps);
    CHECK(svc::answer_top(baked, alphabet, alen, svc::TopRequest{.k = 2, .request = request("DO")}, kv.data(),
                          work.data())
              .steps == 0);
    CHECK(svc::answer_top(baked, alphabet, alen, svc::TopRequest{.k = 0, .request = request("hist")}, kv.data(),
                          work.data())
              .steps == 0);
}

TEST_CASE("a completer client bounds the step counts a peer reports before comparing them (M5.69)") {
    namespace svc = fs::completion;
    constexpr fs::TransformerRef baked = fs::completer_model();
    const svc::Info info = svc::info(baked);
    // One completion runs at most the whole window; k of them at most k windows.
    CHECK(svc::max_steps(info, 1) == baked.max_seq);
    CHECK(svc::max_steps(info, svc::kTop) == svc::kTop * baked.max_seq);
    CHECK(svc::max_steps(svc::Info{}, 1) == 2);
    // Real counts: what the M5.63 kernel client sees for "hist".
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    svc::Request req;
    for (std::size_t i = 0; i < 4; ++i) {
        req.prefix[i] = "hist"[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
    }
    req.length = 4;
    const svc::Reply one = svc::answer(baked, alphabet, alen, req, kv.data(), work.data());
    const svc::TopReply top =
        svc::answer_top(baked, alphabet, alen, svc::TopRequest{.k = svc::kTop, .request = req}, kv.data(), work.data());
    REQUIRE(one.status == svc::kOk);
    REQUIRE(top.status == svc::kOk);
    CHECK(svc::top_saves(info, one.steps, top.steps, svc::kTop));
    // Fabricated counts: zero, past the window, or large enough that k * one wraps in 32 bits.
    CHECK_FALSE(svc::top_saves(info, 0, top.steps, svc::kTop));
    CHECK_FALSE(svc::top_saves(info, one.steps, 0, svc::kTop));
    CHECK_FALSE(svc::top_saves(info, baked.max_seq + 1, top.steps, svc::kTop));
    CHECK_FALSE(svc::top_saves(info, one.steps, (svc::kTop * baked.max_seq) + 1, svc::kTop));
    constexpr std::uint32_t kWraps = 0x5555'5556U;  // 3 * kWraps wraps to 2 in uint32
    CHECK_FALSE(svc::top_saves(info, kWraps, 1, svc::kTop));
    CHECK_FALSE(svc::top_saves(info, one.steps, svc::kTop * one.steps, svc::kTop));  // no saving
    CHECK_FALSE(svc::top_saves(info, one.steps, top.steps, 0));                      // k outside 1..kTop
    CHECK_FALSE(svc::top_saves(info, one.steps, top.steps, svc::kTop + 1));
}
