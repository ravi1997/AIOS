#include "aios/nn/slot_tagger.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/avx2_ops.hpp"

using namespace aios;

TEST_CASE("slot tokens split on spaces and drop trailing punctuation, keeping paths whole") {
    const auto t = nn::slot_tokens("  find ~/notes/todo.txt, please?");
    REQUIRE(t.size() == 3);
    CHECK(t[0] == "find");
    CHECK(t[1] == "~/notes/todo.txt");
    CHECK(t[2] == "please");
    CHECK(nn::slot_tokens("").empty());
    CHECK(nn::slot_tokens(" ?! ").empty());
}

TEST_CASE("the default slot tagger learns its training set") {
    const auto& tagger = nn::SlotTagger::default_model();
    CHECK(tagger.training_accuracy() == 1.0F);
}

TEST_CASE("training is deterministic: two runs give the same model") {
    CHECK(nn::SlotTagger::train_default().model_hash() == nn::SlotTagger::default_model().model_hash());
    // Identical under GCC -O3, Clang -O0 and GCC -march=x86-64-v3; re-pin only if all three agree.
    CHECK(nn::SlotTagger::default_model().model_hash() == 9447339422349903567ULL);
}

TEST_CASE("paths, folders and goal ids are extracted from held-out phrasings") {
    const auto& tagger = nn::SlotTagger::default_model();

    auto s = tagger.extract("find ~/work/plan.md");
    CHECK(s.object == "~/work/plan.md");
    CHECK(s.destination.empty());
    CHECK_FALSE(s.goal.has_value());

    s = tagger.extract("open /var/log/boot.log");
    CHECK(s.object == "/var/log/boot.log");

    s = tagger.extract("move ~/downloads/scan.pdf into ~/archive");
    CHECK(s.object == "~/downloads/scan.pdf");
    CHECK(s.destination == "~/archive");

    s = tagger.extract("cancel goal 17");
    CHECK(s.goal == 17U);
    CHECK(s.object.empty());

    s = tagger.extract("why did goal 305 fail?");
    CHECK(s.goal == 305U);

    s = tagger.extract("what is the system status");
    CHECK(s.object.empty());
    CHECK(s.destination.empty());
    CHECK_FALSE(s.goal.has_value());
}

TEST_CASE("held-out token accuracy stays high") {
    struct Case {
        std::string_view text;
        std::string_view tags;  // one letter per token: n(one) o(bject) d(estination) g(oal)
    };
    constexpr std::array kHeldOut{
        Case{"find ~/music/song.mp3", "no"},
        Case{"delete ./build/cache.bin", "no"},
        Case{"copy notes.txt to ~/backup", "nond"},
        Case{"put report.pdf in /srv/share", "nond"},
        Case{"stop goal 8", "nng"},
        Case{"explain goal 12", "nng"},
        Case{"how is the disk doing", "nnnnn"},
        Case{"show cpu usage", "nnn"},
        Case{"archive /home/me/old", "no"},
        Case{"status of goal 99", "nnng"},
    };
    const auto& tagger = nn::SlotTagger::default_model();
    std::size_t right = 0;
    std::size_t total = 0;
    for (const auto& c : kHeldOut) {
        const auto tags = tagger.tag(c.text);
        REQUIRE(tags.size() == c.tags.size());
        for (std::size_t i = 0; i < tags.size(); ++i) {
            constexpr std::string_view kLetters = "nodg";
            right += kLetters[static_cast<std::size_t>(tags[i])] == c.tags[i] ? 1U : 0U;
            ++total;
        }
    }
    CHECK(right * 10 >= total * 9);  // at least 90% of held-out tokens
}

TEST_CASE("plain-word objects and object#N references are found in held-out phrasings (M5.33)") {
    const auto& tagger = nn::SlotTagger::default_model();
    CHECK(tagger.extract("find the budget").object == "budget");
    CHECK(tagger.extract("archive the report draft").object == "report draft");
    CHECK(tagger.extract("delete the holiday photo").object == "holiday photo");
    CHECK(tagger.extract("read object#2").object == "object#2");
    CHECK(tagger.extract("archive object#4").object == "object#4");
    CHECK(tagger.extract("show cpu usage").object.empty());
}

TEST_CASE("a slot spans adjacent tokens with the same tag, and only the first span counts") {
    const auto& tagger = nn::SlotTagger::default_model();
    const auto s = tagger.extract("move ~/a.txt into ~/b and ~/c");
    CHECK(s.object == "~/a.txt");
    CHECK(s.destination == "~/b");
}

TEST_CASE("goal ids that do not fit 64 bits are not a goal") {
    const auto s = nn::SlotTagger::default_model().extract("cancel goal 99999999999999999999999");
    CHECK_FALSE(s.goal.has_value());
}

TEST_CASE("the slot tagger trains to the same bits on the reference backend and on AVX2 (M5.107)") {
    std::uint64_t reference = 0;
    {
        const nn::avx2::ForceReference force;
        reference = nn::SlotTagger::train_default().model_hash();
    }
    const std::uint64_t before = nn::avx2::matmul_kernel_calls();
    CHECK(reference == nn::SlotTagger::train_default().model_hash());
    CHECK(reference == 9447339422349903567ULL);
    // Witness that the second training really ran the AVX2 row kernel, so the replay compares two
    // backends and not the reference with itself.
    if (nn::avx2::available()) {
        CHECK(nn::avx2::matmul_kernel_calls() > before);
    } else {
        CHECK(nn::avx2::matmul_kernel_calls() == before);
    }
}

TEST_CASE("extract's one forward pass agrees with tag() and confidences() (M5.116)") {
    const auto& t = aios::nn::SlotTagger::default_model();
    // The network runs once per extract (M5.116 review): on AVX2 its 24-wide hidden layer takes one row-kernel
    // call per forward pass (the 4-wide output layer stays scalar), so a second pass would show as +2.
    const std::uint64_t before = aios::nn::avx2::matmul_kernel_calls();
    (void)t.extract("move report.pdf into the archive folder");
    CHECK(aios::nn::avx2::matmul_kernel_calls() - before == (aios::nn::avx2::available() ? 1U : 0U));
    const std::uint64_t blank = aios::nn::avx2::matmul_kernel_calls();
    (void)t.extract("   ");  // no tokens, no forward pass
    CHECK(aios::nn::avx2::matmul_kernel_calls() == blank);
    constexpr std::array<std::string_view, 4> kSentences{"move report.pdf into the archive folder",
                                                         "open ~/notes/todo.txt", "cancel goal 42", "   "};
    for (const std::string_view s : kSentences) {
        CAPTURE(s);
        const auto tags = t.tag(s);
        const auto conf = t.confidences(s);
        const auto slots = t.extract(s);
        REQUIRE(tags.size() == conf.size());
        // Each extracted span's confidence is the least confidence of its tokens, as before.
        for (const auto tag : {aios::nn::SlotTag::Object, aios::nn::SlotTag::Destination}) {
            float least = 2.0F;
            std::size_t i = 0;
            while (i < tags.size() && tags[i] != tag) {
                ++i;
            }
            for (std::size_t k = i; k < tags.size() && tags[k] == tag; ++k) {
                least = std::min(least, conf[k]);
            }
            const auto& text = tag == aios::nn::SlotTag::Object ? slots.object : slots.destination;
            const float got = tag == aios::nn::SlotTag::Object ? slots.object_confidence : slots.destination_confidence;
            CHECK(text.empty() == (i == tags.size()));
            if (!text.empty()) {
                CHECK(got == least);
            }
        }
    }
}

TEST_CASE("the slot tagger gives AVX2's bits on the reference backend, which skips zero features (M5.125)") {
    const auto& t = nn::SlotTagger::default_model();
    REQUIRE(t.net().first_layer_finite());
    for (const std::string_view s : {"move report.pdf into the archive folder", "open ~/notes/todo.txt", "x"}) {
        CAPTURE(s);
        const auto fast = t.confidences(s);
        const auto tags = t.tag(s);
        std::vector<float> ref;
        std::vector<nn::SlotTag> ref_tags;
        {
            const nn::avx2::ForceReference force;
            ref = t.confidences(s);
            ref_tags = t.tag(s);
        }
        REQUIRE(ref.size() == fast.size());
        CHECK(ref_tags == tags);
        for (std::size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::bit_cast<std::uint32_t>(ref[i]) == std::bit_cast<std::uint32_t>(fast[i]));
        }
    }
}
