/* timeline_test.cpp -- MAINLOBE: the kernel timeline's host half (core/device/timeline.h): the
 * switch, the window, the capture buffer and the record format. The device half (signals, the
 * packet processor's timestamps) is device_test's, on a card. mainlobe/timeline.py reads the
 * format pinned here (tests/timeline_script_test.py feeds it the line built in
 * a_record_is_one_line_of_json).
 */
#include "rad_test.h"

#include "rad_internal.h"
#include "device/timeline.h"

#include <fstream>
#include <thread>
#include <vector>

namespace tl = rad::tl;

namespace {

tl::Config cfg(int n, int skip, int64_t cap) {
    tl::Config c;
    c.on = true;
    c.n = n;
    c.skip = skip;
    c.cap = cap;
    return c;
}

/* A record as the backend fills it, settled as collect leaves it. */
void fill(tl::Rec& r, int32_t step, uint8_t kind, uint32_t q, uint64_t idx, uint8_t pk, uint8_t what,
          int32_t op, uint64_t kobj, int64_t b, int64_t e, bool timed) {
    r.step = step;
    r.kind = kind;
    r.rows = 4;
    r.seqs = 1;
    r.q = q;
    r.idx = idx;
    r.pk = pk;
    r.what = what;
    r.op = op;
    r.kobj = kobj;
    r.b = b;
    r.e = e;
    r.st.store(timed ? tl::stTimed : tl::stUntimed);
}

std::vector<std::string> lines_of(const std::string& path) {
    std::vector<std::string> v;
    std::ifstream f(path);
    for (std::string l; std::getline(f, l);) v.push_back(l);
    return v;
}

}  // namespace

/* ------------------------------------------------------------------ the switch */

TEST(the_switch_is_off_unless_set) {
    for (const char* s : { (const char*)nullptr, "", "0" }) {
        const tl::Config c = tl::parse(s, nullptr, nullptr);
        CHECK(!c.on);
        CHECK(c.why.empty());
    }
    CHECK(!tl::on());
    CHECK(!tl::want());
}

TEST(n_and_skip_are_read_and_the_cap_follows_n) {
    tl::Config c = tl::parse("32", nullptr, nullptr);
    CHECK(c.on);
    CHECK_EQ(c.n, 32);
    CHECK_EQ(c.skip, 64);
    CHECK_EQ(c.cap, (int64_t)32 * 4096);
    CHECK_EQ(c.dir, std::string("."));
    c = tl::parse("8,0", "/out", "1000");
    CHECK(c.on);
    CHECK_EQ(c.n, 8);
    CHECK_EQ(c.skip, 0);
    CHECK_EQ(c.cap, (int64_t)1000);
    CHECK_EQ(c.dir, std::string("/out"));
    CHECK_EQ(tl::parse("2,300", nullptr, nullptr).cap, (int64_t)65536);   /* the floor */
}

TEST(a_malformed_switch_is_refused_with_the_reason) {
    for (const char* s : { "abc", "32,", ",5", "0,5", "-3", "2000", "32,x", "3 ", "1e3" }) {
        const tl::Config c = tl::parse(s, nullptr, nullptr);
        CHECK(!c.on);
        CHECK(has(c.why, "RADIANCE_TIMELINE="));
    }
    for (const char* cap : { "0", "abc", "99999999999", "-1" }) {
        const tl::Config c = tl::parse("4", nullptr, cap);
        CHECK(!c.on);
        CHECK(has(c.why, "RADIANCE_TIMELINE_CAP="));
    }
}

TEST(a_pass_kind_comes_from_phase_draft_and_drafts) {
    CHECK_EQ(tl::pass_kind(RAD_PHASE_PREFILL, 0, 0), tl::kPrompt);
    CHECK_EQ(tl::pass_kind(RAD_PHASE_DECODE, 0, 0), tl::kDecode);
    CHECK_EQ(tl::pass_kind(RAD_PHASE_DECODE, 0, 3), tl::kVerify);
    CHECK_EQ(tl::pass_kind(RAD_PHASE_MIXED, 0, 3), tl::kMixed);
    CHECK_EQ(tl::pass_kind(RAD_PHASE_DECODE, -1, 0), tl::kDraft);
    CHECK_EQ(tl::pass_kind(RAD_PHASE_DECODE, 3, 0), tl::kDraft);
    CHECK_EQ(std::string(tl::kind_name(tl::kVerify)), std::string("verify"));
    CHECK(tl::what_name(tl::wNone) == nullptr);
    CHECK_EQ(std::string(tl::what_name(tl::wDmaWait)), std::string("dma-wait"));
}

/* ------------------------------------------------------------------ the window */

TEST(the_window_opens_at_skip_and_ends_after_n_steps) {
    REQUIRE_EQ(tl::begin(cfg(4, 10, 64), { 0 }), (int)RAD_OK);
    CHECK(!tl::on());                       /* begun, not armed */
    tl::arm();
    CHECK(tl::on());
    CHECK_EQ(tl::state(), (int)tl::kArmed);
    tl::set_pass(tl::Pass{ 9, 4, 1, 0, tl::kVerify });
    CHECK(!tl::want());
    CHECK_EQ(tl::state(), (int)tl::kArmed);
    tl::set_pass(tl::Pass{ 10, 4, 1, 0, tl::kVerify });
    CHECK_EQ(tl::state(), (int)tl::kRecording);
    CHECK(tl::want());
    tl::set_pass(tl::Pass{ 13, 1, 1, 2, tl::kDraft });
    CHECK(tl::want());
    tl::set_pass(tl::Pass{ 14, 4, 1, 0, tl::kVerify });
    CHECK(!tl::want());                     /* past the window */
    tl::set_pass(tl::Pass{});
    CHECK(tl::want());                      /* a thread with no step, while the window is open */
    CHECK(!tl::window_over(12));
    CHECK(tl::window_over(13));
    /* Another thread still issuing for the step before the window is not recorded. */
    bool other = true;
    std::thread([&] { tl::set_pass(tl::Pass{ 9, 0, 0, 0, tl::kGlue }); other = tl::want(); }).join();
    CHECK(!other);
    tl::stop(false);
    CHECK(!tl::want());
    CHECK(!tl::window_over(13));
    CHECK(!tl::partial());
    tl::end();
    CHECK(!tl::on());
}

TEST(each_record_is_taken_once_under_concurrent_writers) {
    constexpr int kThreads = 4, kEach = 5000;
    REQUIRE_EQ(tl::begin(cfg(4, 0, (int64_t)kThreads * kEach + 10), { 0, 2 }), (int)RAD_OK);
    tl::arm();
    CHECK(tl::card(0) != nullptr);
    CHECK(tl::card(1) == nullptr);          /* no capture on a card nobody named */
    CHECK(tl::card(2) != nullptr);
    std::vector<std::vector<int64_t>> got(kThreads);
    std::vector<std::thread> th;
    for (int t = 0; t < kThreads; ++t)
        th.emplace_back([&, t] {
            tl::set_pass(tl::Pass{ 1, 4, 1, 0, tl::kVerify });
            for (int i = 0; i < kEach; ++i) got[(size_t)t].push_back(tl::take(0));
        });
    for (std::thread& x : th) x.join();
    std::vector<int> seen((size_t)kThreads * kEach + 10, 0);
    bool in_range = true;
    for (const auto& v : got)
        for (int64_t i : v) {
            if (i < 0 || i >= (int64_t)seen.size()) { in_range = false; continue; }
            ++seen[(size_t)i];
        }
    CHECK(in_range);
    int64_t once = 0, more = 0;
    for (int s : seen) { once += s == 1; more += s > 1; }
    CHECK_EQ(once, (int64_t)kThreads * kEach);
    CHECK_EQ(more, (int64_t)0);
    CHECK_EQ(tl::card(0)->n.load(), (int64_t)kThreads * kEach);
    CHECK_EQ(tl::card(2)->n.load(), (int64_t)0);
    CHECK_EQ(tl::full_at(), -1);
    tl::end();
}

TEST(a_full_card_ends_the_window_at_the_step_it_was_recording) {
    REQUIRE_EQ(tl::begin(cfg(5, 10, 8), { 0 }), (int)RAD_OK);
    tl::arm();
    tl::set_pass(tl::Pass{ 10, 4, 1, 0, tl::kVerify });
    for (int i = 0; i < 6; ++i) CHECK_EQ(tl::take(0), (int64_t)i);
    tl::set_pass(tl::Pass{ 11, 4, 1, 0, tl::kVerify });
    CHECK_EQ(tl::take(0), (int64_t)6);
    CHECK_EQ(tl::take(0), (int64_t)7);
    CHECK_EQ(tl::take(0), (int64_t)-1);
    CHECK_EQ(tl::full_at(), 11);
    CHECK(!tl::want());                     /* step 11 is past the window now */
    CHECK(tl::window_over(10));
    /* Step 10's draft pass, behind step 11's trunk issued ahead, loses a packet too: step 10 is
     * incomplete, and the window ends before it. */
    tl::set_pass(tl::Pass{ 10, 1, 1, 2, tl::kDraft });
    CHECK(tl::want());
    CHECK_EQ(tl::take(0), (int64_t)-1);
    CHECK_EQ(tl::full_at(), 10);
    CHECK(!tl::want());
    CHECK(tl::window_over(9));
    CHECK_EQ(tl::card(0)->n.load(), (int64_t)10);   /* two over: the header's `dropped` */
    CHECK(tl::rec(0, 7) != nullptr);
    CHECK(tl::rec(0, 8) == nullptr);
    tl::end();
}

/* ------------------------------------------------------------------ the format */

TEST(kernel_names_lose_return_type_parameters_and_the_anonymous_namespace) {
    CHECK_EQ(tl::short_kernel_name("_Z10aql_copy16PK15HIP_vector_typeIjLj4EEPS0_m"),
             std::string("aql_copy16"));
    CHECK_EQ(tl::short_kernel_name("_ZN3r4d11gemm_kernelILi4ELi2ELb1EEEvPKfPf"),
             std::string("r4d::gemm_kernel<4, 2, true>"));
    CHECK_EQ(tl::short_kernel_name("_ZN12_GLOBAL__N_1L11anon_kernelEPi"), std::string("anon_kernel"));
    CHECK_EQ(tl::short_kernel_name("_Z14rad_wtab_patchN3rad9WtabPatchE"), std::string("rad_wtab_patch"));
    CHECK_EQ(tl::short_kernel_name("not_mangled"), std::string("not_mangled"));
}

TEST(json_strings_are_escaped) {
    CHECK_EQ(tl::json_str("a\"b\\c\n"), std::string("\"a\\\"b\\\\c\\u000a\""));
    CHECK_EQ(tl::json_str("N=2560 K=3072"), std::string("\"N=2560 K=3072\""));
}

TEST(a_record_is_one_line_of_json) {
    tl::Rec r;
    fill(r, 128, tl::kVerify, 2, 918233, tl::kKernel, tl::wNone, 7, 0x1000, 51870123456789,
         51870123468800, true);
    r.ordered = 1;
    r.sys = 0;
    const tl::Queue q{ 2, 0, "lane0" };
    tl::OpLabel op;
    op.op = "gemm_nt_q";
    op.shape = "N=2560 K=3072 group=128 dtype=fp8a8";
    op.index = 1191;
    op.weight = "blk.0.attn_output.weight";
    CHECK_EQ(tl::line(r, 0, &q, &op, "gemm_fp8a8_kernel<4, 1, true, false>"),
             std::string("{\"step\":128,\"kind\":\"verify\",\"draft\":0,\"rows\":4,\"seqs\":1,"
                         "\"rank\":0,\"q\":2,\"lane\":0,\"role\":\"lane0\",\"idx\":918233,"
                         "\"pk\":\"kernel\",\"what\":null,\"op\":\"gemm_nt_q\","
                         "\"shape\":\"N=2560 K=3072 group=128 dtype=fp8a8\",\"opi\":1191,"
                         "\"w\":\"blk.0.attn_output.weight\","
                         "\"kern\":\"gemm_fp8a8_kernel<4, 1, true, false>\",\"ord\":1,\"sys\":0,"
                         "\"b\":51870123456789,\"e\":51870123468800}"));
    /* A barrier the collect could not time, on a queue the backend did not name. */
    tl::Rec w;
    fill(w, 129, tl::kGlue, 9, 17, tl::kBarrier, tl::wWait, -1, 0, 0, 0, false);
    w.sys = 1;
    CHECK_EQ(tl::line(w, 1, nullptr, nullptr, ""),
             std::string("{\"step\":129,\"kind\":\"glue\",\"draft\":0,\"rows\":4,\"seqs\":1,"
                         "\"rank\":1,\"q\":9,\"lane\":-1,\"role\":\"q9\",\"idx\":17,"
                         "\"pk\":\"barrier\",\"what\":\"wait\",\"op\":null,\"shape\":null,"
                         "\"opi\":null,\"w\":null,\"kern\":null,\"ord\":1,\"sys\":1,"
                         "\"b\":null,\"e\":null}"));
    /* The backend's copies and fills are blits. */
    tl::Rec c;
    fill(c, 129, tl::kGlue, 2, 18, tl::kKernel, tl::wNone, -1, 0x2000, 10, 20, true);
    CHECK(has(tl::line(c, 0, &q, nullptr, "aql_copy16"), "\"pk\":\"blit\""));
    CHECK(has(tl::line(c, 0, &q, nullptr, "aql_fill1"), "\"pk\":\"blit\""));
    CHECK(has(tl::line(c, 0, &q, nullptr, "rad_step_advance"), "\"pk\":\"kernel\""));
}

TEST(a_rank_file_is_a_header_then_a_line_a_packet) {
    CHECK_EQ(tl::file_path("/x/", "20261025-120000", 1),
             std::string("/x/timeline-20261025-120000-rank1.jsonl"));
    CHECK_EQ(tl::file_path("", "s", 0), std::string("./timeline-s-rank0.jsonl"));

    REQUIRE_EQ(tl::begin(cfg(2, 5, 16), { 1 }), (int)RAD_OK);
    tl::arm();
    tl::set_pass(tl::Pass{ 5, 4, 1, 0, tl::kVerify });
    for (int i = 0; i < 5; ++i) REQUIRE(tl::take(1) == i);
    tl::Card* c = tl::card(1);
    REQUIRE(c != nullptr);
    fill(c->rec[0], 5, tl::kVerify, 3, 100, tl::kKernel, tl::wNone, 1, 0xa, 1000, 3000, true);
    fill(c->rec[1], 5, tl::kVerify, 3, 101, tl::kKernel, tl::wNone, 2, 0xb, 5200, 9000, true);
    fill(c->rec[2], 5, tl::kGlue, 3, 102, tl::kBarrier, tl::wRecord, -1, 0, 9100, 9200, true);
    fill(c->rec[3], 6, tl::kVerify, 3, 103, tl::kKernel, tl::wNone, 1, 0xa, 9500, 11000, true);
    fill(c->rec[4], 6, tl::kVerify, 4, 7, tl::kKernel, tl::wNone, 9, 0xa, 0, 0, false);
    /* What collect fills in. */
    c->queues = { tl::Queue{ 3, 0, "lane0" }, tl::Queue{ 4, 1, "lane1" } };
    c->kname[0xa] = "k_a";
    c->kname[0xb] = "k_b";
    c->untimed = 1;
    c->collected = true;
    tl::stop(false);

    tl::RankInfo ri;
    ri.rank = 1;
    ri.world = 2;
    ri.card = 1;
    ri.ops.resize(3);
    ri.ops[1] = tl::OpLabel{ "hc_read", "hc=4 n=2560", "blk.0.attn_hc.norm", 10 };
    ri.ops[2] = tl::OpLabel{ "all_reduce", "n=10240", "-", 11 };
    const std::string path = radtest::tmp_path("timeline-test-rank1.jsonl");
    std::string why;
    CHECK_EQ(tl::write_rank(path, ri, 1000000000, &why), (int64_t)5);
    CHECK(why.empty());
    const std::vector<std::string> v = lines_of(path);
    REQUIRE_EQ(v.size(), (size_t)6);
    CHECK(has(v[0], "{\"format\":\"radiance-timeline/1\",\"rank\":1,\"world\":2,\"card\":1,"));
    CHECK(has(v[0], "\"window\":[5,7],\"requested\":[5,7],\"steps\":[5,6],\"partial\":false,"
                    "\"full_at\":null,\"packets\":5,\"untimed\":1,\"dropped\":0,"
                    "\"raw_mismatch\":0,\"ts_freq\":1000000000,"));
    CHECK(has(v[0], "\"queues\":[{\"q\":3,\"lane\":0,\"role\":\"lane0\"},"
                    "{\"q\":4,\"lane\":1,\"role\":\"lane1\"}]}"));
    CHECK(has(v[1], "\"op\":\"hc_read\",\"shape\":\"hc=4 n=2560\",\"opi\":10,"
                    "\"w\":\"blk.0.attn_hc.norm\",\"kern\":\"k_a\""));
    CHECK(has(v[2], "\"op\":\"all_reduce\""));
    CHECK(has(v[3], "\"pk\":\"barrier\",\"what\":\"record\""));
    CHECK(has(v[5], "\"role\":\"lane1\""));
    CHECK(has(v[5], "\"b\":null,\"e\":null"));
    /* A card with no collected capture writes nothing. */
    ri.card = 0;
    CHECK(tl::write_rank(radtest::tmp_path("none.jsonl"), ri, 1000000000, &why) < 0);
    CHECK(has(why, "card 0"));
    tl::end();
}

RAD_TEST_MAIN()
