/* rowstats_test.cpp -- MAINLOBE: the per-row acceptance counters (core/sched/rowstats.h). */
#include "rad_test.h"

#include "sched/rowstats.h"

#include <cstdlib>

using namespace rad;

TEST(rowstats_are_off_without_the_variable) {
    unsetenv("RADIANCE_ML_ROWSTATS");
    RowStats s;
    CHECK(!s.on());
    s.verify(1, 0, 0, 1, false, true, 3, 2);
    int64_t r = -1, h = -1;
    s.cell(0, 0, &r, &h);
    CHECK_EQ(r, 0);
    CHECK_EQ(s.live_requests(), (size_t)0);
}

TEST(rowstats_split_position_zero_by_width_entry_card_previous_acceptance_and_source) {
    setenv("RADIANCE_ML_ROWSTATS", "1000000", 1);
    RowStats s;
    CHECK(s.on());
    /* Request 7 on card 2, entry 1 of a 4-row step: 3 drafts, 1 accepted; then 3 of 3; then an
     * n-gram fill-in, 2 drafted, 0 accepted. */
    s.verify(7, 2, 1, 4, false, true, 3, 1);
    s.verify(7, 2, 1, 4, false, true, 3, 3);
    s.verify(7, 2, 1, 4, true, true, 2, 0);
    /* Request 9 alone on card 0. */
    s.verify(9, 0, 0, 1, false, true, 3, 0);
    int64_t r, h;
    /* Width class 2 (4-7 rows), position 0: three verifies reached it, two accepted. */
    s.cell(0, 2 * RowStats::kPos + 0, &r, &h);  CHECK_EQ(r, 3); CHECK_EQ(h, 2);
    /* Position 1 in that class: reached by the 1-accepted (refused there) and 3-accepted runs. */
    s.cell(0, 2 * RowStats::kPos + 1, &r, &h);  CHECK_EQ(r, 2); CHECK_EQ(h, 1);
    s.cell(0, 2 * RowStats::kPos + 3, &r, &h);  CHECK_EQ(r, 0);
    s.cell(0, 0, &r, &h);                        CHECK_EQ(r, 1); CHECK_EQ(h, 0);
    s.cell(1, 1, &r, &h);                        CHECK_EQ(r, 3); CHECK_EQ(h, 2);
    s.cell(2, 2, &r, &h);                        CHECK_EQ(r, 3);
    s.cell(2, 0, &r, &h);                        CHECK_EQ(r, 1);
    /* Previous acceptance: none (first verifies of 7 and 9), 1 (second of 7), 3 (third of 7). */
    s.cell(3, 0, &r, &h);                        CHECK_EQ(r, 2); CHECK_EQ(h, 1);
    s.cell(3, 2, &r, &h);                        CHECK_EQ(r, 1); CHECK_EQ(h, 1);
    s.cell(3, 4, &r, &h);                        CHECK_EQ(r, 1); CHECK_EQ(h, 0);
    s.cell(4, 0, &r, &h);                        CHECK_EQ(r, 3); CHECK_EQ(h, 2);
    s.cell(4, 1, &r, &h);                        CHECK_EQ(r, 1); CHECK_EQ(h, 0);
    CHECK_EQ(s.live_requests(), (size_t)2);
    s.finish(7, "length");
    s.finish(9, "length");
    s.finish(9, "length");   /* a second close is a no-op */
    CHECK_EQ(s.live_requests(), (size_t)0);
    unsetenv("RADIANCE_ML_ROWSTATS");
}

RAD_TEST_MAIN()
