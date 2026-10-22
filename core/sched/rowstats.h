/* rowstats.h -- MAINLOBE: per-row acceptance counters for the batch-acceptance diagnosis.
 *
 * Off unless RADIANCE_ML_ROWSTATS is set (any value; a number N > 1 is the period, in verifies,
 * of the aggregate log line, default 4096). Costs nothing when off: one branch per verify.
 *
 * Why: the pooled per-position counters (DraftController::reached/hits) cannot say whether a drop
 * in position-0 acceptance under batch is every row a little worse, or some rows much worse (one
 * card slot, one entry index, the rows of a wide step, rows after a partial rejection). These
 * tables split position-0 acceptance along each of those axes, and each finished request gets one
 * line with its own per-position acceptance, so identical-prompt and distinct-prompt runs can be
 * compared row by row.
 *
 * Tables (position 0 unless stated):
 *   by step width   decode rows in the step: 1, 2-3, 4-7, 8-15, 16+; all positions
 *   by entry        the row's index among the step's decode rows (0..7, 8+ pooled)
 *   by card         the row's StepSlot index (0..7, 8+ pooled)
 *   by prev acc     the sequence's previous verify: none yet, 0, 1, 2, 3+ drafts accepted. The
 *                   head's round 1 runs over a history window of 1 + n_spec rows whatever the
 *                   acceptance (sched/advance_impl.h ADV_HIST), so a defect tied to a partial
 *                   rejection shows here (natural autocorrelation of predictability shows too, so
 *                   compare against RADIANCE_ML_HIST_MASK on/off, not against a constant)
 *   by source       head drafts vs prompt-lookup (n-gram) fill-ins
 *
 * Called with the scheduler's lock held (Scheduler::commit / close_request). */
#pragma once
#include <cstdint>
#include <unordered_map>

namespace rad {

class RowStats {
public:
    static constexpr int kPos = 4, kClass = 5, kIdx = 9, kPrev = 5;

    RowStats();
    bool on() const { return on_; }

    /* One verify: `drafted` proposed (0 = a plain decode row), `accepted` of them taken. */
    void verify(uint64_t req, int card, int entry, int n_rows, bool ngram, bool sampled,
                int drafted, int accepted);
    /* The request finished: one line, and its state is dropped. */
    void finish(uint64_t req, const char* reason);

    /* For tests: a table's (reached, accepted) at an index. `table` 0 = by step width (index
     * class * kPos + position), 1 = by entry, 2 = by card, 3 = by prev acc, 4 = by source. */
    void cell(int table, int idx, int64_t* reached, int64_t* hit) const;
    size_t live_requests() const { return reqs_.size(); }

private:
    struct Req {
        int32_t card = -1;
        int32_t prev = -1;           /* drafts accepted at its previous verify; -1 none yet */
        int64_t verifies = 0, ngram = 0, nodraft = 0, tokens = 0;
        int64_t rows_sum = 0;        /* sum of the step widths it ran in */
        int64_t reach[kPos] = {}, hit[kPos] = {};
        bool    sampled = false;
    };
    struct Pair { int64_t r = 0, h = 0; };

    bool    on_ = false;
    int64_t every_ = 4096, n_ = 0;
    Pair    by_class_[kClass][kPos];
    Pair    by_entry_[kIdx], by_card_[kIdx], by_prev_[kPrev], by_src_[2];
    std::unordered_map<uint64_t, Req> reqs_;

    static int cls(int n_rows);
    void dump() const;
};

}  /* namespace rad */
