/* rowstats.cpp -- MAINLOBE: see rowstats.h. */
#include "rowstats.h"

#include "rad_internal.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace rad {

RowStats::RowStats() {
    const char* v = std::getenv("RADIANCE_ML_ROWSTATS");
    on_ = v && *v && std::string(v) != "0";
    if (on_) {
        const long long n = std::strtoll(v, nullptr, 10);
        if (n > 1) every_ = n;
        RAD_WARN("MAINLOBE rowstats: per-row acceptance counters on (RADIANCE_ML_ROWSTATS), an "
                 "aggregate line every %lld verifies and one line per finished request",
                 (long long)every_);
    }
}

int RowStats::cls(int n) {
    return n <= 1 ? 0 : n <= 3 ? 1 : n <= 7 ? 2 : n <= 15 ? 3 : 4;
}

void RowStats::verify(uint64_t id, int card, int entry, int n_rows, bool ngram, bool sampled,
                      int drafted, int accepted) {
    if (!on_) return;
    Req& q = reqs_[id];
    q.card = card;
    q.sampled = sampled;
    ++q.verifies;
    q.rows_sum += n_rows;
    q.tokens += 1 + (accepted > 0 ? accepted : 0);
    if (drafted <= 0) { ++q.nodraft; q.prev = -1; return; }
    if (ngram) ++q.ngram;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;

    /* As DraftController::observe: 0..accepted-1 reached and taken, `accepted` reached and
     * refused when it was drafted. */
    const int last = accepted < drafted ? accepted : drafted - 1;
    const int c = cls(n_rows);
    for (int j = 0; j <= last && j < kPos; ++j) {
        ++by_class_[c][j].r; ++q.reach[j];
        if (j < accepted) { ++by_class_[c][j].h; ++q.hit[j]; }
    }
    const int hit0 = accepted > 0 ? 1 : 0;
    auto add = [&](Pair& p) { ++p.r; p.h += hit0; };
    add(by_entry_[entry < 0 ? 0 : entry < kIdx - 1 ? entry : kIdx - 1]);
    add(by_card_[card < 0 ? 0 : card < kIdx - 1 ? card : kIdx - 1]);
    add(by_prev_[q.prev < 0 ? 0 : 1 + (q.prev < kPrev - 2 ? q.prev : kPrev - 2)]);
    add(by_src_[ngram ? 1 : 0]);
    q.prev = ngram ? -1 : accepted;

    if (++n_ % every_ == 0) dump();
}

void RowStats::finish(uint64_t id, const char* reason) {
    if (!on_) return;
    auto it = reqs_.find(id);
    if (it == reqs_.end()) return;
    const Req& q = it->second;
    char pos[160];
    int o = 0;
    for (int j = 0; j < kPos && o < (int)sizeof pos - 32; ++j)
        o += std::snprintf(pos + o, sizeof pos - (size_t)o, " p%d %.3f/%lld", j,
                           q.reach[j] ? (double)q.hit[j] / (double)q.reach[j] : 0.0,
                           (long long)q.reach[j]);
    RAD_INFO("rowstats req %llu (%s): card %d, %s, %lld verifies (%lld n-gram, %lld undrafted), "
             "%.3f tokens a verify, mean step width %.2f;%s",
             (unsigned long long)id, reason ? reason : "-", q.card,
             q.sampled ? "sampling" : "greedy", (long long)q.verifies, (long long)q.ngram,
             (long long)q.nodraft, q.verifies ? (double)q.tokens / (double)q.verifies : 0.0,
             q.verifies ? (double)q.rows_sum / (double)q.verifies : 0.0, pos);
    reqs_.erase(it);
}

void RowStats::cell(int table, int idx, int64_t* reached, int64_t* hit) const {
    const Pair* p = nullptr;
    if (table == 0 && idx >= 0 && idx < kClass * kPos) p = &by_class_[idx / kPos][idx % kPos];
    if (table == 1 && idx >= 0 && idx < kIdx) p = &by_entry_[idx];
    if (table == 2 && idx >= 0 && idx < kIdx) p = &by_card_[idx];
    if (table == 3 && idx >= 0 && idx < kPrev) p = &by_prev_[idx];
    if (table == 4 && idx >= 0 && idx < 2) p = &by_src_[idx];
    *reached = p ? p->r : 0;
    *hit = p ? p->h : 0;
}

void RowStats::dump() const {
    auto f = [](const Pair& p) {
        char b[32];
        std::snprintf(b, sizeof b, "%.3f/%lld", p.r ? (double)p.h / (double)p.r : 0.0,
                      (long long)p.r);
        return std::string(b);
    };
    static const char* cn[kClass] = { "1", "2-3", "4-7", "8-15", "16+" };
    std::string s = "rowstats: pos-0 acc by step width:";
    for (int c = 0; c < kClass; ++c) {
        if (!by_class_[c][0].r) continue;
        s += std::string(" [") + cn[c] + "]";
        for (int j = 0; j < kPos; ++j) s += " " + f(by_class_[c][j]);
    }
    s += " | by entry:";
    for (int i = 0; i < kIdx; ++i) if (by_entry_[i].r) s += " " + std::to_string(i) + ":" + f(by_entry_[i]);
    s += " | by card:";
    for (int i = 0; i < kIdx; ++i) if (by_card_[i].r) s += " " + std::to_string(i) + ":" + f(by_card_[i]);
    static const char* pn[kPrev] = { "none", "0", "1", "2", "3+" };
    s += " | by prev acc:";
    for (int i = 0; i < kPrev; ++i) if (by_prev_[i].r) s += std::string(" ") + pn[i] + ":" + f(by_prev_[i]);
    s += " | head " + f(by_src_[0]) + " ngram " + f(by_src_[1]);
    RAD_INFO("%s", s.c_str());
}

}  /* namespace rad */
