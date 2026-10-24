/* engine_timeline.cpp -- MAINLOBE: the kernel timeline's engine half (RADIANCE_TIMELINE;
 * core/device/timeline.h, mainlobe/TIMELINE.md).
 *
 * The capture is opened at bring-up, before the ranks' contexts, so their lanes are named and every
 * pass recorded into a tape carries its ops. The scheduler thread labels the packets it issues
 * between passes (Engine::step_loop). Once the window's last step has committed, the scheduler
 * thread collects every card's records and writes one JSONL file a rank; an engine stopped inside
 * the window writes what it has.
 */
#include "engine_priv.h"
#include "device/device.h"
#include "device/timeline.h"

#include <chrono>
#include <cstdlib>
#include <ctime>

namespace rad {

namespace {
/* How long the collect waits for recorded packets to complete. The step issued ahead keeps the
 * cards running meanwhile; a packet still waiting after this is written untimed. */
constexpr int kTimelineWaitMs = 3000;
}  // namespace

int Engine::timeline_open() {
    const tl::Config c = tl::parse(std::getenv("RADIANCE_TIMELINE"),
                                   std::getenv("RADIANCE_TIMELINE_DIR"),
                                   std::getenv("RADIANCE_TIMELINE_CAP"));
    if (!c.why.empty()) {
        RAD_ERR("MAINLOBE timeline: %s", c.why.c_str());
        return RAD_E_INVAL;
    }
    if (!c.on) return RAD_OK;
    if (!tl_supported()) {
        RAD_ERR("MAINLOBE timeline: RADIANCE_TIMELINE needs the AQL backend, which times its own "
                "packets; the %s backend has no packet timestamps", device_backend_name());
        return RAD_E_UNSUPPORTED;
    }
    std::vector<int> cards;
    for (auto& r : ranks_) cards.push_back(r->device);
    const auto t0 = std::chrono::steady_clock::now();
    RAD_TRY(tl::begin(c, cards));
    for (int d : cards) {
        const int rc = tl_open_card(d, c.cap);
        if (rc < 0) {
            RAD_ERR("MAINLOBE timeline: %s", rad_dev_last_error());
            for (int e : cards) tl_close_card(e);
            tl::end();
            return rc;
        }
    }
    for (auto& r : ranks_)
        if (RadStream s = r->mover.transfer_stream()) (void)tl_name_stream(s, -1, "mover");
    tl::arm();
    RAD_WARN("MAINLOBE timeline: on (RADIANCE_TIMELINE): steps %d..%d are recorded, after %d warm "
             "steps; every packet gets a completion signal while they run, which may change what is "
             "measured (mainlobe/TIMELINE.md). %lld packets a card at most; %lld signals made in "
             "%.2f s; files to %s",
             c.skip, c.skip + c.n - 1, c.skip, (long long)c.cap, (long long)c.cap * (long long)cards.size(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
             c.dir.c_str());
    return RAD_OK;
}

void Engine::timeline_step(int step) {
    if (tl::window_over(step)) timeline_write(false);
}

void Engine::timeline_write(bool partial) {
    const int st = tl::state();
    const tl::Config& c = tl::config();
    if (st == tl::kArmed && partial) {
        RAD_WARN("MAINLOBE timeline: the engine stopped before step %d, so nothing was recorded",
                 c.skip);
        return;
    }
    if (st != tl::kRecording) return;
    tl::stop(partial);
    const auto t0 = std::chrono::steady_clock::now();
    int64_t freq = 0;
    for (auto& r : ranks_) {
        if (tl_collect_card(r->device, kTimelineWaitMs, &freq) < 0) {
            RAD_ERR("MAINLOBE timeline: card %d's records could not be collected: %s", r->device,
                    rad_dev_last_error());
            return;
        }
    }
    char stamp[32] = "now";
    const std::time_t now = std::time(nullptr);
    std::tm tmv{};
    if (localtime_r(&now, &tmv)) std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tmv);
    std::string files, counts;
    int64_t untimed = 0, mismatch = 0;
    for (auto& r : ranks_) {
        tl::RankInfo ri;
        ri.rank = r->index;
        ri.world = cfg_.tp;
        ri.card = r->device;
        const Program& P = r->program;
        ri.ops.resize(P.ops.size());
        for (size_t i = 1; i < P.ops.size(); ++i) {
            const OpInfo& o = P.ops[i];
            tl::OpLabel& l = ri.ops[i];
            l.op = o.op;
            l.shape = o.base.str();
            l.index = o.index;
            l.weight = !o.weights.empty() && o.weights[0] < P.weights.size() ? P.weights[o.weights[0]].name
                                                                              : "-";
        }
        const std::string path = tl::file_path(c.dir, stamp, r->index);
        std::string why;
        const int64_t n = tl::write_rank(path, ri, freq, &why);
        if (n < 0) {
            RAD_ERR("MAINLOBE timeline: rank %d's file was not written: %s", r->index, why.c_str());
            continue;
        }
        if (const tl::Card* card = tl::card(r->device)) {
            untimed += card->untimed;
            mismatch += card->raw_mismatch;
        }
        files += (files.empty() ? "" : ", ") + path;
        counts += fmt("%s%lld", counts.empty() ? "" : " and ", (long long)n);
    }
    const int32_t full = tl::full_at();
    RAD_INFO("MAINLOBE timeline: steps %d..%d%s%s, %s packets (%lld untimed), written to %s in %.2f s",
             c.skip, std::min(c.skip + c.n, full >= 0 ? full : c.skip + c.n) - 1,
             partial ? " (partial: the engine stopped inside the window)" : "",
             full >= 0 ? fmt(" (a card's buffer filled at step %d; RADIANCE_TIMELINE_CAP raises it)",
                             full).c_str() : "",
             counts.empty() ? "no" : counts.c_str(), (long long)untimed,
             files.empty() ? "nowhere" : files.c_str(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (mismatch > 0)
        RAD_WARN("MAINLOBE timeline: %lld packets' raw timestamps, converted as a recycled signal's "
                 "are, disagree with the runtime's reading by more than 1 us; the times copied at "
                 "recycle (pool signals, drains) are suspect", (long long)mismatch);
}

}  // namespace rad
