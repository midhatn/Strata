// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_main.cpp - maya-ds4: DeepSeek-V4.1-Flash on Maya.
//
//   maya-ds4 --pack <model>/maya-ds4 --ids 0,128803,... --n 16          greedy tokens after the ids
//   maya-ds4 --pack ... --ids ... --dump-logits out.f32                every position's logits (the oracle's check)
//   maya-ds4 --pack ... --serve                                       Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then `READY <context> stop`; per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `T <id>` lines and `DONE <generated> <prompt> <prompt ms>
// <decode ms> <stop|length|cancel> 0 0 <reused> 0 0`; `STOP` ends a request early, `QUIT` the engine.  A prompt that
// continues the state (the conversation so far) reuses it; one that only shares the last prompt's start goes back to
// that prompt's end; anything else starts over.  `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures
// (the file: see read_pics); the state is shared only where the same picture sits at the same place.  With
// STRATA_DS4_SLOT_KEEP=1 the conversations are kept when another one takes the model (a slot each: the state, the
// compressed KV included), and across runs in STRATA_DS4_SLOT_DIR - so a request that does not continue the state but
// does continue a kept conversation reads only its new tokens.
// `shared=N` (or `pin=N`) on a GEN marks the first N prompt tokens as a start other requests share (a system prompt and
// its tools): the read stops there for a restore point, so a request behind the same start - another agent - goes back
// to it instead of reading it again (also without slots).  `marks=a,b,..` and `tail=P` ask for more restore points (the
// start of the last user message, a point near the prompt's tail; ds4_marks.hpp, STRATA_DS4_RESTORE_POINTS of them at
// most a conversation, 4; 0: none kept), where a prompt that leaves the conversation after one goes back to it instead
// of further.  STRATA_DS4_REUSE=0 turns every reuse off (each request reads its whole prompt).
#if defined(__APPLE__)
#include <execinfo.h>
#include <csignal>
#include <unistd.h>
#include <libproc.h>   // proc_pid_rusage: the bytes this process had the storage read (io_read_bytes)
#endif
#include "ds4_launch.h"   // ds4_dbg
#include "ds4_evt.hpp"
#include "ds4_marks.hpp"
#include "ds4_model.hpp"
#include "ds4_kv_l3_s27.hpp"
#include "ds4_s66_prefix_l2.hpp"
#include "ds4_pld.hpp"
#include "ds4_pctree.hpp"
#include "ds4_hold_s18.hpp"
#include "ds4_sched_s19.hpp"
#include "ds4_sched_s20.hpp"
#include "ds4_vmm_promote_s23.hpp"
#include "ds4_s66_hisparse_ik.hpp"
#include "ds4_s66_prefill_sched.hpp"
#include "ds4_s68_prefill.hpp"
#include "ds4_pipe_s17.cuh"
#include "ds4_rest_sa.hpp"
#include "ds4_s69_shortdelta.hpp"
#include "ds4_experts_rule.hpp"
#include "ds4_os.hpp"
#include "strata/platform/io_priority.hpp"
#include "ds4_packinfo.hpp"
#include "ds4_slotmeta.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <memory>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#endif

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the bytes this process had the storage read for it (Linux's /proc/self/io, macOS's rusage; -1 where there is none): the
// Monitor's disk reads a token, the experts read in place from the model's files included
long long io_read_bytes() {
#ifdef __linux__
    std::FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return -1;
    char line[128];
    long long v = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "read_bytes: %lld", &v) == 1) break;
    std::fclose(f);
    return v;
#elif defined(__APPLE__)
    // (the same number `iotop`/Activity Monitor's "Bytes read" shows: every read the storage did for this process, the
    // page cache's misses of the experts read in place included; a page-cache hit counts no storage read, which is what
    // the 60 tps go/no-go needs)
    struct rusage_info_v4 ri;
    std::memset(&ri, 0, sizeof ri);
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*) &ri) != 0) return -1;
    return (long long) ri.ri_diskio_bytesread;
#else
    return -1;
#endif
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
                 "strata-dsv41 (--model FILE.gguf|DIR [--engram PATH] [--engram-meta PATH] [--dspark FILE.gguf|on|off|none|auto] [--mmproj FILE.gguf] | --pack <dir>)\n"
                 "           [--gpus 0,1,...] [--max-context N] [--reserve-mib N]\n"
                 "           [--vram-experts F] [--cpu-threads N] [--expert-profile FILE|none] [--profile-readonly] [--ssd-cache GB] [--ssd-policy lru|lfu|lfulru] [--kv-host-gb GB] [--no-expert-cache] [--verbose]\n"
                 "           [--tp N] [--threads on|off] [--prefill-chunk N] [--dspark-gguf FILE.gguf] [--dspark-block N] [--dspark-conf F] [--experts N|auto]\n"
                 "           [--vision on|off] [--vision-mode auto|cpu|gpu] [--vision-resident (--serve: keep the picture tower on the card; default: in RAM between pictures)] [--mmap-experts on|off|auto] [--parallel N (--serve: N conversations at once)]\n"
                 "           (--ids I,J,... [--images FILE] [--n N] [--dump-logits FILE] | --serve\n"
                 "           | --encode-image FILE.rgb --size WxH --dump-image OUT\n"
                 "           | --pack-info)\n");
}

// stdin lines on a thread, so a request can see STOP while it decodes.  read(2), not std::cin - glibc's exit()
// flushes stdio and waits on stdin's lock, which getline holds while it waits for input (the GLM serve's pattern)
struct Lines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    // --parallel: `STOP <rid>` ends that request alone (stop_rids), a bare STOP, QUIT or the input's end all of them
    std::vector<long long> stop_rids;
    std::atomic<bool> stop_all{false};
    bool stopped(long long rid) {
        if (stop_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    void forget(long long rid) {   // (the request is over: a late STOP of it changes nothing)
        std::lock_guard<std::mutex> lk(mu);
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), rid), stop_rids.end());
    }
    // the next line if one is waiting (false: none now) - the several-conversation loop reads between its steps
    bool poll(std::string& l, bool& end) {
        std::lock_guard<std::mutex> lk(mu);
        end = q.empty() && eof;
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
    void start() {
        std::thread([this] {
            std::string l;
            strata::ds4::s69::LineFramer framer;
            std::vector<char> chunk(65536);
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    if (framer.pop_line(out)) return true;
#if defined(_WIN32)
                    const int n = _read(0, chunk.data(), (unsigned) chunk.size());
#else
                    const ssize_t n = ::read(0, chunk.data(), chunk.size());
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) return framer.flush_eof(out);
                    framer.append(chunk.data(), (size_t) n);
                }
            };
            while (getline_fd(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                std::lock_guard<std::mutex> lk(mu);
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    stop.store(true);
                    if (l == "STOP") stop_all.store(true);
                    else stop_rids.push_back(std::atoll(l.c_str() + 5));
                    cv.notify_all();
                    continue;
                }
                if (l == "QUIT") stop.store(true), stop_all.store(true);
                q.push_back(l);
                cv.notify_all();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            stop.store(true);
            stop_all.store(true);
            cv.notify_all();
        }).detach();
    }
    bool next(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
};

// The drafts between two stats: each draft position (1st, 2nd, ..) - how often it was verified with every draft
// before it kept, and how often it was kept then
std::string per_position(const strata::ds4::Stats& s0, const strata::ds4::Stats& s1) {
    std::string pp = "per position (kept / reached):";
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[64];
        std::snprintf(b, sizeof b, " %d: %lld/%lld %.0f%%", i + 1, k, r, 100.0 * (double) k / (double) r);
        pp += b;
    }
    return pp;
}

static std::FILE* g_round_log = nullptr;
static std::string g_round_tag;
static int g_spec_depth = 64;   // --dspark-depth: at most this many drafts a round
static std::vector<float> g_round_conf;
static int g_round_nd = 0;

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule): a draft is verified while the chance
// that it and every draft before it are kept stays at least this - a long window whose later drafts are likely lost is
// not verified whole.  STRATA_DS4_DSPARK_CUM=F, a request's dspark_cum key; 0: off, only the floor on each draft's own
// confidence (dspark_conf).  0.5 is the default on gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) only: measured on 4x R9700, DeepSeek 2.25 bpw,
// six 128-token decodes an arm in one load - 71.7 -> 76.9 tok/s (medians), the same ids.  Project Maya ran 0.5 on a Radeon 8065S (Strix Halo,
// gfx1151: +6.5% decode, the same tokens), but that is a single datapoint on a box the 0.2.7 defaults have not been tested on, so
// Strix keeps 0 until it is; the CUDA measurements in 0.2.7 had it flat, so CUDA keeps 0.  STRATA_DS4_DSPARK_CUM overrides everywhere.
float dspark_cum_default(const strata::ds4::Model& m) {
    static const char* const e = [] {
        const char* v = std::getenv("DS4_DSPARK_CUM");
        return (v && *v) ? v : std::getenv("STRATA_DS4_DSPARK_CUM");
    }();
    return strata::ds4::dspark_cum_value(e != nullptr, e != nullptr ? (float) std::atof(e) : 0.0f, m.gpus_are_gfx12(),
                                         strata::ds4::defaults_026());
}

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them), verified together; else a plain step.  `out` gets the tokens that follow
// tok (the accepted drafts, then the trunk's next), the last of them the next round's tok.
struct RoundTimes {   // DS4_ROUND_TIMES: where a decode round's time goes (ms, summed), printed at exit
    double draft = 0, verify = 0, step = 0;
    unsigned long long draft_d = 0, verify_d = 0, step_d = 0;
    long rounds = 0, spec_rounds = 0, steps = 0;
    ~RoundTimes() {
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "rounds: %ld (%ld speculative, %ld plain steps): draft %.1f ms (%.2f a round), verify %.1f ms (%.2f), plain step %.1f ms (%.2f)\n",
                         rounds, spec_rounds, steps, draft, spec_rounds ? draft / (double) spec_rounds : 0.0, verify, spec_rounds ? verify / (double) spec_rounds : 0.0,
                         step, steps ? step / (double) steps : 0.0);
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "dispatches a round: draft %.0f, verify %.0f, plain step %.0f\n", spec_rounds ? (double) draft_d / (double) spec_rounds : 0.0, spec_rounds ? (double) verify_d / (double) spec_rounds : 0.0, steps ? (double) step_d / (double) steps : 0.0);
    }
} g_rt;
#if defined(STRATA_METAL)
extern "C" unsigned long long ds4_dispatch_seq();
#endif
#if defined(STRATA_METAL)
extern "C" void ds4_timeline_gate(int);
#endif
static void tl_gate(bool open) {
#if defined(STRATA_METAL)
    static const bool only_draft = std::getenv("DS4_TL_DRAFT") != nullptr;
    if (only_draft) ds4_timeline_gate(open ? 1 : 0);
#endif
}
static unsigned long long rt_seq() {
#if defined(STRATA_METAL)
    return ds4_dispatch_seq();
#else
    return 0;
#endif
}
static double rt_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// O(1) Hash-Indexed Full-1M-Ctx Prompt-Lookup / Suffix Drafter (DS4_PLD=1 / --suffix-lookahead).
// Zero VRAM, < 15 us O(1) lookup, exact lossless verification for both temperature == 0 and temperature > 0.
static strata::ds4::PldDrafter g_suffix;
static strata::ds4::RestSpecPool g_rest;
static bool g_suffix_cli_val = false;

// Adaptive backoff for DSpark on tight-VRAM cards (<=16 GiB): compares rolling ms/tok of speculative rounds
// vs plain steps and backs off temporarily when drafting loses on the current workload.
struct DsparkAdaptive {
    bool active = false;
    double plain_ms_tok = 0.0;
    double spec_ms = 0.0;
    int spec_toks = 0;
    int spec_rounds = 0;
    int plain_probe = 0;
    int backoff_left = 0;

    bool should_draft() {
        if (!active) return true;
        if (plain_probe > 0) { --plain_probe; return false; }
        if (backoff_left > 0) { --backoff_left; return false; }
        return true;
    }
    void on_plain(double ms) {
        if (!active) return;
        plain_ms_tok = (plain_ms_tok <= 0.0) ? ms : (0.75 * plain_ms_tok + 0.25 * ms);
    }
    void on_spec(double ms, int toks) {
        if (!active) return;
        spec_ms += ms;
        spec_toks += std::max(1, toks);
        ++spec_rounds;
        if (spec_rounds >= 8) {
            const double sp_ms_tok = spec_ms / (double) std::max(1, spec_toks);
            if (plain_ms_tok <= 0.0) {
                plain_probe = 3;
            } else if (sp_ms_tok > plain_ms_tok * 1.05) {
                backoff_left = 24;
                plain_probe = 2;
            }
            spec_ms = 0.0;
            spec_toks = 0;
            spec_rounds = 0;
        }
    }
} g_dspark_adapt;

static bool g_suffix_cli_set = false;

bool round(strata::ds4::Model& m, int tok, int room, bool spec, float conf_min, float temperature, float top_p, int top_k,
           float min_p, unsigned long long seed, unsigned long long& counter, std::vector<int>& out, int& offered,
           int& accepted, std::string& err, float cum_min = -1.0f) {
    out.clear();
    offered = accepted = 0;
    const auto try_pld_round = [&](bool& ran) -> bool {
        ran = false;
        if (!spec || room <= 2 || !g_suffix.cfg.enabled) return true;
        std::vector<int> sdrafts;
        const int seq_id = m.seq_count() > 0 ? m.seq_bound() : 0;
        if (!g_suffix.propose(seq_id, m.tokens(), tok, std::min(room, g_spec_depth + 1), sdrafts)) return true;
        int acc = 0, next = -1;
        m.clear_draft_q();   // point-mass q(d)=1.0 -> exact lossless verify for both T==0 and T>0
        const double rt1 = rt_now();
        if (!m.verify(tok, sdrafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
        g_rt.verify += rt_now() - rt1;
        ++g_rt.spec_rounds;
        ++g_rt.rounds;
        g_suffix.record(seq_id, (int) sdrafts.size(), acc);
        counter += (unsigned long long) acc + 1;
        for (int i = 0; i < acc; ++i) out.push_back(sdrafts[(size_t) i]);
        out.push_back(next);
        offered = (int) sdrafts.size();
        accepted = acc;
        ran = true;
        return true;
    };
    // Try 3-Tier Lossless REST Workspace SA / Cross-Agent SAM BEFORE DSpark (0 ms GPU cost, exact lossless at any T)
    if (spec && room > 2 && g_rest.cfg.enabled) {
        std::vector<int> rdrafts;
        const int seq_id = m.seq_count() > 0 ? m.seq_bound() : 0;
        const int rest_room = std::min(room, std::max(1, m.verify_max()));
        if (g_rest.propose(m.tokens(), tok, rest_room, rdrafts, nullptr, true) > 0) {
            int acc = 0, next = -1;
            m.clear_draft_q();
            const double rt1 = rt_now();
            if (!m.verify(tok, rdrafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            ++g_rt.spec_rounds;
            ++g_rt.rounds;
            g_rest.record((int) rdrafts.size(), acc);
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(rdrafts[(size_t) i]);
            out.push_back(next);
            g_rest.observe_emitted(seq_id, out.data(), (int) out.size());
            offered = (int) rdrafts.size();
            accepted = acc;
            return true;
        }
    }
    // Try O(1) Prompt-Lookup Drafting BEFORE DSpark on exact hit (0 ms draft cost, exact lossless at any temperature)
    if (g_suffix.cfg.enabled && g_suffix.cfg.try_before_dspark) {
        bool pld_ran = false;
        if (!try_pld_round(pld_ran)) return false;
        if (pld_ran) return true;
    }
    const bool try_dspark = spec && room > 1 && m.draft_block() > 0 && g_dspark_adapt.should_draft();
    if (try_dspark) {
        std::vector<int> drafts;
        std::vector<float> conf;
        ++g_rt.rounds;
        static const bool tl_init = (tl_gate(false), true);
        (void) tl_init;
        tl_gate(true);
        const double rt0 = rt_now();
        const unsigned long long rs0 = rt_seq();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter)) return false;
        g_rt.draft += rt_now() - rt0;
        tl_gate(false);
        g_rt.draft_d += rt_seq() - rs0;
        g_round_conf = conf;
        g_round_nd = (int) drafts.size();
        int keep = 0;
        if (cum_min < 0) cum_min = dspark_cum_default(m);
        float cum = 1.0f;
        while (keep < (int) drafts.size() && keep < room - 1 && keep < g_spec_depth && conf[(size_t) keep] >= conf_min &&
               (cum *= conf[(size_t) keep]) >= cum_min)
            ++keep;
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            const double rt1 = rt_now();
            const unsigned long long rs1 = rt_seq();
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            g_rt.verify_d += rt_seq() - rs1;
            ++g_rt.spec_rounds;
            if (g_round_log != nullptr) {   // DS4_ROUND_LOG: tag, drafts offered, accepted, the confidences
                std::fprintf(g_round_log, "%s\t%d\t%d", g_round_tag.c_str(), keep, acc);
                for (int i = 0; i < keep; ++i) std::fprintf(g_round_log, "\t%.4f", g_round_conf[(size_t) i]);
                std::fprintf(g_round_log, "\n");
            }
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            g_dspark_adapt.on_spec(rt_now() - rt0, acc + 1);
            if (g_rest.cfg.enabled) g_rest.observe_emitted(m.seq_count() > 0 ? m.seq_bound() : 0, out.data(), (int) out.size());
            offered = keep;
            accepted = acc;
            return true;
        }
    }
    if (g_suffix.cfg.enabled && !g_suffix.cfg.try_before_dspark) {
        bool pld_ran = false;
        if (!try_pld_round(pld_ran)) return false;
        if (pld_ran) return true;
    }
    const double rt2 = rt_now();
    const unsigned long long rs2 = rt_seq();
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    const double step_dt = rt_now() - rt2;
    if (!try_dspark) g_dspark_adapt.on_plain(step_dt);
    else g_dspark_adapt.on_spec(step_dt + 20.0, 1);
    g_rt.step += step_dt;
    g_rt.step_d += rt_seq() - rs2;
    ++g_rt.steps;
    return true;
}

struct Req {
    long long max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    unsigned long long seed = 0;
    int spec = -1;          // spec=0|1: this request drafts or not (-1: as the engine was started)
    float conf = -1.0f;     // dspark_conf=F: the drafts' confidence floor for this request (-1: the engine's)
    long long pin = 0;      // pin=N: the first N prompt tokens are a start other requests share (a system prompt and its
                            // tools): the state at N is kept as a checkpoint, so another agent behind the same start
                            // goes back to it instead of reading it again
    // marks=<pos>,... and shared=<pos>: restore points the read keeps (the server's: the start of the last user message;
    // the end of a start other conversations share, given up last) - a later prompt that leaves this one past one of them
    // goes back there (ds4_marks.hpp); pin=N is shared=N.  tail=<pos>: the point near the prompt's tail, kept like a mark
    std::vector<int64_t> marks;
    long long shared = -1, tail = -1;
    long long rid = -1;     // rid=<id> (--parallel: every request's, its lines tagged with it)
    float cum = -1.0f;      // dspark_cum=F: the cut on the product of the confidences (-1: the engine's, dspark_cum_default)
    // the penalties (penalty_last_n / _repeat / _freq / _present, llama.cpp's): over the last pen_n tokens of the state
    // (-1: the whole context, which the engine caps at its window; 0: none)
    int pen_n = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    std::string file;   // GENI: the pictures
    std::string cache_key;   // optional OpenAI prompt_cache_key affinity tie-breaker
    long long hold_n = 0;    // hold=N:ID: stop cleanly with finish="hold" after N reasoning tokens unless ID emitted
    int hold_end = -1;       // closing </think> token id (clears hold & brake when emitted)
    long long hold_brake = 0;  // hold_brake=M: clamp speculative drafts to 1-tok steps at produced >= M while holding
    std::vector<int> ids;
};

// A prompt's picture: where its span starts, its pixels (the server's resize: RGB rows, both sides multiples of the
// patch size), a hash of them; once encoded, its span's rows
struct Pic {
    int64_t start = 0;
    int width = 0, height = 0;
    uint64_t hash = 0;
    uint32_t hash_kind = 0;   // 0 = FNV-1a (DSI1), 1 = DSI2 content hash
    size_t len = 0;   // the span (0: not known yet)
    std::vector<uint8_t> rgb;
    std::string rgb_path;   // optional DSI2 manifest external raw RGB path (loaded lazily on SpanCache miss)
};

// GENI's file: int32 'DSI1', int32 count, then per picture int64 start, int32 width, int32 height and its
// height x width x 3 RGB bytes, in prompt order
namespace {
// After a fatal GPU error (an illegal memory access, a launch failure, a hardware exception) the device context is gone: every later
// CUDA / HIP call of this process fails, so an engine that keeps serving only turns each request into an error until someone restarts
// it (#4350, an unattended agent loop is dead).  The engine says so on stdout and exits; the server starts it again on the next
// request, like any engine death, and fails only the request in flight with a 503 (retryable).
bool gpu_fatal_text(const std::string& e) {
    static const char* const k[] = {"illegal memory access", "unspecified launch failure", "hardware exception", "illegal instruction",
                                    "misaligned address", "device-side assert", "uncorrectable ECC", "launch timed out",
                                    "launch failure", "device lost", "ERROR_DEVICE_LOST"};
    for (const char* w : k)
        if (e.find(w) != std::string::npos) return true;
    return false;
}
const strata::ds4::Model* g_fatal_dump_model = nullptr;

[[noreturn]] void die_gpu_fatal(const std::string& e) {
    if (g_fatal_dump_model != nullptr) g_fatal_dump_model->dump_vmm_va_table(e.c_str());
    std::fprintf(stderr, "ds4: fatal GPU error (%s): the GPU context cannot be used again, so the engine ends and the server starts it again\n",
                 e.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", e.c_str());
    std::fflush(stdout);
    std::_Exit(3);   // (not a clean unwind: freeing device memory on a dead context can hang, as the Qwen engine's #224 exit knows)
}
// DS4_INJECT_FATAL=N (a test hook, off when unset): the Nth GEN request fails with the text of a real fatal error, taking the same path
bool inject_fatal_now() {
    static const long n = [] { const char* v = std::getenv("DS4_INJECT_FATAL"); return v != nullptr ? std::atol(v) : 0L; }();
    static long seen = 0;
    if (!(n > 0 && ++seen == n)) return false;
    // DS4_INJECT_FATAL_ONCE=<file>: fires once across restarts (the file is made when it fires; while it exists nothing is injected)
    if (const char* f = std::getenv("DS4_INJECT_FATAL_ONCE"); f != nullptr && *f) {
        if (std::FILE* t = std::fopen(f, "rb")) { std::fclose(t); return false; }
        if (std::FILE* t = std::fopen(f, "wb")) std::fclose(t);
    }
    return true;
}
}  // namespace

bool load_pic_rgb(const Pic& p, std::vector<uint8_t>& buf, std::string& err) {
    const size_t need = (size_t) p.width * (size_t) p.height * 3u;
    if (!p.rgb.empty()) {
        if (p.rgb.size() != need) {
            err = "picture RGB buffer size mismatch";
            return false;
        }
        return true;
    }
    if (p.rgb_path.empty()) {
        err = "picture has no RGB payload or path";
        return false;
    }
    std::FILE* f = std::fopen(p.rgb_path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open picture RGB file " + p.rgb_path;
        return false;
    }
    buf.resize(need);
    const size_t got = std::fread(buf.data(), 1, need, f);
    std::fclose(f);
    if (got != need) {
        err = "short read on picture RGB file " + p.rgb_path;
        return false;
    }
    return true;
}

bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    char magic[4] = {};
    int32_t n = 0;
    const bool hdr_ok = std::fread(magic, 1, 4, f) == 4 && std::fread(&n, 4, 1, f) == 1 && n >= 0 && n <= 4096;
    const bool is_dsi1 = hdr_ok && std::memcmp(magic, "DSI1", 4) == 0;
    const bool is_dsi2 = hdr_ok && std::memcmp(magic, "DSI2", 4) == 0;
    bool ok = is_dsi1 || is_dsi2;
    for (int i = 0; ok && i < n; ++i) {
        Pic p;
        int32_t wh[2] = {};
        ok = std::fread(&p.start, 8, 1, f) == 1 && std::fread(wh, 4, 2, f) == 2 && wh[0] > 0 && wh[1] > 0 &&
             (int64_t) wh[0] * wh[1] <= (64 << 20);
        if (!ok) break;
        p.width = wh[0], p.height = wh[1];
        if (is_dsi1) {
            p.rgb.resize((size_t) p.width * p.height * 3);
            ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
            uint64_t h = 1469598103934665603ull;   // FNV-1a over the size and the pixels
            for (int32_t x : wh)
                for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
            for (uint8_t b : p.rgb) h = (h ^ b) * 1099511628211ull;
            p.hash = h;
        } else {
            uint64_t h = 0;
            uint32_t plen = 0;
            ok = std::fread(&h, 8, 1, f) == 1 && std::fread(&plen, 4, 1, f) == 1 && plen > 0 && plen <= 4096u;
            if (!ok) break;
            p.rgb_path.resize(plen);
            ok = std::fread(&p.rgb_path[0], 1, plen, f) == plen && p.rgb_path.find('\0') == std::string::npos;
            p.hash = h;
        }
        v.push_back(std::move(p));
    }
    std::fclose(f);
    if (!ok) err = path + ": not a pictures' file (DSI1/DSI2)";
    return ok;
}

// Host-RAM LRU cache of encoded vision spans (STRATA_DS4_SPAN_CACHE=256, STRATA_DS4_SPAN_CACHE_MIB=4096 default).
// Eliminates Vision Tower re-encode on multi-screenshot CUA sessions (0 extra VRAM).
struct SpanCache {
    std::deque<std::pair<uint64_t, std::shared_ptr<const std::vector<uint16_t>>>> q;
    size_t total_bytes = 0;
    static size_t max_entries() {
        static const size_t cap = [] {
            const char* v = std::getenv("STRATA_DS4_SPAN_CACHE");
            if (v == nullptr) v = std::getenv("DS4_SPAN_CACHE");
            const int x = v != nullptr ? std::atoi(v) : 256;
            return (size_t) std::max(1, x);
        }();
        return cap;
    }
    static size_t max_bytes() {
        static const size_t cap = [] {
            const char* v = std::getenv("STRATA_DS4_SPAN_CACHE_MIB");
            if (v == nullptr) v = std::getenv("DS4_SPAN_CACHE_MIB");
            const long long x = v != nullptr ? std::atoll(v) : 4096LL;
            return x > 0 ? (size_t) x * 1048576u : 0u;
        }();
        return cap;
    }
    std::shared_ptr<const std::vector<uint16_t>> get(strata::ds4::Model& m, const Pic& p, std::string& err) {
        for (size_t i = 0; i < q.size(); ++i)
            if (q[i].first == p.hash) {
                auto r = q[i].second;
                q.erase(q.begin() + (long) i);
                q.emplace_front(p.hash, r);
                return r;
            }
        std::vector<uint8_t> tmp;
        if (!load_pic_rgb(p, tmp, err)) return nullptr;
        const uint8_t* rgb_ptr = !p.rgb.empty() ? p.rgb.data() : tmp.data();
        auto rows = std::make_shared<std::vector<uint16_t>>();
        if (!m.encode_image(rgb_ptr, p.width, p.height, *rows, err)) return nullptr;
        insert_lru(p.hash, rows);
        return rows;
    }
    void insert_lru(uint64_t hash, const std::shared_ptr<const std::vector<uint16_t>>& rows) {
        const size_t rb = rows->size() * sizeof(uint16_t);
        q.emplace_front(hash, rows);
        total_bytes += rb;
        const size_t e_cap = max_entries();
        const size_t b_cap = max_bytes();
        while (q.size() > 1 && (q.size() > e_cap || (b_cap > 0 && total_bytes > b_cap))) {
            const size_t tail_b = q.back().second->size() * sizeof(uint16_t);
            total_bytes = total_bytes >= tail_b ? (total_bytes - tail_b) : 0u;
            q.pop_back();
        }
    }
    bool get_batch(strata::ds4::Model& m, const std::vector<const Pic*>& want,
                   std::vector<std::shared_ptr<const std::vector<uint16_t>>>& out, std::string& err) {
        out.assign(want.size(), nullptr);
        if (want.empty()) return true;
        std::vector<size_t> miss_uniq;
        std::vector<std::vector<size_t>> miss_slots;
        for (size_t wi = 0; wi < want.size(); ++wi) {
            const Pic& p = *want[wi];
            bool hit = false;
            for (size_t i = 0; i < q.size(); ++i) {
                if (q[i].first == p.hash) {
                    auto r = q[i].second;
                    q.erase(q.begin() + (long) i);
                    q.emplace_front(p.hash, r);
                    out[wi] = std::move(r);
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
            bool dup = false;
            for (size_t ui = 0; ui < miss_uniq.size(); ++ui) {
                if (want[miss_uniq[ui]]->hash == p.hash) {
                    miss_slots[ui].push_back(wi);
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                miss_uniq.push_back(wi);
                miss_slots.push_back({wi});
            }
        }
        if (miss_uniq.empty()) return true;
        if (miss_uniq.size() == 1) {
            const size_t wi = miss_uniq[0];
            auto r = get(m, *want[wi], err);
            if (!r) return false;
            for (size_t slot : miss_slots[0]) out[slot] = r;
            return true;
        }
        std::vector<std::vector<uint8_t>> tmps(miss_uniq.size());
        std::vector<strata::ds4::Model::ImagePixels> batch(miss_uniq.size());
        for (size_t ui = 0; ui < miss_uniq.size(); ++ui) {
            const Pic& p = *want[miss_uniq[ui]];
            if (!load_pic_rgb(p, tmps[ui], err)) return false;
            batch[ui].rgb = !p.rgb.empty() ? p.rgb.data() : tmps[ui].data();
            batch[ui].width = p.width;
            batch[ui].height = p.height;
        }
        std::vector<std::vector<uint16_t>> spans_raw;
        if (!m.encode_images(batch, spans_raw, err)) return false;
        for (size_t ui = 0; ui < miss_uniq.size(); ++ui) {
            auto rows = std::make_shared<std::vector<uint16_t>>(std::move(spans_raw[ui]));
            insert_lru(want[miss_uniq[ui]]->hash, rows);
            for (size_t slot : miss_slots[ui]) out[slot] = rows;
        }
        return true;
    }
};

static bool read_ids_bin(const std::string& path, std::vector<int32_t>& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    const long sz = std::ftell(f);
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return false; }
    constexpr long kMaxBinBytes = (long) (16 << 20) * (long) sizeof(int32_t);
    if (sz <= 0 || sz > kMaxBinBytes || (sz % (long) sizeof(int32_t)) != 0) { std::fclose(f); return false; }
    const size_t n = (size_t) sz / sizeof(int32_t);
    out.resize(n);
    const size_t got = std::fread(out.data(), sizeof(int32_t), n, f);
    std::fclose(f);
    if (got != n) { out.clear(); return false; }
    return !out.empty();
}

bool parse_gen(const std::string& line, Req& r, bool geni) {
    const size_t sp0 = line.find(' ');
    const char* p = (sp0 != std::string::npos) ? (line.c_str() + sp0 + 1) : (line.c_str() + (geni ? 5 : 4));
    char* e = nullptr;
    r.max_new = std::strtoll(p, &e, 10);
    if (e == p) return false;
    p = e;
    for (;;) {
        while (*p == ' ') ++p;
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (p == s) break;
        const std::string tok(s, (size_t) (p - s));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos && geni && r.file.empty()) {
            r.file = tok;
            continue;
        }
        if (eq == std::string::npos) {
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "pin") r.pin = std::atoll(v.c_str());
        else if (k == "shared") r.shared = std::atoll(v.c_str());
        else if (k == "tail") r.tail = std::atoll(v.c_str());
        else if (k == "marks") {
            std::stringstream ss(v);
            std::string x;
            while (std::getline(ss, x, ',')) {
                const long long n = std::atoll(x.c_str());
                if (n > 0) r.marks.push_back(n);
            }
        }
        else if (k == "dspark_cum" || k == "spec_cum") r.cum = std::strtof(v.c_str(), nullptr);
        else if (k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);   // (the server's strata_tune names)
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "rid") r.rid = std::atoll(v.c_str());
        else if (k == "cache_key") r.cache_key = v;
        else if (k == "hold") {
            (void) strata::ds4::s18::parse_hold_spec(v, r.hold_n, r.hold_end);
        } else if (k == "hold_brake") {
            r.hold_brake = std::max(0LL, std::atoll(v.c_str()));
        } else if (k == "ids_bin") {
            if (!read_ids_bin(v, r.ids)) return false;
        }
    }
    return !r.ids.empty() && (!geni || !r.file.empty());
}

int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float conf_min, const std::string& pack, double kv_host_gb = 0.0) {
    g_fatal_dump_model = &m;
    struct FatalDumpGuard {
        ~FatalDumpGuard() { g_fatal_dump_model = nullptr; }
    } fatal_dump_guard_{};
    std::vector<int> eos = parse_ids(eos_list);
    for (const std::string& l : m.info_lines()) std::printf("%s\n", l.c_str());
    if (m.seq_count() > 1)   // (--parallel: n conversations at once, GEN rid=<id>)
        std::printf("READY %lld stop hold holdb multi=%d\n", (long long) m.max_context(), m.seq_count());
    else
        std::printf("READY %lld stop hold\n", (long long) m.max_context());
    std::fflush(stdout);
    std::fprintf(stderr, "maya ds4 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <pictures> <ids>; STOP, QUIT\n");
    Lines in;
    in.start();
    std::string line;
    unsigned long long counter = 0;
    std::vector<Pic> held;   // the pictures the state holds (start, hash, span)
    // (DS4_SERVE_DUMP=<prefix>, tests: request i's logits - the prompt's last row, then every decode step's rows - into
    //  <prefix>.<i>.f32, to compare a request's logits byte for byte across processes and histories)
    const char* dump_prefix = std::getenv("DS4_SERVE_DUMP");
    int n_req = 0;
    std::vector<float> dump_lg;
    std::FILE* dump_f = nullptr;
    auto dump_rows = [&]() {
        if (dump_f != nullptr && m.logits(dump_lg)) std::fwrite(dump_lg.data(), 4, dump_lg.size(), dump_f);
    };
    // STRATA_DS4_RESTORE_TAIL_AUTO (1): the tail point is left out where its cost is measured higher than reading its
    // tokens again; 0: kept on every read that reaches it
    static const bool tail_auto = [] {
        const char* v = std::getenv("STRATA_DS4_RESTORE_TAIL_AUTO");
        return v == nullptr || std::atoi(v) != 0;
    }();
    strata::ds4::TailCost tail_cost;
    SpanCache spans;
    const int img_tok = m.image_token();
    // CONVERSATION SLOTS: a request that does not continue the conversation in the model first sets that one aside
    // (Model::slot_save: its window rings, the compressors' partial groups and every source's compressed KV and index
    // keys), then takes back the kept conversation this prompt does continue (slot_load) - chats, and an agent's side
    // requests, that interleave no longer re-read each other's prompts (70k and 185k tokens alternating: 75-200 s a
    // switch at ~930 tok/s).  STRATA_DS4_SLOT_KEEP=1 turns them on and keeps them across runs, in STRATA_DS4_SLOT_DIR
    // (default <pack>/slots): a slot is a .bin (the state) and a .meta (this model's identity, the conversation's
    // tokens and its size), both written under a temporary name first; a slot whose .meta is missing, foreign or does
    // not match its file, or unused for STRATA_DS4_SLOT_DAYS (7) days, is removed at start.  STRATA_DS4_SLOT_CAP (4) is
    // the conversations kept in RAM; past it the least recently used is written to the folder and read back from there
    // (RAM first, the folder past the cap), and the engine's end writes the ones in RAM to the folder, so the next run
    // reads on from them.  STRATA_DS4_SLOT_GB (16) caps the folder's .bin files: at start, and after every write, the
    // folder's least recently used conversation is removed while they are over it (never the one just written, so a
    // conversation bigger than the cap stays).  STRATA_DS4_SLOT_MIN (1024) is the shortest conversation set aside (a
    // shorter one is read again in about the time its slot would take).  Text only: a conversation that holds pictures
    // is not set aside, and a prompt with pictures takes none back.
    const auto env_num = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
    const bool slot_keep =
        std::getenv("STRATA_DS4_SLOT_KEEP") != nullptr && std::atoi(std::getenv("STRATA_DS4_SLOT_KEEP")) != 0;
    const bool reuse = std::getenv("STRATA_DS4_REUSE") == nullptr || std::atoi(std::getenv("STRATA_DS4_REUSE")) != 0;
    int slot_max = slot_keep ? std::max(0, (int) env_num("STRATA_DS4_SLOT_CAP", 4)) : 0;
    const size_t slot_min = (size_t) std::max(1.0, env_num("STRATA_DS4_SLOT_MIN", 1024));
    const double slot_days = env_num("STRATA_DS4_SLOT_DAYS", 7);
    const uint64_t slot_budget = (uint64_t) (env_num("STRATA_DS4_SLOT_GB", 16) * 1073741824.0);
    if (kv_host_gb <= 0.0) {
        const char* ev = std::getenv("DS4_KV_HOST_GB");
        if (ev == nullptr) ev = std::getenv("STRATA_DS4_KV_HOST_GB");
        if (ev != nullptr) kv_host_gb = std::max(0.0, std::atof(ev));
    }
    const size_t kv_host_min = (size_t) std::max(1.0, env_num("DS4_KV_HOST_MIN", 4096));
    strata::ds4::KvHostCache kv_host_cache;
    if (kv_host_gb > 0.0) {
        const uint64_t avail_r = m.host_ram_avail();
        const uint64_t total_r = m.host_ram_total();
        const uint64_t pinned_r = m.host_pinned_bytes();
        const uint64_t l2_cap = strata::ds4::compute_kv_host_budget_bytes(kv_host_gb, avail_r, total_r, pinned_r);
        if (l2_cap > 0) {
            kv_host_cache.configure(
                l2_cap,
                [&m](void* p, size_t n) { return m.host_pin_buf(p, n); },
                [&m](void* p) { m.host_unpin_buf(p); });
            std::fprintf(stderr,
                         "ds4: host KV L2 pool: %.2f GiB pinned 2 MiB-hugepage cap (req %.1f GiB; avail %.1f / total %.1f GiB, existing pinned %.1f GiB, min %zu tok)\n",
                         (double) l2_cap / 1073741824.0, kv_host_gb,
                         avail_r == ~uint64_t{0} ? 0.0 : (double) avail_r / 1073741824.0,
                         total_r == ~uint64_t{0} ? 0.0 : (double) total_r / 1073741824.0,
                         (double) pinned_r / 1073741824.0, kv_host_min);
        } else {
            std::fprintf(stderr,
                         "ds4: host KV L2 pool: disabled (req %.1f GiB clamped to 0 by RAM/pinned guard: avail %.1f / total %.1f GiB, pinned %.1f GiB)\n",
                         kv_host_gb,
                         avail_r == ~uint64_t{0} ? 0.0 : (double) avail_r / 1073741824.0,
                         total_r == ~uint64_t{0} ? 0.0 : (double) total_r / 1073741824.0,
                         (double) pinned_r / 1073741824.0);
        }
    }
    // Wave S27: Persistent NVMe L3 tier behind RAM L2 (DS4_KV_L3_DIR / DS4_KV_L3_GB / DS4_KV_L3_MIN_TOK).
    strata::ds4::s27::KvL3DiskCache kv_l3_cache;
    strata::ds4::s27::KvL3AsyncWriter kv_l3_writer;
    const size_t kv_l3_min_tok = (size_t) std::max(1.0, env_num("DS4_KV_L3_MIN_TOK", 16384));
    if (kv_host_cache.enabled()) {
        const char* l3_dir_env = std::getenv("DS4_KV_L3_DIR");
        const double l3_gb = env_num("DS4_KV_L3_GB", 64.0);
        if (l3_dir_env != nullptr && l3_dir_env[0] != '\0' && l3_gb > 0.0) {
            const uint64_t l3_cap = (uint64_t) (l3_gb * 1073741824.0);
            size_t loaded_l3 = 0, pruned_l3 = 0;
            if (kv_l3_cache.configure(std::filesystem::path(l3_dir_env), l3_cap, m.slot_identity(),
                                      strata::ds4::s27::KvL3DiskCache::kDefaultFreeFloor, &loaded_l3, &pruned_l3)) {
                kv_l3_writer.start(&kv_l3_cache);
                const auto l3_cfg = kv_l3_cache.config();
                std::fprintf(stderr,
                             "ds4: host KV L3 NVMe pool: %s (%.1f GiB cap, min %zu tok; %zu saved / %.2f GiB phys / %.2f GiB log, %zu slabs, %zu cuts, %zu pruned; odirect=%d threads=%d radix=%d page=%u slab_ram=%zu MiB)\n",
                             l3_dir_env, l3_gb, kv_l3_min_tok, loaded_l3,
                             (double) kv_l3_cache.total_bytes() / 1073741824.0,
                             (double) kv_l3_cache.logical_bytes() / 1073741824.0,
                             kv_l3_cache.slab_count(), kv_l3_cache.cutpoint_count(), pruned_l3,
                             l3_cfg.use_odirect ? 1 : 0, l3_cfg.read_threads,
                             l3_cfg.radix_enabled ? 1 : 0, kv_l3_cache.effective_page_tokens(),
                             (size_t) (l3_cfg.slab_cache_bytes >> 20));
            } else {
                std::fprintf(stderr, "ds4: host KV L3 NVMe pool: failed to open %s (disabled)\n", l3_dir_env);
            }
        }
    }
    const auto to_slot_pics = [](const std::vector<Pic>& pv) {
        std::vector<strata::ds4::SlotPic> out;
        out.reserve(pv.size());
        for (const Pic& q : pv) {
            out.push_back({q.start, (int64_t) q.len, q.hash, q.hash_kind, 0u});
        }
        return out;
    };
    const auto kv_host_put = [&](bool cur_closed, long long cur_rid) {
        if (!kv_host_cache.enabled() || cur_closed) return;
        const std::vector<int32_t>& t = m.tokens();
        if (t.size() < kv_host_min) return;
        const auto sp = to_slot_pics(held);
        if (kv_host_cache.has_exact(t, sp, (int64_t) cur_rid)) return;
        const size_t need = m.slot_bytes(-1, sp.size());
        strata::ds4::KvHostCache::ScopedSupersede sup_guard(kv_host_cache, t, sp);
        strata::ds4::PinnedHugeBuf buf;
        if (!kv_host_cache.acquire_buf(need, buf)) return;
        const double tp0 = now_ms();
        std::string e;
        const uint64_t saved = m.slot_save_buf(buf.ptr, buf.cap, sp, e, -1, /*mark_held=*/slot_max <= 0);
        if (saved == 0) {
            kv_host_cache.recycle_buf(std::move(buf));
            if (e != "it is already set aside")
                std::fprintf(stderr, "ds4: host KV L2 save failed (%s)\n", e.c_str());
            return;
        }
        const double ms = now_ms() - tp0;
        const bool was_pinned = buf.pinned;
        if (kv_l3_cache.enabled() && t.size() >= kv_l3_min_tok && !kv_l3_cache.has_exact(t, sp)) {
            (void) kv_l3_writer.enqueue(t, sp, m.check_positions(), buf.ptr, saved);
        }
        kv_host_cache.commit(t, sp, m.check_positions(), std::move(buf), saved, false, (int64_t) cur_rid);
        std::fprintf(stderr,
                     "ds4: host KV L2 parked %zu tok (%zu pics, %.1f MB in %.1f ms, %.1f GB/s, %s); %zu entries (%.2f/%.2f GiB)\n",
                     t.size(), sp.size(), (double) saved / 1e6, ms,
                     ms > 0.0 ? ((double) saved / 1e9) / (ms / 1e3) : 0.0,
                     was_pinned ? "pinned-2M" : "pageable",
                     kv_host_cache.entry_count(),
                     (double) kv_host_cache.live_alloc_bytes() / 1073741824.0,
                     (double) kv_host_cache.budget_bytes() / 1073741824.0);
    };
    const auto kv_host_take = [&](const std::vector<int>& prompt, const std::vector<Pic>& prompt_pics,
                                  size_t floor, bool& whole, std::vector<strata::ds4::SlotPic>& restored_pics,
                                  const std::vector<int>* active_seqs, long long rid) -> size_t {
        whole = false;
        restored_pics.clear();
        if (!kv_host_cache.enabled() || prompt.size() < 2) return 0;
        const auto pp = to_slot_pics(prompt_pics);
        size_t len = 0;
        const size_t best = kv_host_cache.pick(prompt, pp, floor, len);
        size_t l3_len = 0, l3_whole_len = 0;
        uint64_t l3_bytes = 0;
        const size_t l3_best = kv_l3_cache.enabled()
                                   ? kv_l3_cache.pick(prompt, pp, floor, l3_len, &l3_bytes, &l3_whole_len)
                                   : SIZE_MAX;
        if (l3_best != SIZE_MAX && l3_len > len && l3_len > floor) {
            strata::ds4::PinnedHugeBuf buf;
            if (kv_host_cache.acquire_buf((size_t) l3_bytes, buf)) {
                const double tr0 = now_ms();
                uint64_t got_b = 0;
                size_t got_w = 0;
                strata::ds4::s27::KvL3LoadInfo l3_info;
                if (kv_l3_cache.load_into(l3_best, buf.ptr, buf.cap, got_b, got_w, &l3_info)) {
                    std::string e;
                    if (m.slot_load_pics(buf.ptr, (size_t) got_b, (int64_t) got_w, restored_pics, e, active_seqs)) {
                        if (l3_len < got_w && !(m.restore((int64_t) l3_len) && (size_t) m.pos() == l3_len)) {
                            std::fprintf(stderr, "ds4: host KV L3 rewind to %zu of %zu failed - reading prompt again\n",
                                         l3_len, got_w);
                            m.reset();
                            restored_pics.clear();
                            kv_host_cache.recycle_buf(std::move(buf));
                            return 0;
                        }
                        const double ms = now_ms() - tr0;
                        whole = (l3_len == got_w);
                        const bool was_pinned = buf.pinned;
                        // Promote loaded NVMe L3 slot into RAM L2 for future turns!
                        kv_host_cache.commit(m.tokens(), restored_pics, m.check_positions(), std::move(buf), got_b,
                                             false, (int64_t) rid);
                        std::fprintf(stderr,
                                     "ds4: host KV L3 NVMe restored %zu/%zu tok (%zu pics, %.1f MB in %.1f ms, %.1f GB/s, %s, %s/%s, slabs=%zu/%zu ram/nvme); %zu new tok\n",
                                     l3_len, got_w, restored_pics.size(), (double) got_b / 1e6, ms,
                                     ms > 0.0 ? ((double) got_b / 1e9) / (ms / 1e3) : 0.0,
                                     was_pinned ? "pinned-2M" : "pageable",
                                     l3_info.used_odirect ? "O_DIRECT" : "buffered",
                                     l3_info.is_cutpoint ? "radix-cut" : (l3_info.is_radix ? "radix" : "mono"),
                                     l3_info.slab_ram_hits, l3_info.slab_disk_reads,
                                     prompt.size() - l3_len);
                        return l3_len;
                    }
                    std::fprintf(stderr, "ds4: host KV L3 restore failed (%s)\n", e.c_str());
                }
                kv_host_cache.recycle_buf(std::move(buf));
            }
        }
        if (best == SIZE_MAX) return 0;
        const auto& ent = kv_host_cache.entry(best);
        const size_t whole_len = ent.tokens.size();
        const uint64_t used_b = ent.used_bytes;
        const bool was_pinned = ent.buf.pinned;
        const double tr0 = now_ms();
        std::string e;
        if (!m.slot_load_pics(ent.buf.ptr, (size_t) used_b, (int64_t) whole_len, restored_pics, e, active_seqs)) {
            std::fprintf(stderr, "ds4: host KV L2 restore failed (%s) - dropping entry\n", e.c_str());
            kv_host_cache.drop(best);
            return 0;
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            std::fprintf(stderr, "ds4: host KV L2 rewind to %zu of %zu failed - reading prompt again\n", len, whole_len);
            m.reset();
            restored_pics.clear();
            return 0;
        }
        const double ms = now_ms() - tr0;
        whole = (len == whole_len);
        kv_host_cache.mark_outdated(best, (int64_t) rid);
        std::fprintf(stderr,
                     "ds4: host KV L2 restored %zu/%zu tok (%zu pics, %.1f MB in %.1f ms, %.1f GB/s, %s); %zu new tok\n",
                     len, whole_len, restored_pics.size(), (double) used_b / 1e6, ms,
                     ms > 0.0 ? ((double) used_b / 1e9) / (ms / 1e3) : 0.0,
                     was_pinned ? "pinned-2M" : "pageable", prompt.size() - len);
        return len;
    };
    namespace fs = std::filesystem;
    std::filesystem::path slot_dir;
    struct Slot {
        std::vector<int32_t> tokens;
        std::string path;                            // empty: the state is in data (RAM)
        uint64_t bytes = 0, used = 0;
        std::shared_ptr<std::vector<uint8_t>> data;   // the RAM slot's bytes (null: a file slot)
        std::vector<int64_t> cks;                     // the positions short of its end it can be taken back at
        std::vector<strata::ds4::slotmeta::Pic> pics; // #12306 DS4META3: pictures held in this slot
        bool closed = false;                          // closed session: evicted before active sessions under pressure
        bool stale = false;                           // outdated turn restored onto GPU: evicted before active sessions
    };
    const auto slot_evict_before = [](const Slot& a, const Slot& b) -> bool {
        const int ta = a.closed ? 0 : (a.stale ? 1 : 2);
        const int tb = b.closed ? 0 : (b.stale ? 1 : 2);
        return ta != tb ? (ta < tb) : (a.used < b.used);
    };
    std::vector<Slot> slots;
    uint64_t slot_clock = 0, slot_seq = 0;
    const std::string slot_identity = m.slot_identity();
    const auto note = [&](const std::string& msg) {
        std::fprintf(stderr, "ds4 slots: %s\n", msg.c_str());
        std::printf("NOTE sessions: %s\n", msg.c_str());
        std::fflush(stdout);
    };
    const auto gb = [](uint64_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f GB", (double) b / 1e9);
        return std::string(s);
    };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    const auto to_meta_pics = [](const std::vector<Pic>& pv) -> std::vector<strata::ds4::slotmeta::Pic> {
        std::vector<strata::ds4::slotmeta::Pic> out;
        out.reserve(pv.size());
        for (const Pic& q : pv)
            if (q.start >= 0 && q.len > 0) out.push_back({q.start, q.hash, (uint64_t) q.len});
        return out;
    };
    const auto meta_write = [&](const std::string& path, const std::vector<int32_t>& toks, uint64_t bytes,
                                const std::vector<int64_t>& cks,
                                const std::vector<strata::ds4::slotmeta::Pic>& spics = {}) -> bool {
        return strata::ds4::slotmeta::write(path, slot_identity, toks, bytes, cks, spics);
    };
    // a .meta of this model -> its tokens and the slot's size (false: foreign, damaged or not this model's)
    const auto meta_read = [&](const std::string& path, std::vector<int32_t>& toks, uint64_t& bytes,
                               std::vector<int64_t>& cks,
                               std::vector<strata::ds4::slotmeta::Pic>* spics = nullptr) -> bool {
        return strata::ds4::slotmeta::read(path, slot_identity, m.max_context(), toks, bytes, cks, spics);
    };
    const auto slot_age_days = [](const std::string& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return 1e9;
        return std::chrono::duration<double>(fs::file_time_type::clock::now() - t).count() / 86400.0;
    };
    const auto slot_drop = [&](size_t i) {
        if (slots[i].data)   // a RAM slot: its buffer simply dies
            slots[i].data.reset();
        else {
            std::error_code ec;
            std::filesystem::remove(slots[i].path, ec);
            std::filesystem::remove(meta_of(slots[i].path), ec);
        }
        slots.erase(slots.begin() + (long) i);
    };
    const auto slot_count = [&](int& ram, int& disk) {
        ram = disk = 0;
        for (const Slot& s : slots) (s.data ? ram : disk) += 1;
    };
    // the folder's conversations (their .bin; a .meta beside each is a few KB: identity and tokens)
    const auto slot_folder_bytes = [&]() {
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                const uint64_t bytes = (uint64_t) std::filesystem::file_size(de.path(), ec);
                if (!ec) total += bytes;
            }
        }
        return total;
    };
    // the folder over STRATA_DS4_SLOT_GB: its least recently used conversation goes first, and never `keep` (the one just
    // written), so a conversation bigger than the cap stays
    const auto slot_trim = [&](const std::string& keep) {
        const uint64_t before = slot_folder_bytes();
        size_t dropped = 0;
        while (slot_folder_bytes() > slot_budget) {
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (!slots[i].data && slots[i].path != keep &&
                    (lru == SIZE_MAX || slot_evict_before(slots[i], slots[lru])))
                    lru = i;
            if (lru == SIZE_MAX) break;
            slot_drop(lru);
            ++dropped;
        }
        if (dropped > 0) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "the folder held %s (over STRATA_DS4_SLOT_GB, %s): %zu least recently used "
                          "conversation(s) removed, %s left", gb(before).c_str(), gb(slot_budget).c_str(), dropped,
                          gb(slot_folder_bytes()).c_str());
            note(msg);
        }
    };
    // a RAM slot into the folder (its bytes, then its .meta); false: not written (its bytes go, then)
    const auto slot_write_file = [&](Slot& s) -> bool {
        std::error_code ec;
        const auto space = std::filesystem::space(slot_dir, ec);
        if (!ec && space.available < ((uint64_t) 8 << 30)) {   // (8 GB free, the GLM engine's guard)
            std::fprintf(stderr, "ds4 slots: under 8 GB free in %s - the conversation is not written\n",
                         slot_dir.string().c_str());
            return false;
        }
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string path =
            (slot_dir / ("slot-" + std::to_string(stamp) + "-" + std::to_string(++slot_seq) + ".bin")).string();
        {
            std::ofstream f(path + ".tmp", std::ios::binary | std::ios::trunc);
            f.write((const char*) s.data->data(), (std::streamsize) s.data->size());
            f.flush();
            if (!f) {
                std::filesystem::remove(path + ".tmp", ec);
                std::fprintf(stderr, "ds4 slots: writing %s.tmp failed (disk full?)\n", path.c_str());
                return false;
            }
        }
        fs::rename(path + ".tmp", path, ec);
        if (ec || !meta_write(meta_of(path), s.tokens, s.data->size(), s.cks, s.pics)) {
            std::filesystem::remove(path + ".tmp", ec);
            std::filesystem::remove(path, ec);
            std::fprintf(stderr, "ds4 slots: writing %s failed\n", path.c_str());
            return false;
        }
        s.path = path;
        s.bytes = s.data->size();
        s.data.reset();
        slot_trim(path);   // (the folder over its cap: the least recently used conversation goes, not this one)
        return true;
    };
    // the conversation in the model into a slot (the state is lost otherwise: another one takes the model)
    const auto slot_put = [&](const char* why) {
        if (slot_max <= 0) return;
        const std::vector<int32_t>& t = m.tokens();
        if (t.size() < slot_min) return;   // (a fresh engine's 0-token state is no conversation: nothing to set aside)
        const auto t0 = std::chrono::steady_clock::now();
        auto buf = std::make_shared<std::vector<uint8_t>>();
        std::string e;
        const uint64_t bytes = m.slot_save(*buf, e);   // (a state unchanged since it was taken refuses here: nothing
        if (bytes == 0) {                             // changes, its slot stays)
            if (e == "it is already set aside") {
                for (Slot& sl : slots) {
                    if (sl.tokens == t) {
                        sl.stale = false;
                        sl.closed = false;
                        sl.used = ++slot_clock;
                    }
                }
            } else {
                std::fprintf(stderr, "ds4 slots: setting the conversation aside failed (%s) - it is read from token 0 "
                                     "when it comes back\n", e.c_str());
            }
            return;
        }
        const auto spics = to_meta_pics(held);
        auto meta_pics_agree = [](const std::vector<strata::ds4::slotmeta::Pic>& a,
                                  const std::vector<strata::ds4::slotmeta::Pic>& b, size_t n) {
            auto has = [](const std::vector<strata::ds4::slotmeta::Pic>& v, const strata::ds4::slotmeta::Pic& q) {
                for (const auto& x : v) if (x.start == q.start && x.hash == q.hash) return true;
                return false;
            };
            for (const auto& q : a) if (q.start >= 0 && (size_t) q.start < n && !has(b, q)) return false;
            for (const auto& q : b) if (q.start >= 0 && (size_t) q.start < n && !has(a, q)) return false;
            return true;
        };
        for (size_t i = slots.size(); i-- > 0;)   // an earlier state of this conversation is superseded
            if (slots[i].tokens.size() <= t.size() && std::equal(slots[i].tokens.begin(), slots[i].tokens.end(), t.begin()) &&
                meta_pics_agree(slots[i].pics, spics, slots[i].tokens.size()))
                slot_drop(i);
        slots.push_back({t, "", bytes, ++slot_clock, nullptr, m.check_positions(), spics, false, false});
        slots.back().data = buf;
        while (true) {   // past the cap: the least recently used conversation in RAM to the folder, or gone
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            if (ram <= slot_max) break;
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].data &&
                    (lru == SIZE_MAX || slot_evict_before(slots[i], slots[lru])))
                    lru = i;
            if (lru == SIZE_MAX) break;
            if (!slot_write_file(slots[lru])) slot_drop(lru);
        }
        int ram = 0, disk = 0;
        slot_count(ram, disk);
        char msg[256];
        std::snprintf(msg, sizeof msg, "saved a %zu-token conversation%s (%s in RAM in %.1f s); %d in RAM, %d in %s",
                      t.size(), why, gb(bytes).c_str(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ram, disk,
                      slot_dir.string().c_str());
        note(msg);
    };
    // the kept conversation this prompt shares the most of - past `floor` tokens, what the model itself can go back
    // to - back in the model: the tokens it covers (0: none).  A conversation the prompt continues whole comes back
    // whole (`whole`); one it leaves part way - a retried prompt, a history the client renders again without the
    // earlier reasoning - comes back at its latest checkpoint the prompt still agrees with (the end of a prompt, the
    // position before it, the anchor where its run of continued prompts began).
    const auto slot_take = [&](const std::vector<int>& prompt, const std::vector<Pic>& prompt_pics, size_t floor,
                               bool& whole, std::vector<Pic>& restored_pics) -> size_t {
        whole = false;
        restored_pics.clear();
        if (slot_max <= 0 || prompt.size() < 2) return 0;
        const auto pp = to_meta_pics(prompt_pics);
        std::vector<strata::ds4::slotmeta::Cand> cands;
        for (const Slot& sl : slots) cands.push_back({&sl.tokens, &sl.cks, &sl.pics});
        size_t len = 0;
        const size_t best = strata::ds4::slotmeta::pick(cands, prompt, floor, &len, pp);
        if (best == SIZE_MAX) return 0;
        const size_t whole_len = slots[best].tokens.size();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ram = slots[best].data != nullptr;
        std::string e;
        bool back = false;
        if (ram) back = m.slot_load(slots[best].data->data(), slots[best].data->size(), (int64_t) whole_len, e);
        else {
            std::ifstream f(slots[best].path, std::ios::binary);
            std::vector<uint8_t> file;
            if (f) {
                f.seekg(0, std::ios::end);
                const std::streamoff n = f.tellg();
                f.seekg(0, std::ios::beg);
                if (n > 0) {
                    file.resize((size_t) n);
                    if (f.read((char*) file.data(), n))
                        back = m.slot_load(file.data(), file.size(), (int64_t) whole_len, e);
                    else e = "reading " + slots[best].path + " failed";
                } else e = slots[best].path + " is empty";
            } else e = "cannot read " + slots[best].path;
        }
        if (!back) {
            note("taking a conversation back failed (" + (e.empty() ? std::string("it did not load") : e) +
                 ") - reading its prompt again");
            slot_drop(best);
            return 0;
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            note("going back to token " + std::to_string(len) + " of a kept conversation failed - reading its prompt again");
            m.reset();
            return 0;
        }
        whole = len == whole_len;
        for (const auto& sp : slots[best].pics) {
            if (sp.start >= 0 && sp.len > 0 && (size_t) sp.start + (size_t) sp.len <= len) {
                Pic hp;
                hp.start = sp.start;
                hp.len = (size_t) sp.len;
                hp.hash = sp.hash;
                restored_pics.push_back(std::move(hp));
            }
        }
        slots[best].used = ++slot_clock;
        slots[best].closed = false;
        slots[best].stale = true;
        if (!ram) {   // its age counts from its last use (a file slot's only)
            std::error_code ec;
            fs::last_write_time(meta_of(slots[best].path), fs::file_time_type::clock::now(), ec);
        }
        char msg[256];
        std::string part;
        if (!whole) part = " at token " + std::to_string(len) + " of " + std::to_string(whole_len);
        std::snprintf(msg, sizeof msg, "took back a %zu-token conversation%s from %s (%.1f s); %zu new tokens to read",
                      len, part.c_str(), ram ? "RAM" : "the folder",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      prompt.size() - len);
        note(msg);
        return len;
    };
    // SHARED STARTS (#607): the state at the end of a system prompt and its tools (the shared start of a prompt read from
    // token 0) is also kept apart from its conversation, in RAM, so a NEW conversation behind the same start - after an
    // unrelated one, with or without STRATA_DS4_SLOT_KEEP - takes it back and reads only the rest.  It is the state the read
    // itself keeps at that point (a whole read up to it).  STRATA_DS4_PREFIX_KEEP (2) starts at most, the least recently
    // used giving way, STRATA_DS4_PREFIX_GB (2) their bytes at most, STRATA_DS4_PREFIX_MIN (1024) the shortest start kept;
    // STRATA_DS4_PREFIX_KEEP=0: none.  Starts with pictures are not kept.
    struct Prefix {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> data;
        uint64_t used = 0;
    };
    std::vector<Prefix> prefixes;
    uint64_t prefix_clock = 0;
    const int prefix_max = m.marks_cap() > 0 ? std::max(0, (int) env_num("STRATA_DS4_PREFIX_KEEP", 2)) : 0;
    const uint64_t prefix_budget = (uint64_t) (std::max(0.0, env_num("STRATA_DS4_PREFIX_GB", 2)) * 1073741824.0);
    const size_t prefix_min = (size_t) std::max(1.0, env_num("STRATA_DS4_PREFIX_MIN", 1024));
    // the longest kept start the prompt begins with, past `floor` tokens and short of its last token (none: -1)
    const auto prefix_find = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor) -> int {
        int best = -1;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const auto& t = prefixes[i].tokens;
            if (t.size() <= floor || t.size() + 1 > prompt.size() ||
                (best >= 0 && t.size() <= prefixes[(size_t) best].tokens.size()))
                continue;
            if (!std::equal(t.begin(), t.end(), prompt.begin())) continue;
            bool pic = false;   // (a picture inside the start: its KV needs that picture - none is kept)
            for (const Pic& q : want) pic = pic || (size_t) q.start < t.size();
            if (!pic) best = (int) i;
        }
        return best;
    };
    // the state as the read keeps it at a shared start: kept apart (a copy of it), unless it already is
    // (at > 0: the state as it stood at that restore point of the read, which went on past it - no stop at the start)
    const auto prefix_keep = [&](size_t at = 0) {
        const std::vector<int32_t> t = at > 0 ? std::vector<int32_t>(m.tokens().begin(), m.tokens().begin() + (long) at)
                                              : m.tokens();
        if (prefix_max <= 0 || t.size() < prefix_min) return;
        for (Prefix& p : prefixes)
            if (p.tokens == t) {
                p.used = ++prefix_clock;
                return;
            }
        const auto t0 = std::chrono::steady_clock::now();
        Prefix p;
        std::string e;
        const uint64_t bytes = m.slot_save(p.data, e, at > 0 ? (int64_t) at : -1);
        if (bytes == 0) {
            std::fprintf(stderr, "ds4: keeping the shared start failed (%s)\n", e.c_str());
            return;
        }
        if (bytes > prefix_budget) return;
        p.tokens = t;
        p.used = ++prefix_clock;
        prefixes.push_back(std::move(p));
        uint64_t total = 0;
        for (const Prefix& x : prefixes) total += x.data.size();
        while (prefixes.size() > 1 && ((int) prefixes.size() > prefix_max || total > prefix_budget)) {
            size_t lru = 0;
            for (size_t i = 1; i < prefixes.size(); ++i)
                if (prefixes[i].used < prefixes[lru].used) lru = i;
            total -= prefixes[lru].data.size();
            prefixes.erase(prefixes.begin() + (long) lru);
        }
        std::fprintf(stderr, "ds4: kept a %zu-token shared start (%s in RAM in %.2f s); %zu kept, %s\n", t.size(),
                     gb(bytes).c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     prefixes.size(), gb(total).c_str());
    };
    // kept start i back in the model (false: it did not load - the state is reset, and the start is dropped)
    const auto prefix_take = [&](int i) -> bool {
        Prefix& p = prefixes[(size_t) i];
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        if (!m.slot_load(p.data.data(), p.data.size(), (int64_t) p.tokens.size(), e) ||
            (size_t) m.pos() != p.tokens.size()) {
            std::fprintf(stderr, "ds4: taking a shared start back failed (%s) - reading it again\n", e.c_str());
            prefixes.erase(prefixes.begin() + i);
            m.reset();
            return false;
        }
        p.used = ++prefix_clock;
        std::fprintf(stderr, "ds4: took back a %zu-token shared start (%.2f s)\n", p.tokens.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    };
    if (slot_max > 0) {
        slot_dir = std::getenv("STRATA_DS4_SLOT_DIR") ? std::filesystem::path(std::getenv("STRATA_DS4_SLOT_DIR"))
                                                      : std::filesystem::path(pack) / "slots";
        std::error_code ec;
        std::filesystem::create_directories(slot_dir, ec);
        if (!std::filesystem::is_directory(slot_dir, ec)) {
            std::fprintf(stderr, "ds4 slots: %s is not writable - conversations are not set aside\n",
                         slot_dir.string().c_str());
            slot_max = 0;
        } else {
            struct Found {
                std::string bin;
                std::vector<int32_t> toks;
                uint64_t bytes;
                std::vector<int64_t> cks;
                std::vector<strata::ds4::slotmeta::Pic> pics;
                fs::file_time_type t;
            };
            std::vector<Found> found;
            size_t refused = 0;
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a previous run's slots
                const std::string fn = de.path().filename().string(), p = de.path().string();
                if (fn.rfind("slot-", 0) != 0) continue;
                const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
                const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
                if (!is_bin && !is_meta) {   // a .tmp an interrupted write left
                    std::filesystem::remove(de.path(), ec);
                    continue;
                }
                if (!is_meta) continue;      // a .bin is judged by its .meta
                const std::string bin = p.substr(0, p.size() - 5) + ".bin";
                Found fd{bin, {}, 0, {}, {}, fs::last_write_time(de.path(), ec)};
                const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
                if (meta_read(p, fd.toks, fd.bytes, fd.cks, &fd.pics) && have == fd.bytes && fd.bytes > 0 && slot_age_days(p) <= slot_days)
                    found.push_back(std::move(fd));
                else {
                    ++refused;
                    std::filesystem::remove(p, ec);
                    std::filesystem::remove(bin, ec);
                }
            }
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a .bin without its .meta
                const std::string p = de.path().string(), fn = de.path().filename().string();
                if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
                    !fs::exists(meta_of(p), ec))
                    std::filesystem::remove(de.path(), ec);
            }
            std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
            uint64_t total = 0;
            for (auto& fd : found) {
                total += fd.bytes;
                slots.push_back({std::move(fd.toks), fd.bin, fd.bytes, ++slot_clock, nullptr, std::move(fd.cks), std::move(fd.pics), false, false});
            }
            std::string msg = "folder " + slot_dir.string() + ": " + std::to_string(slots.size()) +
                              " conversation(s) kept from earlier runs (" + gb(total) + ")";
            if (refused) msg += ", " + std::to_string(refused) + " not this model's or incomplete - removed";
            note(msg);
            slot_trim("");   // (the folder over STRATA_DS4_SLOT_GB: the least recently used conversation goes first)
        }
    }
    if (slot_max > 0 || kv_l3_cache.enabled()) {
#if !defined(_WIN32)
        // (the server ends the engine with QUIT and waits for it; a SIGTERM to the whole process group - systemd
        // stopping a service, a supervisor killing the server's group - must not end it mid-write, and a server that
        // is already gone must not end it with SIGPIPE when it writes its last lines)
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
#endif
    }
    // WP-8's option (1): the post-prompt cache settle runs in the gaps between requests and gives way the moment one arrives
    // (DS4_SETTLE_IDLE=0 turns it off).  An agent's turn ends, its tool runs, and the swaps the next answer wants go in during
    // that idle - which is what the 800 ms prompt-side budget cannot do for a run that has no next request.
    std::atomic<bool> settle_cancel{false};
    std::thread settle_th;
    const bool settle_idle_on = [] {
        const char* v = std::getenv("DS4_SETTLE_IDLE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const auto settle_stop = [&] {
        if (!settle_th.joinable()) return;
        settle_cancel.store(true, std::memory_order_release);
        settle_th.join();
    };
    const auto settle_start = [&] {
        if (!settle_idle_on || settle_th.joinable()) return;
        settle_cancel.store(false, std::memory_order_release);
        settle_th = std::thread([&m, &settle_cancel] { m.settle_idle(settle_cancel); });
    };
    // STAT for the Monitor over a decode so far (from t1, the counters s_dec and the storage's io_dec then): the GLM
    // engine's keys (speed, the VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB
    // a token the storage read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
    const auto stat_text = [&](double t1, const strata::ds4::Stats& s_dec, long long io_dec, long long produced,
                               long long d_off, long long d_acc) -> std::string {
        const strata::ds4::Stats& s = m.stats();
        const double ms = now_ms() - t1;
        const double fed = (double) std::max<int64_t>(1, s.tokens - s_dec.tokens);
        const double ex = (double) (s.experts - s_dec.experts), cx = (double) (s.cpu_experts - s_dec.cpu_experts),
                     sx = (double) (s.stream_experts - s_dec.stream_experts);
        std::string out = "STAT";
        char b[160];
        std::snprintf(b, sizeof b, " tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f ram=%.3f promo=%.3f engram_ms=%.3f",
                      ms > 0 ? 1000.0 * (double) produced / ms : 0.0, produced > 0 ? ms / (double) produced : 0.0,
                      ex > 0 ? 1.0 - (cx + sx) / ex : 1.0, cx / fed, (double) (s.ram_experts - s_dec.ram_experts) / fed,
                      (double) (s.swaps - s_dec.swaps) / fed, (s.engram_ms - s_dec.engram_ms) / fed);
        out += b;
        if (sx > 0) {   // (the PCIe lane: experts a token streamed to the GPU)
            std::snprintf(b, sizeof b, " pcie=%.3f", sx / fed);
            out += b;
        }
        const long long io = io_read_bytes();
        if (io >= 0 && io_dec >= 0) {
            std::snprintf(b, sizeof b, " disk_mb=%.3f", (double) (io - io_dec) / 1e6 / fed);
            out += b;
        }
        if (d_off > 0) {
            std::snprintf(b, sizeof b, " drafts=%.3f", (double) d_acc / (double) d_off);
            out += b;
        }
        if (s.skipped > s_dec.skipped) {   // (STRATA_DS4_DISK_SKIP_W: experts left out a token)
            std::snprintf(b, sizeof b, " skipped=%.3f", (double) (s.skipped - s_dec.skipped) / fed);
            out += b;
        }
        if (s.skip_on >= 0) {   // (... _AUTO: skipping now)
            std::snprintf(b, sizeof b, " skip_on=%d", s.skip_on);
            out += b;
        }
        return out;
    };
    // a request's prompt into the bound conversation (one conversation's requests and --parallel's alike): its
    // pictures read, the state it continues reused (in place, a checkpoint, or a kept conversation), the rest read.
    // Its lines carry `tag` (" <rid>" with --parallel), stop_now() is its STOP; false: it ended here (its ERR or
    // DONE written)
    struct Prompt {
        double t0 = 0;
        size_t from = 0;         // the tokens the state already held
        size_t done = 0;         // the prompt's tokens in the state so far
        size_t next_pp = 0;      // (the next PP line's)
        bool continued = false;  // (the conversation goes on - its anchor stays)
        std::vector<Pic> pics;
        std::vector<strata::ds4::Image> imgs;    // per-Act encoded spans (re-bound per piece; fixes CUA GENI HOL freeze)
        std::vector<strata::ds4::MarkAt> cuts;   // the restore points the read stops at (ds4_marks.hpp)
        size_t next_cut = 0;                     // (the next of them)
        int64_t tail_at = -1;                    // (the tail point the read keeps, TailCost)
        double ms_main = 0.0, ms_tail = 0.0;
    };
    // a request's prompt in three steps (Project Maya #587): prompt_begin (its pictures read, the state it continues
    // reused - in place, a checkpoint, or a kept conversation), prompt_piece (the next tokens of the rest read: one
    // conversation reads it in one piece, --parallel with STRATA_DS4_READ_PIECES a piece at a time with the other
    // conversations' tokens between) and prompt_end (the state's checkpoints)
    static const bool prefix_share_on = [] {
        const char* e = std::getenv("DS4_PREFIX_SHARE");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_SHARE");
        if (e == nullptr) e = std::getenv("MAYA_DS4_PREFIX_SHARE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool prefix_inflight_on = [] {
        const char* e = std::getenv("DS4_PREFIX_INFLIGHT");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_INFLIGHT");
        if (e != nullptr) return std::atoi(e) != 0;
        return prefix_share_on;
    }();
    static const size_t prefix_inflight_min = [] {
        const char* e = std::getenv("DS4_PREFIX_INFLIGHT_MIN");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_INFLIGHT_MIN");
        const long long v = e != nullptr ? std::atoll(e) : 1024LL;
        return (size_t) std::max<long long>(16LL, v);
    }();
    const auto prompt_begin = [&](Req& r, bool geni, const std::string& tag, Prompt& P,
                                  const std::vector<std::vector<Pic>>* all_held = nullptr,
                                  const std::vector<int>* active_seqs = nullptr,
                                  bool cur_closed = false, long long cur_rid = -1) -> bool {
        const double t0 = now_ms();
        P.t0 = t0;
        std::vector<Pic>& pics = P.pics;
        pics.clear();
        {
            std::string e;
            if (geni && img_tok < 0) e = "this engine has no vision tower, so it cannot read pictures";
            else if (geni && read_pics(r.file, pics, e)) {
                for (Pic& q : pics) {
                    [](auto& qp) {
                        if constexpr (requires { qp.rgb_path; }) {
                            if (!qp.rgb_path.empty()) qp.hash_kind = 1u;
                        }
                    }(q);
                    if (q.start < 0 || (size_t) q.start >= r.ids.size() || r.ids[(size_t) q.start] != img_tok)
                        e = "a picture's span does not start at an image token of the prompt";
                }
            }
            if (!e.empty()) {
                std::printf("ERR%s %s\n", tag.c_str(), e.c_str());
                std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
                std::fflush(stdout);
                return false;
            }
        }
        // Refuse over-context prompts before touching/resetting state (Project Maya #2088);
        // compare without signed overflow and emit DONE so strict waiters never hang.
        if (std::max(0LL, r.max_new) > (long long) m.max_context() - (long long) r.ids.size()) {
            std::printf("ERR%s the prompt (%zu tokens) and max_new %lld are more than the context %lld\n",
                        tag.c_str(), r.ids.size(), r.max_new, (long long) m.max_context());
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            std::fflush(stdout);
            return false;
        }
        if (!reuse) {   // (STRATA_DS4_REUSE=0, for A/Bs and tests: every request is a fresh read of its whole prompt)
            m.reset();
            held.clear();
        }
        const auto& st = m.tokens();
        const size_t n_state = st.size();
        size_t c = 0;
        while (c < n_state && c < r.ids.size() && st[c] == r.ids[c]) ++c;
        // the same tokens with another picture (or none) do not share the state from that picture's span on
        auto same = [](const std::vector<Pic>& v, const Pic& q) {
            for (const Pic& x : v)
                if (x.start == q.start && x.hash == q.hash && x.hash_kind == q.hash_kind) return true;
            return false;
        };
        for (const Pic& q : pics)
            if ((size_t) q.start < c && !same(held, q)) c = (size_t) q.start;
        for (const Pic& q : held)
            if ((size_t) q.start < c && !same(pics, q)) c = (size_t) q.start;
        size_t from = 0;
        bool took = false, continued = false, restored_with_pics = false;
        bool l2_parked = false;
        auto park_current_l2 = [&]() {
            if (l2_parked || n_state == 0) return;
            l2_parked = true;
            kv_host_put(cur_closed, cur_rid);
        };
        auto find_seq_clone = [&](size_t floor_reuse, int& out_src, int64_t& out_len) {
            out_src = -1;
            out_len = 0;
            if (!prefix_share_on || !reuse || !pics.empty() || m.seq_count() <= 1 || r.ids.size() <= 1) return;
            for (int s = 0; s < m.seq_count(); ++s) {
                if (s == m.seq_bound()) continue;
                if (all_held != nullptr && (size_t) s < all_held->size() && !(*all_held)[(size_t) s].empty()) continue;
                const auto& ot = m.seq_tokens(s);
                size_t k = 0;
                while (k < ot.size() && k < r.ids.size() - 1 && ot[k] == r.ids[k]) ++k;
                if (k <= floor_reuse || k < 16) continue;
                const int64_t cl = m.seq_clonable_prefix(s, (int64_t) k);
                if (cl > (int64_t) floor_reuse && cl > out_len) {
                    out_src = s;
                    out_len = cl;
                }
            }
        };
        auto exec_seq_clone = [&](int clone_src, int64_t clone_len) -> int64_t {
            if (clone_src < 0 || clone_len <= 0) return 0;
            park_current_l2();
            if (n_state > 0) slot_put("");
            std::string clone_err;
            const double tc0 = now_ms();
            const int64_t cloned = m.seq_copy_prefix(clone_src, clone_len, clone_err);
            if (cloned > 0) {
                static int clone_logs = 0;
                if (clone_logs < 16) {
                    ++clone_logs;
                    std::fprintf(stderr,
                                 "ds4: prefix share (DS4_PREFIX_SHARE=1): cloned %lld tok from seq %d -> seq %d in %.2f ms\n",
                                 (long long) cloned, clone_src, m.seq_bound(), now_ms() - tc0);
                }
            } else if (!clone_err.empty()) {
                std::fprintf(stderr, "ds4: prefix share fallback (%s)\n", clone_err.c_str());
            }
            return cloned;
        };
        auto try_seq_clone = [&](size_t floor_reuse) -> int64_t {
            int clone_src = -1;
            int64_t clone_len = 0;
            find_seq_clone(floor_reuse, clone_src, clone_len);
            return exec_seq_clone(clone_src, clone_len);
        };
        const bool has_l2 = slot_max > 0 || kv_host_cache.enabled();
        // the conversation continues, reused in place - a conversation has to be in the model first: a fresh engine
        // (the start of a run, so every restart) holds 0 tokens, and every prompt "continues" that to token 0; taken
        // as a continuation, the take below would never run for L2/folder conversations, the case they are for
        if ((n_state > 0 || !has_l2) && c == n_state && n_state < r.ids.size()) {
            const int64_t cloned = try_seq_clone(n_state);
            if (cloned > 0) {
                from = (size_t) cloned;
                took = true;
                continued = false;
            } else {
                from = (size_t) m.pos();
                continued = (from == n_state && n_state > 0);
            }
        }
        else {
            // CONVERSATION SLOTS & HOST-RAM L2 POOL: park evicted state first, then restore best match.
            park_current_l2();
            slot_put("");
            const int64_t limit = (int64_t) std::min(c, r.ids.size() - 1);
            const int64_t rs = m.restorable(limit);
            bool whole = false;
            const int pi = prefix_find(r.ids, pics, rs > 0 ? (size_t) rs : 0);
            const size_t plen = pi >= 0 ? prefixes[(size_t) pi].tokens.size() : 0;
            const size_t local_floor = std::max<size_t>(plen, rs > 0 ? (size_t) rs : 0);
            // Check resident GPU SharedKvPrefix FIRST so 128 shared-prefix agents stay zero-copy on GPU;
            // only pull from Host-RAM L2 when L2 covers strictly more tokens than any resident GPU prefix.
            int gpu_src = -1;
            int64_t gpu_len = 0;
            find_seq_clone(local_floor, gpu_src, gpu_len);
            size_t l2_peek = 0;
            if (reuse && kv_host_cache.enabled() && r.ids.size() >= 2) {
                const auto pp_peek = to_slot_pics(pics);
                (void) kv_host_cache.pick(r.ids, pp_peek, local_floor, l2_peek);
                if (kv_l3_cache.enabled()) {
                    size_t l3_peek = 0;
                    (void) kv_l3_cache.pick(r.ids, pp_peek, local_floor, l3_peek);
                    if (l3_peek > l2_peek) l2_peek = l3_peek;
                }
            }
            const int64_t cloned = strata::ds4::kv_host_prefer_gpu_clone((size_t) std::max<int64_t>(0, gpu_len), l2_peek, local_floor)
                                       ? exec_seq_clone(gpu_src, gpu_len)
                                       : 0;
            size_t l2_back = 0;
            bool l2_whole = false;
            std::vector<strata::ds4::SlotPic> restored_pics;
            if (cloned == 0 && reuse && l2_peek > local_floor)
                l2_back = kv_host_take(r.ids, pics, local_floor, l2_whole, restored_pics, active_seqs, r.rid);
            std::vector<Pic> slot_restored_pics;
            const size_t back = (cloned == 0 && l2_back == 0) ? slot_take(r.ids, pics, local_floor, whole, slot_restored_pics) : 0;
            if (cloned > 0) {
                from = (size_t) cloned;
                took = true;
                continued = false;
            } else if (l2_back > 0) {
                from = l2_back;
                took = true;
                continued = l2_whole;
                held.clear();
                for (const strata::ds4::SlotPic& sp : restored_pics) {
                    if (sp.start >= 0 && sp.len > 0 && (size_t) sp.start + (size_t) sp.len <= l2_back) {
                        Pic hp;
                        hp.start = sp.start;
                        hp.len = (size_t) sp.len;
                        hp.hash = sp.hash;
                        hp.hash_kind = sp.hash_kind;
                        held.push_back(std::move(hp));
                    }
                }
                restored_with_pics = !held.empty();
            } else if (back > 0) {
                from = back;
                took = true;
                continued = whole;
                held = std::move(slot_restored_pics);
                restored_with_pics = !held.empty();
            } else if (pi >= 0 && prefix_take(pi)) {
                from = plen;
                took = true;   // (the state that comes back holds no pictures)
            } else if (rs >= 0 && m.restore(limit))
                from = (size_t) m.pos();
            else m.reset();
        }
        if ((took && !restored_with_pics) || from == 0) held.clear();
        else held.erase(std::remove_if(held.begin(), held.end(),
                                       [from](const Pic& q) { return (size_t) q.start + q.len > from; }),
                        held.end());
        if (took || !continued || from == 0) g_suffix.reset_seq(m.seq_count() > 0 ? m.seq_bound() : 0);
        std::string err;
        bool ok = true;
        // the pictures whose spans the prompt reads (the rest the state holds): encoded (or the cache's), checked
        if (!pics.empty()) {
            std::vector<strata::ds4::Image> imgs;
            const double te = now_ms();
            std::vector<Pic*> need_pics;
            std::vector<const Pic*> need_c;
            for (Pic& q : pics) {
                for (const Pic& x : held)
                    if (x.start == q.start && x.hash == q.hash && x.hash_kind == q.hash_kind) q.len = x.len;
                if (q.len > 0 && (size_t) q.start + q.len <= from) continue;
                need_pics.push_back(&q);
                need_c.push_back(&q);
            }
            std::vector<std::shared_ptr<const std::vector<uint16_t>>> batch_rows;
            if (!spans.get_batch(m, need_c, batch_rows, err)) {
                ok = false;
            }
            const int encoded = ok ? (int) need_pics.size() : 0;
            for (size_t ni = 0; ok && ni < need_pics.size(); ++ni) {
                Pic& q = *need_pics[ni];
                auto rows = batch_rows[ni];
                q.len = rows->size() / (size_t) m.dim();
                bool fits = (size_t) q.start + q.len <= r.ids.size() - 1;
                for (size_t i = 0; fits && i < q.len; ++i) fits = r.ids[(size_t) q.start + i] == img_tok;
                if (!fits) {
                    err = "a picture's span (" + std::to_string(q.len) + " tokens at " + std::to_string(q.start) +
                          ") is not a run of image tokens in the prompt";
                    ok = false;
                    break;
                }
                imgs.push_back({q.start, std::move(rows)});
            }
            if (ok) {
                P.imgs = std::move(imgs);
                m.set_images(P.imgs);
                std::fprintf(stderr, "maya ds4 serve: %zu pictures, %d read (%.0f ms)\n", pics.size(), encoded,
                             now_ms() - te);
            }
            for (Pic& q : pics) { q.rgb = {}; q.rgb_path.clear(); }   // (only the start, hash and span stay)
            m.vision_idle();   // (the tower's graphics memory back before the prompt and its experts need it)
        }
        if (!ok) {
            std::fprintf(stderr, "ds4: %s\n", err.c_str());
            std::printf("ERR%s %s\n", tag.c_str(), err.c_str());
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            std::fflush(stdout);
            m.set_images({});
            m.reset();
            held.clear();
            return false;
        }
        // the restore points the request asks for (marks= / tail= / shared= / pin=N; ds4_marks.hpp picks the ones this
        // read reaches, and leaves the prompt's last token to the usual end): the read stops at each and keeps the state
        const size_t total = r.ids.size();
        std::vector<strata::ds4::MarkAt>& cuts = P.cuts;
        cuts.clear();
        size_t& next_cut = P.next_cut;
        next_cut = 0;
        // the tail point (tail=): only where the read reaches it, and - once two reads measured it - where its run costs
        // no more than reading its tokens again (TailCost, ds4_marks.hpp; Maya #668: a 4-GPU split or experts outside
        // VRAM make the stop cost 4-9x); one in 32 is still kept to measure again
        int64_t& tail_at = P.tail_at;
        tail_at = -1;
        P.ms_main = P.ms_tail = 0.0;
        if (m.marks_cap() > 0) {
            std::vector<int64_t> asked = r.marks;
            if (r.tail > (long long) from && r.tail < (long long) total - 1) {
                const bool was = tail_cost.costly();
                if (!tail_auto || tail_cost.keep()) {
                    asked.push_back(r.tail);
                    tail_at = r.tail;
                }
                static bool said_off = false;
                if (tail_auto && was && !said_off) {
                    std::fprintf(stderr, "ds4 serve: the tail restore point is left out on this PC: its read stop cost "
                                         "%.1fx a long read's time a token (more than reading its tokens again: the last "
                                         "tail run %zu tokens in %.0f ms, the long read %.2f ms a token); one in 32 still "
                                         "keeps it, to measure again (STRATA_DS4_RESTORE_TAIL_AUTO=0 keeps it always)\n",
                                 tail_cost.ratio, tail_cost.last_tail_tokens, tail_cost.last_tail_ms,
                                 tail_cost.last_main_ms_token);
                    said_off = true;
                }
            }
            const long long shared = r.shared >= 0 ? r.shared : (r.pin >= 256 ? r.pin : -1);
            if (!asked.empty() || shared >= 0) {
                std::vector<std::pair<int64_t, int64_t>> spans;
                for (const Pic& q : pics) spans.push_back({q.start, (int64_t) q.len});
                cuts = strata::ds4::mark_plan(asked, shared, (int64_t) from, (int64_t) total, m.marks_cap(), 16, spans);
            }
        }
        // a STOP while the prompt is read ends it there (the engine's run of chunks at a layer or chunk, windows between
        // feeds, --parallel's between pieces) and goes back to the state before this prompt - kept here first, in
        // checkpoint 1, which the prompt's own end overwrites as before - so the next request still shares the
        // conversation up to it
        if (from > 0 && from < total) m.checkpoint(1);
        if (!cuts.empty() && cuts[0].pos == (int64_t) from) m.mark(cuts[next_cut++].shared);   // (the state as it is)
        else if (from > 0 && from < total && m.marks_cap() > 0) m.mark_prompt_start();
        P.from = from;
        P.done = from;
        P.next_pp = from + 64;
        P.continued = continued;
        return true;
    };
    // the prompt's next `piece` tokens (or the rest): PP lines every 64 tokens, restore points kept on the way, the last
    // token with a checkpoint before it.  `yield_fn`: the model ends a run of chunks early at a chunk every stage reaches
    // once it says true (Model::set_yield) and the piece returns with the prompt not all read.  false: the request ended
    // here (its DONE written, the conversation before it kept when it can be)
    const auto prompt_piece = [&](Req& r, const std::string& tag, const std::function<bool()>& stop_now, Prompt& P,
                                  size_t piece, const std::function<bool()>& yield_fn) -> bool {
        const size_t total = r.ids.size();
        const size_t from = P.from;
        const double t0 = P.t0;
        const size_t start = P.done;
        std::vector<Pic>& pics = P.pics;
        std::vector<strata::ds4::MarkAt>& cuts = P.cuts;
        size_t& next_cut = P.next_cut;
        size_t& done = P.done;
        size_t& next_pp = P.next_pp;
        int64_t& tail_at = P.tail_at;
        double& ms_main = P.ms_main;
        double& ms_tail = P.ms_tail;
        std::string err;
        bool ok = true;
        m.set_progress([&](int64_t d) {   // (a run of chunks: each one through every layer)
            const double ms = now_ms() - t0;
            std::printf("PP%s %zu %zu %.1f %.1f %zu\n", tag.c_str(), done + (size_t) d, r.ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (done + (size_t) d - from) / ms : 0.0, from);
            std::fflush(stdout);
        });
        // (DS4_LAST_WINDOW=1: the last token in a window of its own after the checkpoint, as before - for A/B runs)
        static const bool last_window = std::getenv("DS4_LAST_WINDOW") != nullptr;
        if (!P.imgs.empty()) m.set_images(P.imgs);
        m.set_cancel(stop_now);
        bool stopped = false;
        static const size_t read_slice = [] {
            const char* v = std::getenv("STRATA_DS4_READ_SLICE");
            return v ? (size_t) std::max(0, std::atoi(v)) : (size_t) 131072;
        }();
        bool sliced = false;
        bool slice_base_set = false;
        std::vector<Pic> slice_base;

        while (ok && done < total) {
            if (stop_now()) {
                stopped = true;
                break;
            }
            if (done - start >= piece) break;
            if (done > start && yield_fn && yield_fn()) break;
            while (next_cut < cuts.size() && (size_t) cuts[next_cut].pos <= done) ++next_cut;
            size_t n = std::min<size_t>({(size_t) m.feed_unit(), total - done, piece - (done - start)});
            if (next_cut < cuts.size() && (size_t) cuts[next_cut].pos < done + n) n = (size_t) cuts[next_cut].pos - done;
            // (the rest of the prompt in one read that keeps the restore points left on the way, where that costs at most
            //  a chunk's rows more than stopping at each - a run of chunks has a fixed cost of its own, the CPU lane's
            //  experts streamed for it: a point near the prompt's tail read alone cost as much as the rest; not past a
            //  shared start a read from token 0 reaches first: the read stops there and prefix_keep keeps its state)
            std::vector<std::pair<int64_t, bool>> inner;
            const size_t rest = total - done;
            // (a shared start a read from token 0 reaches first is kept from the one read too - its mark, then the state at
            //  it saved apart - unless STRATA_DS4_PREFIX_STOP=1 stops the read there as before)
            static const bool start_stop = std::getenv("STRATA_DS4_PREFIX_STOP") != nullptr;
            const bool start_kept = start_stop && prefix_max > 0 && from == 0 && next_cut == 0 && next_cut < cuts.size() &&
                                    cuts[0].shared && (size_t) cuts[0].pos >= prefix_min;
            const bool keep_start = !start_stop && prefix_max > 0 && from == 0 && next_cut == 0 && next_cut < cuts.size() &&
                                    cuts[0].shared && (size_t) cuts[0].pos >= prefix_min;
            const auto& il_cfg = strata::ds4::s19::InterleaveCfg::get();
            const bool tail_only_merge = (next_cut < cuts.size()) &&
                                         strata::ds4::s20::allow_tail_mark_merge(
                                             cuts[next_cut].pos, total, static_cast<bool>(yield_fn) && yield_fn());
            if (next_cut < cuts.size() && !last_window && !start_kept && piece >= rest && rest <= (size_t) m.feed_unit() &&
                (size_t) m.pos() == done &&
                (tail_only_merge || strata::ds4::s20::allow_inner_marks_merge(rest, static_cast<bool>(yield_fn),
                                                                              il_cfg.enabled(), il_cfg.min_rem))) {
                std::vector<int64_t> rel;
                std::vector<std::pair<int64_t, bool>> cand_inner;
                int64_t prev_pos = (int64_t) done;
                for (size_t j = next_cut; j < cuts.size(); ++j) {
                    const int64_t cp = cuts[j].pos;
                    if (cp <= prev_pos || cp >= (int64_t) total - 1) continue;
                    rel.push_back(cp - (int64_t) done);
                    cand_inner.push_back({cp, cuts[j].shared});
                    prev_pos = cp;
                }
                if (!rel.empty() && m.marks_inside((int) rest, rel)) inner = std::move(cand_inner);
            }
            if (!inner.empty()) n = rest;
            if (!yield_fn && read_slice > 0 && n > read_slice && done + read_slice < total) {
                n = read_slice;
                inner.clear();
                sliced = true;
            }
            // (the prompt's end: the last token in the same run, the checkpoint before it kept on the way)
            const bool fin = done + n == total;
            const double f0 = tail_at >= 0 ? now_ms() : 0.0;   // (TailCost: the run's wall time)
            size_t took = n;   // (fewer: a yield - the model ended the run early, the rest a later piece's)
            m.set_yield(inner.empty() ? yield_fn : nullptr);
            if (!inner.empty()) {
                ok = m.feed_marks(r.ids.data() + done, (int) n, 1, 1, inner, err);
                if (ok) next_cut = cuts.size();   // (the points the read went past: kept by it)
                if (ok && keep_start && inner.front().second && (int64_t) inner.front().first == cuts[0].pos) {
                    bool pic = false;
                    for (const Pic& q : pics) pic = pic || (int64_t) q.start < cuts[0].pos;
                    if (!pic) prefix_keep((size_t) cuts[0].pos);
                }
            } else if (fin && last_window) {
                const int lw_after = strata::ds4::s20::compute_feed_after(done, n > 0 ? n - 1 : 0u, total);
                ok = (n < 2 || m.feed(r.ids.data() + done, (int) n - 1, 0, err, lw_after));
                if (ok && n >= 2 && (size_t) m.fed() < n - 1) took = (size_t) m.fed();
                else {
                    if (ok) m.checkpoint(1);
                    ok = ok && m.feed(r.ids.data() + done + n - 1, 1, 1, err);
                }
            } else {
                const size_t stop_pos = (next_cut < cuts.size() && (size_t) cuts[next_cut].pos < total)
                                            ? (size_t) cuts[next_cut].pos
                                            : total;
                const int feed_after = strata::ds4::s20::compute_feed_after(done, n, stop_pos);
                ok = fin ? m.feed_mark(r.ids.data() + done, (int) n, 1, 1, err)
                         : m.feed(r.ids.data() + done, (int) n, 0, err, feed_after);
                if (ok) took = (size_t) m.fed();
            }
            m.set_yield(nullptr);
            if (ok && tail_at >= 0 && took == n) {
                const bool after = done >= (size_t) tail_at;
                (after ? ms_tail : ms_main) += now_ms() - f0;
                if (after && done + took == total && tail_auto) {   // (the read's end: its cost measured)
                    const bool was = tail_cost.costly(), known = tail_cost.measured();
                    if (tail_cost.add(ms_main, (size_t) tail_at - from, ms_tail, total - (size_t) tail_at) &&
                        ((was && !tail_cost.costly()) || (!known && tail_cost.measured() && !tail_cost.costly())))
                        std::fprintf(stderr, "ds4 serve: the tail restore point is kept%s: its read stop costs %.1fx a "
                                             "long read's time a token (2x or less: no more than reading its tokens "
                                             "again; the last tail run %zu tokens in %.0f ms, the long read %.2f ms a "
                                             "token)\n", was ? " again" : "", tail_cost.ratio, tail_cost.last_tail_tokens,
                                     tail_cost.last_tail_ms, tail_cost.last_main_ms_token);
                }
            }
            done += took;
            if (sliced && ok && took == n && done < total) {
                m.checkpoint(0);
                if (!slice_base_set) { slice_base = held; slice_base_set = true; }
                held = slice_base;
                for (const Pic& q : pics) {
                    if (q.len == 0 || (size_t) q.start + q.len > done) continue;
                    Pic h = q;
                    h.rgb.clear();
                    held.push_back(std::move(h));
                }
                slot_put(" at a read slice");
                std::fflush(stderr);
            }
            if (ok && next_cut < cuts.size() && done == (size_t) cuts[next_cut].pos) {
                const bool sh = cuts[next_cut++].shared;
                m.mark(sh);
                // (a shared start read from token 0 with no stop before it: kept apart for new conversations, #607)
                bool pic = false;
                for (const Pic& q : pics) pic = pic || (size_t) q.start < done;
                if (sh && from == 0 && next_cut == 1 && !pic) prefix_keep();
            }
            if (ok && (done >= next_pp || done == total)) {
                const double ms = now_ms() - t0;
                std::printf("PP%s %zu %zu %.1f %.1f %zu\n", tag.c_str(), done, r.ids.size(), ms,
                            ms > 0 ? 1000.0 * (double) (done - from) / ms : 0.0, from);
                std::fflush(stdout);
                next_pp = done + 64;
            }
            if (took < n) break;
        }
        m.set_cancel(nullptr);
        m.set_progress(nullptr);   // (its lambda reads this call's locals)
        if (ok && !stopped && done < total) {
            if (!P.imgs.empty()) m.set_images({});
            return true;   // (a piece: more to read)
        }
        P.imgs.clear();
        m.set_images({});
        if (inject_fatal_now()) die_gpu_fatal("injected (DS4_INJECT_FATAL): an illegal memory access was encountered");
        if (!ok && gpu_fatal_text(err)) die_gpu_fatal(err);
        if (stopped || (!ok && m.cancelled())) {
            const int64_t at = m.pos();
            bool back = sliced && at > 0 && m.restore(at) && m.pos() > 0;
            if (!back && from > 0) back = m.restore((int64_t) from) && (size_t) m.pos() == from;
            size_t kept = 0;
            if (!back) {
                m.reset();
                held.clear();
            } else {
                kept = (size_t) m.pos();
                if (sliced) slot_put(" after a stopped read");
            }
            std::fprintf(stderr, "ds4 serve: stopped while reading the prompt of %zu tokens, after %.0f ms%s\n", total,
                         now_ms() - t0,
                         back ? (std::string("; ") + std::to_string(kept) + " tokens of it are kept").c_str() : "");
            std::fflush(stderr);
            std::printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(), r.ids.size(), now_ms() - t0, kept);
            std::fflush(stdout);
            return false;
        }
        if (!ok) {
            std::fprintf(stderr, "ds4: %s\n", err.c_str());
            std::printf("ERR%s %s\n", tag.c_str(), err.c_str());
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            std::fflush(stdout);
            m.reset();
            held.clear();
            return false;
        }
        return true;
    };
    const auto prompt_end = [&](Prompt& P) {
        held = std::move(P.pics);
        P.imgs.clear();
        m.set_images({});
        m.checkpoint(0);
        if (!P.continued && (slot_max > 0 || kv_host_cache.enabled())) m.pin();   // (a new run of prompts: where it may be rendered again from)
    };
    const auto prompt_in = [&](Req& r, bool geni, const std::string& tag, const std::function<bool()>& stop_now,
                               Prompt& P) -> bool {
        if (!prompt_begin(r, geni, tag, P) || !prompt_piece(r, tag, stop_now, P, r.ids.size(), nullptr)) return false;
        prompt_end(P);
        return true;
    };
    const bool multi = m.seq_count() > 1;
    while (!multi) {   // one conversation: a request at a time
        settle_start();   // (nothing in flight: this is the idle)
        const bool have_line = in.next(line);
        settle_stop();    // (a line arrived, or the input closed)
        if (!have_line) break;
        if (line == "QUIT") break;
        const bool geni = line.rfind("GENI ", 0) == 0 || line.rfind("GENIB ", 0) == 0;
        const bool gen_ok = geni || line.rfind("GEN ", 0) == 0 || line.rfind("GENB ", 0) == 0;
        if (!gen_ok) {
            std::printf("ERR unsupported command '%s' (GEN, GENI, STOP and QUIT)\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        in.stop.store(false);
        Req r;
        if (!parse_gen(line, r, geni)) {
            std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        m.begin_request();   // (DISK_SKIP_AUTO: between requests only)
        Prompt P;
        if (!prompt_in(r, geni, "", [&in] { return in.stop.load(); }, P)) continue;
        const double t0 = P.t0;
        const size_t from = P.from;
        std::string err;
        const double t1 = now_ms();
        long long produced = 0;
        const char* finish = "length";
        const long long limit = r.max_new > 0 ? r.max_new : m.max_context() - (long long) r.ids.size();
        long long d_off = 0, d_acc = 0;
        bool cool = false;
        strata::ds4::s18::HoldState hold;
        hold.init(r.hold_n, r.hold_end, r.hold_brake);
        strata::ds4::s19::RunawayDetector runaway;
        runaway.init(strata::ds4::s19::RunawayCfg::get(), r.ids.data(), r.ids.size());
        if (dump_prefix != nullptr) {
            if (dump_f != nullptr) std::fclose(dump_f);
            dump_f = std::fopen((std::string(dump_prefix) + "." + std::to_string(++n_req) + ".f32").c_str(), "wb");
            dump_rows();
        }
        // this request's penalties (a repeat penalty of 0 or below, or a value that is not a number: neutral) for every
        // pick of its answer, the drafts' verify included
        m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                        std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                        std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f, std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
        int tok = m.sample(r.temperature, r.top_p, r.top_k, r.min_p, r.seed, counter++);
        std::vector<int> got;
        // STAT for the Monitor every 8 tokens and at the end, over this answer so far: the GLM engine's keys (speed, the
        // VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB a token the storage
        // read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
        const strata::ds4::Stats s_dec = m.stats();
        const long long io_dec = io_read_bytes();
        auto stat_line = [&]() {
            std::printf("%s\n", stat_text(t1, s_dec, io_dec, produced, d_off, d_acc).c_str());
        };
        bool nan_stop = false;
        // test only: STRATA_TEST_NAN_STOP_AT=<n> takes the NaN stop (the same ERR, reset and state drop) once, on the n-th request
        // this engine serves, at its first poll.  Unset (or 0) it does nothing at all.
        static const long test_nan_at = [] { const char* v = std::getenv("STRATA_TEST_NAN_STOP_AT"); return v != nullptr ? std::atol(v) : 0L; }();
        static long served = 0;
        const bool test_nan = test_nan_at > 0 && ++served == test_nan_at;
        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            // (the router had no pick to make: every score it met was NaN, so the model's numbers are gone and what follows is
            //  nonsense: said once in the log by the model, here the request ends with an error instead of streaming it.  Polled at
            //  the first token and every 8 - one small copy from the device, not a per-token sync)
            if ((produced == 0 || produced % 8 == 0) && ((test_nan && produced == 0) || m.router_nonfinite())) {
                std::printf("ERR the model's numbers went non-finite (NaN reached the router), so the answer would be nonsense: the request is stopped and the conversation dropped\n");
                std::fflush(stdout);
                nan_stop = true;
                finish = "cancel";
                break;
            }
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler: no T -1 to the client; Project Maya #619)
                std::fprintf(stderr, "ds4 serve: the sample failed\n");
                finish = "cancel";
                break;
            }
            std::printf("T %d\n", tok);
            ++produced;
            if (produced % 8 == 0) stat_line();
            std::fflush(stdout);
            bool end = false;
            for (int e : eos) end = end || tok == e;
            if (end) {
                finish = "stop";
                break;
            }
            if (hold.on_emit(tok)) {
                finish = "hold";
                break;
            }
            if (runaway.on_token(tok, r.ids.data(), r.ids.size())) {
                finish = "length";
                break;
            }
            if (produced >= limit || m.pos() >= m.max_context()) break;
            if (got.empty()) {   // the next round: the drafts (if any) and the token after them
                const int raw_room = (int) std::min<long long>(limit - produced, m.max_context() - m.pos());
                const int room = hold.clamp_room(raw_room, produced);
                int off = 0, acc = 0;
                // a round whose drafts were all below the confidence floor: the next one does without the drafter
                // (a request's spec / dspark_conf keys over the engine's: the speed calibration measures both ways)
                const bool try_spec = (r.spec < 0 ? spec : r.spec != 0) && !cool;
                if (!round(m, tok, room, try_spec, r.conf >= 0 ? r.conf : conf_min, r.temperature, r.top_p, r.top_k,
                           r.min_p, r.seed, counter, got,
                           off, acc, err, r.cum)) {
                    if (gpu_fatal_text(err)) die_gpu_fatal(err);
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    finish = "cancel";
                    break;
                }
                d_off += off;
                d_acc += acc;
                cool = try_spec && m.draft_block() > 0 && off == 0;
                std::reverse(got.begin(), got.end());
                dump_rows();
            }
            tok = got.back();
            got.pop_back();
        }
        if (dump_f != nullptr) std::fflush(dump_f);
        // (a stop within accepted drafts leaves the state past it: the next prompt shares less with it, and goes back to
        //  the checkpoint at this prompt's end)
        stat_line();
        const double t2 = now_ms();
        // (a request that ended on an ERR line - the NaN stop above - is over with that line: a DONE after it would be read by the
        //  next request as its own, and every answer after it would arrive one request late)
        if (!nan_stop) {
            std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0\n", produced, r.ids.size(), t1 - t0, t2 - t1, finish,
                        d_acc, d_off, from);
            std::fflush(stdout);
        }
        const auto& s = m.stats();
        std::fprintf(stderr,
                     "maya ds4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms (%.2f tok/s); CPU lane %.1f%% of the experts\n",
                     r.ids.size(), from, r.ids.size() - from, t1 - t0,
                     t1 > t0 ? 1000.0 * (double) (r.ids.size() - from) / (t1 - t0) : 0.0, produced, t2 - t1,
                     t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0,
                     s.experts ? 100.0 * (double) s.cpu_experts / (double) s.experts : 0.0);
        if (d_off > 0) std::fprintf(stderr, "maya ds4 serve: drafts %lld of %lld kept; %s\n", d_acc, d_off,
                                    per_position(s_dec, s).c_str());
        if (nan_stop) {   // (its state holds the NaNs: the next request starts from nothing)
            m.reset();
            held.clear();
        }
        m.save_profile();
    }
    // ---- SEVERAL CONVERSATIONS AT ONCE (--parallel <n>: READY ... multi=<n>).  GEN lines carry rid=<id>, and every
    // line a request causes carries it after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid> ...);
    // STOP <rid> ends that request, a bare STOP every one.  Each request runs in one of the n conversations the model
    // holds (Model::seq_bind): the idle one whose state its prompt reuses the most, else an empty one, else the least
    // recently used (whose conversation is set aside first with STRATA_DS4_SLOT_KEEP, as one conversation's is).  A new
    // request's prompt - its pictures too - is read while the others wait; then each running request writes a token a
    // step.  A request alone decodes in its rounds as with one conversation (DSpark's drafts); two or more go through
    // Model::step_multi - a token of each through the model together, no drafts.
    if (multi) {
        struct Act {
            Req r;
            Prompt P;
            int seq = 0;
            double t1 = 0, admit_ms = 0;
            long long produced = 0, limit = 0, d_off = 0, d_acc = 0;
            const char* finish = "length";
            bool cool = false, done = false, inflight = false;
            float spec_ema = 0.75f;  // smoothed per-token acceptance rate for TETRIS/D-cut batched spec
            int steps_since_spec = 0; // consecutive steps skipped by EMA gate (Wave S35 periodic re-probe)
            bool reading = false;   // its prompt is being read, a piece a turn
            bool ended = false;     // it ended while its prompt was read (its DONE written)
            unsigned long long counter = 0;   // (its own: its picks the same alone or beside others)
            int tok = -1;                     // written next, not fed yet
            std::vector<int> got;             // a round's tokens still to write, the last first
            strata::ds4::s18::HoldState hold; // hold=N:ID + hold_brake=M (S18-F)
            strata::ds4::s19::RunawayDetector runaway; // stack-resident <= 2 KiB loop guard (S19-A3)
        };
        const int nseq = m.seq_count();
        std::vector<long long> seq_rid((size_t) nseq, -1);       // the request in each conversation (-1: idle)
        std::vector<long long> seq_last_rid((size_t) nseq, -1);  // last request rid served on each slot (for CLOSE <rid>)
        std::vector<bool> seq_closed((size_t) nseq, false);      // explicitly closed idle session: evicted first
        std::vector<uint64_t> seq_used((size_t) nseq, 0);        // (the least recently used goes first)
        std::vector<double> seq_idle_since_ms((size_t) nseq, 0.0); // wall-clock idle start for S66-D3 park cooldown
        bool ultra_decode_turn = false;                            // 1:1 cadence toggle for S66-D2 >256K isolation
        std::vector<std::string> seq_cache_key((size_t) nseq);   // prompt_cache_key affinity tie-breaker
        std::vector<std::vector<Pic>> held_of((size_t) nseq);   // the pictures each one holds (`held`: the bound one's)
        uint64_t use_clock = 0;
        std::vector<std::unique_ptr<Act>> acts;
        std::deque<std::string> waiting;   // GEN lines no conversation is free for yet
        strata::ds4::s19::InterleaveState interleave;
        std::deque<std::string> deferred_warm;     // WARM lines deferred across yielded prefill boundaries (S19-A1)
        std::deque<std::string> deferred_vision;   // GENI/GENIB lines deferred across yielded prefill boundaries (S19-A1)
        const auto has_yielded_prefill = [&]() -> bool {
            for (const auto& ap : acts) {
                if (interleave.is_yielded_prefill(ap->reading, ap->done, ap->P.from, ap->P.done, ap->r.ids.size())) {
                    return true;
                }
            }
            return false;
        };
        struct PrefixWait {
            std::string ln;
            long long rid = -1;
            size_t prompt_len = 0;
            long long leader_rid = -1;
            size_t target_pos = 0;
        };
        std::deque<PrefixWait> prefix_wait;   // single-flight in-flight prefix waiters (DS4_PREFIX_INFLIGHT=1)
        std::deque<Act*> read_line;        // the prompts being read, in turn: a piece each, then to the back
        struct PipeGroup {
            int slot = 0;
            std::vector<Act*> acts;
        };
        std::deque<PipeGroup> pipe_q;
        std::deque<PipeGroup> pipe_p0;
        std::deque<Act*> pipe_wait;
        bool pipe_slot_used[8] = {};
        const bool pipe_wf = (m.pipe_max_passes() == 2) &&
                             (std::getenv("DS4_PIPE_WAVEFRONT") == nullptr || std::atoi(std::getenv("DS4_PIPE_WAVEFRONT")) != 0);
        const int pipe_min = std::getenv("DS4_PIPE_MIN") ? std::max(2, std::atoi(std::getenv("DS4_PIPE_MIN"))) : 8;
        const bool pipe_pf_on = std::getenv("DS4_PIPE_PREFILL") == nullptr || std::atoi(std::getenv("DS4_PIPE_PREFILL")) != 0;
        const int pipe_pf_vmax = std::max(1, m.verify_max());
        const int pipe_pf_bs = std::getenv("DS4_PIPE_FEED_BS")
                                   ? std::clamp(std::atoi(std::getenv("DS4_PIPE_FEED_BS")), 1, pipe_pf_vmax)
                                   : pipe_pf_vmax;
        const size_t pipe_pf_max = std::getenv("DS4_PIPE_FEED_MAX")
                                       ? (size_t) std::max(1, std::atoi(std::getenv("DS4_PIPE_FEED_MAX")))
                                       : (size_t) (pipe_pf_vmax >= 64 ? 1024 : 256);
        const auto pipe_put = [&](std::vector<Act*> grp) -> bool {
            int sl = -1;
            const int nsl = std::min(8, m.pipe_slots());
            for (int k = 0; k < nsl; ++k) if (!pipe_slot_used[k]) { sl = k; break; }
            if (sl < 0 || grp.empty()) return false;
            const int nn = (int) grp.size();
            std::vector<int> sv(nn), tv(nn), tks(nn);
            std::vector<float> temps(nn), tps(nn), mps(nn);
            std::vector<uint64_t> seeds(nn), ctrs(nn);
            for (int i = 0; i < nn; ++i) {
                Act& a = *grp[(size_t) i];
                sv[i] = a.seq; tv[i] = a.tok;
                temps[i] = a.r.temperature; tps[i] = a.r.top_p; tks[i] = a.r.top_k; mps[i] = a.r.min_p;
                seeds[i] = a.r.seed; ctrs[i] = a.counter++;
            }
            std::string perr;
            if (!m.pipe_submit(sl, sv.data(), tv.data(), nn, temps.data(), tps.data(), tks.data(), mps.data(),
                               seeds.data(), ctrs.data(), perr)) {
                if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                for (Act* a : grp) { a->inflight = false; a->finish = "cancel"; a->done = true; }
                return false;
            }
            pipe_slot_used[sl] = true;
            pipe_q.push_back({sl, std::move(grp)});
            return true;
        };
        const auto pipe_put_p0 = [&](std::vector<Act*> grp) -> bool {
            int sl = -1;
            const int nsl = std::min(8, m.pipe_slots());
            for (int k = 0; k < nsl; ++k) if (!pipe_slot_used[k]) { sl = k; break; }
            if (sl < 0 || grp.empty()) return false;
            const int nn = (int) grp.size();
            std::vector<int> sv(nn), tv(nn), tks(nn);
            std::vector<float> temps(nn), tps(nn), mps(nn);
            std::vector<uint64_t> seeds(nn), ctrs(nn);
            for (int i = 0; i < nn; ++i) {
                Act& a = *grp[(size_t) i];
                sv[i] = a.seq; tv[i] = a.tok;
                temps[i] = a.r.temperature; tps[i] = a.r.top_p; tks[i] = a.r.top_k; mps[i] = a.r.min_p;
                seeds[i] = a.r.seed; ctrs[i] = a.counter++;
            }
            std::string perr;
            if (!m.pipe_submit_pass0(sl, sv.data(), tv.data(), nn, temps.data(), tps.data(), tks.data(), mps.data(),
                                     seeds.data(), ctrs.data(), perr)) {
                if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                for (Act* a : grp) { a->inflight = false; a->finish = "cancel"; a->done = true; }
                return false;
            }
            pipe_slot_used[sl] = true;
            pipe_p0.push_back({sl, std::move(grp)});
            return true;
        };
        const auto pipe_flush_p0 = [&]() -> bool {
            while (!pipe_p0.empty()) {
                PipeGroup pg = std::move(pipe_p0.front());
                pipe_p0.pop_front();
                std::string perr;
                if (!m.pipe_submit_pass1(pg.slot, perr)) {
                    if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                    std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                    pipe_slot_used[pg.slot] = false;
                    for (Act* a : pg.acts) { a->inflight = false; a->finish = "cancel"; a->done = true; }
                    return false;
                }
                pipe_q.push_back(std::move(pg));
            }
            return true;
        };
        const auto pipe_take = [&]() {
            if (pipe_q.empty()) return;
            PipeGroup pg = std::move(pipe_q.front());
            pipe_q.pop_front();
            pipe_slot_used[pg.slot] = false;
            std::vector<int> out(pg.acts.size(), -1);
            std::string perr;
            const bool ok = m.pipe_complete(pg.slot, out.data(), perr);
            if (!ok) {
                if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                std::fprintf(stderr, "ds4: %s\n", perr.c_str());
            }
            for (size_t i = 0; i < pg.acts.size(); ++i) {
                Act& a = *pg.acts[i];
                a.inflight = false;
                if (!ok) { a.finish = "cancel"; a.done = true; }
                else a.tok = out[i];
            }
        };
        struct SpecPipeGroup {
            int slot = 0;
            std::vector<Act*> acts;
            std::vector<std::vector<int>> drafts;
            std::vector<char> tried;
        };
        std::deque<SpecPipeGroup> spipe_q;
        std::deque<SpecPipeGroup> spipe_p0;
        bool spipe_slot_used[8] = {};
        const int spipe_min = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_MIN");
            if (v == nullptr) v = std::getenv("MAYA_DS4_PIPE_SPEC_MIN");
            return v != nullptr ? std::max(2, std::atoi(v)) : 2;
        }();
        const auto spipe_put = [&](std::vector<Act*> grp, bool pass0 = false, int total_active_b = 0) -> bool {
            if (grp.empty()) return false;
            const int nsl = std::min(8, m.pipe_spec_slots());
            int sl = -1;
            for (int k = 0; k < nsl; ++k) if (!spipe_slot_used[k]) { sl = k; break; }
            if (sl < 0) return false;
            const int nn = (int) grp.size();
            const int vmax = std::max(1, m.verify_max());
            static const bool spipe_adapt = [] {
                const char* v = std::getenv("DS4_PIPE_SPEC_ADAPTIVE");
                return v != nullptr && std::atoi(v) != 0;
            }();
            static const int spipe_budget_env = [] {
                const char* v = std::getenv("DS4_PIPE_SPEC_BUDGET");
                return v != nullptr ? std::atoi(v) : 0;
            }();
            const int row_budget = std::clamp(spipe_budget_env > 0 ? spipe_budget_env : vmax, nn, vmax);
            const int share = std::max(1, vmax / nn);
            SpecPipeGroup pg;
            pg.slot = sl;
            pg.acts = std::move(grp);
            pg.drafts.resize((size_t) nn);
            pg.tried.assign((size_t) nn, 0);
            std::vector<std::vector<float>> confs((size_t) nn);
            std::vector<int> rooms((size_t) nn, 1), dsv, dys, dix;
            std::vector<char> rest_hit((size_t) nn, 0);
            static const int spipe_nospec_min = [] {
                const char* v = std::getenv("DS4_SPIPE_NOSPEC_MIN");
                if (v == nullptr) v = std::getenv("MAYA_DS4_SPIPE_NOSPEC_MIN");
                return v != nullptr ? std::max(0, std::atoi(v)) : 0;
            }();
            const auto& spec_iso_sp = strata::ds4::s19::SpecIsolationCfg::get();
            int n_spec_elig_sp = 0;
            if (spec_iso_sp.enabled) {
                for (int i = 0; i < nn; ++i) {
                    const Act& a = *pg.acts[(size_t) i];
                    const int base_r = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    const int cl_r = a.hold.clamp_room(base_r, a.produced);
                    const bool ws = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                    if (ws && cl_r > 1) ++n_spec_elig_sp;
                }
            }
            const int eff_nn_sp = (spec_iso_sp.enabled && n_spec_elig_sp > 0 && n_spec_elig_sp < nn)
                                      ? n_spec_elig_sp : nn;
            const int spec_share = strata::ds4::s19::mixed_spec_share(
                row_budget, nn, n_spec_elig_sp, spec_iso_sp.enabled);
            const auto& sp_s17 = strata::ds4::s17::PipeSpecS17Cfg::get();
            const auto& sp_s20 = strata::ds4::s20::PipeSpecHybridCfg::get();
            const bool group_nospec = strata::ds4::s68::group_nospec_applies(sp_s20.enabled, spipe_nospec_min, eff_nn_sp);
            const bool rest_only_batch = sp_s17.rest_only && g_rest.cfg.enabled && (eff_nn_sp >= sp_s17.min_slots_for_rest);
            // Adaptive TETRIS/D-cut or fixed-K (DS4_PIPE_SPEC_K=1|2) keeps sum(1 + K_i) <= row_budget (<= kWin=64, 0 B extra VRAM!)
            std::vector<int> k_cap((size_t) nn, 0);
            if (sp_s20.enabled && !group_nospec) {
                // Wave S68-B2: Default ma_max_t to 64 (matching MULTI_ATTN max_t=64) while still honoring explicit DS4_MSCR_MAX_T.
                static const int ma_max_t_env = strata::ds4::s68::resolve_multi_attn_max_t(
                    std::getenv("DS4_MULTI_ATTN"), std::getenv("DS4_MSCR_MAX_T"));
                std::vector<strata::ds4::s20::HybridSlotInput> hin((size_t) nn);
                const int db = std::max(0, m.draft_block());
                for (int i = 0; i < nn; ++i) {
                    Act& a = *pg.acts[(size_t) i];
                    const int base_room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    const int raw_room = a.hold.clamp_room(base_room, a.produced);
                    const bool want_s = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                    hin[(size_t) i].want_spec = want_s;
                    hin[(size_t) i].raw_room = raw_room;
                    hin[(size_t) i].spec_ema = a.spec_ema;
                    hin[(size_t) i].has_probed = (a.d_off > 0);
                    hin[(size_t) i].steps_since_spec = a.steps_since_spec;
                    if (!want_s || raw_room <= 1) continue;
                    if (g_rest.cfg.enabled && raw_room > 2) {
                        const bool cw_ok = (nn == 1) && g_rest.cfg.copy_window;
                        const int max_rk = cw_ok
                            ? std::max({sp_s20.rest_k_hi, sp_s20.rest_k, g_rest.cfg.copy_window_max})
                            : std::max({sp_s20.rest_k_hi, sp_s20.rest_k, g_rest.cfg.max_draft});
                        const int rmax = std::min({raw_room, vmax, 1 + max_rk});
                        int rmatch = 0;
                        const int rtier = g_rest.propose(m.seq_tokens(a.seq), a.tok, rmax, pg.drafts[(size_t) i], &rmatch, cw_ok);
                        if (rtier > 0) {
                            rest_hit[(size_t) i] = 1;
                            hin[(size_t) i].rest_draft_len = (int) pg.drafts[(size_t) i].size();
                            hin[(size_t) i].rest_copy_win = cw_ok && (rmatch >= g_rest.cfg.copy_window_min_match);
                        }
                    }
                }
                const auto hres = strata::ds4::s20::hybrid_allocate_spipe(
                    hin, row_budget, ma_max_t_env, db, g_spec_depth, sp_s20, total_active_b);
                k_cap = hres.k_cap;
                for (int i = 0; i < nn; ++i) {
                    rooms[(size_t) i] = 1 + k_cap[(size_t) i];
                    Act& a_s35 = *pg.acts[(size_t) i];
                    if (rest_hit[(size_t) i]) {
                        a_s35.steps_since_spec = 0;
                        if ((int) pg.drafts[(size_t) i].size() > k_cap[(size_t) i])
                            pg.drafts[(size_t) i].resize((size_t) k_cap[(size_t) i]);
                        continue;
                    }
                    if (!rest_only_batch && hres.use_dspark[(size_t) i] && k_cap[(size_t) i] > 0) {
                        if (db > 0 && m.seq_pos(a_s35.seq) + db <= m.max_context()) {
                            a_s35.steps_since_spec = 0;
                            pg.tried[(size_t) i] = 1;
                            dsv.push_back(a_s35.seq);
                            dys.push_back(a_s35.tok);
                            dix.push_back(i);
                        }
                    } else if (hin[(size_t) i].want_spec && hin[(size_t) i].raw_room > 1) {
                        ++a_s35.steps_since_spec;
                    }
                }
                // Wave S69-C2: Short-match HiPrec-B/C REST fallback (m=4..9 -> K=1..2) strictly on non-DSpark
                // slots (never preempts DSpark at B=1..8), bounded by remaining verify row budget.
                if (g_rest.cfg.enabled && g_rest.cfg.adapt_k > 0) {
                    int used_rows = 0;
                    for (int i = 0; i < nn; ++i) {
                        if (rest_hit[(size_t) i]) used_rows += 1 + (int) pg.drafts[(size_t) i].size();
                        else if (pg.tried[(size_t) i]) used_rows += 1 + k_cap[(size_t) i];
                        else used_rows += 1;
                    }
                    int rem_budget = std::max(0, hres.eff_budget - used_rows);
                    for (int i = 0; i < nn && rem_budget > 0; ++i) {
                        if (!hin[(size_t) i].want_spec || hin[(size_t) i].raw_room <= 1) continue;
                        if (rest_hit[(size_t) i] || pg.tried[(size_t) i] || k_cap[(size_t) i] > 0) continue;
                        if (!rest_only_batch && hres.use_dspark[(size_t) i]) continue;
                        const int rmax_s = std::min({hin[(size_t) i].raw_room, 1 + rem_budget, vmax});
                        if (rmax_s < 2) continue;
                        Act& a_fb = *pg.acts[(size_t) i];
                        if (g_rest.propose_non_dspark(m.seq_tokens(a_fb.seq), a_fb.tok, rmax_s, pg.drafts[(size_t) i]) > 0) {
                            const int dk = (int) pg.drafts[(size_t) i].size();
                            rest_hit[(size_t) i] = 1;
                            k_cap[(size_t) i] = dk;
                            rooms[(size_t) i] = 1 + dk;
                            rem_budget -= dk;
                        }
                    }
                }
            } else if ((spipe_adapt || sp_s17.fixed_k > 0 || rest_only_batch) && !group_nospec) {
                std::vector<strata::ds4::TetrisSlotInput> tin((size_t) nn);
                const int db = std::max(1, m.draft_block());
                const int k_lim = (sp_s17.fixed_k > 0) ? std::min(sp_s17.fixed_k, g_spec_depth) : std::min(db, g_spec_depth);
                for (int i = 0; i < nn; ++i) {
                    Act& a = *pg.acts[(size_t) i];
                    const int base_room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    const int raw_room = a.hold.clamp_room(base_room, a.produced);
                    const bool want_s = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                    if (!want_s || raw_room <= 1) continue;
                    if (g_rest.cfg.enabled && raw_room > 2) {
                        const bool cw_ok = (nn == 1) && g_rest.cfg.copy_window && (sp_s17.fixed_k <= 0);
                        const int rmax = (sp_s17.fixed_k > 0)
                            ? std::min(raw_room, 1 + std::max(sp_s17.fixed_k, 4))
                            : std::min({raw_room, vmax, 1 + (cw_ok ? std::max(g_rest.cfg.max_draft, g_rest.cfg.copy_window_max) : g_rest.cfg.max_draft)});
                        if (g_rest.propose(m.seq_tokens(a.seq), a.tok, rmax, pg.drafts[(size_t) i], nullptr, cw_ok) > 0) {
                            rest_hit[(size_t) i] = 1;
                            tin[(size_t) i] = {(int) pg.drafts[(size_t) i].size(), 0.92f, true};
                            continue;
                        }
                    }
                    if (!rest_only_batch && m.draft_block() > 0 && m.seq_pos(a.seq) + db <= m.max_context()) {
                        tin[(size_t) i] = {std::min(raw_room - 1, k_lim), a.spec_ema, false};
                    }
                }
                k_cap = strata::ds4::tetris_allocate_budget(tin, row_budget);
                for (int i = 0; i < nn; ++i) {
                    rooms[(size_t) i] = 1 + k_cap[(size_t) i];
                    if (rest_hit[(size_t) i]) {
                        if ((int) pg.drafts[(size_t) i].size() > k_cap[(size_t) i])
                            pg.drafts[(size_t) i].resize((size_t) k_cap[(size_t) i]);
                        continue;
                    }
                    if (!rest_only_batch && k_cap[(size_t) i] > 0) {
                        Act& a = *pg.acts[(size_t) i];
                        pg.tried[(size_t) i] = 1;
                        dsv.push_back(a.seq);
                        dys.push_back(a.tok);
                        dix.push_back(i);
                    }
                }
            } else {
                for (int i = 0; i < nn; ++i) {
                    Act& a = *pg.acts[(size_t) i];
                    const bool want_s = !group_nospec && (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                    int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    const int slot_share = (spec_iso_sp.enabled && want_s) ? spec_share : share;
                    room = a.hold.clamp_room(std::max(1, std::min(room, want_s ? slot_share : 1)), a.produced);
                    rooms[(size_t) i] = room;
                    if (!want_s) continue;
                    if (g_rest.cfg.enabled && room > 2) {
                        if (g_rest.propose(m.seq_tokens(a.seq), a.tok, room, pg.drafts[(size_t) i]) > 0) continue;
                    }
                    if (g_suffix.cfg.enabled && g_suffix.cfg.try_before_dspark && room > 2) {
                        if (g_suffix.propose(a.seq, m.seq_tokens(a.seq), a.tok, std::min(room, g_spec_depth + 1),
                                             pg.drafts[(size_t) i])) {
                            continue;
                        }
                    }
                    if (!(room > 1 && m.draft_block() > 0 && m.seq_pos(a.seq) + m.draft_block() <= m.max_context())) continue;
                    pg.tried[(size_t) i] = 1;
                    dsv.push_back(a.seq);
                    dys.push_back(a.tok);
                    dix.push_back(i);
                }
            }
            const int nd = (int) dsv.size();
            const int db = std::max(1, m.draft_block());
            const int grp_max = std::max(1, vmax / db);
            std::string serr;
            for (int g0 = 0; g0 < nd; g0 += grp_max) {
                const int gn = std::min(grp_max, nd - g0);
                std::vector<std::vector<int>> dd;
                std::vector<std::vector<float>> cc;
                if (!m.pipe_spec_draft(dsv.data() + g0, dys.data() + g0, gn, dd, cc, serr)) {
                    if (gpu_fatal_text(serr)) die_gpu_fatal(serr);
                    std::fprintf(stderr, "ds4: %s\n", serr.c_str());
                    return false;
                }
                for (int j = 0; j < gn; ++j) {
                    pg.drafts[(size_t) dix[(size_t) (g0 + j)]] = std::move(dd[(size_t) j]);
                    confs[(size_t) dix[(size_t) (g0 + j)]] = std::move(cc[(size_t) j]);
                }
            }
            std::vector<int> sv(nn), lens(nn);
            std::vector<std::vector<int>> rows((size_t) nn);
            std::vector<const int*> tps((size_t) nn);
            std::vector<strata::ds4::Model::VerifySpec> vspecs((size_t) nn);
            for (int i = 0; i < nn; ++i) {
                Act& a = *pg.acts[(size_t) i];
                if (pg.tried[(size_t) i]) {
                    const int room = rooms[(size_t) i];
                    std::vector<int>& d = pg.drafts[(size_t) i];
                    const std::vector<float>& cf = confs[(size_t) i];
                    const float cmin = a.r.conf >= 0 ? a.r.conf : conf_min;
                    const float cum_min = a.r.cum >= 0 ? a.r.cum : dspark_cum_default(m);
                    int keep = 0;
                    float cum = 1.0f;
                    while (keep < (int) d.size() && keep < room - 1 && keep < g_spec_depth &&
                           cf[(size_t) keep] >= cmin && (cum *= cf[(size_t) keep]) >= cum_min)
                        ++keep;
                    d.resize((size_t) keep);
                }
                rows[(size_t) i].reserve(1 + pg.drafts[(size_t) i].size());
                rows[(size_t) i].push_back(a.tok);
                for (int dt : pg.drafts[(size_t) i]) rows[(size_t) i].push_back(dt);
                sv[(size_t) i] = a.seq;
                lens[(size_t) i] = (int) rows[(size_t) i].size();
                tps[(size_t) i] = rows[(size_t) i].data();
                vspecs[(size_t) i] = {&pg.drafts[(size_t) i], a.r.temperature, a.r.top_p, a.r.min_p,
                                      a.r.top_k, a.r.seed, a.counter, 0, 1.0f, 0.0f, 0.0f};
            }
            const bool sub_ok = pass0
                ? m.pipe_spec_submit_pass0(sl, sv.data(), tps.data(), lens.data(), nn, vspecs.data(), serr)
                : m.pipe_spec_submit(sl, sv.data(), tps.data(), lens.data(), nn, vspecs.data(), serr);
            if (!sub_ok) {
                if (gpu_fatal_text(serr)) die_gpu_fatal(serr);
                std::fprintf(stderr, "ds4: %s\n", serr.c_str());
                return false;
            }
            for (Act* a : pg.acts) a->inflight = true;
            spipe_slot_used[sl] = true;
            if (pass0) spipe_p0.push_back(std::move(pg));
            else spipe_q.push_back(std::move(pg));
            return true;
        };
        const auto spipe_flush_p0 = [&]() -> bool {
            bool all_ok = true;
            while (!spipe_p0.empty()) {
                SpecPipeGroup pg = std::move(spipe_p0.front());
                spipe_p0.pop_front();
                std::string serr;
                if (!m.pipe_spec_submit_pass1(pg.slot, serr)) {
                    if (gpu_fatal_text(serr)) die_gpu_fatal(serr);
                    std::fprintf(stderr, "ds4: %s\n", serr.c_str());
                    spipe_slot_used[pg.slot] = false;
                    for (Act* a : pg.acts) { a->inflight = false; a->finish = "cancel"; a->done = true; }
                    all_ok = false;
                    continue;
                }
                spipe_q.push_back(std::move(pg));
            }
            return all_ok;
        };
        const auto spipe_take = [&]() {
            if (spipe_q.empty()) return;
            SpecPipeGroup pg = std::move(spipe_q.front());
            spipe_q.pop_front();
            spipe_slot_used[pg.slot] = false;
            const int nn = (int) pg.acts.size();
            std::vector<int> acc((size_t) nn, 0), nxt((size_t) nn, -1);
            std::string serr;
            const bool ok = m.pipe_spec_complete(pg.slot, acc.data(), nxt.data(), serr);
            if (!ok) {
                if (gpu_fatal_text(serr)) die_gpu_fatal(serr);
                std::fprintf(stderr, "ds4: %s\n", serr.c_str());
            }
            for (int i = 0; i < nn; ++i) {
                Act& a = *pg.acts[(size_t) i];
                a.inflight = false;
                if (!ok) { a.finish = "cancel"; a.done = true; continue; }
                const std::vector<int>& d = pg.drafts[(size_t) i];
                const int m_acc = acc[(size_t) i];
                a.counter += (uint64_t) m_acc + 1;
                a.d_off += (long long) d.size();
                a.d_acc += m_acc;
                if (!d.empty()) {
                    if (pg.tried[(size_t) i]) {
                        const float obs = (float) m_acc / (float) d.size();
                        a.spec_ema = 0.70f * a.spec_ema + 0.30f * std::clamp(obs, 0.05f, 0.99f);
                    } else if (g_rest.cfg.enabled) {
                        g_rest.record((int) d.size(), m_acc);
                    }
                } else if (pg.tried[(size_t) i] && strata::ds4::s20::PipeSpecHybridCfg::get().enabled) {
                    a.spec_ema = 0.70f * a.spec_ema + 0.30f * 0.05f;
                }
                a.cool = pg.tried[(size_t) i] && d.empty();
                a.got.assign(d.begin(), d.begin() + m_acc);
                a.got.push_back(nxt[(size_t) i]);
                if (g_rest.cfg.enabled) g_rest.observe_emitted(a.seq, a.got.data(), (int) a.got.size());
                std::reverse(a.got.begin(), a.got.end());
                a.tok = a.got.back();
                a.got.pop_back();
            }
        };
        const auto pipe_drain = [&]() {
            (void) pipe_flush_p0();
            while (!pipe_q.empty()) pipe_take();
            while (!pipe_wait.empty()) {
                const int vmax = std::max(1, m.verify_max());
                std::vector<Act*> grp;
                while (!pipe_wait.empty() && (int) grp.size() < vmax) {
                    grp.push_back(pipe_wait.front());
                    pipe_wait.pop_front();
                }
                if (!grp.empty()) {
                    if (pipe_put(std::move(grp))) pipe_take();
                }
            }
            (void) spipe_flush_p0();
            while (!spipe_q.empty()) spipe_take();
        };
        // STRATA_DS4_READ_PIECES=1 (Project Maya #587, default off): the prompts being read take turns, a piece each (a chunk
        // per pipeline stage: the split's stages all busy), and every running request writes a token between two
        // pieces - a long prompt no longer holds every answer, and a prompt whole in one piece goes ahead of the longer
        // reads.  A prompt read alone goes in one run until a line comes (Model::set_yield).  Off: each prompt is read
        // whole as it arrives, the others waiting.  STRATA_DS4_READ_PIECE=<chunks> a piece is that many chunks a
        // stage (1); STRATA_DS4_READ_ROUNDS=<n> the answers write n tokens each between two pieces (1);
        // DS4_READ_PIECE_TOK=<tokens> caps each interleaved prefill piece explicitly (Sarathi-style stall-free decode).
        const auto env_count = [](const char* name, int dflt) {
            const char* v = std::getenv(name);
            const int x = v != nullptr ? std::atoi(v) : 0;
            return x > 0 ? x : dflt;
        };
        const bool sched_srpt = env_count("DS4_SCHED_SRPT", 0) > 0;
        const double sched_age_ms = (double) env_count("DS4_SCHED_AGE_MS", 2000);
        const bool sched_ftf = env_count("DS4_FIRST_TOKEN_FIRST", 0) > 0;
        const int ftf_max_burst = env_count("DS4_FTF_MAX_BURST", 4);
        const int read_piece_tok = std::max(env_count("DS4_READ_PIECE_TOK", 0), env_count("STRATA_DS4_READ_PIECE_TOK", 0));
        const bool read_pieces = (env_count("STRATA_DS4_READ_PIECES", 0) > 0 || read_piece_tok > 0 || sched_srpt || sched_ftf) &&
                                 m.prompt_chunk() > 0;
        const size_t read_piece = read_piece_tok > 0
                                      ? (size_t) read_piece_tok
                                      : (m.prompt_chunk() > 0 ? (size_t) m.prompt_chunk() * (size_t) m.pipeline_stages() *
                                                                    (size_t) env_count("STRATA_DS4_READ_PIECE", 1)
                                                              : (size_t) m.feed_unit());
        const int read_rounds = env_count("STRATA_DS4_READ_ROUNDS", 1);
        // the reader's lines posted and taken: one waiting, a prompt read alone yields to it
        std::atomic<long long> lines_posted{0};
        long long lines_taken = 0;
        // the Monitor's counters: over everything written since the engine was last idle
        double busy_t1 = 0;
        long long busy_n = 0, busy_io = -1;
        strata::ds4::Stats busy_s;
        std::string err;
        std::fprintf(stderr, "maya ds4 serve: %d conversations at once (--parallel): GEN needs rid=<id>; STOP <rid>\n",
                     nseq);
        const auto bind = [&](int s) {
            const int b = m.seq_bound();
            if (s == b) return;
            held_of[(size_t) b] = std::move(held);
            m.seq_bind(s);
            held = std::move(held_of[(size_t) s]);
            held_of[(size_t) s].clear();
        };
        const auto penalties = [&](const Req& r) {
            m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                            std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                            std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f,
                            std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
        };
        const auto release = [&](const Act& a) {   // (its conversation free for the next request)
            seq_rid[(size_t) a.seq] = -1;
            seq_last_rid[(size_t) a.seq] = a.r.rid;
            seq_used[(size_t) a.seq] = ++use_clock;
            seq_idle_since_ms[(size_t) a.seq] = now_ms();
            in.forget(a.r.rid);
        };
        // Wave S23 Track 1: proactively park idle resident VRAM slots into the 80 GiB Host KV L2 pool
        // whenever HBM2 pool pressure is high or active slots are spilled, freeing HBM2 for immediate auto-promotion.
        const auto proactive_park_idle_l2 = [&]() {
            if (!kv_host_cache.enabled() || !strata::ds4::s23::proactive_l2_park_enabled()) return;
            const double park_now = now_ms();
            bool has_active_spilled = false;
            std::vector<strata::ds4::s66::ParkCandidateS66> cands;
            cands.reserve((size_t) nseq);
            for (int s = 0; s < nseq; ++s) {
                strata::ds4::s66::ParkCandidateS66 c{};
                c.slot = s;
                c.active = (seq_rid[(size_t) s] >= 0);
                c.closed = seq_closed[(size_t) s];
                c.spilled = m.kv_slot_is_spilled(s);
                c.tokens = m.seq_tokens(s).size();
                c.last_used = seq_used[(size_t) s];
                c.idle_ms = (seq_idle_since_ms[(size_t) s] > 0.0)
                                ? std::max(0.0, park_now - seq_idle_since_ms[(size_t) s])
                                : 1e9;
                if (c.spilled && c.tokens > 0 && c.active) has_active_spilled = true;
                cands.push_back(c);
            }
            const int avail_pct = m.kv_min_avail_pct();
            // Wave S66-D3: Enforce idle cooldown (DS4_KV_HOST_PARK_COOLDOWN_MS) + VRAM watermark
            // (DS4_KV_HOST_PARK_VRAM_FREE_PCT) across both resident and HiSparse-spilled open idle
            // slots so hot multi-turn tool callers stay warm in HBM2 between turns.
            const auto victims = strata::ds4::s66::pick_proactive_l2_park_victims_s66(
                cands, kv_host_min, strata::ds4::s23::proactive_l2_park_max(),
                avail_pct, has_active_spilled, strata::ds4::s23::proactive_l2_hot_protect());
            if (victims.empty()) return;
            // Wave S28.1: Drain all in-flight spipe/pipe GPU waves across all 8 GPUs BEFORE bind(v) + m.reset()
            // (cuMemUnmap!), preventing races when a slot parks while companion conversations are in flight.
            pipe_drain();
            const int orig_bound = m.seq_bound();
            for (int v : victims) {
                bind(v);
                if (!seq_closed[(size_t) v] && m.tokens().size() >= kv_host_min) {
                    kv_host_put(/*cur_closed=*/false, seq_last_rid[(size_t) v]);
                }
                m.reset();
                held.clear();
                held_of[(size_t) v].clear();
                seq_closed[(size_t) v] = false;
                seq_idle_since_ms[(size_t) v] = 0.0;
            }
            bind(orig_bound);
        };
        const auto finish_act = [&](Act& a) {
            const double t2 = now_ms();
            std::printf("DONE %lld %lld %zu %.1f %.1f %s %lld %lld %zu 0 0\n", a.r.rid, a.produced, a.r.ids.size(),
                        a.t1 - a.P.t0, t2 - a.t1, a.finish, a.d_acc, a.d_off, a.P.from);
            std::fflush(stdout);
            std::fprintf(stderr,
                         "maya ds4 serve: request %lld: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.2f tok/s, %zu conversations running; drafts %lld of %lld kept)\n",
                         a.r.rid, a.r.ids.size(), a.P.from, a.r.ids.size() - a.P.from, a.t1 - a.P.t0,
                         a.t1 > a.P.t0 ? 1000.0 * (double) (a.r.ids.size() - a.P.from) / (a.t1 - a.P.t0) : 0.0,
                         a.produced, t2 - a.t1, t2 > a.t1 ? 1000.0 * (double) a.produced / (t2 - a.t1) : 0.0,
                         acts.size() + 1, a.d_acc, a.d_off);
            release(a);
        };
        // one round of the running requests: each writes its next token, the model makes the next ones (a plain step, its rounds with
        // drafts alone, or one multi step for several)
        const auto round_turn = [&]() {
        // each running request writes its next token; those whose next one the model must make go below
        std::vector<Act*> need;
        const long long n0 = busy_n;
        size_t n_answer = 0;
        // (with several running, a round's tokens all at once: every one then needs the model in the same step, so
        //  their rounds go through it together - the drafts of each in one window; Project Maya #611)
        size_t several_n = 0;
        for (auto& ap : acts) several_n += ap->reading ? 0 : 1;
        const bool several = several_n > 1;
        std::vector<Act*> ready_ans;
        ready_ans.reserve(acts.size());
        for (auto& ap : acts) {
            if (!ap->reading && !ap->done && !ap->inflight) ready_ans.push_back(ap.get());
        }
        // Wave S66-D2: Isolate >256K ultra-long decoders from <=256K decode batches (1:1 cadence),
        // tracking mid-decode context crossings dynamically from m.seq_pos(seq) BEFORE token emission.
        if (ready_ans.size() > 1 && strata::ds4::s66::MixedPrefillBudgetCfg::get().ultra_decode_iso) {
            std::vector<int64_t> ans_pos;
            ans_pos.reserve(ready_ans.size());
            for (const Act* cand : ready_ans) ans_pos.push_back(m.seq_pos(cand->seq));
            const auto usplit = strata::ds4::s66::partition_ultra_decode(ans_pos);
            if (usplit.is_mixed()) {
                const auto& picked = strata::ds4::s66::select_ultra_decode_turn(usplit, ultra_decode_turn);
                std::vector<Act*> filt;
                filt.reserve(picked.size());
                for (size_t idx : picked) filt.push_back(ready_ans[idx]);
                ready_ans = std::move(filt);
            }
        }
        for (Act* ap : ready_ans) {
            Act& a = *ap;
            ++n_answer;
            for (;;) {
                if (in.stopped(a.r.rid)) {
                    a.finish = "cancel";
                    a.done = true;
                    break;
                }
                std::printf("T %lld %d\n", a.r.rid, a.tok);
                ++a.produced;
                ++busy_n;
                bool eos_tok = false;
                for (int e : eos) eos_tok = eos_tok || a.tok == e;
                if (eos_tok) {
                    a.finish = "stop";
                    a.done = true;
                    break;
                }
                if (a.hold.on_emit(a.tok)) {
                    a.finish = "hold";
                    a.done = true;
                    break;
                }
                if (a.runaway.on_token(a.tok, a.r.ids.data(), a.r.ids.size())) {
                    a.finish = "length";
                    a.done = true;
                    break;
                }
                if (a.produced >= a.limit || m.seq_pos(a.seq) >= m.max_context()) {
                    a.done = true;
                    break;
                }
                if (!a.got.empty()) {
                    a.tok = a.got.back();
                    a.got.pop_back();
                    if (several) continue;
                    break;
                }
                need.push_back(&a);
                break;
            }
        }
        if (busy_n / 8 != n0 / 8) {   // the Monitor's line, every 8 tokens of all of them
            std::string st = stat_text(busy_t1, busy_s, busy_io, busy_n, 0, 0);
            st += " active=" + std::to_string(n_answer);
            std::printf("%s\n", st.c_str());
        }
        std::fflush(stdout);
        size_t in_air = pipe_wait.size();
        for (const PipeGroup& pg : pipe_q) in_air += pg.acts.size();
        for (const PipeGroup& pg : pipe_p0) in_air += pg.acts.size();
        static const int pipe_spec_off_at_env = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_OFF_AT");
            if (v == nullptr) v = std::getenv("STRATA_DS4_PIPE_SPEC_OFF_AT");
            return v != nullptr ? std::max(0, std::atoi(v)) : -1;
        }();
        static const bool spipe_adapt_env = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_ADAPTIVE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        static const int64_t pipe_spec_long_ctx = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_LONG_CTX");
            return v != nullptr ? std::max<int64_t>(0, std::atoll(v)) : 65536LL;
        }();
        static const int pipe_spec_long_off_at = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_LONG_OFF_AT");
            return v != nullptr ? std::max(0, std::atoi(v)) : 16;
        }();
        const auto& sp_s17_g = strata::ds4::s17::PipeSpecS17Cfg::get();
        const auto& sp_s20_g = strata::ds4::s20::PipeSpecHybridCfg::get();
        int eff_spec_off_at = pipe_spec_off_at_env;
        if (sp_s20_g.enabled && m.pipe_spec_ready()) {
            eff_spec_off_at = sp_s20_g.effective_off_at(eff_spec_off_at);
        } else if (eff_spec_off_at < 0) {
            if ((sp_s17_g.fixed_k > 0 || sp_s17_g.rest_only) && m.pipe_spec_ready()) {
                const int nsl_sp = std::min(8, m.pipe_spec_slots());
                const int max_g = std::min(32, std::max(1, m.verify_max()));
                eff_spec_off_at = nsl_sp * max_g + 1;
            } else if (spipe_adapt_env && m.pipe_spec_ready()) {
                const int nsl_sp = std::min(8, m.pipe_spec_slots());
                const int max_g = std::min(32, std::max(1, m.verify_max()));
                eff_spec_off_at = std::min(16, nsl_sp * max_g + 1);
            } else {
                eff_spec_off_at = 8;
            }
        }
        if (eff_spec_off_at > 0 && pipe_spec_long_ctx > 0 && pipe_spec_long_off_at > eff_spec_off_at) {
            int64_t max_pos = 0;
            for (const Act* a : need) max_pos = std::max(max_pos, m.seq_pos(a->seq));
            for (const SpecPipeGroup& pg : spipe_q)
                for (const Act* a : pg.acts) max_pos = std::max(max_pos, m.seq_pos(a->seq));
            for (const SpecPipeGroup& pg : spipe_p0)
                for (const Act* a : pg.acts) max_pos = std::max(max_pos, m.seq_pos(a->seq));
            if (max_pos >= pipe_spec_long_ctx) eff_spec_off_at = pipe_spec_long_off_at;
        }
        const auto& spec_iso = strata::ds4::s19::SpecIsolationCfg::get();
        std::vector<strata::ds4::s19::SpecSlotInfo> iso_info;
        strata::ds4::s19::SpecPartition iso_part;
        if (spec_iso.enabled && !need.empty()) {
            iso_info.resize(need.size());
            for (size_t i = 0; i < need.size(); ++i) {
                Act& a = *need[i];
                const int raw_r = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                iso_info[i].want_spec = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                iso_info[i].has_pen = a.r.pen_n != 0 &&
                                      (a.r.pen_repeat != 1.0f || a.r.pen_freq != 0.0f || a.r.pen_present != 0.0f);
                iso_info[i].clamped_room = a.hold.clamp_room(std::max(1, raw_r), a.produced);
            }
            iso_part = strata::ds4::s19::partition_spec_batch(iso_info);
        }
        const bool iso_mixed = spec_iso.enabled && iso_part.is_mixed();
        const size_t spec_count_eff = iso_mixed ? iso_part.spec_idx.size() : (need.size() + in_air);
        const bool spec_yields_to_pipe = eff_spec_off_at > 0 && (spec_count_eff >= (size_t) eff_spec_off_at);
        bool all_pipe_ok = true;
        for (Act* a : need) {
            const bool want_s = !spec_yields_to_pipe && (a->r.spec < 0 ? spec : a->r.spec != 0) &&
                                (m.draft_block() > 0 || (iso_mixed && g_rest.cfg.enabled));
            const bool has_pen = a->r.pen_n != 0 && (a->r.pen_repeat != 1.0f || a->r.pen_freq != 0.0f || a->r.pen_present != 0.0f);
            if (want_s || has_pen) { all_pipe_ok = false; break; }
        }
        // Wave S27.6: Exit non-speculative pipe_q cleanly once concurrency drops below eff_spec_off_at
        // and agents want speculative drafting (fixes sticky pipe_q lock-in with 0/0 drafts after bursts).
        const bool keep_pipe_active = (!pipe_q.empty() || !pipe_p0.empty() || !pipe_wait.empty()) &&
                                      all_pipe_ok;
        if (m.pipe_ready() && spipe_q.empty() && spipe_p0.empty() && (keep_pipe_active || (all_pipe_ok && need.size() + in_air >= (size_t) pipe_min))) {
            if (m.pipe_tick_due()) {
                pipe_drain();
                m.pipe_tick();
            }
            for (Act* a : need) { a->inflight = true; pipe_wait.push_back(a); }
            need.clear();
            const int nsl = m.pipe_slots();
            const int vmax = std::max(1, m.verify_max());
            static const int pipe_bs_env = [] {
                const char* v = std::getenv("DS4_PIPE_BS");
                return v != nullptr ? std::atoi(v) : 32;
            }();
            const size_t bs_cap = (size_t) std::clamp(pipe_bs_env > 0 ? pipe_bs_env : vmax, 1, vmax);
            size_t n_active = pipe_wait.size();
            for (const PipeGroup& pg : pipe_q) n_active += pg.acts.size();
            for (const PipeGroup& pg : pipe_p0) n_active += pg.acts.size();
            const size_t bs_eff = std::max<size_t>(1, std::min<size_t>(bs_cap, (n_active + (size_t) nsl - 1) / (size_t) nsl));
            if (pipe_wf) {
                while ((int) (pipe_q.size() + pipe_p0.size()) < nsl && !pipe_wait.empty()) {
                    const size_t bs = std::min<size_t>(bs_eff, pipe_wait.size());
                    std::vector<Act*> grp;
                    grp.reserve(bs);
                    for (size_t i = 0; i < bs; ++i) {
                        grp.push_back(pipe_wait.front());
                        pipe_wait.pop_front();
                    }
                    if (!pipe_put_p0(std::move(grp))) { pipe_drain(); return; }
                }
                if (pipe_q.empty() && !pipe_p0.empty()) {
                    if (!pipe_flush_p0()) { pipe_drain(); return; }
                }
                if (!pipe_q.empty()) pipe_take();
                return;
            }
            while ((int) pipe_q.size() < nsl && !pipe_wait.empty()) {
                const size_t bs = std::min<size_t>(bs_eff, pipe_wait.size());
                std::vector<Act*> grp;
                grp.reserve(bs);
                for (size_t i = 0; i < bs; ++i) {
                    grp.push_back(pipe_wait.front());
                    pipe_wait.pop_front();
                }
                if (!pipe_put(std::move(grp))) { pipe_drain(); return; }
            }
            if (!pipe_q.empty()) pipe_take();
            return;
        }
        if (!pipe_q.empty() || !pipe_p0.empty() || !pipe_wait.empty()) pipe_drain();
        size_t sin_air = 0;
        for (const SpecPipeGroup& pg : spipe_q) sin_air += pg.acts.size();
        for (const SpecPipeGroup& pg : spipe_p0) sin_air += pg.acts.size();
        const int spipe_nsl = m.pipe_spec_ready() ? std::min(8, m.pipe_spec_slots()) : 0;
        static const bool spipe_adapt_cap = [] {
            const char* v = std::getenv("DS4_PIPE_SPEC_ADAPTIVE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const size_t spipe_max_grp = (spipe_adapt_cap || sp_s17_g.fixed_k > 0 || sp_s17_g.rest_only || sp_s20_g.enabled)
            ? (size_t) std::min(32, std::max(1, m.verify_max()))
            : (size_t) std::min(10, std::max(1, m.verify_max() / std::max(1, 1 + m.draft_block())));
        bool spipe_ok = spipe_nsl >= 2 && (need.size() + sin_air >= (size_t) spipe_min) &&
                        (need.size() + sin_air <= (size_t) spipe_nsl * spipe_max_grp);
        for (Act* a : need) {
            if (!spipe_ok) break;
            const bool has_pen = a->r.pen_n != 0 && (a->r.pen_repeat != 1.0f || a->r.pen_freq != 0.0f || a->r.pen_present != 0.0f);
            if (has_pen) spipe_ok = false;
        }
        if (spipe_ok && iso_mixed) {
            const int vmax_sp = std::max(1, m.verify_max());
            if (!strata::ds4::s19::can_share_mixed_spipe(
                    iso_part, spipe_nsl, (int) spipe_max_grp, vmax_sp, (int) sin_air, spipe_min)) {
                spipe_ok = false;
            }
        }
        if (spipe_ok) {
            if (m.pipe_tick_due()) {
                pipe_drain();
                m.pipe_tick();
            }
            const size_t in_use = spipe_q.size() + spipe_p0.size();
            const size_t free_slots = (size_t) std::max(0, spipe_nsl - (int) in_use);
            if (in_use > 0 && need.size() > free_slots * spipe_max_grp) pipe_drain();
            const size_t free_n = (size_t) std::max(0, spipe_nsl - (int) (spipe_q.size() + spipe_p0.size()));
            size_t spipe_air_now = 0;
            for (const SpecPipeGroup& pg0 : spipe_q) spipe_air_now += pg0.acts.size();
            for (const SpecPipeGroup& pg0 : spipe_p0) spipe_air_now += pg0.acts.size();
            const int spipe_total_b = (int) (need.size() + spipe_air_now);
            const size_t k = std::min<size_t>(free_n, need.size());
            size_t off = 0;
            bool ok_all = true;
            for (size_t gi = 0; gi < k && off < need.size() && ok_all; ++gi) {
                const size_t rem = need.size() - off;
                const size_t sz = std::min(spipe_max_grp, (rem + (k - gi) - 1) / (k - gi));
                std::vector<Act*> g(need.begin() + (ptrdiff_t) off, need.begin() + (ptrdiff_t) (off + sz));
                if (!spipe_put(std::move(g), pipe_wf, spipe_total_b)) { ok_all = false; break; }
                off += sz;
            }
            if (ok_all && off == need.size()) {
                if (spipe_q.empty() && !spipe_p0.empty()) {
                    if (!spipe_flush_p0()) {
                        pipe_drain();
                        return;
                    }
                }
                if (!spipe_q.empty()) { spipe_take(); return; }
            }
            // Fallback: drain anything submitted and process remaining need[off..] cleanly below (no dropped/dup tokens).
            pipe_drain();
            need.erase(need.begin(), need.begin() + (ptrdiff_t) off);
        }
        if (!spipe_q.empty() || !spipe_p0.empty()) pipe_drain();
        // S19-A2: Split nospec slots onto full-width step_multi ONLY when combining in one
        // verify_multi pass would starve spec slots below 2 rows each (nospec + 2*spec > vmax).
        // Small mixed batches (e.g. 3 spec + 1 cool <= 64) stay in ONE verify_multi pass using
        // mixed_spec_share() so cooldown rounds never pay a 2x forward-pass latency penalty!
        const bool split_mixed_verify =
            iso_mixed && need.size() > 1 &&
            iso_part.spec_idx.size() + iso_part.nospec_idx.size() == need.size() &&
            strata::ds4::s19::should_split_mixed_verify(
                (int) iso_part.spec_idx.size(), (int) iso_part.nospec_idx.size(), std::max(1, m.verify_max()));
        if (split_mixed_verify) {
            std::vector<Act*> spec_need, nospec_need;
            spec_need.reserve(iso_part.spec_idx.size());
            nospec_need.reserve(iso_part.nospec_idx.size());
            for (int idx : iso_part.spec_idx) spec_need.push_back(need[(size_t) idx]);
            for (int idx : iso_part.nospec_idx) nospec_need.push_back(need[(size_t) idx]);
            const int vmax_ns = std::max(1, m.verify_max());
            for (size_t b0 = 0; b0 < nospec_need.size(); b0 += (size_t) vmax_ns) {
                const size_t b1 = std::min(nospec_need.size(), b0 + (size_t) vmax_ns);
                const int bsz = (int) (b1 - b0);
                if (bsz == 1) {
                    Act& a = *nospec_need[b0];
                    bind(a.seq);
                    penalties(a.r);
                    int off_ns = 0, acc_ns = 0;
                    if (!round(m, a.tok, 1, false, a.r.conf >= 0 ? a.r.conf : conf_min, a.r.temperature, a.r.top_p,
                               a.r.top_k, a.r.min_p, a.r.seed, a.counter, a.got, off_ns, acc_ns, err, a.r.cum)) {
                        if (gpu_fatal_text(err)) die_gpu_fatal(err);
                        std::fprintf(stderr, "ds4: %s\n", err.c_str());
                        a.finish = "cancel";
                        a.done = true;
                    } else {
                        std::reverse(a.got.begin(), a.got.end());
                        a.tok = a.got.back();
                        a.got.pop_back();
                        a.cool = false;
                    }
                    continue;
                }
                std::vector<int> sv((size_t) bsz), tv((size_t) bsz);
                for (int i = 0; i < bsz; ++i) {
                    sv[(size_t) i] = nospec_need[b0 + (size_t) i]->seq;
                    tv[(size_t) i] = nospec_need[b0 + (size_t) i]->tok;
                }
                if (!m.step_multi(sv.data(), tv.data(), bsz, err)) {
                    if (gpu_fatal_text(err)) die_gpu_fatal(err);
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    for (int i = 0; i < bsz; ++i) {
                        nospec_need[b0 + (size_t) i]->finish = "cancel";
                        nospec_need[b0 + (size_t) i]->done = true;
                    }
                } else {
                    for (int i = 0; i < bsz; ++i) {
                        Act& a = *nospec_need[b0 + (size_t) i];
                        penalties(a.r);
                        a.tok = m.sample_multi(i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                               a.counter++);
                        a.cool = false;
                    }
                }
            }
            need = std::move(spec_need);
        }
        if (need.size() == 1) {   // alone (or the last of several still running): its rounds, as with one conversation
            Act& a = *need[0];
            bind(a.seq);
            const int raw_room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.pos());
            const int room = a.hold.clamp_room(raw_room, a.produced);
            penalties(a.r);
            int off = 0, acc = 0;
            const bool try_spec = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
            if (!round(m, a.tok, room, try_spec, a.r.conf >= 0 ? a.r.conf : conf_min, a.r.temperature, a.r.top_p,
                       a.r.top_k, a.r.min_p, a.r.seed, a.counter, a.got, off, acc, err, a.r.cum)) {
                if (gpu_fatal_text(err)) die_gpu_fatal(err);
                std::fprintf(stderr, "ds4: %s\n", err.c_str());
                a.finish = "cancel";
                a.done = true;
            } else {
                a.d_off += off;
                a.d_acc += acc;
                a.cool = try_spec && m.draft_block() > 0 && off == 0;
                std::reverse(a.got.begin(), a.got.end());
                a.tok = a.got.back();
                a.got.pop_back();
            }
        } else if (need.size() > 1) {   // several: slice into batches <= verify_max() so --parallel > kWin runs cleanly
            const std::vector<Act*> need_all = std::move(need);
            const int vmax = std::max(1, m.verify_max());
            const int slice_max = (split_mixed_verify && vmax >= 2) ? std::max(1, vmax / 2) : vmax;
            for (size_t b0 = 0; b0 < need_all.size(); b0 += (size_t) slice_max) {
            const size_t b1 = std::min(need_all.size(), b0 + (size_t) slice_max);
            std::vector<Act*> need(need_all.begin() + (ptrdiff_t) b0, need_all.begin() + (ptrdiff_t) b1);
            const int nn = (int) need.size(), share = vmax / nn;
            int n_spec_b = 0;
            if (spec_iso.enabled) {
                for (int i = 0; i < nn; ++i) {
                    const Act& a = *need[(size_t) i];
                    const int base_r = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    const int cl_r = a.hold.clamp_room(base_r, a.produced);
                    const bool ws = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                    if (ws && cl_r > 1) ++n_spec_b;
                }
            }
            const int spec_share_b = strata::ds4::s19::mixed_spec_share(vmax, nn, n_spec_b, spec_iso.enabled);
            const auto cancel_all = [&] {
                if (gpu_fatal_text(err)) die_gpu_fatal(err);
                std::fprintf(stderr, "ds4: %s\n", err.c_str());
                for (Act* a : need) {
                    a->finish = "cancel";
                    a->done = true;
                }
            };
            std::vector<std::vector<int>> drafts((size_t) nn);
            std::vector<std::vector<float>> confs((size_t) nn);
            std::vector<char> tried((size_t) nn, 0);
            std::vector<char> pld_used((size_t) nn, 0);
            std::vector<char> rest_used((size_t) nn, 0);
            std::vector<int> rooms((size_t) nn, 1), dsv, dys, dix;   // (the ones that draft: conversation, y, index)
            bool any = false, failed = false;
            for (int i = 0; i < nn; ++i) {
                Act& a = *need[(size_t) i];
                const bool want_spec = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                const int slot_cap = (spec_iso.enabled && want_spec) ? spec_share_b : share;
                room = a.hold.clamp_room(std::max(1, std::min(room, want_spec ? slot_cap : 1)), a.produced);
                rooms[(size_t) i] = room;
                if (!want_spec) continue;
                if (spec_iso.enabled && g_rest.cfg.enabled && room > 2) {
                    if (g_rest.propose(m.seq_tokens(a.seq), a.tok, room, drafts[(size_t) i]) > 0) {
                        rest_used[(size_t) i] = 1;
                        any = true;
                        continue;
                    }
                }
                if (g_suffix.cfg.enabled && g_suffix.cfg.try_before_dspark && room > 2) {
                    if (g_suffix.propose(a.seq, m.seq_tokens(a.seq), a.tok, std::min(room, g_spec_depth + 1),
                                         drafts[(size_t) i])) {
                        pld_used[(size_t) i] = 1;
                        any = true;
                        continue;
                    }
                }
                if (!(room > 1 && m.draft_block() > 0)) continue;
                tried[(size_t) i] = 1;
                dsv.push_back(a.seq);
                dys.push_back(a.tok);
                dix.push_back(i);
            }
            // Grouped batched drafting (<= grp_max convs per draft_multi pass so >win_max/d_block never collapses
            // to serial per-conversation drafts).
            const int nd = (int) dsv.size();
            const int db = std::max(1, m.draft_block());
            const int grp_max = std::max(1, vmax / db);
            for (int g0 = 0; g0 < nd && !failed; g0 += grp_max) {
                const int gn = std::min(grp_max, nd - g0);
                if (gn > 1 && m.can_draft_multi(dsv.data() + g0, gn)) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    failed = !m.draft_multi(dsv.data() + g0, dys.data() + g0, gn, dd, cc, err);
                    for (int j = 0; j < gn && !failed; ++j) {
                        drafts[(size_t) dix[(size_t) (g0 + j)]] = std::move(dd[(size_t) j]);
                        confs[(size_t) dix[(size_t) (g0 + j)]] = std::move(cc[(size_t) j]);
                    }
                } else {
                    for (int j = 0; j < gn && !failed; ++j) {
                        bind(dsv[(size_t) (g0 + j)]);
                        failed = !m.draft(dys[(size_t) (g0 + j)], drafts[(size_t) dix[(size_t) (g0 + j)]],
                                          confs[(size_t) dix[(size_t) (g0 + j)]], err);
                    }
                }
            }
            for (int i = 0; i < nn && !failed; ++i) {
                if (!tried[(size_t) i]) continue;
                Act& a = *need[(size_t) i];
                const int room = rooms[(size_t) i];
                std::vector<int>& d = drafts[(size_t) i];
                const std::vector<float>& conf = confs[(size_t) i];
                const float cmin = a.r.conf >= 0 ? a.r.conf : conf_min;
                const float cum_min = a.r.cum >= 0 ? a.r.cum : dspark_cum_default(m);
                int keep = 0;
                float cum = 1.0f;
                while (keep < (int) d.size() && keep < room - 1 && keep < g_spec_depth && conf[(size_t) keep] >= cmin &&
                       (cum *= conf[(size_t) keep]) >= cum_min)
                    ++keep;
                d.resize((size_t) keep);
                any = any || keep > 0;
            }
            if (failed) cancel_all();
            else if (!any) {
                std::vector<int> sv, tv;
                for (Act* a : need) {
                    sv.push_back(a->seq);
                    tv.push_back(a->tok);
                }
                if (!m.step_multi(sv.data(), tv.data(), nn, err)) cancel_all();
                else
                    for (int i = 0; i < nn; ++i) {
                        Act& a = *need[(size_t) i];
                        penalties(a.r);
                        a.tok = m.sample_multi(i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                               a.counter++);
                        a.cool = tried[(size_t) i] != 0;   // (its drafter tried and kept none: rests a round)
                    }
            } else {
                std::vector<std::vector<int>> rows((size_t) nn);
                std::vector<const int*> tp((size_t) nn);
                std::vector<int> sv((size_t) nn), lens((size_t) nn);
                for (int i = 0; i < nn; ++i) {
                    rows[(size_t) i].push_back(need[(size_t) i]->tok);
                    rows[(size_t) i].insert(rows[(size_t) i].end(), drafts[(size_t) i].begin(), drafts[(size_t) i].end());
                    tp[(size_t) i] = rows[(size_t) i].data();
                    lens[(size_t) i] = (int) rows[(size_t) i].size();
                    sv[(size_t) i] = need[(size_t) i]->seq;
                }
                if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), nn, err)) cancel_all();
                else {
                    std::vector<strata::ds4::Model::VerifySpec> vsp((size_t) nn);
                    std::vector<int> vaccs((size_t) nn, 0), vnext((size_t) nn, -1);
                    for (int i = 0; i < nn; ++i) {
                        Act& a = *need[(size_t) i];
                        vsp[(size_t) i].drafts = &drafts[(size_t) i];
                        vsp[(size_t) i].temperature = a.r.temperature;
                        vsp[(size_t) i].top_p = a.r.top_p;
                        vsp[(size_t) i].top_k = a.r.top_k;
                        vsp[(size_t) i].min_p = a.r.min_p;
                        vsp[(size_t) i].seed = a.r.seed;
                        vsp[(size_t) i].counter = a.counter;
                        vsp[(size_t) i].pen_n = a.r.pen_n < 0 ? INT_MAX : a.r.pen_n;
                        vsp[(size_t) i].pen_repeat = a.r.pen_repeat;
                        vsp[(size_t) i].pen_freq = a.r.pen_freq;
                        vsp[(size_t) i].pen_present = a.r.pen_present;
                    }
                    if (!m.verify_multi_batch(vsp.data(), nn, vaccs.data(), vnext.data(), err)) cancel_all();
                    else
                        for (int i = 0; i < nn; ++i) {
                            Act& a = *need[(size_t) i];
                            const std::vector<int>& d = drafts[(size_t) i];
                            const int acc = vaccs[(size_t) i], next = vnext[(size_t) i];
                            a.counter += (unsigned long long) acc + 1;
                            a.d_off += (long long) d.size();
                            a.d_acc += acc;
                            if (pld_used[(size_t) i]) g_suffix.record(a.seq, (int) d.size(), acc);
                            else if (rest_used[(size_t) i]) g_rest.record((int) d.size(), acc);
                            a.cool = tried[(size_t) i] && !pld_used[(size_t) i] && !rest_used[(size_t) i] && d.empty();
                            a.got.assign(d.begin(), d.begin() + acc);
                            a.got.push_back(next);
                            if (g_rest.cfg.enabled) g_rest.observe_emitted(a.seq, a.got.data(), (int) a.got.size());
                            std::reverse(a.got.begin(), a.got.end());
                            a.tok = a.got.back();
                            a.got.pop_back();
                        }
                }
            }
            }   // end batch slice loop
        }
        };
        // its prompt read: its first token picked, and it writes from the next turn on
        const auto start_answer = [&](Act& a) {
            prompt_end(a.P);
            a.reading = false;
            a.t1 = now_ms();
            a.limit = a.r.max_new > 0 ? a.r.max_new : m.max_context() - (long long) a.r.ids.size();
            a.hold.init(a.r.hold_n, a.r.hold_end, a.r.hold_brake);
            a.runaway.init(strata::ds4::s19::RunawayCfg::get(), a.r.ids.data(), a.r.ids.size());
            penalties(a.r);
            a.tok = m.sample(a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed, a.counter++);
        };
        // the next `piece` tokens of its prompt into its conversation (a STOP ends it here, its DONE written); `yield`:
        // the piece ends early at a chunk the model reaches once a line is waiting
        const auto read_turn = [&](Act& a, size_t piece, bool yield, double yield_budget_ms = 0.0) {
            bind(a.seq);
            if (!a.P.imgs.empty()) m.set_images(a.P.imgs);
            else m.set_images({});
            const long long rid = a.r.rid;
            const double rt_t0 = (yield_budget_ms > 0.0) ? now_ms() : 0.0;
            std::function<bool()> y;
            if (yield || yield_budget_ms > 0.0) {
                y = [&, yield, rt_t0, yield_budget_ms] {
                    if (yield && lines_posted.load(std::memory_order_acquire) != lines_taken) return true;
                    if (yield_budget_ms > 0.0 && (now_ms() - rt_t0) >= yield_budget_ms) return true;
                    return false;
                };
            }
            const bool read = prompt_piece(a.r, " " + std::to_string(rid), [&in, rid] { return in.stopped(rid); }, a.P,
                                           piece, y);
            if (!read) {
                a.ended = a.done = true;
                return;
            }
            if (a.P.done == a.r.ids.size()) start_answer(a);
        };
        // a prompt whole in one piece (or short interactive <= short_prompt_max) joins ahead of longer reads
        const auto one_piece = [&](const Act* a) {
            const size_t rem = a->r.ids.size() > a->P.done ? a->r.ids.size() - a->P.done : 0u;
            return rem <= read_piece || interleave.cfg.is_short_prompt(rem);
        };
        const auto join_read = [&](Act* a) {
            if (!one_piece(a)) {
                read_line.push_back(a);
                return;
            }
            auto at = read_line.begin();
            while (at != read_line.end() && one_piece(*at)) ++at;
            read_line.insert(at, a);
        };
        // a GEN line into a free conversation: its prompt begun, and read in turn (arrival, or with pictures: whole now)
        const auto admit = [&](const std::string& ln) {
            const bool geni = ln.rfind("GENI ", 0) == 0 || ln.rfind("GENIB ", 0) == 0;
            auto a = std::make_unique<Act>();
            Req& r = a->r;
            if (!parse_gen(ln, r, geni)) {
                std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
                std::fflush(stdout);
                return;
            }
            if (r.rid < 0) {
                std::printf("ERR this engine runs several conversations: GEN needs rid=<id>\n");
                std::fflush(stdout);
                return;
            }
            if (in.stopped(r.rid)) {
                std::printf("DONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.ids.size());
                std::fflush(stdout);
                in.forget(r.rid);
                return;
            }
            // Check for any free slot BEFORE draining DS4_PIPE or mutating bindings.
            if (std::find(seq_rid.begin(), seq_rid.end(), -1LL) == seq_rid.end()) {
                waiting.push_front(ln);
                return;
            }
            // Drain any in-flight DS4_PIPE stages BEFORE scanning/binding idle slots so seq_park/seq_unpark
            // can never race with bind(s) and corrupt a slot's pos/toks (BUG-25).
            pipe_drain();
            // the conversation: the idle one the prompt reuses the most of (its whole state continued, else a
            // checkpoint it can go back to), else matching cache_key, else an empty one, else the least recently used
            int best = -1;
            int64_t best_u = -1;
            bool best_kmatch = false;
            for (int s = 0; s < nseq; ++s) {
                if (seq_rid[(size_t) s] >= 0) continue;
                bind(s);
                const auto& st = m.tokens();
                size_t c = 0;
                while (c < st.size() && c < r.ids.size() && st[c] == r.ids[c]) ++c;
                int64_t u = 0;
                if (!st.empty() && c == st.size() && st.size() < r.ids.size()) u = (int64_t) st.size();
                else if (c > 0) u = std::max<int64_t>(0, m.restorable((int64_t) std::min(c, r.ids.size() - 1)));
                const bool kmatch = !r.cache_key.empty() && seq_cache_key[(size_t) s] == r.cache_key;
                bool better = best < 0 || u > best_u;
                if (!better && u == best_u) {
                    if (kmatch != best_kmatch) better = kmatch;
                    else if (st.empty() != m.seq_tokens(best).empty()) better = st.empty();
                    else if (seq_closed[(size_t) s] != seq_closed[(size_t) best]) better = seq_closed[(size_t) s];
                    else better = seq_used[(size_t) s] < seq_used[(size_t) best];
                }
                if (better) best = s, best_u = u, best_kmatch = kmatch;
            }
            if (best < 0) {   // (the server gives each conversation one request: a request over that waits)
                waiting.push_front(ln);
                return;
            }
            // Single-flight in-flight prefix gate (DS4_PREFIX_INFLIGHT=1): if an active reading leader is prefilling
            // a shared prefix >= prefix_inflight_min that meaningfully beats our best already-ready resident/L2 reuse
            // (Wave S66: skips waiting when already-ready reuse covers within DS4_PREFIX_INFLIGHT_MIN_GAIN or
            // >= DS4_PREFIX_INFLIGHT_MAX_READY_PCT%), park until the leader checkpoints/completes that shared prefix!
            if (prefix_share_on && prefix_inflight_on && reuse && !geni && r.ids.size() > prefix_inflight_min) {
                const size_t inflight_min_gain = strata::ds4::s66::prefix_inflight_min_gain();
                const int inflight_max_ready_pct = strata::ds4::s66::prefix_inflight_max_ready_pct();
                size_t ready_reuse = best_u > 0 ? (size_t) best_u : 0u;
                for (int s = 0; s < nseq; ++s) {
                    const auto& ot = m.seq_tokens(s);
                    size_t k = 0;
                    while (k < ot.size() && k < r.ids.size() - 1 && ot[k] == r.ids[k]) ++k;
                    if (k > ready_reuse && k >= 16) {
                        const int64_t cl = m.seq_clonable_prefix(s, (int64_t) k);
                        if (cl > (int64_t) ready_reuse) ready_reuse = (size_t) cl;
                    }
                }
                if (kv_host_cache.enabled()) {
                    static const std::vector<strata::ds4::SlotPic> kNoPics;
                    size_t l2_ready = 0;
                    (void) kv_host_cache.pick(r.ids, kNoPics, ready_reuse, l2_ready);
                    if (l2_ready > ready_reuse) ready_reuse = l2_ready;
                }
                Act* best_leader = nullptr;
                size_t best_target = 0;
                for (auto& up : acts) {
                    if (!up->reading || up->done || up->ended || !up->P.pics.empty()) continue;
                    size_t lcp = 0;
                    const size_t cap = std::min(up->r.ids.size(), r.ids.size());
                    while (lcp + 1 < cap && up->r.ids[lcp] == r.ids[lcp]) ++lcp;
                    if (!strata::ds4::s66::should_wait_inflight_prefix(
                            lcp, ready_reuse, prefix_inflight_min, inflight_min_gain, inflight_max_ready_pct)) continue;
                    // Pick an existing planned cut on the leader <= lcp (or prompt end - 1, or inject a shared mark)
                    size_t target = 0;
                    if (lcp == up->r.ids.size() - 1 && up->P.done < lcp) {
                        target = lcp;
                    } else {
                        for (size_t ci = up->P.next_cut; ci < up->P.cuts.size(); ++ci) {
                            const size_t cp = (size_t) up->P.cuts[ci].pos;
                            if (cp <= lcp && cp > up->P.done && cp > target) target = cp;
                        }
                        if (target < prefix_inflight_min && up->P.done < lcp && m.marks_cap() > 0 && lcp < up->r.ids.size() - 1) {
                            target = lcp;
                        }
                    }
                    if (strata::ds4::s66::should_wait_inflight_prefix(
                            target, ready_reuse, prefix_inflight_min, inflight_min_gain, inflight_max_ready_pct) &&
                        target > best_target) {
                        best_leader = up.get();
                        best_target = target;
                    }
                }
                if (best_leader != nullptr) {
                    // Ensure the leader actually checkpoints best_target if it is a strictly interior point
                    if (best_target > best_leader->P.done && best_target + 1 < best_leader->r.ids.size() && m.marks_cap() > 0) {
                        bool found_cut = false;
                        for (size_t ci = best_leader->P.next_cut; ci < best_leader->P.cuts.size(); ++ci) {
                            if ((size_t) best_leader->P.cuts[ci].pos == best_target) {
                                best_leader->P.cuts[ci].shared = true;
                                found_cut = true;
                                break;
                            }
                        }
                        if (!found_cut &&
                            best_leader->P.cuts.size() - best_leader->P.next_cut < (size_t) strata::ds4::kMarksMax) {
                            auto it = best_leader->P.cuts.begin() + (long) best_leader->P.next_cut;
                            while (it != best_leader->P.cuts.end() && (size_t) it->pos < best_target) ++it;
                            best_leader->P.cuts.insert(it, strata::ds4::MarkAt{(int64_t) best_target, true});
                        }
                    }
                    prefix_wait.push_back({ln, r.rid, r.ids.size(), best_leader->r.rid, best_target});
                    static int inflight_logs = 0;
                    if (inflight_logs < 16) {
                        ++inflight_logs;
                        std::fprintf(stderr,
                                     "ds4: prefix inflight gate (DS4_PREFIX_INFLIGHT=1): rid=%lld waits on leader rid=%lld (target=%zu tok, ready=%zu)\n",
                                     r.rid, best_leader->r.rid, best_target, ready_reuse);
                    }
                    return;
                }
            }
            pipe_drain();
            bind(best);
            const bool prev_closed = seq_closed[(size_t) best];
            const long long prev_rid = seq_last_rid[(size_t) best];
            seq_closed[(size_t) best] = false;
            m.seq_set_closed(best, false);
            seq_used[(size_t) best] = ++use_clock;
            seq_idle_since_ms[(size_t) best] = 0.0;
            seq_cache_key[(size_t) best] = r.cache_key;
            a->admit_ms = now_ms();
            if (acts.empty()) m.begin_request();   // (DISK_SKIP_AUTO: between requests only - none runs now)
            const long long rid = r.rid;
            std::vector<int> act_seqs;
            act_seqs.reserve(acts.size());
            for (const auto& up : acts) act_seqs.push_back(up->seq);
            if (!prompt_begin(r, geni, " " + std::to_string(rid), a->P, &held_of, &act_seqs, prev_closed, prev_rid)) {
                in.forget(rid);
                return;
            }
            a->seq = best;
            a->reading = true;
            while (a->P.next_cut < a->P.cuts.size() && (size_t) a->P.cuts[a->P.next_cut].pos <= a->P.done) ++a->P.next_cut;
            const bool no_pen_admit = r.pen_n == 0 || (r.pen_repeat == 1.0f && r.pen_freq == 0.0f && r.pen_present == 0.0f);
            const size_t admit_pf_max = std::max(pipe_pf_max, strata::ds4::s66::PipeFeedConcCfg::get().max_conc);
            const bool defer_pipe_pf = pipe_pf_on && m.pipe_ready() && a->P.pics.empty() &&
                                       no_pen_admit && r.ids.size() > a->P.done && (r.ids.size() - a->P.done <= admit_pf_max);
            // Never run synchronous read_turn() inside admit() (kLine priority) while other prompts/answers are active,
            // preventing long/marked prompts (including CUA GENI with per-Act P.imgs) from starving queued/decoding agents!
            const size_t admit_rem = r.ids.size() > a->P.done ? r.ids.size() - a->P.done : 0u;
            const bool chunk_for_interleave = interleave.should_chunk_admit(admit_rem, m.prompt_chunk());
            if (!read_pieces && !chunk_for_interleave && !defer_pipe_pf && read_line.empty() && acts.empty()) {
                read_turn(*a, r.ids.size(), false);
                if (a->ended) {
                    in.forget(rid);
                    return;
                }
            }
            seq_rid[(size_t) best] = rid;
            if (acts.empty()) {
                busy_t1 = now_ms();
                busy_n = 0;
                busy_s = m.stats();
                busy_io = io_read_bytes();
            }
            if (a->reading) join_read(a.get());
            acts.push_back(std::move(a));
        };
        // the loop's events (ds4_evt.hpp, Project Maya #587), run one at a time on this thread: the reader's lines, then the
        // turns - a token of every answer running (a round), or the next prompt's piece, in turn.  A line outranks a
        // turn, so every request that came is admitted before the next one; nothing polls: with no request running
        // the engine waits for a line
        enum : int { kTurn = 1, kLine = 2 };
        strata::ds4::evt::Engine eng;
        bool quit = false;
        bool turn_queued = false;   // (one turn in the queue at a time: each queues the next as it ends)
        int rounds = 0;             // (the rounds since the last piece)
        int ftf_burst = 0;          // (consecutive FIRST_TOKEN_FIRST prefill pieces without a decode round)
        const auto admit_waiting = [&] {
            while (!quit && !waiting.empty() && std::find(seq_rid.begin(), seq_rid.end(), -1LL) != seq_rid.end()) {
                const std::string g = waiting.front();
                waiting.pop_front();
                admit(g);
            }
        };
        const auto release_prefix_waiters = [&]() -> bool {
            if (prefix_wait.empty()) return false;
            bool woke = false;
            std::deque<PrefixWait> stay;
            std::vector<std::string> ready_lns;
            while (!prefix_wait.empty()) {
                PrefixWait w = std::move(prefix_wait.front());
                prefix_wait.pop_front();
                if (quit || in.stopped(w.rid)) {
                    std::printf("DONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", w.rid, w.prompt_len);
                    std::fflush(stdout);
                    in.forget(w.rid);
                    continue;
                }
                const Act* ldr = nullptr;
                for (const auto& up : acts) {
                    if (up->r.rid == w.leader_rid) { ldr = up.get(); break; }
                }
                const bool leader_ready = (ldr == nullptr) || !ldr->reading || ldr->done || ldr->ended ||
                                          ldr->P.done >= w.target_pos;
                if (leader_ready) {
                    ready_lns.push_back(std::move(w.ln));
                    woke = true;
                } else {
                    stay.push_back(std::move(w));
                }
            }
            prefix_wait = std::move(stay);
            // Push woken waiters to the front of waiting in arrival order so they clone immediately
            for (auto it = ready_lns.rbegin(); it != ready_lns.rend(); ++it)
                waiting.push_front(std::move(*it));
            return woke;
        };
        // the next prompt in line reads a piece (its first token picked once it is all read), then goes to the back.
        // Alone - no other prompt read, no answer running - the rest of it in one run, the pipeline full throughout,
        // until a line comes (a request: the run ends at the next chunk all stages reach, and pieces again)
        const auto read_turn_next = [&](bool answering) {
            pipe_drain();
            size_t n_active_decoders = 0;
            int64_t max_active_ctx = 0;
            for (const auto& up : acts) {
                if (!up->reading && !up->done) {
                    ++n_active_decoders;
                    max_active_ctx = std::max(max_active_ctx, m.seq_pos(up->seq));
                }
            }
            if (pipe_pf_on && m.pipe_ready() && read_line.size() >= 2) {
                const int nsl_cfg = std::min(8, m.pipe_slots());
                const size_t eff_pipe_pf_max = strata::ds4::s66::effective_pipe_feed_max(
                    pipe_pf_max, n_active_decoders, read_line.size(), nsl_cfg);
                std::deque<Act*> elig;
                std::deque<Act*> rest;
                size_t base_elig_cnt = 0;
                int64_t max_pf_ctx = max_active_ctx;
                while (!read_line.empty()) {
                    Act* x = read_line.front();
                    read_line.pop_front();
                    while (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos <= x->P.done)
                        ++x->P.next_cut;
                    const bool no_pen = x->r.pen_n == 0 || (x->r.pen_repeat == 1.0f && x->r.pen_freq == 0.0f && x->r.pen_present == 0.0f);
                    const size_t x_rem = x->r.ids.size() > x->P.done ? x->r.ids.size() - x->P.done : 0u;
                    const bool ok_e = !x->done && x->reading && x->P.pics.empty() && no_pen &&
                                      x_rem > 0u && x_rem <= eff_pipe_pf_max;
                    if (ok_e) {
                        if (x_rem <= pipe_pf_max) ++base_elig_cnt;
                        max_pf_ctx = std::max(max_pf_ctx, (int64_t) x->r.ids.size());
                        elig.push_back(x);
                    } else {
                        rest.push_back(x);
                    }
                }
                if (strata::ds4::s66::should_run_pipe_feed_batch(base_elig_cnt, elig.size(), nsl_cfg)) {
                    const int nsl = nsl_cfg;
                    const int wmax = std::min(pipe_pf_bs, pipe_pf_vmax);
                    static const bool batch_sfx_on = [] {
                        const char* v = std::getenv("DS4_BATCH_SUFFIX");
                        if (v == nullptr) v = std::getenv("MAYA_DS4_BATCH_SUFFIX");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
                    static bool logged_pf = false;
                    if (!logged_pf) {
                        logged_pf = true;
                        const auto& pfc = strata::ds4::s66::PipeFeedConcCfg::get();
                        std::fprintf(stderr, "ds4: pipe_feed (DS4_PIPE_PREFILL=1, batch_suffix=%d): bs=%d max_rem=%zu conc_max=%zu budget_tok=%zu budget_ms=%.0f slots=%d (interior marks supported)\n",
                                     batch_sfx_on ? 1 : 0, wmax, pipe_pf_max, pfc.max_conc, pfc.budget_tok, pfc.budget_ms, nsl);
                    }
                    struct PfSeg { Act* act = nullptr; int n = 0; bool last = false; bool hit_cut = false; };
                    struct PfSlot { int slot = 0; std::vector<PfSeg> segs; int n_samp = 0; };
                    std::deque<PfSlot> pq;
                    std::deque<PfSlot> pq_p0;
                    std::deque<Act*> short_q;   // coalesces short continuation tails (<= wmax/2) so 4x12-tok tails pack into T=48..60 WMMA slots
                    std::vector<Act*> pf_done;
                    std::vector<Act*> pf_cut;
                    bool used[8] = {};
                    const auto pf_flush_p0 = [&]() {
                        while (!pq_p0.empty()) {
                            PfSlot ps = std::move(pq_p0.front());
                            pq_p0.pop_front();
                            std::string perr;
                            if (!m.pipe_feed_pass1(ps.slot, perr)) {
                                if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                                std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                                used[ps.slot] = false;
                                for (const PfSeg& sg : ps.segs) {
                                    sg.act->finish = "cancel";
                                    sg.act->done = true;
                                }
                                continue;
                            }
                            pq.push_back(std::move(ps));
                        }
                    };
                    const auto rem_to_stop = [](Act* x) -> size_t {
                        while (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos <= x->P.done)
                            ++x->P.next_cut;
                        const size_t total = x->r.ids.size();
                        size_t stop_at = total;
                        if (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos + 1 < total)
                            stop_at = (size_t) x->P.cuts[x->P.next_cut].pos;
                        return stop_at > x->P.done ? (stop_at - x->P.done) : 0u;
                    };
                    const auto pf_take = [&]() {
                        if (pq.empty()) return;
                        PfSlot ps = std::move(pq.front());
                        pq.pop_front();
                        used[ps.slot] = false;
                        std::vector<int> toks((size_t) std::max(1, ps.n_samp), -1);
                        std::string perr;
                        const bool ok = (ps.segs.size() == 1)
                                            ? m.pipe_feed_complete(ps.slot, ps.n_samp > 0 ? &toks[0] : nullptr, perr)
                                            : m.pipe_feed_multi_complete(ps.slot, toks.data(), ps.n_samp, perr);
                        if (!ok) {
                            if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                            std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                            for (const PfSeg& sg : ps.segs) {
                                sg.act->finish = "cancel";
                                sg.act->done = true;
                            }
                            return;
                        }
                        int samp_i = 0;
                        // Push multi-chunk continuations in reverse onto front so arrival order stays stable;
                        // route short continuation tails (<= wmax/2) into short_q so they pack together cleanly!
                        std::vector<Act*> cont;
                        for (const PfSeg& sg : ps.segs) {
                            Act* x = sg.act;
                            x->P.done += (size_t) sg.n;
                            if (sg.last) {
                                x->reading = false;
                                x->t1 = now_ms();
                                x->limit = x->r.max_new > 0 ? x->r.max_new : m.max_context() - (long long) x->r.ids.size();
                                x->hold.init(x->r.hold_n, x->r.hold_end, x->r.hold_brake);
                                x->runaway.init(strata::ds4::s19::RunawayCfg::get(), x->r.ids.data(), x->r.ids.size());
                                x->tok = toks[(size_t) samp_i++];
                                pf_done.push_back(x);
                            } else if (sg.hit_cut) {
                                pf_cut.push_back(x);
                            } else if (batch_sfx_on && rem_to_stop(x) <= (size_t) (wmax / 2)) {
                                short_q.push_back(x);
                            } else {
                                cont.push_back(x);
                            }
                        }
                        for (auto it = cont.rbegin(); it != cont.rend(); ++it) elig.push_front(*it);
                    };
                    const double pf_t0 = now_ms();
                    size_t pf_toks_sub = 0;
                    bool pf_stop_admit = false;
                    while ((!pf_stop_admit && (!elig.empty() || !short_q.empty())) || !pq.empty() || !pq_p0.empty() || !pf_cut.empty()) {
                        while ((!pf_stop_admit && (!elig.empty() || !short_q.empty())) || !pq.empty() || !pq_p0.empty()) {
                            while (!pf_stop_admit && (int) (pq.size() + pq_p0.size()) < nsl && (!elig.empty() || !short_q.empty())) {
                                if (strata::ds4::s66::should_stop_pipe_feed_admit(
                                        answering, pf_toks_sub, now_ms() - pf_t0, pf_done.size(), nsl, wmax, max_pf_ctx)) {
                                    pf_stop_admit = true;
                                    break;
                                }
                                int sl = -1;
                                for (int k = 0; k < nsl; ++k) if (!used[k]) { sl = k; break; }
                                if (sl < 0) break;
                                size_t short_toks = 0;
                                for (Act* sx : short_q) short_toks += rem_to_stop(sx);
                                const bool pull_short = !short_q.empty() && (elig.empty() || short_toks >= (size_t) ((wmax * 3) / 4));
                                std::deque<Act*>& src_q = pull_short ? short_q : elig;
                                // Balance slot token cap across pipeline stages when short suffixes fit inside < nsl * wmax
                                // (e.g. 128 x 1-tok suffixes split 32+32+32+32 across all 4 stages!).
                                int slot_cap = wmax;
                                if (batch_sfx_on && src_q.size() >= 2) {
                                    const int free_slots = std::max(1, nsl - (int) (pq.size() + pq_p0.size()));
                                    size_t sum_rem = 0;
                                    const size_t cap_scan = (size_t) free_slots * (size_t) wmax;
                                    for (Act* cand : src_q) {
                                        sum_rem += rem_to_stop(cand);
                                        if (sum_rem >= cap_scan) break;
                                    }
                                    if (sum_rem < cap_scan && (elig.empty() || !pull_short)) {
                                        slot_cap = std::clamp((int) ((sum_rem + (size_t) free_slots - 1u) / (size_t) free_slots), 1, wmax);
                                    }
                                }
                                std::vector<PfSeg> segs;
                                int used_rows = 0;
                                auto next_seg = [&](Act* x, int budget) -> PfSeg {
                                    while (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos <= x->P.done)
                                        ++x->P.next_cut;
                                    const size_t total = x->r.ids.size();
                                    size_t stop_at = total;
                                    bool has_cut = false;
                                    if (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos + 1 < total) {
                                        stop_at = (size_t) x->P.cuts[x->P.next_cut].pos;
                                        has_cut = true;
                                    }
                                    const size_t rem = stop_at - x->P.done;
                                    const int n = (int) std::min<size_t>((size_t) budget, rem);
                                    const bool hit_cut = has_cut && (x->P.done + (size_t) n == stop_at);
                                    const bool last = !has_cut && (x->P.done + (size_t) n == total);
                                    return {x, n, last, hit_cut};
                                };
                                auto pack_from = [&](std::deque<Act*>& q, bool allow_first) {
                                    while (!q.empty() && used_rows < slot_cap) {
                                        if (segs.empty() && allow_first) {
                                            Act* x = q.front();
                                            q.pop_front();
                                            if (in.stopped(x->r.rid)) { x->finish = "cancel"; x->done = true; continue; }
                                            const PfSeg sg = next_seg(x, slot_cap - used_rows);
                                            used_rows += sg.n;
                                            segs.push_back(sg);
                                            if (!batch_sfx_on) break;
                                        } else {
                                            if (!batch_sfx_on) break;
                                            const int bud = slot_cap - used_rows;
                                            size_t pick = q.size();
                                            for (size_t idx = 0; idx < q.size() && idx < 32u; ) {
                                                Act* cand_a = q[idx];
                                                if (in.stopped(cand_a->r.rid)) {
                                                    q.erase(q.begin() + (ptrdiff_t) idx);
                                                    cand_a->finish = "cancel";
                                                    cand_a->done = true;
                                                    continue;
                                                }
                                                const PfSeg cand = next_seg(cand_a, bud);
                                                if (cand.last || cand.hit_cut) { pick = idx; break; }
                                                ++idx;
                                            }
                                            if (pick >= q.size()) break;
                                            Act* x = q[pick];
                                            q.erase(q.begin() + (ptrdiff_t) pick);
                                            const PfSeg sg = next_seg(x, bud);
                                            used_rows += sg.n;
                                            segs.push_back(sg);
                                        }
                                    }
                                };
                                pack_from(src_q, true);
                                if (batch_sfx_on && &src_q != &short_q && !short_q.empty() && used_rows < slot_cap) {
                                    pack_from(short_q, false);
                                }
                                if (segs.empty()) continue;
                                std::string perr;
                                bool ok_sub = false;
                                int n_samp = 0;
                                if (segs.size() == 1) {
                                    const PfSeg& sg = segs[0];
                                    n_samp = sg.last ? 1 : 0;
                                    const uint64_t ctr = sg.last ? sg.act->counter++ : 0;
                                    ok_sub = m.pipe_feed_submit(sl, sg.act->seq, sg.act->r.ids.data() + sg.act->P.done, sg.n,
                                                                sg.last, sg.act->r.temperature, sg.act->r.top_p,
                                                                sg.act->r.top_k, sg.act->r.min_p, sg.act->r.seed, ctr, perr,
                                                                pipe_wf);
                                } else {
                                    const int ns = (int) segs.size();
                                    std::vector<int> sv(ns), lens(ns), tks_k(ns);
                                    std::vector<const int*> tps(ns);
                                    std::unique_ptr<bool[]> ws_b(new bool[(size_t) ns]);
                                    std::vector<float> temps(ns), tps_f(ns), mps_f(ns);
                                    std::vector<uint64_t> seeds(ns), ctrs(ns);
                                    for (int i = 0; i < ns; ++i) {
                                        const PfSeg& sg = segs[(size_t) i];
                                        Act& a = *sg.act;
                                        sv[i] = a.seq;
                                        tps[i] = a.r.ids.data() + a.P.done;
                                        lens[i] = sg.n;
                                        ws_b[i] = sg.last;
                                        if (sg.last) ++n_samp;
                                        temps[i] = a.r.temperature;
                                        tps_f[i] = a.r.top_p;
                                        tks_k[i] = a.r.top_k;
                                        mps_f[i] = a.r.min_p;
                                        seeds[i] = a.r.seed;
                                        ctrs[i] = sg.last ? a.counter++ : 0;
                                    }
                                    ok_sub = m.pipe_feed_multi_submit(sl, sv.data(), tps.data(), lens.data(), ws_b.get(), ns,
                                                                      temps.data(), tps_f.data(), tks_k.data(), mps_f.data(),
                                                                      seeds.data(), ctrs.data(), perr, pipe_wf);
                                }
                                if (!ok_sub) {
                                    if (gpu_fatal_text(perr)) die_gpu_fatal(perr);
                                    std::fprintf(stderr, "ds4: %s\n", perr.c_str());
                                    for (const PfSeg& sg : segs) {
                                        sg.act->finish = "cancel";
                                        sg.act->done = true;
                                    }
                                    continue;
                                }
                                used[sl] = true;
                                pf_toks_sub += (size_t) used_rows;
                                if (pipe_wf) pq_p0.push_back({sl, std::move(segs), n_samp});
                                else pq.push_back({sl, std::move(segs), n_samp});
                            }
                            if (pq.empty() && !pq_p0.empty()) pf_flush_p0();
                            if (!pq.empty()) pf_take();
                        }
                        // pq is empty -> pipe_live_n == 0 (unparked): safe to bind() & snapshot interior marks before continuing.
                        if (!pf_cut.empty()) {
                            std::vector<Act*> cut_batch = std::move(pf_cut);
                            pf_cut.clear();
                            for (Act* x : cut_batch) {
                                if (x->done || x->ended) continue;
                                bind(x->seq);
                                while (x->P.next_cut < x->P.cuts.size() && (size_t) x->P.cuts[x->P.next_cut].pos <= x->P.done) {
                                    const bool sh = x->P.cuts[x->P.next_cut++].shared;
                                    if (m.marks_cap() > 0 && (size_t) m.pos() == x->P.done) m.mark(sh);
                                    if (sh && x->P.from == 0 && x->P.next_cut == 1 && x->P.pics.empty()) prefix_keep();
                                }
                                if (x->P.done < x->r.ids.size()) elig.push_back(x);
                            }
                        }
                    }
                    // Finalize completed prompts only after pipe_feed drains (pipe_live_n == 0, unparked) with bind(x->seq)
                    for (Act* x : pf_done) {
                        if (x->done || x->ended) continue;
                        bind(x->seq);
                        prompt_end(x->P);
                    }
                    // Preserve any phase-budgeted unfinished prompts ahead of rest so they resume monotonically.
                    std::deque<Act*> next_rl;
                    for (Act* x : short_q) if (!x->done && x->reading) next_rl.push_back(x);
                    for (Act* x : elig) if (!x->done && x->reading) next_rl.push_back(x);
                    for (Act* x : rest) if (!x->done && x->reading) next_rl.push_back(x);
                    read_line = std::move(next_rl);
                    return;
                }
                for (auto it = elig.rbegin(); it != elig.rend(); ++it) rest.push_front(*it);
                read_line = std::move(rest);
            }
            // Wave S68-A2b (DS4_PREFILL_BATCH_MAX=8): coalesce 2..8 queued >flow_min prompts from read_line
            // into ONE lent-tail borrow + S68-A1 HBM2 c_KV stage-in + S68-A2a 2-pass wavefront pass!
            const int batch_max_s68 = strata::ds4::s68::prefill_batch_max();
            const int flow_min_s68 = m.prompt_flow_min();
            static const bool last_window_s68 = std::getenv("DS4_LAST_WINDOW") != nullptr;
            if (batch_max_s68 >= 2 && flow_min_s68 > 0 && m.seq_count() > 1 && m.prompt_chunk() > 0 &&
                !last_window_s68 && read_line.size() >= 2) {
                std::vector<strata::ds4::s68::BatchCand> bcands;
                std::vector<size_t> b_feed_n;
                std::vector<size_t> b_stop_pos;
                bcands.reserve(read_line.size());
                b_feed_n.reserve(read_line.size());
                b_stop_pos.reserve(read_line.size());
                const size_t fu = (size_t) m.feed_unit();
                for (Act* cand : read_line) {
                    while (cand->P.next_cut < cand->P.cuts.size() && (size_t) cand->P.cuts[cand->P.next_cut].pos <= cand->P.done)
                        ++cand->P.next_cut;
                    const size_t c_tot = cand->r.ids.size();
                    const size_t c_stop = (cand->P.next_cut < cand->P.cuts.size() &&
                                           (size_t) cand->P.cuts[cand->P.next_cut].pos < c_tot)
                                              ? (size_t) cand->P.cuts[cand->P.next_cut].pos
                                              : c_tot;
                    const size_t c_rem = c_stop > cand->P.done ? (c_stop - cand->P.done) : 0u;
                    const size_t c_rem_tot = c_tot > cand->P.done ? (c_tot - cand->P.done) : 0u;
                    const size_t capped = strata::ds4::s66::apply_mixed_prefill_cap_s66(
                        std::min({fu, c_rem, read_piece > 0 ? std::max(read_piece, (size_t) 16384) : fu}),
                        c_rem_tot, (int64_t) cand->P.done, /*alone=*/false, n_active_decoders);
                    const size_t feed_n = std::min(c_rem, capped);
                    const bool stopped_now = in.stopped(cand->r.rid);
                    const bool ok_b = !cand->done && cand->reading && !stopped_now &&
                                      cand->P.pics.empty() && cand->P.imgs.empty() &&
                                      (size_t) m.seq_pos(cand->seq) == cand->P.done &&
                                      feed_n >= (size_t) flow_min_s68;
                    bcands.push_back({cand->seq, feed_n, fu, ok_b});
                    b_feed_n.push_back(feed_n);
                    b_stop_pos.push_back(c_stop);
                }
                const auto picked_idx = strata::ds4::s68::select_batch_prefill_indices(
                    bcands, batch_max_s68, strata::ds4::s68::prefill_batch_max_tok(), (size_t) flow_min_s68);
                if (picked_idx.size() >= 2) {
                    std::vector<char> in_batch(read_line.size(), 0);
                    std::vector<Act*> batch_acts;
                    std::vector<strata::ds4::Model::BatchPrefillItem> bitems;
                    batch_acts.reserve(picked_idx.size());
                    bitems.reserve(picked_idx.size());
                    for (size_t idx : picked_idx) {
                        in_batch[idx] = 1;
                        Act* x = read_line[idx];
                        const size_t fn = b_feed_n[idx];
                        const size_t stop_p = b_stop_pos[idx];
                        const bool fin = (x->P.done + fn == x->r.ids.size());
                        strata::ds4::Model::BatchPrefillItem bi;
                        bi.seq = x->seq;
                        bi.tokens = x->r.ids.data() + x->P.done;
                        bi.n = (int) fn;
                        bi.snap_slot = fin ? 1 : -1;
                        bi.after = fin ? 0 : strata::ds4::s20::compute_feed_after(x->P.done, fn, stop_p);
                        bi.want_logits = fin;
                        batch_acts.push_back(x);
                        bitems.push_back(std::move(bi));
                    }
                    std::deque<Act*> rem_rl;
                    for (size_t i = 0; i < read_line.size(); ++i)
                        if (!in_batch[i]) rem_rl.push_back(read_line[i]);
                    read_line = std::move(rem_rl);

                    m.set_images({});
                    m.set_yield(nullptr);
                    m.set_cancel([&in, &batch_acts]() {
                        for (const Act* x : batch_acts)
                            if (!in.stopped(x->r.rid)) return false;
                        return true;
                    });
                    std::string berr;
                    const bool ok_b = m.feed_chunks_batch(bitems, berr);
                    m.set_cancel(nullptr);
                    if (!ok_b && gpu_fatal_text(berr)) die_gpu_fatal(berr);
                    for (size_t bi = 0; bi < batch_acts.size(); ++bi) {
                        Act* x = batch_acts[bi];
                        const std::string tag = " " + std::to_string(x->r.rid);
                        bind(x->seq);
                        if (!ok_b) {
                            const bool canc = m.cancelled() || in.stopped(x->r.rid);
                            if (canc) {
                                const bool back = x->P.from > 0 && m.restore((int64_t) x->P.from) &&
                                                  (size_t) m.pos() == x->P.from;
                                if (!back) {
                                    m.reset();
                                    held.clear();
                                }
                                std::printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(),
                                            x->r.ids.size(), now_ms() - x->P.t0, back ? x->P.from : (size_t) 0);
                            } else {
                                std::fprintf(stderr, "ds4: %s\n", berr.c_str());
                                std::printf("ERR%s %s\n", tag.c_str(), berr.c_str());
                                std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), x->r.ids.size());
                                m.reset();
                                held.clear();
                            }
                            std::fflush(stdout);
                            x->ended = x->done = true;
                            continue;
                        }
                        x->P.done += (size_t) bitems[bi].fed;
                        if (x->P.next_cut < x->P.cuts.size() && x->P.done == (size_t) x->P.cuts[x->P.next_cut].pos) {
                            const bool sh = x->P.cuts[x->P.next_cut++].shared;
                            m.mark(sh);
                            if (sh && x->P.from == 0 && x->P.next_cut == 1 && x->P.pics.empty()) prefix_keep();
                        }
                        if (x->P.done >= x->P.next_pp || x->P.done == x->r.ids.size()) {
                            const double ms = now_ms() - x->P.t0;
                            std::printf("PP%s %zu %zu %.1f %.1f %zu\n", tag.c_str(), x->P.done, x->r.ids.size(), ms,
                                        ms > 0 ? 1000.0 * (double) (x->P.done - x->P.from) / ms : 0.0, x->P.from);
                            std::fflush(stdout);
                            x->P.next_pp = x->P.done + 64;
                        }
                        if (x->P.done == x->r.ids.size()) {
                            std::string lerr;
                            if (!bitems[bi].logits.empty() && m.set_host_logits(bitems[bi].logits.data(), lerr)) {
                                start_answer(*x);
                            } else {
                                std::fprintf(stderr, "ds4: %s\n", lerr.c_str());
                                std::printf("ERR%s %s\n", tag.c_str(), lerr.c_str());
                                std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), x->r.ids.size());
                                std::fflush(stdout);
                                m.reset();
                                held.clear();
                                x->ended = x->done = true;
                            }
                        } else if (x->reading && !x->done) {
                            read_line.push_back(x);
                        }
                    }
                    return;
                }
            }
            Act* a = nullptr;
            int short_pick = -1;
            if (interleave.cfg.enabled() && read_line.size() > 1) {
                const double pick_now = now_ms();
                std::vector<strata::ds4::s66::ReaderCand> rcands;
                std::vector<size_t> rems;
                rcands.reserve(read_line.size());
                rems.reserve(read_line.size());
                for (const Act* cand : read_line) {
                    const size_t crem = cand->r.ids.size() > cand->P.done ? cand->r.ids.size() - cand->P.done : 0u;
                    rems.push_back(crem);
                    rcands.push_back({crem, std::max(0.0, pick_now - cand->admit_ms), cand->P.done > cand->P.from});
                }
                short_pick = strata::ds4::s66::pick_short_reader_anti_livelock(
                    rcands, (size_t) std::max(0, interleave.cfg.short_prompt_max),
                    (size_t) std::max(0, interleave.cfg.min_rem));
                if (short_pick < 0) short_pick = interleave.pick_short_reader(rems);
            }
            if (short_pick >= 0) {
                a = read_line[(size_t) short_pick];
                read_line.erase(read_line.begin() + (long) short_pick);
            } else if (sched_srpt && read_line.size() > 1) {
                const double now = now_ms();
                size_t bi = 0;
                double bscore = 1e300;
                for (size_t i = 0; i < read_line.size(); ++i) {
                    const Act* cand = read_line[i];
                    const double rem = (double) (cand->r.ids.size() > cand->P.done ? cand->r.ids.size() - cand->P.done : 0);
                    const double wait_ms = std::max(0.0, now - cand->admit_ms);
                    const double score = rem / (1.0 + wait_ms / sched_age_ms);
                    if (score < bscore) {
                        bscore = score;
                        bi = i;
                    }
                }
                a = read_line[bi];
                read_line.erase(read_line.begin() + (long) bi);
            } else {
                a = read_line.front();
                read_line.pop_front();
            }
            const bool alone = read_line.empty() && !answering;
            while (a->P.next_cut < a->P.cuts.size() && (size_t) a->P.cuts[a->P.next_cut].pos <= a->P.done)
                ++a->P.next_cut;
            const size_t a_rem = a->r.ids.size() > a->P.done ? a->r.ids.size() - a->P.done : 0u;
            const size_t a_stop = (a->P.next_cut < a->P.cuts.size() && (size_t) a->P.cuts[a->P.next_cut].pos < a->r.ids.size())
                                      ? (size_t) a->P.cuts[a->P.next_cut].pos
                                      : a->r.ids.size();
            const size_t a_rem_stop = a_stop > a->P.done ? a_stop - a->P.done : 0u;
            auto rt_plan = strata::ds4::s20::plan_read_turn(
                a->r.ids.size(), a_rem, read_piece, m.prompt_chunk(), alone,
                interleave.cfg.enabled(), interleave.cfg.min_rem,
                strata::ds4::s20::PrefillCutCfg::get(), a_rem_stop);
            const int64_t a_kv_pos = (int64_t) a->P.done;
            // Wave S66-D2: Generalize mixed-load prefill piece cap (>=8K under >=8 decoders, >=128K -> 2048); solo untouched.
            rt_plan.piece = strata::ds4::s66::apply_mixed_prefill_cap_s66(
                rt_plan.piece, a_rem, a_kv_pos, alone, n_active_decoders);
            // Wave S66-D1-B: Keep single/pair high-conc 2K-4K non-spilled tool returns on 4-stage pipelined
            // feed_windows() (0 ms handback, 0 lent-tail teardown) instead of stop-the-world forward_chunks.
            const int flow_min = m.prompt_flow_min();
            const bool a_ik_sp = m.kv_ik_is_spilled(a->seq);
            const bool a_ckv_only_sp = m.kv_slot_is_spilled(a->seq) && !a_ik_sp;
            const bool a_win_blocked = !strata::ds4::s66::feed_windows_pipe_allowed(
                a_ik_sp, a_ckv_only_sp, strata::ds4::s66::hisparse_pipe_feed_win_enabled());
            rt_plan.piece = strata::ds4::s66::apply_conc_win_piece_cap(
                rt_plan.piece, a_rem, alone, n_active_decoders, !a->P.pics.empty(),
                m.pipe_ready(), a_win_blocked, flow_min, pipe_pf_vmax);
            // Wave S66-D2-B: Wall-time mixed-load yield budget for forward_chunks pieces (solo untouched).
            const bool uses_flow_piece = (flow_min > 0 && rt_plan.piece >= (size_t) flow_min);
            const double yield_budget_ms = uses_flow_piece
                ? strata::ds4::s66::mixed_prefill_yield_budget_ms(alone, answering, n_active_decoders, a_rem, a_kv_pos)
                : 0.0;
            if (!a->done) read_turn(*a, rt_plan.piece, rt_plan.yield, yield_budget_ms);
            if (a->reading && !a->done) read_line.push_back(a);
        };
        std::function<void()> settle;
        // the next turn: a piece once the rounds since the last one are due while a prompt is being read, else a round
        // while an answer runs
        const auto queue_turn = [&] {
            if (turn_queued || acts.empty()) return;
            turn_queued = true;
            eng.add([&] {
                turn_queued = false;
                const bool answering = std::any_of(acts.begin(), acts.end(),
                                                   [](const std::unique_ptr<Act>& a) { return !a->reading; });
                const bool ftf_ready = sched_ftf && answering && ftf_burst < ftf_max_burst &&
                                       std::any_of(read_line.begin(), read_line.end(), one_piece);
                bool has_long_r = false, has_short_r = false, has_ultra_r = false;
                const int64_t ultra_ctx = strata::ds4::s66::MixedPrefillBudgetCfg::get().ultra_ctx_tok;
                for (const Act* cand : read_line) {
                    const size_t rem = cand->r.ids.size() > cand->P.done ? cand->r.ids.size() - cand->P.done : 0u;
                    if (interleave.cfg.enabled()) {
                        if (interleave.cfg.is_long_prefill(rem)) has_long_r = true;
                        if (interleave.cfg.is_short_prompt(rem)) has_short_r = true;
                    }
                    if (ultra_ctx > 0 && ((int64_t) cand->P.done >= ultra_ctx || (int64_t) cand->r.ids.size() >= ultra_ctx)) {
                        has_ultra_r = true;
                    }
                }
                const int eff_read_rounds = strata::ds4::s66::effective_read_rounds_s66(read_rounds, has_ultra_r);
                const auto turn_choice = interleave.choose_turn(
                    !read_line.empty(), answering, has_long_r, has_short_r, rounds, eff_read_rounds, ftf_ready);
                if (turn_choice == strata::ds4::s19::TurnChoice::kPrefill) {
                    read_turn_next(answering);
                    rounds = 0;
                    if (answering) ++ftf_burst;
                } else if (turn_choice == strata::ds4::s19::TurnChoice::kDecode) {
                    round_turn();
                    ++rounds;
                    ftf_burst = 0;
                }
                settle();
            }, kTurn);
        };
        const auto exec_warm = [&](const std::string& wln) {
            std::vector<int32_t> wids;
            const std::string arg = wln.substr(5);
            if (arg.rfind("ids_bin=", 0) == 0) (void) read_ids_bin(arg.substr(8), wids);
            else wids = parse_ids(arg);
            int dst_s = -1;
            size_t restored = 0;
            if (!quit && !interleave.quit_deferred && !wids.empty() && kv_host_cache.enabled() && acts.empty()) {
                uint64_t best_u = UINT64_MAX;
                for (int s = 0; s < nseq; ++s) {
                    if (seq_rid[(size_t) s] >= 0) continue;
                    if (seq_closed[(size_t) s] || seq_used[(size_t) s] < best_u) {
                        best_u = seq_closed[(size_t) s] ? 0 : seq_used[(size_t) s];
                        dst_s = s;
                        if (seq_closed[(size_t) s]) break;
                    }
                }
                if (dst_s >= 0) {
                    pipe_drain();
                    bind(dst_s);
                    bool whole_w = false;
                    std::vector<Pic> wpics;
                    std::vector<strata::ds4::SlotPic> rpics;
                    restored = kv_host_take(wids, wpics, 0, whole_w, rpics, nullptr, -1);
                    if (restored > 0) {
                        seq_closed[(size_t) dst_s] = false;
                        m.seq_set_closed(dst_s, false);
                        seq_used[(size_t) dst_s] = ++use_clock;
                        seq_idle_since_ms[(size_t) dst_s] = now_ms();
                    }
                }
            }
            std::printf("OK WARM %zu %d\n", restored, dst_s);
            std::fflush(stdout);
        };
        // after every event: a STOP of a prompt waiting for its turn (ended now, the conversation before it kept), the
        // requests ended (their conversations to the requests waiting), then the next turn - or, none running, idle
        settle = [&] {
            for (auto& ap : acts)
                if (ap->reading && !ap->done && in.stopped(ap->r.rid)) read_turn(*ap, 0, false);
            bool freed = false;
            for (size_t i = 0; i < acts.size();) {
                if (!acts[i]->done) {
                    ++i;
                    continue;
                }
                std::unique_ptr<Act> a = std::move(acts[i]);
                acts.erase(acts.begin() + (long) i);
                read_line.erase(std::remove(read_line.begin(), read_line.end(), a.get()), read_line.end());
                if (a->ended) release(*a);   // (its DONE written as its prompt was read)
                else finish_act(*a);
                freed = true;
            }
            if (freed && !has_yielded_prefill()) {
                proactive_park_idle_l2();
                // Wave S30: When the active batch drains and GPU VMM has ample free headroom (no spills),
                // automatically warm the MRU parked active (!closed) L2 conversation back into an empty/closed GPU slot
                // so its next post-tool turn pays 0.0 ms restore TTFT!
                static const bool auto_pf_on = [] {
                    const char* e = std::getenv("DS4_KV_L2_AUTO_PREFETCH");
                    return e != nullptr && std::atoi(e) != 0;
                }();
                if (auto_pf_on && acts.empty() && kv_host_cache.enabled() && !m.kv_has_spilled_slots()) {
                    const size_t min_free = m.kv_vmm_min_free_bytes();
                    const size_t margin = 128ULL << 20;
                    if (min_free > margin) {
                        int dst_s = -1;
                        for (int s = 0; s < nseq; ++s) {
                            if (seq_rid[(size_t) s] >= 0) continue;
                            if (m.seq_tokens(s).empty() || seq_closed[(size_t) s]) { dst_s = s; break; }
                        }
                        if (dst_s >= 0) {
                            // Require total entry size / 4 <= min_free - margin (conservative per-pair VMM check)
                            const size_t max_ent_bytes = (min_free - margin) * 4ULL;
                            const int l2_idx = kv_host_cache.find_mru_active([&](int64_t r) {
                                for (int s = 0; s < nseq; ++s)
                                    if (seq_last_rid[(size_t) s] == r && !m.seq_tokens(s).empty()) return true;
                                return false;
                            }, max_ent_bytes);
                            if (l2_idx >= 0) {
                                pipe_drain();
                                m.seq_bind(dst_s);
                                if (!m.tokens().empty()) m.reset();
                                const auto& ent = kv_host_cache.entry((size_t) l2_idx);
                                const int64_t target_rid = ent.last_rid;
                                std::vector<strata::ds4::SlotPic> rpics;
                                std::string perr;
                                const double t0 = now_ms();
                                if (m.slot_load_pics(ent.buf.ptr, (size_t) ent.used_bytes, (int64_t) ent.tokens.size(), rpics, perr, nullptr)) {
                                    seq_last_rid[(size_t) dst_s] = target_rid;
                                    seq_closed[(size_t) dst_s] = false;
                                    seq_used[(size_t) dst_s] = ++use_clock;
                                    seq_idle_since_ms[(size_t) dst_s] = now_ms();
                                    m.seq_set_closed(dst_s, false);
                                    const double dt = now_ms() - t0;
                                    const size_t ntok = ent.tokens.size();
                                    const size_t nbytes = (size_t) ent.used_bytes;
                                    kv_host_cache.mark_outdated((size_t) l2_idx, target_rid);
                                    std::fprintf(stderr, "ds4: AUTO-PREFETCH rid=%lld -> slot %d (%zu tok, %.1f MB in %.1f ms, 0 ms next-turn TTFT)\n",
                                                 (long long) target_rid, dst_s, ntok, (double) nbytes / 1e6, dt);
                                }
                            }
                        }
                    }
                }
            }
            bool woke_deferred = false;
            if (!has_yielded_prefill()) {
                if (interleave.quit_deferred) {
                    quit = true;
                    interleave.quit_deferred = false;
                }
                while (!deferred_warm.empty()) {
                    std::string wln = std::move(deferred_warm.front());
                    deferred_warm.pop_front();
                    exec_warm(wln);
                }
                if (!deferred_vision.empty()) {
                    std::vector<std::string> vbatch;
                    while (!deferred_vision.empty()) {
                        vbatch.push_back(std::move(deferred_vision.front()));
                        deferred_vision.pop_front();
                    }
                    if (quit) {
                        for (const std::string& vln : vbatch) {
                            Req vr;
                            if (parse_gen(vln, vr, true) && vr.rid >= 0) {
                                std::printf("DONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", vr.rid, vr.ids.size());
                                std::fflush(stdout);
                                in.forget(vr.rid);
                            }
                        }
                    } else {
                        for (auto it = vbatch.rbegin(); it != vbatch.rend(); ++it) {
                            waiting.push_front(std::move(*it));
                        }
                        woke_deferred = true;
                    }
                }
            }
            const bool woke_prefix = release_prefix_waiters();
            if (freed || woke_prefix || woke_deferred) admit_waiting();
            if (!acts.empty()) {
                queue_turn();
                return;
            }
            if (quit) {
                release_prefix_waiters();
                eng.stop();
                return;
            }
            if (waiting.empty() && prefix_wait.empty()) {
                m.save_profile();
                settle_start();   // (nothing in flight: this is the idle)
            }
        };
        // a line: a request (admitted when a conversation is free), QUIT (every request stopped, the engine's end once
        // they are), anything else answered at once (STOP <rid> is the reader's)
        const auto on_line = [&](const std::string& ln) {
            ++lines_taken;
            if (ln == "QUIT") {
                pipe_drain();
                in.stop_all.store(true);
                if (interleave.should_defer_quit(has_yielded_prefill())) {
                    interleave.quit_deferred = true;
                } else {
                    quit = true;
                }
            } else if (ln.rfind("PREFETCH ", 0) == 0) {
                // Wave S28: Non-blocking background L2 RAM -> GPU HBM2 KV prefetch by last_rid (e.g. during DSH tool exec).
                // Only runs when no prefill is yielded and an idle empty/closed slot exists (zero disruption to active turns!).
                const long long target_rid = std::atoll(ln.c_str() + 9);
                int pf_slot = -1;
                size_t pf_toks = 0;
                if (target_rid >= 0 && kv_host_cache.enabled() && !has_yielded_prefill()) {
                    bool already_gpu = false;
                    for (int s = 0; s < nseq; ++s) {
                        if (seq_last_rid[(size_t) s] == target_rid && !m.seq_tokens(s).empty()) {
                            already_gpu = true;
                            pf_slot = s;
                            pf_toks = m.seq_tokens(s).size();
                            break;
                        }
                    }
                    if (!already_gpu) {
                        const int l2_idx = kv_host_cache.find_by_rid((int64_t) target_rid);
                        if (l2_idx >= 0) {
                            int dst_s = -1;
                            for (int s = 0; s < nseq; ++s) {
                                if (seq_rid[(size_t) s] >= 0) continue;
                                if (m.seq_tokens(s).empty() || seq_closed[(size_t) s]) { dst_s = s; break; }
                            }
                            if (dst_s >= 0) {
                                pipe_drain();
                                m.seq_bind(dst_s);
                                if (!m.tokens().empty()) m.reset();
                                const auto& ent = kv_host_cache.entry((size_t) l2_idx);
                                std::vector<int> act_seqs;
                                act_seqs.reserve(acts.size());
                                for (const auto& up : acts) act_seqs.push_back(up->seq);
                                std::vector<strata::ds4::SlotPic> rpics;
                                std::string perr;
                                const double t0 = now_ms();
                                if (m.slot_load_pics(ent.buf.ptr, (size_t) ent.used_bytes, (int64_t) ent.tokens.size(), rpics, perr, &act_seqs)) {
                                    seq_last_rid[(size_t) dst_s] = target_rid;
                                    seq_closed[(size_t) dst_s] = false;
                                    seq_used[(size_t) dst_s] = ++use_clock;
                                    seq_idle_since_ms[(size_t) dst_s] = now_ms();
                                    m.seq_set_closed(dst_s, false);
                                    pf_slot = dst_s;
                                    pf_toks = ent.tokens.size();
                                    const double dt = now_ms() - t0;
                                    kv_host_cache.mark_outdated((size_t) l2_idx, (int64_t) target_rid);
                                    std::fprintf(stderr, "ds4: PREFETCH rid=%lld -> slot %d (%zu tok, %.1f MB in %.1f ms, 0 ms next-turn TTFT)\n",
                                                 target_rid, dst_s, pf_toks, (double) ent.used_bytes / 1e6, dt);
                                }
                            }
                        }
                    }
                }
                std::printf("PREFETCHED %lld %d %zu\n", target_rid, pf_slot, pf_toks);
                std::fflush(stdout);
            } else if (ln.rfind("CLOSE ", 0) == 0 || ln.rfind("CLOSE_SLOT ", 0) == 0) {
                const bool by_slot = ln.rfind("CLOSE_SLOT ", 0) == 0;
                const long long id = std::atoll(ln.c_str() + (by_slot ? 11 : 6));
                int marked = 0;
                for (int s = 0; s < nseq; ++s) {
                    if (seq_rid[(size_t) s] >= 0) continue;
                    if ((by_slot && s == (int) id) || (!by_slot && seq_last_rid[(size_t) s] == id)) {
                        seq_closed[(size_t) s] = true;
                        m.seq_set_closed(s, true);
                        const auto& st = m.seq_tokens(s);
                        if (!st.empty()) {
                            for (Slot& sl : slots)
                                if (sl.tokens == st) sl.closed = true;
                            if (kv_host_cache.enabled()) {
                                const auto& hp = (s == m.seq_bound()) ? held : held_of[(size_t) s];
                                (void) kv_host_cache.mark_closed(st, to_slot_pics(hp));
                            }
                        }
                        ++marked;
                    }
                }
                if (!by_slot && kv_host_cache.enabled()) marked += kv_host_cache.mark_closed_rid(id);
                std::printf("OK CLOSE %lld %d\n", id, marked);
                std::fflush(stdout);
            } else if (ln.rfind("GEN ", 0) == 0 || ln.rfind("GENI ", 0) == 0 ||
                       ln.rfind("GENB ", 0) == 0 || ln.rfind("GENIB ", 0) == 0) {
                settle_stop();   // (a request: the idle ends)
                const bool is_vision = ln.rfind("GENI ", 0) == 0 || ln.rfind("GENIB ", 0) == 0;
                if (is_vision && interleave.should_defer_vision(has_yielded_prefill())) {
                    deferred_vision.push_back(ln);
                } else {
                    waiting.push_back(ln);
                    admit_waiting();
                }
            } else if (ln.rfind("WARM ", 0) == 0) {
                // Pre-warm DS4SLOT2 Host-RAM L2 entry into an idle VRAM slot before user hits Enter (0 ms restore TTFT!)
                if (interleave.should_defer_warm(has_yielded_prefill())) {
                    deferred_warm.push_back(ln);
                } else {
                    exec_warm(ln);
                }
            } else if (ln.rfind("REST_ADD ", 0) == 0) {
                const std::string pth = ln.substr(9);
                const bool ok_r = g_rest.static_sa.load_binary_file(pth, (size_t) g_rest.cfg.max_corpus);
                if (ok_r) g_rest.cfg.enabled = true;
                std::printf("OK REST_ADD %zu\n", ok_r ? g_rest.static_sa.size() : (size_t) 0);
                std::fflush(stdout);
            } else {
                std::printf("ERR unsupported command '%s' (GEN, GENI, GENB, GENIB, WARM, REST_ADD, STOP, CLOSE and QUIT)\n",
                            ln.substr(0, ln.find(' ')).c_str());
                std::fflush(stdout);
            }
            settle();
        };
        settle_start();   // (nothing in flight: this is the idle)
        std::thread reader([&] {   // (the reader's lines into the loop; the input's end is a QUIT)
            std::string l;
            bool quit_seen = false;
            while (!quit_seen && in.next(l)) {
                quit_seen = l == "QUIT";
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&, l] { on_line(l); }, kLine);
            }
            if (!quit_seen) {
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&] { on_line("QUIT"); }, kLine);
            }
        });
        eng.run();
        reader.join();
        settle_stop();
        // Wave S27: Clean-shutdown persist of ALL active live GPU slots (>= kv_host_min) to NVMe L3 so restarts resume in <1 s!
        if (kv_l3_cache.enabled()) {
            const double ts0 = now_ms();
            size_t live_saved = 0;
            for (int s = 0; s < nseq; ++s) {
                if (seq_closed[(size_t) s]) continue;
                const auto& st = m.seq_tokens(s);
                if (st.size() < kv_host_min) continue;
                const auto sp = to_slot_pics((s == m.seq_bound()) ? held : held_of[(size_t) s]);
                if (kv_l3_cache.has_exact(st, sp)) continue;
                m.seq_bind(s);
                const size_t need = m.slot_bytes(-1, sp.size());
                std::vector<uint8_t> tmp(need);
                std::string e;
                const uint64_t got = m.slot_save_buf(tmp.data(), tmp.size(), sp, e, -1, /*mark_held=*/false);
                if (got > 0 && kv_l3_cache.save_bytes(st, sp, m.check_positions(), tmp.data(), got)) {
                    ++live_saved;
                }
            }
            // Flush any RAM L2 entries not yet mirrored to NVMe L3 & drain async writer
            for (size_t i = 0; i < kv_host_cache.entry_count(); ++i) {
                const auto& ent = kv_host_cache.entry(i);
                if (ent.closed || ent.tokens.size() < kv_host_min || ent.used_bytes == 0 || ent.buf.ptr == nullptr) continue;
                if (kv_l3_cache.has_exact(ent.tokens, ent.pics)) continue;
                if (kv_l3_cache.save_bytes(ent.tokens, ent.pics, ent.cks, ent.buf.ptr, ent.used_bytes)) {
                    ++live_saved;
                }
            }
            kv_l3_writer.stop_and_flush();
            std::fprintf(stderr,
                         "ds4: host KV L3 shutdown flush: %zu slot(s) persisted in %.0f ms (%zu total / %.2f GiB phys / %.2f GiB log, %zu slabs, %zu cuts in %s)\n",
                         live_saved, now_ms() - ts0, kv_l3_cache.entry_count(),
                         (double) kv_l3_cache.total_bytes() / 1073741824.0,
                         (double) kv_l3_cache.logical_bytes() / 1073741824.0,
                         kv_l3_cache.slab_count(), kv_l3_cache.cutpoint_count(),
                         kv_l3_cache.dir_str().c_str());
        }
    }
    // the engine ends (QUIT or the end of its input): the conversation in the model is set aside, and every one in
    // RAM is written to the folder, so the next run reads on from them
    if (slot_max > 0) {
        slot_put(" as the engine ended");
        size_t written = 0;
        while (true) {   // (a write can take the folder's least recently used conversation away: the list is asked again)
            size_t i = SIZE_MAX;
            for (size_t k = 0; k < slots.size(); ++k)
                if (slots[k].data) {
                    i = k;
                    break;
                }
            if (i == SIZE_MAX) break;
            if (slot_write_file(slots[i])) ++written;
            else slot_drop(i);   // (its state could not be written: there is nothing more to do at the engine's end)
        }
        if (written > 0) {
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            char msg[256];
            std::snprintf(msg, sizeof msg, "wrote %zu conversation(s) to %s; %d there in all", written,
                          slot_dir.string().c_str(), disk);
            note(msg);
        }
    }
    settle_stop();   // (the idle thread must be off the cache before the profile is saved and the engine ends)
    m.save_profile();
    return 0;
}


// ---- Strata addition: teacher-forced scoring (the quality gate) -------------------------------------------------
// --score IDS.json --score-out RUN.tsv: every segment of a tools/quant_quality.py ids file (name + ids) is read through
// the model from a fresh state; per position the log-probability of the text's next token and the 64 most likely
// tokens go out in the STRATA_LOGPOS row format that `quant_quality.py compare` reads (natural logs, full-vocabulary
// log-softmax in double).  RUN.tsv.seg.json lists each segment's first line and size.
struct ScoreSeg {
    std::string name;
    std::vector<int> ids;
};

bool read_score_ids(const std::string& path, std::vector<ScoreSeg>& segs, std::string& err, int vocab = 0) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = path + ": cannot open";
        return false;
    }
    std::string s;
    char buf[1 << 16];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
    std::fclose(f);
    size_t p = 0;
    for (;;) {
        const size_t n0 = s.find("\"name\"", p);
        if (n0 == std::string::npos) break;
        const size_t q0 = s.find('"', s.find(':', n0) + 1);
        const size_t q1 = s.find('"', q0 + 1);
        const size_t i0 = s.find("\"ids\"", q1);
        if (q0 == std::string::npos || q1 == std::string::npos || i0 == std::string::npos) break;
        const size_t b0 = s.find('[', i0), b1 = s.find(']', b0);
        if (b0 == std::string::npos || b1 == std::string::npos) break;
        ScoreSeg g;
        g.name = s.substr(q0 + 1, q1 - q0 - 1);
        g.ids = parse_ids(s.substr(b0 + 1, b1 - b0 - 1));
        segs.push_back(std::move(g));
        p = b1;
    }
    if (segs.empty()) {
        err = path + ": no segments (expected quant_quality.py's ids file)";
        return false;
    }
    // an ids file made with another model's tokenizer (the committed data/quant_quality/v1/set.ids.json is Qwen's: ids up to 248,069)
    // reads as nonsense here, or fails deep in a run: refuse it up front, naming the segment (the model's vocabulary: m.vocab())
    for (const ScoreSeg& g : segs)
        for (size_t i = 0; vocab > 0 && i < g.ids.size(); ++i)
            if (g.ids[i] < 0 || g.ids[i] >= vocab) {
                err = path + ": segment '" + g.name + "' has token id " + std::to_string(g.ids[i]) + " at position " + std::to_string(i) +
                      ", outside this model's vocabulary (0.." + std::to_string(vocab - 1) +
                      "): the ids file was made with another tokenizer (DeepSeek ids: tools/quant_quality.py ids with the pack's tokenizer folder)";
                return false;
            }
    return true;
}

int score(strata::ds4::Model& m, const std::string& ids_path, const std::string& out_path, int window, int eos) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    // DS4_SCORE_PREFIX=N (a test of the long-prompt layer skip): the segments are joined into one stream, its first N
    // tokens are read as one prompt (logits of the last row only: the path a long prompt takes, where the skip applies)
    // and only the positions after them are scored, in windows
    const long long prefix_n = std::getenv("DS4_SCORE_PREFIX") ? std::atoll(std::getenv("DS4_SCORE_PREFIX")) : 0;
    if (prefix_n > 0 && segs.size() > 1) {
        ScoreSeg all;
        all.name = "concat";
        for (const ScoreSeg& sg : segs) all.ids.insert(all.ids.end(), sg.ids.begin(), sg.ids.end());
        segs.assign(1, all);
    }
    std::FILE* out = std::fopen(out_path.c_str(), "wb");
    std::FILE* sj = std::fopen((out_path + ".seg.json").c_str(), "wb");
    if (out == nullptr || sj == nullptr) {
        std::fprintf(stderr, "strata-dsv41: cannot write %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(sj, "{\"segments\": [");
    const int V = m.vocab();
    long long line = 0;
    std::vector<float> lg;
    std::vector<int> order;
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        const long long first = line;
        double sum_nll = 0.0;
        long long top1 = 0, cnt = 0;
        size_t a0 = 0;
        if (prefix_n > 0 && (size_t) prefix_n + 1 < ids.size()) {
            a0 = (size_t) prefix_n;
            if (!m.feed(ids.data(), (int) a0, 1, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
        }
        for (size_t a = a0; a + 1 < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - 1 - a);   // (positions a .. a+T-1 are scored)
            if (!m.feed(ids.data() + a, T, T, err) || !m.logits(lg) || lg.size() < (size_t) T * (size_t) V) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.empty() ? "no logits" : err.c_str());
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const float* r = lg.data() + (size_t) t * (size_t) V;
                float mx = r[0];
                for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
                double z = 0.0;
                for (int v = 0; v < V; ++v) z += std::exp((double) (r[v] - mx));
                const double lz = std::log(z) + (double) mx;
                order.resize((size_t) V);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 64, order.end(), [&](int x, int y) {
                    return r[x] > r[y] || (r[x] == r[y] && x < y);
                });
                const int tgt = ids[a + (size_t) t + 1];
                const double lt = (double) r[tgt] - lz;
                const double la = (double) r[order[0]] - lz;
                const double le = eos >= 0 && eos < V ? (double) r[eos] - lz : -1e30;
                // logp(target) with the end token left out of the distribution, as the engine's row has it
                const double lt_ne = tgt == eos ? lt : std::log(std::max(1e-300, std::exp(lt) / std::max(1e-300, 1.0 - std::exp(le))));
                std::fprintf(out, "%zu\t%d\t%.6f\t%d\t%.6f\t%d\t%.6f\t%.6f", a + (size_t) t, tgt, lt, order[0], la,
                             order[0] == tgt ? 1 : 0, le, lt_ne);
                for (int j = 0; j < 64; ++j) std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) r[order[(size_t) j]] - lz);
                std::fprintf(out, "\n");
                ++line;
                ++cnt;
                top1 += order[0] == tgt;
                sum_nll -= lt;
            }
            a += (size_t) T;
        }
        std::fprintf(sj, "%s{\"name\": \"%s\", \"first_line\": %lld, \"end_line\": %lld, \"n\": %lld, \"ppl\": %.6f, \"top1\": %.6f}", si ? ", " : "",
                     segs[si].name.c_str(), first, first + cnt, cnt, std::exp(sum_nll / (double) std::max(1LL, cnt)),
                     (double) top1 / (double) std::max(1LL, cnt));
        std::fprintf(stderr, "score %s: %lld positions, ppl %.4f, top-1 %.4f (%.0f s)\n", segs[si].name.c_str(), cnt,
                     std::exp(sum_nll / (double) std::max(1LL, cnt)), (double) top1 / (double) std::max(1LL, cnt),
                     (now_ms() - t0) / 1000.0);
        std::fflush(out);
    }
    std::fprintf(sj, "]}\n");
    std::fclose(sj);
    std::fclose(out);
    return 0;
}
// ---- Strata H100 addition: profile run -------------------------------------------------------------------------
// --profile-run IDS.json: every segment is fed through the model from a fresh state (no logits); the engine's expert
// profile (--expert-profile FILE, counts a layer and expert) and DS4_TRACE collect the routing.  The profile is saved
// every 10 segments.  --window sets the chunk (a chunked prompt path above 16).
int profile_run(strata::ds4::Model& m, const std::string& ids_path, int window) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    const double t0 = now_ms();
    long long tot = 0;
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            if (!m.feed(ids.data() + a, T, 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        tot += (long long) ids.size();
        std::fprintf(stderr, "profile-run %zu/%zu %s: %zu tokens, %lld in all, %.0f s, %.1f tok/s\n", si + 1, segs.size(),
                     segs[si].name.c_str(), ids.size(), tot, (now_ms() - t0) / 1000.0, 1000.0 * (double) tot / (now_ms() - t0));
        if ((si + 1) % 10 == 0) m.save_profile();
    }
    m.save_profile();
    return 0;
}
// ---- Strata H100 addition: DSpark acceptance log ---------------------------------------------------------------
// --spec-eval IDS.json --n N: each segment is a prompt: fed from reset, then N greedy tokens decoded with the drafter, every
// draft verified (--dspark-conf 0); DS4_ROUND_LOG=file gets a line a round (segment name, drafts, accepted, confidences).
int spec_eval(strata::ds4::Model& m, const std::string& ids_path, int n, int window, float conf_min, bool spec) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    if (const char* f = std::getenv("DS4_ROUND_LOG")) g_round_log = std::fopen(f, "wb");
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        g_round_tag = segs[si].name;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            const bool last = a + (size_t) T == ids.size();
            if (!m.feed(ids.data() + a, T, last ? 1 : 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        unsigned long long counter = 0;
        int tok = m.sample(0.0f, 1.0f, 1, 0.0f, 1, counter++);
        std::vector<int> got;
        int emitted = 1;
        long long rounds = 0, acc_all = 0;
        bool stop = false;
        while (emitted < n && !stop) {
            int off = 0, acc = 0;
            if (!round(m, tok, n - emitted, spec, conf_min, 0.0f, 1.0f, 1, 0.0f, 1, counter, got, off, acc, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            acc_all += acc;
            for (int t : got) {
                ++emitted;
                if (t == 1) stop = true;
            }
            tok = got.back();
        }
        std::fprintf(stderr, "spec-eval %zu/%zu %s: prompt %zu, %d tokens, %lld rounds, %.2f tokens a round, accepted %lld (%.0f s)\n", si + 1,
                     segs.size(), segs[si].name.c_str(), ids.size(), emitted, rounds, (double) (emitted - 1) / (double) std::max(1LL, rounds),
                     acc_all, (now_ms() - t0) / 1000.0);
        if (g_round_log != nullptr) std::fflush(g_round_log);
    }
    return 0;
}
// --multi-check (tests, with --parallel N): N conversations - the first len - 5 i tokens of the --ids prompt each -
// decode n greedy tokens alone (a plain step at a time, one conversation after another), then all of them together
// (Model::step_multi).  Each row's logits must be its own step's alone bit for bit, its tokens the same.  (The times
// are the steps' alone and together on tiers the first pass warmed; the server's real questions are the measure.)
int check_multi(strata::ds4::Model& m, const std::vector<int>& ids, int n) {
    const int N = m.seq_count(), V = m.vocab();
    std::string err;
    std::vector<std::vector<int>> prompts((size_t) N);
    for (int i = 0; i < N; ++i) {
        const size_t len = ids.size() > (size_t) (5 * i + 2) ? ids.size() - (size_t) (5 * i) : ids.size();
        prompts[(size_t) i].assign(ids.begin(), ids.begin() + (long) len);
    }
    const auto prompt = [&](int i) -> bool {
        m.seq_bind(i);
        m.reset();
        const std::vector<int>& p = prompts[(size_t) i];
        for (size_t done = 0; done < p.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), p.size() - done);
            if (!m.feed(p.data() + done, (int) k, done + k == p.size() ? 1 : 0, err)) return false;
            done += k;
        }
        return true;
    };
    std::vector<std::vector<int>> alone((size_t) N), together((size_t) N);
    std::vector<std::vector<std::vector<float>>> lg_alone((size_t) N);
    std::vector<float> lg;
    double ms_alone = 0, ms_together = 0;
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        alone[(size_t) i].push_back(tok);
        const double t0 = now_ms();
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err) || !m.logits(lg)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            lg_alone[(size_t) i].push_back(lg);
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            alone[(size_t) i].push_back(tok);
        }
        ms_alone += now_ms() - t0;
    }
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        together[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
    }
    long long rows = 0, same_rows = 0;
    double max_d = 0;
    std::vector<int> sv((size_t) N), tv((size_t) N);
    for (int k = 1; k < n; ++k) {
        for (int i = 0; i < N; ++i) {
            sv[(size_t) i] = i;
            tv[(size_t) i] = together[(size_t) i].back();
        }
        const double t0 = now_ms();
        if (!m.step_multi(sv.data(), tv.data(), N, err) || !m.logits(lg) || lg.size() < (size_t) N * V) {
            std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) together[(size_t) i].push_back(m.sample_multi(i, 0.0f, 1.0f, 0, 0.0f, 0, 0));
        ms_together += now_ms() - t0;
        for (int i = 0; i < N; ++i) {   // (while the tokens agree: the same history, so the same logits are due)
            if (together[(size_t) i][(size_t) k - 1] != alone[(size_t) i][(size_t) k - 1]) continue;
            const float* a = lg_alone[(size_t) i][(size_t) k - 1].data();
            const float* b = lg.data() + (size_t) i * V;
            ++rows;
            if (std::memcmp(a, b, (size_t) V * 4) == 0) ++same_rows;
            else
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(a[v] - b[v]));
        }
    }
    bool tokens_same = true;
    for (int i = 0; i < N; ++i) {
        size_t d = 0;
        while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == together[(size_t) i][d]) ++d;
        const bool same = d == alone[(size_t) i].size();
        tokens_same = tokens_same && same;
        std::printf("multi check: conversation %d (%zu prompt tokens): %d tokens %s", i, prompts[(size_t) i].size(), n,
                    same ? "the same alone and together\n" : "");
        if (!same) std::printf("differ from token %zu on\n", d);
    }
    const double steps = (double) (n - 1);
    std::printf("multi check: %d conversations x %d tokens: logits bit for bit in %lld of %lld rows (max |d| %.3g); "
                "tokens the same: %s; alone %.2f tok/s, together %.2f tok/s in all (x%.2f)\n",
                N, n, same_rows, rows, max_d, tokens_same ? "yes" : "NO",
                ms_alone > 0 ? 1000.0 * steps * N / ms_alone : 0.0, ms_together > 0 ? 1000.0 * steps * N / ms_together : 0.0,
                ms_together > 0 ? ms_alone / ms_together : 0.0);
    // ... then with the drafter, greedy, so the tokens alone are due again - every draft verified, whatever its
    // confidence, so rejected windows are undone often: each conversation alone (draft / verify, one conversation's
    // rounds), then together (step_multi_spec / verify_multi, as the server's rounds, each conversation's drafts its
    // share of a window) with the drafts made one conversation after another, then in one drafter pass (draft_multi)
    bool spec_same = true;
    double ms_spec_alone = 0;
    for (int pass = 0; pass < 3 && m.draft_block() > 0; ++pass) {
        std::vector<std::vector<int>> spec_t((size_t) N);
        long long offered = 0, kept = 0, rounds = 0, one_pass = 0;
        double ms_spec = 0;
        for (int i = 0; i < N; ++i) {
            if (!prompt(i)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            spec_t[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        if (pass == 0)
            for (int i = 0; i < N; ++i) {
                std::vector<int>& got = spec_t[(size_t) i];
                m.seq_bind(i);
                const double t0 = now_ms();
                while ((int) got.size() < n) {
                    const int room = std::min(m.verify_max(), n - (int) got.size());
                    std::vector<int> drafts;
                    std::vector<float> conf;
                    int acc = 0, next = -1;
                    if (room > 1 && !m.draft(got.back(), drafts, conf, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
                    if (drafts.empty()) {
                        if (!m.step(got.back(), true, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                        next = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                    } else if (!m.verify(got.back(), drafts, 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    got.insert(got.end(), drafts.begin(), drafts.begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts.size();
                    kept += acc;
                    ++rounds;
                }
                ms_spec += now_ms() - t0;
            }
        else {
            const int share = m.verify_max() / N;
            const double t0 = now_ms();
            for (;;) {
                std::vector<int> sv;
                for (int i = 0; i < N; ++i)
                    if ((int) spec_t[(size_t) i].size() < n) sv.push_back(i);
                if (sv.empty()) break;
                const int k = (int) sv.size();
                std::vector<std::vector<int>> rws((size_t) k), drafts((size_t) k);
                std::vector<const int*> tp((size_t) k);
                std::vector<int> lens((size_t) k), dsv, dys, dix;
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    if (std::min(share, n - (int) got.size()) > 1) {
                        dsv.push_back(sv[(size_t) j]);
                        dys.push_back(got.back());
                        dix.push_back(j);
                    }
                }
                const int nd = (int) dsv.size();
                if (pass == 2 && nd > 1 && m.can_draft_multi(dsv.data(), nd)) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    if (!m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < nd; ++j) drafts[(size_t) dix[(size_t) j]] = dd[(size_t) j];
                    ++one_pass;
                } else
                    for (int j = 0; j < nd; ++j) {
                        std::vector<float> conf;
                        m.seq_bind(dsv[(size_t) j]);
                        if (!m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], conf, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                    }
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    const int room = std::min(share, n - (int) got.size());
                    if ((int) drafts[(size_t) j].size() > room - 1) drafts[(size_t) j].resize((size_t) std::max(0, room - 1));
                    rws[(size_t) j].push_back(got.back());
                    rws[(size_t) j].insert(rws[(size_t) j].end(), drafts[(size_t) j].begin(), drafts[(size_t) j].end());
                    tp[(size_t) j] = rws[(size_t) j].data();
                    lens[(size_t) j] = (int) rws[(size_t) j].size();
                }
                if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), k, err)) {
                    std::fprintf(stderr, "multi check: %s\n", err.c_str());
                    return 1;
                }
                for (int j = 0; j < k; ++j) {
                    int acc = 0, next = -1;
                    if (!m.verify_multi(j, drafts[(size_t) j], 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    got.insert(got.end(), drafts[(size_t) j].begin(), drafts[(size_t) j].begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts[(size_t) j].size();
                    kept += acc;
                }
                ++rounds;
            }
            ms_spec = now_ms() - t0;
        }
        if (pass == 0) ms_spec_alone = ms_spec;
        bool same_all = true;
        for (int i = 0; i < N; ++i) {
            size_t d = 0;
            while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == spec_t[(size_t) i][d]) ++d;
            const bool same = d == alone[(size_t) i].size();
            same_all = same_all && same;
            if (!same) std::printf("multi check: conversation %d with the drafter (pass %d): differs from token %zu on\n", i, pass, d);
        }
        spec_same = spec_same && same_all;
        static const char* const what[3] = {"alone with the drafter", "together, drafts one after another",
                                            "together, drafts in one pass"};
        std::printf("multi check: %d conversations x %d tokens %s: tokens the same: %s; %lld rounds%s, drafts %lld of "
                    "%lld kept; %.2f tok/s in all (x%.2f over together without, x%.2f over alone with the drafter)\n",
                    N, n, what[pass], same_all ? "yes" : "NO", rounds,
                    pass == 2 ? (" (" + std::to_string(one_pass) + " drafted in one pass)").c_str() : "", kept, offered,
                    ms_spec > 0 ? 1000.0 * steps * N / ms_spec : 0.0, ms_spec > 0 ? ms_together / ms_spec : 0.0,
                    ms_spec > 0 ? ms_spec_alone / ms_spec : 0.0);
    }
    return tokens_same && spec_same && same_rows == rows ? 0 : 1;
}

}  // namespace

#ifndef DS4_BUILD_ID
#define DS4_BUILD_ID "unknown"
#endif

#if defined(STRATA_METAL)
#include "sampler_stat.inc"
#endif
int main(int argc, char** argv) {
    strata::ds4::os::fine_timer();
    strata::platform::restore_normal_io_priority();   // #4733
#if defined(STRATA_METAL)
    if (argc > 1 && std::string(argv[1]) == "--sampler-test") return sampler_stat::run(argc - 1, argv + 1);   // (the sampler's statistics harness)
#endif
#if defined(__APPLE__)
    if (std::getenv("DS4_BT")) {   // a crash prints where it was (no debugger on the Mac box)
        signal(SIGSEGV, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(139); });
        signal(SIGBUS, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(138); });
        signal(SIGABRT, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(134); });
    }
#endif
    strata::ds4::Options o;
    std::string ids_s, dump, eos = "1";
    int n = 0, window = 0;   // (0: the model's feed unit - a whole prompt on the chunked path; 16 for the scoring runs)
    bool spec = true;
    float temp = 0.0f;   // the CLI's sampling (0: greedy)
    unsigned long long cli_seed = 1;
    bool serve_mode = false, multi_check = false, vision_resident = false, vision_lazy_asked = false;   // (--vision-lazy: the default now, still accepted)
    bool pack_info_mode = false;
    std::string images, enc_rgb, enc_out;
    std::string score_ids, score_out, prof_ids, spec_ids;
    int enc_w = 0, enc_h = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") o.pack = val("--pack");
        else if (a == "--model") o.model = val("--model");
        else if (a == "--engram") o.engram = val("--engram");
        else if (a == "--engram-meta") o.engram_meta = val("--engram-meta");
        else if (a == "--dspark-gguf") {
            o.dspark_gguf = val("--dspark-gguf");
            o.dspark = true;
            o.dspark_auto = false;
            spec = true;
        } else if (a == "--mmproj") o.mmproj = val("--mmproj");
        else if (a == "--gpus") {
            for (int g : parse_ids(val("--gpus"))) o.gpus.push_back(g);
        } else if (a == "--max-context") o.max_context = std::atoll(val("--max-context").c_str());
        else if (a == "--reserve-mib") o.reserve_mib = std::atoll(val("--reserve-mib").c_str());
        else if (a == "--vram-experts") { o.vram_experts = std::atof(val("--vram-experts").c_str()); o.vram_experts_auto = false; }
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--expert-profile") o.profile = val("--expert-profile");
        else if (a == "--profile-readonly") o.profile_readonly = true;   // (read the placement, never write the counts back)
        else if (a == "--ssd-cache") o.ssd_cache_gb = std::atof(val("--ssd-cache").c_str());
        else if (a == "--kv-host-gb") o.kv_host_gb = std::max(0.0, std::atof(val("--kv-host-gb").c_str()));
        else if (a == "--ssd-policy") {
            const std::string v = val("--ssd-policy");
            o.ssd_policy = v == "lfu" ? 1 : v == "lfulru" ? 2 : 0;
        }
        else if (a == "--eos") eos = val("--eos");
        else if (a == "--no-expert-cache") o.expert_cache = false;
        else if (a == "--dspark") {
            const std::string v = val("--dspark");
            if (v == "on" || v == "off" || v == "none" || v == "auto") {
                spec = v != "off";
                o.dspark = v != "none";   // none: not even loaded
                o.dspark_auto = v == "auto";
            } else {
                o.dspark_gguf = v;
                o.dspark = true;
                o.dspark_auto = false;
                spec = true;
            }
        } else if (a == "--dspark-conf") o.dspark_conf = (float) std::atof(val("--dspark-conf").c_str());
        else if (a == "--experts") {
            const std::string v = val("--experts");
            o.experts = v == "auto" ? -1 : std::max(1, std::atoi(v.c_str()));
        }
        else if (a == "--dspark-block") o.dspark_block = std::max(0, std::atoi(val("--dspark-block").c_str()));
        else if (a == "--dspark-depth") g_spec_depth = std::max(1, std::atoi(val("--dspark-depth").c_str()));
        else if (a == "--tp") o.tp = std::max(1, std::atoi(val("--tp").c_str()));
        else if (a == "--prefill-chunk") o.prefill_chunk = std::max(0, std::atoi(val("--prefill-chunk").c_str()));
        else if (a == "--threads") o.threads = val("--threads") != "off";
        else if (a == "--vision") o.vision = val("--vision") != "off";
        else if (a == "--suffix-lookahead") {
            g_suffix_cli_val = val("--suffix-lookahead") != "off";
            g_suffix_cli_set = true;
        }
        else if (a == "--vision-mode") {
            const std::string v = val("--vision-mode");
            if (v != "auto" && v != "cpu" && v != "gpu") {
                std::fprintf(stderr, "--vision-mode takes auto, cpu, or gpu\n");
                return 2;
            }
            o.vision_mode = v;
        }
        else if (a == "--vision-resident") vision_resident = true;
        else if (a == "--vision-lazy") (void) (vision_lazy_asked = true);
        else if (a == "--mmap-experts") {
            const std::string v = val("--mmap-experts");
            o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
        } else if (a == "--images") images = val("--images");
        else if (a == "--encode-image") enc_rgb = val("--encode-image");
        else if (a == "--dump-image") enc_out = val("--dump-image");
        else if (a == "--size") {
            const std::string v = val("--size");
            enc_w = std::atoi(v.c_str());
            enc_h = v.find('x') != std::string::npos ? std::atoi(v.c_str() + v.find('x') + 1) : 0;
        }
        else if (a == "--temperature") temp = (float) std::atof(val("--temperature").c_str());
        else if (a == "--seed") cli_seed = std::strtoull(val("--seed").c_str(), nullptr, 10);
        else if (a == "--verbose" || a == "-v") {
            o.verbose = true;
            std::fprintf(stderr, "ds4: build %s (%s)\n", DS4_BUILD_ID, STRATA_VERSION);
        } else if (a == "--version") {
            std::printf("strata-dsv41 %s build %s\n", STRATA_VERSION, DS4_BUILD_ID);
            return 0;
        }
        else if (a == "--ids") ids_s = val("--ids");
        else if (a == "--n") n = std::atoi(val("--n").c_str());
        else if (a == "--window") window = std::max(1, std::atoi(val("--window").c_str()));   // (> 16: the chunked prompt path)
        else if (a == "--dump-logits") dump = val("--dump-logits");
        else if (a == "--score") score_ids = val("--score");
        else if (a == "--score-out") score_out = val("--score-out");
        else if (a == "--profile-run") prof_ids = val("--profile-run");
        else if (a == "--spec-eval") spec_ids = val("--spec-eval");
        else if (a == "--serve") serve_mode = true;
        else if (a == "--parallel") {   // (--serve: conversations at once)
            o.seqs = std::atoi(val("--parallel").c_str());
            if (o.seqs < 1 || o.seqs > 256) {
                std::fprintf(stderr, "--parallel takes 1 to 256\n");
                return 2;
            }
        }
        else if (a == "--multi-check") multi_check = true;   // (tests: --parallel's rows against each alone)
        else if (a == "--pack-info") pack_info_mode = true;
        else if (a == "--layer-split") (void) val("--layer-split");   // the server's (this engine balances its own split)
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (pack_info_mode) {   // the pack's description only: no device, no weights, no lock
        if (o.pack.empty()) {
            usage();
            return 2;
        }
        return strata::ds4::pack_info(o.pack, stdout);
    }
    if (multi_check && (o.seqs < 2 || ids_s.empty())) {
        std::fprintf(stderr, "--multi-check needs --parallel 2..8 and --ids\n");
        return 2;
    }
    if ((o.pack.empty() && o.model.empty()) || (!serve_mode && ids_s.empty() && enc_rgb.empty() && score_ids.empty() && prof_ids.empty() && spec_ids.empty())) {
        usage();
        return 2;
    }
    if (o.profile.empty() && !o.pack.empty()) o.profile = o.pack + "/expert-profile.bin";   // "none": no profile
    if (o.profile == "none") o.profile.clear();
    o.vision_only = !enc_rgb.empty();
    o.vision_lazy = serve_mode && !vision_resident && !o.vision_only;   // (--vision-lazy is the same as the default; kept for configs that name it)
    if (o.kv_host_gb <= 0.0) {
        const char* ev = std::getenv("DS4_KV_HOST_GB");
        if (ev == nullptr) ev = std::getenv("STRATA_DS4_KV_HOST_GB");
        if (ev != nullptr) o.kv_host_gb = std::max(0.0, std::atof(ev));
    }
    strata::ds4::Model m;
    std::string err;
    if (!m.load(o, err)) {
        std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
        return 1;
    }
    g_suffix.configure_from_env(g_suffix_cli_set, g_suffix_cli_val, m.is_tight_vram(), m.draft_block() > 0);
    g_rest.configure_from_env();
    if (m.is_tight_vram() && m.draft_block() > 0 && std::getenv("DS4_NO_DSPARK_BACKOFF") == nullptr) {
        g_dspark_adapt.active = true;
    }
    if (!o.vision_only) std::fprintf(stderr, "%s", m.describe().c_str());
    if (const char* idle = std::getenv("DS4_TEST_IDLE_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(idle)));   // (tests: a person typing)
    if (serve_mode) return serve(m, eos, spec, o.dspark_conf, o.pack, o.kv_host_gb);
    const int window_given = window;
    if (window == 0) window = 16;   // (the scoring / profiling runs; the plain run below takes the model's feed unit)
    if (!prof_ids.empty()) return profile_run(m, prof_ids, window);
    if (!spec_ids.empty()) return spec_eval(m, spec_ids, n, window, o.dspark_conf, spec);
    if (!score_ids.empty()) return score(m, score_ids, score_out.empty() ? score_ids + ".tsv" : score_out, window, std::atoi(eos.c_str()));

    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's span rows (BF16 [rows][dim]) into --dump-image
        std::vector<uint8_t> px((size_t) std::max(0, enc_w) * std::max(0, enc_h) * 3);
        std::FILE* f = std::fopen(enc_rgb.c_str(), "rb");
        const bool got = f != nullptr && !px.empty() && std::fread(px.data(), 1, px.size(), f) == px.size();
        if (f != nullptr) std::fclose(f);
        if (!got) {
            std::fprintf(stderr, "maya-ds4: %s: expected %d x %d RGB bytes (--size WxH)\n", enc_rgb.c_str(), enc_w, enc_h);
            return 1;
        }
        std::vector<uint16_t> span;
        for (int k = 0; k < 2; ++k) {   // (the second: warm)
            const double te = now_ms();
            if (!m.encode_image(px.data(), enc_w, enc_h, span, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "vision: %d x %d pixels -> a span of %zu rows in %.0f ms\n", enc_w, enc_h,
                         span.size() / (size_t) m.dim(), now_ms() - te);
        }
        std::FILE* o2 = enc_out.empty() ? nullptr : std::fopen(enc_out.c_str(), "wb");
        if (o2 != nullptr) {
            std::fwrite(span.data(), 2, span.size(), o2);
            std::fclose(o2);
        }
        return 0;
    }
    if (!ids_s.empty() && ids_s[0] == '@') {   // --ids @file: the ids in a file (a command line is 32 KB on Windows)
        std::ifstream idf(ids_s.substr(1));
        std::stringstream ss;
        ss << idf.rdbuf();
        ids_s = ss.str();
    }
    const std::vector<int> ids = parse_ids(ids_s);
    if (multi_check) return check_multi(m, ids, std::max(2, n));
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        if (!read_pics(images, pics, err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        std::vector<strata::ds4::Image> imgs;
        if (pics.size() > 1) {
            std::vector<std::vector<uint8_t>> tmps(pics.size());
            std::vector<strata::ds4::Model::ImagePixels> batch(pics.size());
            for (size_t i = 0; i < pics.size(); ++i) {
                if (!load_pic_rgb(pics[i], tmps[i], err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                batch[i].rgb = !pics[i].rgb.empty() ? pics[i].rgb.data() : tmps[i].data();
                batch[i].width = pics[i].width;
                batch[i].height = pics[i].height;
            }
            std::vector<std::vector<uint16_t>> spans_raw;
            const double te = now_ms();
            if (!m.encode_images(batch, spans_raw, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            const double dt = now_ms() - te;
            for (size_t i = 0; i < pics.size(); ++i) {
                auto rows = std::make_shared<std::vector<uint16_t>>(std::move(spans_raw[i]));
                std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens (batched %zu in %.0f ms)\n",
                             (long long) pics[i].start, pics[i].width, pics[i].height,
                             rows->size() / (size_t) m.dim(), pics.size(), dt);
                imgs.push_back({pics[i].start, std::move(rows)});
            }
        } else {
            for (const Pic& q : pics) {
                std::vector<uint8_t> tmp;
                if (!load_pic_rgb(q, tmp, err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                const uint8_t* rgb_ptr = !q.rgb.empty() ? q.rgb.data() : tmp.data();
                auto rows = std::make_shared<std::vector<uint16_t>>();
                const double te = now_ms();
                if (!m.encode_image(rgb_ptr, q.width, q.height, *rows, err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens, %.0f ms\n", (long long) q.start,
                             q.width, q.height, rows->size() / (size_t) m.dim(), now_ms() - te);
                imgs.push_back({q.start, std::move(rows)});
            }
        }
        m.set_images(std::move(imgs));
    }
    std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    std::vector<float> lg;
    if (window_given == 0) window = df != nullptr ? 16 : std::max(16, std::min(m.feed_unit(), 1 << 30));
    m.begin_request();
    const double t0 = now_ms();
    for (size_t a = 0; a < ids.size();) {
        const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
        const bool last = a + (size_t) T == ids.size();
        const double tf0 = now_ms();
        if (!m.feed(ids.data() + a, T, df != nullptr ? T : (last ? 1 : 0), err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        if (std::getenv("DS4_FEEDLOG") != nullptr)   // each feed's time: the incremental turn (--window W: a long prefix, then a short one)
            std::fprintf(stderr, "feed at %zu: %d tokens in %.0f ms (%.1f tok/s)\n", a, T, now_ms() - tf0, 1000.0 * T / (now_ms() - tf0));
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        a += (size_t) T;
    }
    m.set_images({});
    const double t1 = now_ms();
    std::fprintf(stderr, "prompt: %zu tokens in %.0f ms (%.2f tok/s, windows of %d)\n", ids.size(), t1 - t0,
                 1000.0 * (double) ids.size() / (t1 - t0), window);
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_SEQ_LOG")) std::fprintf(stderr, "dispatch seq after the prompt: %llu\n", ds4_dispatch_seq());
#endif
    const strata::ds4::Stats s0 = m.stats();
    if (s0.eg_rows > 0)
        std::fprintf(stderr, "prompt's Engram rows: %lld, %.1f%% without a read (repeats and the row cache), %lld read\n",
                     (long long) s0.eg_rows, 100.0 * (double) s0.eg_hits / (double) s0.eg_rows, (long long) s0.eg_reads);
    const long long io0 = io_read_bytes();
    std::vector<int> out;
    std::vector<double> tok_ms;   // (DS4_TOKLOG: each token's time since the one before - the latency ledger)
    double t_prev = t1;
    unsigned long long counter = 0;
    long long d_off = 0, d_acc = 0, rounds = 0;
    bool cool = false;
    if (n > 0) {
        int tok = m.sample(temp, 1.0f, temp > 0 ? 64 : 1, 0.0f, cli_seed, counter++);
        std::vector<int> got;
        for (;;) {
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler)
                std::fprintf(stderr, "strata-dsv41: the sample failed\n");
                return 1;
            }
            out.push_back(tok);
            {
                const double tn = now_ms();
                tok_ms.push_back(tn - t_prev);
                t_prev = tn;
            }
            std::printf("%d,", tok);
            std::fflush(stdout);
            if (ds4_dbg("DS4_PROGRESS") && out.size() % 200 == 0) {   // (sustained-run time series)
                static double tp = now_ms();
                static size_t np = 0;
                const double tn = now_ms();
                std::fprintf(stderr, "progress %zu tokens: %.2f tok/s over the last %zu\n", out.size(), 1000.0 * (double) (out.size() - np) / (tn - tp), out.size() - np);
                tp = tn;
                np = out.size();
            }
            if ((tok == 1 && std::getenv("DS4_NO_EOS") == nullptr) || (int) out.size() >= n) break;   // (DS4_NO_EOS: decode n tokens whatever)
            if (got.empty()) {
                int off = 0, acc = 0;
                const bool try_spec = spec && !cool;
                if (!round(m, tok, n - (int) out.size(), try_spec, o.dspark_conf, temp, 1.0f, temp > 0 ? 64 : 1, 0.0f,
                           cli_seed, counter, got, off, acc, err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                d_off += off;
                d_acc += acc;
                ++rounds;
                cool = try_spec && m.draft_block() > 0 && off == 0;
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        std::printf("\n");
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
    }
    if (spec && rounds > 0) {
        const auto& s1 = m.stats();
        const double nv = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
        std::fprintf(stderr, "dspark: %lld rounds, %lld drafts offered, %lld accepted (%.2f tokens a round); drafting "
                             "%.2f ms a round, verifying %.1f ms in all (%lld windows)\n",
                     rounds, d_off, d_acc, (double) out.size() / (double) rounds, (s1.draft_ms - s0.draft_ms) / nv,
                     s1.verify_ms - s0.verify_ms, (long long) (s1.drafts_offered > 0 ? 0 : 0));
        std::fprintf(stderr, "dspark %s\n", per_position(s0, s1).c_str());
    }
    if (std::getenv("DS4_TOKLOG") != nullptr && tok_ms.size() > 8) {   // the decode's tokens after the first (which carries the prompt's tail)
        std::vector<double> v(tok_ms.begin() + 1, tok_ms.end());
        std::sort(v.begin(), v.end());
        std::fprintf(stderr, "token latency ms: p50 %.0f p95 %.0f p99 %.0f max %.0f mean %.0f (%zu tokens)\n", v[v.size() / 2],
                     v[(size_t) ((double) v.size() * 0.95)], v[(size_t) ((double) v.size() * 0.99)], v.back(),
                     std::accumulate(v.begin(), v.end(), 0.0) / (double) v.size(), v.size());
    }
    const double t2 = now_ms();
    const auto& s = m.stats();
    const double nt = std::max<double>(1.0, (double) (s.tokens - s0.tokens));
    if (g_rest.queries > 0)
        std::fprintf(stderr, "ds4: REST spec: queries=%llu hits(T1=%llu T2=%llu T3=%llu) offered=%llu accepted=%llu (%.1f%%)\n",
                     (unsigned long long) g_rest.queries, (unsigned long long) g_rest.hits_t1,
                     (unsigned long long) g_rest.hits_t2, (unsigned long long) g_rest.hits_t3,
                     (unsigned long long) g_rest.offered, (unsigned long long) g_rest.accepted,
                     g_rest.offered > 0 ? 100.0 * (double) g_rest.accepted / (double) g_rest.offered : 0.0);
    if (g_suffix.rounds > 0)
        std::fprintf(stderr, "suffix lookahead (0-VRAM): %lld rounds, %lld drafts offered, %lld accepted (%.1f%%)\n",
                     g_suffix.rounds, g_suffix.offered, g_suffix.accepted,
                     g_suffix.offered > 0 ? 100.0 * (double) g_suffix.accepted / (double) g_suffix.offered : 0.0);
    std::fprintf(stderr, "decode: %zu tokens in %.0f ms (%.2f tok/s); CPU lane: %lld of %lld experts, streamed to the GPU: "
                         "%lld; the cache moved %lld (%lld in all)\n", out.size(), t2 - t1,
                 out.size() > 1 ? 1000.0 * (double) (out.size() - 1) / (t2 - t1) : 0.0,
                 (long long) (s.cpu_experts - s0.cpu_experts), (long long) (s.experts - s0.experts),
                 (long long) (s.stream_experts - s0.stream_experts), (long long) (s.swaps - s0.swaps),
                 (long long) s.swaps);
    std::fprintf(stderr, "decode per token: layers %.2f ms (of it: routing waits %.2f, CPU lane %.2f, the rest host launches), "
                         "head wait %.2f, Engram reads %.2f\n",
                 (s.layer_ms - s0.layer_ms) / nt, (s.gpu_wait_ms - s0.gpu_wait_ms) / nt, (s.cpu_ms - s0.cpu_ms) / nt,
                 (s.head_ms - s0.head_ms) / nt, (s.engram_ms - s0.engram_ms) / nt);
    if (s.eg_rows > s0.eg_rows) {   // the Engram rows: how many the row cache served, the reads' time behind the layers
        const double rows = (double) (s.eg_rows - s0.eg_rows);
        std::fprintf(stderr, "Engram per token: %.0f rows, %.1f%% without a read (the row cache holds %lld of %lld), "
                             "%.1f read, the reads %.2f ms from asking to the last one (left to wait: %.2f)\n",
                     rows / nt, 100.0 * (double) (s.eg_hits - s0.eg_hits) / rows, (long long) s.eg_cached,
                     (long long) s.eg_cache_cap, (double) (s.eg_reads - s0.eg_reads) / nt, (s.eg_io_ms - s0.eg_io_ms) / nt,
                     (s.engram_ms - s0.engram_ms) / nt);
    }
    const long long io1 = io_read_bytes();
    if (io0 >= 0 && io1 >= 0)
        std::fprintf(stderr, "decode reads from the disk: %.1f MB a token\n", (double) (io1 - io0) / 1e6 / nt);
    if (s.skipped > s0.skipped)   // STRATA_DS4_DISK_SKIP_W
        std::fprintf(stderr, "decode left out %.1f experts a token not in RAM (%.1f%% of the routed)\n",
                     (double) (s.skipped - s0.skipped) / nt,
                     100.0 * (double) (s.skipped - s0.skipped) / std::max<double>(1.0, (double) (s.experts - s0.experts)));
    if (s.store_slots_max > 0) {   // --ssd-cache
        const double h = (double) (s.store_hits - s0.store_hits), m = (double) (s.store_misses - s0.store_misses);
        std::fprintf(stderr,
                     "store: %.1f%% of the CPU lane's experts were in RAM (%.1f hits, %.1f misses a token); read %.1f MB a token "
                     "(demand and guesses), the CPU lane waited %.1f ms a token for them; %lld prefetched, %lld used, %lld given up "
                     "unused; slots %lld of %lld, %lld evictions, %lld failed reads; the GPU computed %.1f experts a token from the store "
                     "(%lld slots visible)\n",
                     100.0 * h / std::max(1.0, h + m), h / nt, m / nt, (double) (s.store_bytes - s0.store_bytes) / 1e6 / nt,
                     (s.store_wait_ms - s0.store_wait_ms) / nt, (long long) (s.store_prefetched - s0.store_prefetched),
                     (long long) (s.store_pf_used - s0.store_pf_used), (long long) (s.store_pf_wasted - s0.store_pf_wasted),
                     (long long) s.store_slots, (long long) s.store_slots_max, (long long) (s.store_evictions - s0.store_evictions),
                     (long long) (s.store_fails - s0.store_fails), (double) (s.store_zc - s0.store_zc) / nt,
                     (long long) s.store_zc_visible);
    }
    if (s.skip_on >= 0)
        std::fprintf(stderr, "DISK_SKIP auto: %s at the end, %lld switches\n", s.skip_on ? "on" : "off",
                     (long long) s.skip_switches);
    if (s.ahead_picks > s0.ahead_picks) {   // lookahead
        const double p = (double) (s.ahead_picks - s0.ahead_picks), c = (double) (s.ahead_cold - s0.ahead_cold);
        std::fprintf(stderr, "lookahead: the guesses a layer before held %.1f%% of the picks (their top k %.1f%%, two layers "
                             "before %.1f%%); file-read picks asked for early %.1f%% (%lld of %lld); %.1f experts asked "
                             "for early a token\n",
                     100.0 * (double) (s.ahead_hit - s0.ahead_hit) / p, 100.0 * (double) (s.ahead_hit_k - s0.ahead_hit_k) / p,
                     100.0 * (double) (s.ahead_hit2 - s0.ahead_hit2) / p,
                     c > 0 ? 100.0 * (double) (s.ahead_cold_hit - s0.ahead_cold_hit) / c : 0.0,
                     (long long) (s.ahead_cold_hit - s0.ahead_cold_hit), (long long) (s.ahead_cold - s0.ahead_cold),
                     (double) (s.ahead_pf - s0.ahead_pf) / nt);
        std::string rk = "lookahead: picked by the guess's rank (1 ..):";
        for (int i = 0; i < 16; ++i) {
            const long long n = (long long) (s.ahead_rank_n[i] - s0.ahead_rank_n[i]);
            if (n <= 0) break;
            char b[24];
            std::snprintf(b, sizeof b, " %.0f%%", 100.0 * (double) (s.ahead_rank_hit[i] - s0.ahead_rank_hit[i]) / (double) n);
            rk += b;
        }
        std::fprintf(stderr, "%s\n", rk.c_str());
    }
    if (s.prof_tokens > s0.prof_tokens) {   // DS4_PROF
        const double pt = (double) (s.prof_tokens - s0.prof_tokens);
        double sum = 0;
        for (int i = 0; i < 6; ++i) sum += (s.prof_ms[i] - s0.prof_ms[i]) / pt;
        std::fprintf(stderr, "GPU per token (DS4_PROF): %.2f ms - between layers %.2f, attention %.2f, routing + shared "
                             "expert %.2f, experts gate/up %.2f, waiting for the CPU lane %.2f, down + post %.2f\n", sum,
                     (s.prof_ms[0] - s0.prof_ms[0]) / pt, (s.prof_ms[1] - s0.prof_ms[1]) / pt,
                     (s.prof_ms[2] - s0.prof_ms[2]) / pt, (s.prof_ms[3] - s0.prof_ms[3]) / pt,
                     (s.prof_ms[4] - s0.prof_ms[4]) / pt, (s.prof_ms[5] - s0.prof_ms[5]) / pt);
    }
    if (df != nullptr) std::fclose(df);
    m.save_profile();
    return 0;
}
