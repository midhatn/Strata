// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE).
// engine/src/dsv41/ds4_multi_attn.hpp - DS4_MULTI_ATTN: batched multi-conversation decode attention planning.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::ds4 {

constexpr int kMaRows = 64;   // matches kWin

struct MaRun {
    int seq = 0, r0 = 0, n = 0;   // conversation index, first row, row count
    int64_t p0 = 0;               // first row position (row r0 + i is at p0 + i)
    int e0 = 0;                   // block start in shared mext buffer: win ring rows, then n new rows
};

struct MaPlan {
    int nrun = 0, T = 0, rows = 0;
    MaRun run[kMaRows];
    int row_run[kMaRows] = {};
    int pos[kMaRows] = {};
    int dst[kMaRows] = {};
    int win0[kMaRows] = {}, nwin[kMaRows] = {};
};

inline bool ma_plan(const int* rseq, const int64_t* rpos, int T, int win, bool mtp, MaPlan& p) {
    p = MaPlan{};
    if (T < 1 || T > kMaRows || win < 1) return false;
    p.T = T;
    int e = 0;
    for (int t = 0; t < T;) {
        int u = t + 1;
        while (u < T && rseq[u] == rseq[t]) ++u;
        for (int k = 0; k < p.nrun; ++k)
            if (p.run[k].seq == rseq[t]) return false;
        MaRun& r = p.run[p.nrun];
        r.seq = rseq[t];
        r.r0 = t;
        r.n = u - t;
        r.p0 = rpos[t];
        r.e0 = e;
        for (int i = 0; i < r.n; ++i) {
            const int row = t + i;
            if (rpos[row] != r.p0 + i) return false;
            p.row_run[row] = p.nrun;
            p.pos[row] = (int) (r.p0 + i);
            p.dst[row] = e + win + i;
            if (mtp) {
                p.win0[row] = e;
                p.nwin[row] = (int) std::min<int64_t>(win, r.p0);
            } else {
                const int first = (int) std::max<int64_t>(win - r.p0, i + 1);
                p.win0[row] = e + first;
                p.nwin[row] = win + i - first + 1;
            }
        }
        e += win + r.n;
        ++p.nrun;
        t = u;
    }
    p.rows = e;
    return true;
}

constexpr int ma_rows_max(int win) { return kMaRows * (win + 1); }

struct MaSpan {
    int run0 = 0, nrun = 0, r0 = 0, n = 0, cls = 0;
};

inline int ma_spans(const MaPlan& p, const int* cls, int max_rows, MaSpan* out) {
    int ns = 0;
    for (int k = 0; k < p.nrun; ++k) {
        const MaRun& r = p.run[k];
        if (ns > 0) {
            MaSpan& b = out[ns - 1];
            if (cls[k] != 0 && b.cls == cls[k] && b.n + r.n <= max_rows) {
                ++b.nrun;
                b.n += r.n;
                continue;
            }
        }
        MaSpan& s = out[ns++];
        s.run0 = k;
        s.nrun = 1;
        s.r0 = r.r0;
        s.n = r.n;
        s.cls = r.n <= max_rows ? cls[k] : 0;
    }
    return ns;
}

}  // namespace strata::ds4
