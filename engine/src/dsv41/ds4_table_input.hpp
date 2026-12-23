// Ring-buffered non-blocking table-update input selector for tick_flush() (kTabIn=4).
#pragma once

namespace strata::ds4 {

// `slots` host-mapped table-update inputs used in turn, each guarded by a CUDA event recorded on the device stream
// immediately after tab_set().  done(k): 0=ready, 1=busy, -1=error; wait(k): sync event (false=error).  Returns slot
// index or -1 on error.
template<class Done, class Wait>
int take_table_input(int& next, int slots, Done&& done, Wait&& wait) {
    const int k = next;
    next = (k + 1) % slots;
    const int q = done(k);
    if (q == 0) return k;
    if (q == 1 && wait(k)) return k;
    return -1;
}

}  // namespace strata::ds4
