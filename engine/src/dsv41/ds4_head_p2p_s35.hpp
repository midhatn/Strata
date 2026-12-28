#pragma once
// Wave S35-A: Direct NV6 NVLink 2.0 2D Logits Scatter Policy (0 B extra VRAM, 0-ULP bit-exact).
// Replaces PCIe host-RAM bounce (GPU7 -> lg_stage -> GPU6 logits_part -> cudaMemcpy2DAsync -> GPU6 logits)
// with a single direct 128-bit st.global.cg.v4.u32 NVLink scatter from GPU7 -> GPU6 d.logits.

#include <cstdlib>

namespace strata::ds4::s35 {

inline bool head_p2p_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_HEAD_P2P");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool can_use_head_p2p(bool gather, int nm, bool p2p_ok, int rows,
                             int v0, int vn, int V, bool env_on) noexcept {
    if (!gather || !env_on || nm != 2 || !p2p_ok) return false;
    if (rows <= 0 || vn <= 0 || V <= 0 || v0 < 0 || v0 + vn > V) return false;
    return ((v0 & 3) == 0) && ((vn & 3) == 0) && ((V & 3) == 0);
}

}  // namespace strata::ds4::s35
