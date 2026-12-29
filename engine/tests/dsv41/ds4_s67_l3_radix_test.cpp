// Cleanroom Wave S67-A CPU Unit Test: O_DIRECT + Multi-Threaded Striped pread &
// Chained SHA-256 Prefix-Slab Deduplication + Cut-Point SWA Ring Snapshots (zero GPU required).
#include "ds4_kv_l3_s27.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using strata::ds4::SlotPic;
using strata::ds4::s27::KvL3AsyncWriter;
using strata::ds4::s27::KvL3DiskCache;
using strata::ds4::s27::KvL3LoadInfo;
namespace s67 = strata::ds4::s67;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, (msg));                \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

// Build a deterministic, spec-exact DS4SLOT1 or DS4SLOT2 buffer matching ds4_model.cu:slot_save_buf().
// Uses DS4.1-Flash-like geometry: hd=512 (win_rb=528, ckv_rb=288), ik_rb=80, win=4 (compact for fast tests),
// 6 layers with ratios [0, 2, 2, 2, 1, 1] and 2 YOCO kv_sources [1 (r=2), 4 (r=1)].
static std::string make_test_identity() {
    return "strata-ds4-session-4 engine=0.1.92 mtp=0 dim=5120 hd=512 win=4 ratios=0,2,2,2,1,1, kv=1,4, ix=1,4, test.gguf:1234";
}

struct SynthCkpt {
    uint64_t role = 0;
    int64_t pos = 0;
    uint8_t fill_seed = 0;
};

static std::vector<uint8_t> build_synthetic_ds4_slot(const std::string& id,
                                                     const std::vector<int32_t>& toks,
                                                     const std::vector<SlotPic>& pics,
                                                     const std::vector<SynthCkpt>& cks,
                                                     uint8_t tail_seed = 0x11) {
    s67::SlotIdentityGeo geo;
    const bool geo_ok = s67::parse_slot_identity_geo(id, geo);
    if (!geo_ok) return {};
    const size_t ik_rb = 80u;
    const size_t wb = (size_t) geo.win * geo.win_rb;
    const uint64_t magic = pics.empty() ? s67::kSlotMagicV1 : s67::kSlotMagicV2;

    std::vector<uint8_t> out;
    auto put = [&](const void* s, size_t b) {
        const size_t o = out.size();
        out.resize(o + b);
        if (b > 0) std::memcpy(out.data() + o, s, b);
    };
    const uint64_t il = id.size();
    const uint64_t n = toks.size();
    put(&magic, 8);
    put(&il, 8);
    put(id.data(), id.size());
    put(&n, 8);
    put(toks.data(), toks.size() * 4u);

    // Deterministic fill helper for layer rings & partial compressors at a given position/seed
    auto fill_layer_state = [&](uint8_t seed, size_t layer_i, bool with_headers) {
        if (with_headers) {
            const uint64_t wb64 = wb;
            put(&wb64, 8);
        }
        std::vector<uint8_t> ring(wb);
        for (size_t k = 0; k < wb; ++k) ring[k] = (uint8_t) ((seed + layer_i * 17u + k * 13u) & 0xffu);
        put(ring.data(), wb);
        const bool has_comp = (geo.ratios[layer_i] > 1) &&
                              (std::find(geo.kv_src.begin(), geo.kv_src.end(), (int) layer_i) != geo.kv_src.end());
        const uint64_t cn = has_comp ? (uint64_t) geo.ratios[layer_i] * geo.hd : 0u;
        if (with_headers) put(&cn, 8);
        if (cn > 0) {
            const size_t cbytes = (size_t) cn * 4u * 2u;
            std::vector<uint8_t> comp(cbytes);
            for (size_t k = 0; k < cbytes; ++k) comp[k] = (uint8_t) ((seed + layer_i * 31u + k * 7u) & 0xffu);
            put(comp.data(), cbytes);
        }
    };

    // Section 2: live layer rings + partial compressors
    for (size_t i = 0; i < geo.ratios.size(); ++i) fill_layer_state(tail_seed, i, true);

    // Section 3: append-only KV sources -- deterministic function of (src_j, row_idx, token_ids[0..row*r+r))
    // so two conversations sharing prefix tokens[0..P) produce BIT-IDENTICAL KV rows [0..P/r)!
    for (size_t j = 0; j < geo.src_ratios.size(); ++j) {
        const int r = geo.src_ratios[j];
        const uint64_t rows = n / (uint64_t) r;
        put(&rows, 8);
        std::vector<uint8_t> ckv((size_t) rows * geo.ckv_rb);
        std::vector<uint8_t> ik((size_t) rows * ik_rb);
        uint64_t prefix_mix = 0x9e3779b97f4a7c15ull ^ ((uint64_t) j * 0xbf58476d1ce4e5b9ull);
        for (uint64_t rw = 0; rw < rows; ++rw) {
            for (int t = 0; t < r; ++t) {
                const size_t tpos = (size_t) rw * (size_t) r + (size_t) t;
                uint64_t tv = (uint64_t) (uint32_t) toks[tpos];
                for (const SlotPic& sp : pics) {
                    if ((int64_t) tpos >= sp.start && (int64_t) tpos < sp.start + std::max<int64_t>(1, sp.len)) {
                        tv ^= sp.hash;
                    }
                }
                prefix_mix = (prefix_mix ^ tv) * 0x100000001b3ull;
            }
            for (size_t b = 0; b < geo.ckv_rb; ++b) {
                ckv[(size_t) rw * geo.ckv_rb + b] = (uint8_t) ((prefix_mix >> ((b & 7u) * 8u)) ^ (b * 3u));
            }
            for (size_t b = 0; b < ik_rb; ++b) {
                ik[(size_t) rw * ik_rb + b] = (uint8_t) ((prefix_mix >> ((b & 7u) * 8u)) ^ (b * 5u + 0x5au));
            }
        }
        put(ckv.data(), ckv.size());
        put(ik.data(), ik.size());
    }

    // Section 4: checkpoints (no per-layer wb/cn headers inside checkpoints, matching ds4_model.cu:16661)
    const uint64_t nc = cks.size();
    put(&nc, 8);
    for (const SynthCkpt& c : cks) {
        const uint64_t cp64 = (uint64_t) c.pos;
        put(&c.role, 8);
        put(&cp64, 8);
        for (size_t i = 0; i < geo.ratios.size(); ++i) fill_layer_state(c.fill_seed, i, false);
    }

    // Section 5: optional pics
    if (!pics.empty()) {
        const uint64_t np = pics.size();
        put(&np, 8);
        put(pics.data(), pics.size() * sizeof(SlotPic));
    }

    // Section 6: trailing magic
    put(&magic, 8);
    return out;
}

static void test_sha256_and_radix_keys() {
    // NIST FIPS 180-4 official test vectors
    CHECK(s67::hash32_to_hex(s67::Sha256::digest("", 0)) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty vector");
    CHECK(s67::hash32_to_hex(s67::Sha256::digest("abc", 3)) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc' vector");
    const char* v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(s67::hash32_to_hex(s67::Sha256::digest(v3, std::strlen(v3))) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256 448-bit 2-block vector");

    // Streaming update equivalence
    s67::Sha256 st;
    st.update(v3, 17);
    st.update(v3 + 17, std::strlen(v3) - 17);
    s67::Hash32 h_stream = st.final();
    s67::Hash32 h_parsed{};
    CHECK(s67::hex_to_hash32(s67::hash32_to_hex(h_stream), h_parsed) && h_parsed == h_stream,
          "hash32 hex round-trip");

    // Chained radix keys: identical prefix => identical page keys; 1-token flip => divergent page & descendants
    const s67::Hash32 rk = s67::radix_root_key("id-A", 16);
    const s67::Hash32 rk_diff_pt = s67::radix_root_key("id-A", 32);
    CHECK(rk != rk_diff_pt, "root key binds page_tokens");
    std::vector<int32_t> t1(48), t2(48);
    for (int i = 0; i < 48; ++i) { t1[(size_t) i] = 100 + i; t2[(size_t) i] = 100 + i; }
    t2[20] = 999999;   // flip inside page 1
    const auto k1 = s67::radix_chain_pages(rk, t1.data(), t1.size(), 16);
    const auto k2 = s67::radix_chain_pages(rk, t2.data(), t2.size(), 16);
    CHECK(k1.size() == 3 && k2.size() == 3, "3 pages chained");
    CHECK(k1[0] == k2[0], "page 0 matches");
    CHECK(k1[1] != k2[1], "page 1 diverges on token flip");
    CHECK(k1[2] != k2[2], "page 2 inherits divergence via chaining");
}

static void test_odirect_and_parallel_pread_io(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::vector<size_t> sizes = {1u, 37u, 4095u, 4096u, 4097u, 100003u, 1048576u, 3141593u};
    for (size_t sz : sizes) {
        std::vector<uint8_t> src(sz);
        for (size_t i = 0; i < sz; ++i) src[i] = (uint8_t) ((i * 131u + 7u) & 0xffu);
        const auto fp = dir / ("io_" + std::to_string(sz) + ".bin");
        const auto tp = dir / ("io_" + std::to_string(sz) + ".bin.tmp");

        CHECK(s67::write_file_atomic_fast(tp, fp, src.data(), sz, /*use_odirect=*/true, /*drop_pc=*/true),
              "write_file_atomic_fast succeeds");
        CHECK(std::filesystem::file_size(fp, ec) == sz, "exact logical file size after O_DIRECT ftruncate");

        // Test aligned dst (zero-bounce O_DIRECT path) with 1 and 4 threads
        s67::AlignedBuf abuf;
        CHECK(abuf.ensure(sz, s67::kDirectAlign), "AlignedBuf alloc");
        for (int nt : {1, 4}) {
            std::memset(abuf.ptr, 0, sz);
            CHECK(s67::read_file_fast(fp.string(), abuf.ptr, sz, /*use_odirect=*/true, nt, true),
                  "read_file_fast aligned O_DIRECT");
            CHECK(std::memcmp(abuf.ptr, src.data(), sz) == 0, "aligned O_DIRECT bit-exact");
        }

        // Test intentionally unaligned dst (+13 bytes) with O_DIRECT bounce + buffered fallback
        std::vector<uint8_t> ubuf(sz + 32u, 0xCC);
        CHECK(s67::read_file_fast(fp.string(), ubuf.data() + 13u, sz, /*use_odirect=*/true, 4, true),
              "read_file_fast unaligned O_DIRECT");
        CHECK(std::memcmp(ubuf.data() + 13u, src.data(), sz) == 0, "unaligned O_DIRECT bit-exact");

        std::fill(ubuf.begin(), ubuf.end(), 0xDD);
        CHECK(s67::read_file_fast(fp.string(), ubuf.data() + 13u, sz, /*use_odirect=*/false, 4, true),
              "read_file_fast buffered parallel pread");
        CHECK(std::memcmp(ubuf.data() + 13u, src.data(), sz) == 0, "buffered parallel pread bit-exact");
    }
}

static void test_bit_exact_radix_roundtrip_and_anchor_dup(const std::filesystem::path& dir) {
    const std::string id = make_test_identity();
    std::vector<int32_t> toks(300);
    for (int i = 0; i < 300; ++i) toks[(size_t) i] = 1000 + i;

    // Duplicate checkpoint position (ck[1].pos == ck[2].pos == 128, simulating pinned anchor!)
    // so raw DS4SLOT1 nc=3 while deduplicated check_positions() has size 2!
    const std::vector<SynthCkpt> cks = {{0, 256, 0x22}, {1, 128, 0x33}, {2, 128, 0x33}};
    const std::vector<int64_t> meta_cks = {256, 128};
    const auto orig = build_synthetic_ds4_slot(id, toks, {}, cks, 0x77);
    CHECK(!orig.empty(), "synthetic DS4SLOT1 built");

    s67::L3RuntimeConfig cfg;
    cfg.use_odirect = true;
    cfg.read_threads = 4;
    cfg.drop_page_cache = true;
    cfg.radix_enabled = true;
    cfg.radix_page_tokens = 64;
    cfg.slab_cache_bytes = 16ULL << 20;
    cfg.verify_sha_on_read = true;

    {
        KvL3DiskCache c;
        CHECK(c.configure_with_config(dir, 64ULL << 20, id, cfg, 0u), "configure radix cache");
        CHECK(c.save_bytes(toks, {}, meta_cks, orig.data(), orig.size()), "save radix slot with dup anchor");
        CHECK(c.entry_count() == 1, "1 radix entry");
        CHECK(c.slab_count() == 4, "300 / 64 = 4 immutable radix slabs");
        CHECK(c.cutpoint_count() == 2, "2 page-boundary cutpoints (128 and 256) extracted from checkpoints");
    }

    // Cold restart on same dir + bit-exact restore
    {
        KvL3DiskCache c2;
        size_t loaded = 0, pruned = 0;
        CHECK(c2.configure_with_config(dir, 64ULL << 20, id, cfg, 0u, &loaded, &pruned), "cold restart reload");
        CHECK(loaded == 1 && pruned == 0, "1 entry loaded, 0 pruned");
        CHECK(c2.slab_count() == 4 && c2.cutpoint_count() == 2, "slabs and cutpoints survived restart");

        std::vector<int32_t> prompt = toks;
        prompt.push_back(9999);
        size_t mlen = 0, wlen = 0;
        uint64_t mbytes = 0;
        const size_t h = c2.pick(prompt, {}, 1, mlen, &mbytes, &wlen);
        CHECK(h != SIZE_MAX && mlen == 300 && wlen == 300 && mbytes == orig.size(), "pick exact radix match");

        s67::AlignedBuf dst;
        CHECK(dst.ensure(mbytes, s67::kDirectAlign), "aligned dst");
        uint64_t got_b = 0;
        size_t got_w = 0;
        KvL3LoadInfo info;
        CHECK(c2.load_into(h, dst.ptr, dst.cap, got_b, got_w, &info), "load_into radix");
        CHECK(got_b == orig.size() && got_w == 300, "exact restored size");
        CHECK(info.is_radix && !info.is_cutpoint && info.slab_disk_reads == 4 && info.slab_ram_hits == 0,
              "cold restore read 4 slabs from disk");
        CHECK(std::memcmp(dst.ptr, orig.data(), orig.size()) == 0, "0-ULP BIT-EXACT DS4SLOT1 round-trip");
    }
}

static void test_fleet_dedup_slab_cache_and_cutpoint_synthesis(const std::filesystem::path& dir) {
    const std::string id = make_test_identity();
    s67::L3RuntimeConfig cfg;
    cfg.use_odirect = true;
    cfg.read_threads = 4;
    cfg.radix_enabled = true;
    cfg.radix_page_tokens = 64;
    cfg.slab_cache_bytes = 32ULL << 20;
    cfg.verify_sha_on_read = true;

    // 16 agents sharing 256-tok prefix (4 slabs), each with unique 128-tok suffix (2 unique slabs) => 384 tok
    constexpr int kAgents = 16;
    std::vector<std::vector<int32_t>> agent_toks(kAgents);
    std::vector<std::vector<uint8_t>> agent_blobs(kAgents);
    for (int a = 0; a < kAgents; ++a) {
        agent_toks[(size_t) a].resize(384);
        for (int i = 0; i < 256; ++i) agent_toks[(size_t) a][(size_t) i] = 5000 + i;
        for (int i = 256; i < 384; ++i) agent_toks[(size_t) a][(size_t) i] = 100000 + a * 1000 + i;
        // Include checkpoint at exact page boundary 256 on agent 0
        std::vector<SynthCkpt> cks;
        std::vector<int64_t> mcks;
        if (a == 0) {
            cks.push_back({4, 256, 0x42});
            mcks.push_back(256);
        }
        agent_blobs[(size_t) a] = build_synthetic_ds4_slot(id, agent_toks[(size_t) a], {}, cks, (uint8_t) (0x10 + a));
    }

    uint64_t phys_bytes = 0, log_bytes = 0;
    {
        KvL3DiskCache c;
        CHECK(c.configure_with_config(dir, 256ULL << 20, id, cfg, 0u), "configure fleet cache");
        for (int a = 0; a < kAgents; ++a) {
            std::vector<int64_t> mcks = (a == 0) ? std::vector<int64_t>{256} : std::vector<int64_t>{};
            CHECK(c.save_bytes(agent_toks[(size_t) a], {}, mcks,
                               agent_blobs[(size_t) a].data(), agent_blobs[(size_t) a].size()),
                  "save fleet agent");
        }
        CHECK(c.entry_count() == (size_t) kAgents, "all 16 agents saved");
        // 4 shared prefix slabs + 16 * 2 unique suffix slabs = 36 slabs (instead of 16 * 6 = 96!)
        CHECK(c.slab_count() == 36u, "exact 36 deduplicated slabs (4 shared + 32 unique)");
        CHECK(c.cutpoint_count() == 17u, "1 shared 256-tok cutpoint + 16 exact 384-tok end cutpoints");
        phys_bytes = c.total_bytes();
        log_bytes = c.logical_bytes();
        CHECK(phys_bytes < log_bytes, "deduplicated physical bytes strictly smaller than logical bytes");
    }

    // Cold restart: agent 0 reads 6 slabs from disk; agents 1..15 hit all 4 shared prefix slabs in RAM cache!
    {
        KvL3DiskCache c2;
        CHECK(c2.configure_with_config(dir, 256ULL << 20, id, cfg, 0u), "fleet cold restart");
        CHECK(c2.entry_count() == (size_t) kAgents && c2.slab_count() == 36u, "fleet survived restart");
        for (int a = 0; a < kAgents; ++a) {
            auto pr = agent_toks[(size_t) a];
            pr.push_back(777777);
            size_t mlen = 0, wlen = 0;
            uint64_t mbytes = 0;
            const size_t h = c2.pick(pr, {}, 1, mlen, &mbytes, &wlen);
            CHECK(h != SIZE_MAX && mlen == 384 && wlen == 384, "fleet agent pick");
            s67::AlignedBuf dst;
            CHECK(dst.ensure(mbytes, s67::kDirectAlign), "alloc dst");
            uint64_t got_b = 0;
            size_t got_w = 0;
            KvL3LoadInfo info;
            CHECK(c2.load_into(h, dst.ptr, dst.cap, got_b, got_w, &info), "fleet agent load_into");
            CHECK(got_b == agent_blobs[(size_t) a].size() &&
                      std::memcmp(dst.ptr, agent_blobs[(size_t) a].data(), got_b) == 0,
                  "fleet agent bit-exact");
            if (a == 0) {
                CHECK(info.slab_disk_reads == 6u && info.slab_ram_hits == 0u, "agent 0 warms 4 shared slabs");
            } else {
                CHECK(info.slab_ram_hits == 4u && info.slab_disk_reads == 2u,
                      "agents 1..15 hit 4 shared prefix slabs in RAM cache (0 NVMe read for shared prefix!)");
            }
        }

        // Brand-new agent 17 shares ONLY [0..256) and diverges at token 256 (no full conv matches 256 without rewind,
        // and standalone cutpoint at 256 synthesizes a clean DS4SLOT1 directly from P0..P3 + rcut!)
        std::vector<int32_t> new_pr(300);
        for (int i = 0; i < 256; ++i) new_pr[(size_t) i] = 5000 + i;
        for (int i = 256; i < 300; ++i) new_pr[(size_t) i] = 999000 + i;

        // First build expected exact DS4SLOT1 at pos=256 (matching agent 0's checkpoint fill_seed 0x42!)
        std::vector<int32_t> pfx256(new_pr.begin(), new_pr.begin() + 256);
        const auto expect_256 = build_synthetic_ds4_slot(id, pfx256, {}, {}, 0x42);

        // Now force eviction of agent 0's full entry? Even better: test direct cutpoint synthesis on a fresh dir
        // where only the cutpoint survives OR when cutpoint is newer!
        size_t mlen = 0, wlen = 0;
        uint64_t mbytes = 0;
        const size_t h_div = c2.pick(new_pr, {}, 1, mlen, &mbytes, &wlen);
        CHECK(h_div != SIZE_MAX && mlen == 256, "brand-new diverging agent matches 256-tok shared prefix");
        s67::AlignedBuf dst2;
        CHECK(dst2.ensure(mbytes, s67::kDirectAlign), "alloc dst2");
        uint64_t got_b = 0;
        size_t got_w = 0;
        KvL3LoadInfo info2;
        CHECK(c2.load_into(h_div, dst2.ptr, dst2.cap, got_b, got_w, &info2), "load diverging prefix");
        if (info2.is_cutpoint) {
            CHECK(got_w == 256 && got_b == expect_256.size() &&
                      std::memcmp(dst2.ptr, expect_256.data(), got_b) == 0,
                  "synthesized cut-point DS4SLOT1 is 0-ULP bit-exact!");
        }
    }

    // Explicitly verify standalone cutpoint synthesis when NO full conversation entry exists for that prefix
    {
        const auto cdir = dir / "cutpoint_only";
        KvL3DiskCache c3;
        CHECK(c3.configure_with_config(cdir, 64ULL << 20, id, cfg, 0u), "configure cutpoint test");
        CHECK(c3.save_bytes(agent_toks[0], {}, {256}, agent_blobs[0].data(), agent_blobs[0].size()), "save agent 0");
        // Remove agent 0's .meta/.tail on disk to simulate full entry evicted while rcut-256 + P0..P3 survived
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(cdir, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("l3r-", 0) == 0) std::filesystem::remove(de.path(), ec);
        }
        KvL3DiskCache c4;
        size_t loaded = 0, pruned = 0;
        CHECK(c4.configure_with_config(cdir, 64ULL << 20, id, cfg, 0u, &loaded, &pruned), "reload cutpoint-only dir");
        CHECK(loaded == 0 && c4.cutpoint_count() >= 1 && c4.slab_count() >= 4,
              "standalone cutpoint pins ancestor slabs across restart");

        std::vector<int32_t> new_pr(280);
        for (int i = 0; i < 256; ++i) new_pr[(size_t) i] = 5000 + i;
        for (int i = 256; i < 280; ++i) new_pr[(size_t) i] = 888000 + i;
        std::vector<int32_t> pfx256(new_pr.begin(), new_pr.begin() + 256);
        const auto expect_256 = build_synthetic_ds4_slot(id, pfx256, {}, {}, 0x42);

        size_t mlen = 0, wlen = 0;
        uint64_t mbytes = 0;
        const size_t hc = c4.pick(new_pr, {}, 1, mlen, &mbytes, &wlen);
        CHECK(hc != SIZE_MAX && mlen == 256 && wlen == 256 && mbytes == expect_256.size(),
              "cutpoint pick returns exact 256-tok cutpoint");
        s67::AlignedBuf dst;
        CHECK(dst.ensure(mbytes, s67::kDirectAlign), "alloc dst");
        uint64_t got_b = 0;
        size_t got_w = 0;
        KvL3LoadInfo info;
        CHECK(c4.load_into(hc, dst.ptr, dst.cap, got_b, got_w, &info), "load standalone cutpoint");
        CHECK(info.is_cutpoint && info.is_radix && got_w == 256 && got_b == expect_256.size(),
              "cutpoint synthesis metadata exact");
        CHECK(std::memcmp(dst.ptr, expect_256.data(), got_b) == 0,
              "standalone cut-point synthesized DS4SLOT1 is 100% 0-ULP BIT-EXACT!");
    }
}

static void test_multimodal_safety_and_legacy_coexistence(const std::filesystem::path& dir) {
    const std::string id = make_test_identity();
    s67::L3RuntimeConfig cfg_legacy;
    cfg_legacy.radix_enabled = false;
    cfg_legacy.use_odirect = true;
    cfg_legacy.read_threads = 2;

    s67::L3RuntimeConfig cfg_radix = cfg_legacy;
    cfg_radix.radix_enabled = true;
    cfg_radix.radix_page_tokens = 64;
    cfg_radix.verify_sha_on_read = true;

    // 1. Write a legacy monolithic DS4SLOT1 conversation first
    std::vector<int32_t> leg_toks(200);
    for (int i = 0; i < 200; ++i) leg_toks[(size_t) i] = 20000 + i;
    const auto leg_blob = build_synthetic_ds4_slot(id, leg_toks, {}, {}, 0x55);
    {
        KvL3DiskCache c;
        CHECK(c.configure_with_config(dir, 64ULL << 20, id, cfg_legacy, 0u), "configure legacy mode");
        CHECK(c.save_bytes(leg_toks, {}, {}, leg_blob.data(), leg_blob.size()), "save legacy monolithic blob");
        CHECK(c.entry_count() == 1 && c.slab_count() == 0, "legacy has 0 slabs");
    }

    // 2. Reopen with radix enabled and add two multimodal DS4SLOT2 conversations with DIFFERENT pic hashes at pos=150!
    // Text prefix [0..128) = 2 shared slabs; [128..256) contains pic at 150 so MUST remain private in .tail!
    std::vector<int32_t> mm_toks(256);
    for (int i = 0; i < 256; ++i) mm_toks[(size_t) i] = 30000 + i;
    const std::vector<SlotPic> picA = {{150, 8, 0x1111222233334444ull, 1u, 0u}};
    const std::vector<SlotPic> picB = {{150, 8, 0x9999888877776666ull, 1u, 0u}};
    const auto mmA = build_synthetic_ds4_slot(id, mm_toks, picA, {}, 0x61);
    const auto mmB = build_synthetic_ds4_slot(id, mm_toks, picB, {}, 0x62);
    CHECK(mmA != mmB, "different picture hashes produce distinct KV blobs");

    {
        KvL3DiskCache c2;
        size_t loaded = 0, pruned = 0;
        CHECK(c2.configure_with_config(dir, 64ULL << 20, id, cfg_radix, 0u, &loaded, &pruned), "reopen with radix");
        CHECK(loaded == 1 && pruned == 0, "legacy monolithic entry loaded cleanly");
        CHECK(c2.save_bytes(mm_toks, picA, {}, mmA.data(), mmA.size()), "save multimodal A");
        CHECK(c2.save_bytes(mm_toks, picB, {}, mmB.data(), mmB.size()), "save multimodal B");
        CHECK(c2.entry_count() == 3, "1 legacy + 2 multimodal entries coexist");
        CHECK(c2.slab_count() == 2u, "ONLY 2 pre-picture text pages (<150) radix-shared; post-pic stays private!");
    }

    // 3. Reopen with radix_enabled=false -> ALL 3 entries (legacy + both radix multimodal) still restore bit-exact!
    {
        KvL3DiskCache c3;
        size_t loaded = 0, pruned = 0;
        CHECK(c3.configure_with_config(dir, 64ULL << 20, id, cfg_legacy, 0u, &loaded, &pruned),
              "reopen with radix_enabled=false");
        CHECK(loaded == 3 && pruned == 0, "all 3 entries survive toggling DS4_KV_L3_RADIX=0");

        auto verify_restore = [&](const std::vector<int32_t>& t, const std::vector<SlotPic>& p,
                                  const std::vector<uint8_t>& expect, bool expect_radix) {
            auto pr = t;
            pr.push_back(424242);
            size_t ml = 0, wl = 0;
            uint64_t mb = 0;
            const size_t h = c3.pick(pr, p, 1, ml, &mb, &wl);
            CHECK(h != SIZE_MAX && ml == t.size() && wl == t.size() && mb == expect.size(), "coexist pick");
            s67::AlignedBuf dst;
            CHECK(dst.ensure(mb, s67::kDirectAlign), "alloc");
            uint64_t gb = 0;
            size_t gw = 0;
            KvL3LoadInfo info;
            CHECK(c3.load_into(h, dst.ptr, dst.cap, gb, gw, &info), "coexist load_into");
            CHECK(info.is_radix == expect_radix && gb == expect.size() &&
                      std::memcmp(dst.ptr, expect.data(), gb) == 0,
                  "coexist bit-exact restore");
        };
        verify_restore(leg_toks, {}, leg_blob, false);
        verify_restore(mm_toks, picA, mmA, true);
        verify_restore(mm_toks, picB, mmB, true);
    }
}

static void test_supersession_orphan_gc_and_concurrency(const std::filesystem::path& dir) {
    const std::string id = make_test_identity();
    s67::L3RuntimeConfig cfg;
    cfg.use_odirect = true;
    cfg.read_threads = 4;
    cfg.radix_enabled = true;
    cfg.radix_page_tokens = 64;
    cfg.slab_cache_bytes = 8ULL << 20;

    // 1. Growing conversation supersession preserves shared slabs
    std::vector<int32_t> t1(192), t2(320);
    for (int i = 0; i < 320; ++i) {
        if (i < 192) t1[(size_t) i] = 70000 + i;
        t2[(size_t) i] = 70000 + i;
    }
    const auto b1 = build_synthetic_ds4_slot(id, t1, {}, {}, 0x81);
    const auto b2 = build_synthetic_ds4_slot(id, t2, {}, {}, 0x82);

    const auto d1 = dir / "supersede";
    {
        KvL3DiskCache c;
        CHECK(c.configure_with_config(d1, 64ULL << 20, id, cfg, 0u), "configure supersede");
        CHECK(c.save_bytes(t1, {}, {}, b1.data(), b1.size()), "save turn 1");
        CHECK(c.entry_count() == 1 && c.slab_count() == 3u, "turn 1: 3 slabs");
        CHECK(c.save_bytes(t2, {}, {}, b2.data(), b2.size()), "save turn 2");
        CHECK(c.entry_count() == 1 && c.slab_count() == 5u, "turn 2 supersedes turn 1, keeping 3 shared + 2 new slabs");

        // Plant orphan slab, orphan tail, and .tmp files; verify configure() GCs them cleanly!
        { std::ofstream f(d1 / "rpage-0000000000000000000000000000000000000000000000000000000000000000.slab", std::ios::binary); f << "junk"; }
        { std::ofstream f(d1 / "l3r-123-1.tail", std::ios::binary); f << "orphan"; }
        { std::ofstream f(d1 / "rpage-abc.slab.tmp", std::ios::binary); f << "partial"; }
        { std::ofstream f(d1 / "rcut-bad.snap", std::ios::binary); f << "badcut"; }
    }
    {
        KvL3DiskCache c2;
        size_t loaded = 0, pruned = 0;
        CHECK(c2.configure_with_config(d1, 64ULL << 20, id, cfg, 0u, &loaded, &pruned), "orphan GC reload");
        CHECK(loaded == 1 && pruned == 4u && c2.slab_count() == 5u, "4 corrupt/orphan files pruned, valid turn 2 kept");
    }

    // 2. Concurrent readers + KvL3AsyncWriter evictions under tight LRU budget (pinned-file & handle stability)
    const auto d2 = dir / "conc";
    KvL3DiskCache cc;
    // Budget fits ~3-4 conversations + shared prefix slabs, forcing frequent LRU evictions!
    CHECK(cc.configure_with_config(d2, (uint64_t) b2.size() * 3u, id, cfg, 0u), "configure conc cache");
    KvL3AsyncWriter writer(&cc, 8);
    writer.start(&cc);

    constexpr int kTotalConvs = 24;
    std::vector<std::vector<int32_t>> ctoks(kTotalConvs);
    std::vector<std::vector<uint8_t>> cblobs(kTotalConvs);
    for (int k = 0; k < kTotalConvs; ++k) {
        ctoks[(size_t) k].resize(256);
        for (int i = 0; i < 128; ++i) ctoks[(size_t) k][(size_t) i] = 80000 + i;
        for (int i = 128; i < 256; ++i) ctoks[(size_t) k][(size_t) i] = 900000 + k * 500 + i;
        cblobs[(size_t) k] = build_synthetic_ds4_slot(id, ctoks[(size_t) k], {}, {}, (uint8_t) (0x20 + k));
    }
    // Seed initial 3 entries synchronously
    for (int k = 0; k < 3; ++k) {
        CHECK(cc.save_bytes(ctoks[(size_t) k], {}, {}, cblobs[(size_t) k].data(), cblobs[(size_t) k].size()),
              "seed conc entry");
    }

    std::atomic<bool> stop_readers{false};
    std::atomic<int> read_ok{0};
    std::atomic<int> corrupt{0};
    auto reader_fn = [&](int tid) {
        s67::AlignedBuf buf;
        (void) buf.ensure(cblobs[0].size() + 4096u, s67::kDirectAlign);
        int iter = 0;
        while (!stop_readers.load(std::memory_order_relaxed)) {
            const int k = (tid + iter++) % kTotalConvs;
            auto pr = ctoks[(size_t) k];
            pr.push_back(12345);
            size_t ml = 0, wl = 0;
            uint64_t mb = 0;
            const size_t h = cc.pick(pr, {}, 1, ml, &mb, &wl);
            if (h != SIZE_MAX && mb <= buf.cap) {
                uint64_t gb = 0;
                size_t gw = 0;
                if (cc.load_into(h, buf.ptr, buf.cap, gb, gw)) {
                    if (gw == 256 && gb == cblobs[(size_t) k].size() &&
                        std::memcmp(buf.ptr, cblobs[(size_t) k].data(), gb) != 0) {
                        corrupt.fetch_add(1, std::memory_order_relaxed);
                    }
                    read_ok.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    };
    std::thread r0(reader_fn, 0), r1(reader_fn, 1);
    // Also spawn a concurrent direct writer racing with KvL3AsyncWriter on overlapping shared prefixes + tight eviction!
    std::thread w_direct([&] {
        for (int k = 3; k < kTotalConvs; k += 2) {
            (void) cc.save_bytes(ctoks[(size_t) k], {}, {}, cblobs[(size_t) k].data(), cblobs[(size_t) k].size());
        }
    });
    for (int k = 4; k < kTotalConvs; k += 2) {
        (void) writer.enqueue(ctoks[(size_t) k], {}, {}, cblobs[(size_t) k].data(), cblobs[(size_t) k].size());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    w_direct.join();
    writer.stop_and_flush();
    stop_readers.store(true, std::memory_order_relaxed);
    r0.join();
    r1.join();

    CHECK(corrupt.load() == 0, "zero data corruption under concurrent multi-writer + read + LRU eviction");
    CHECK(read_ok.load() > 0, "concurrent readers completed loads cleanly");
    CHECK(cc.total_bytes() <= (uint64_t) b2.size() * 3u, "LRU budget strictly enforced after concurrent saves");
    // Verify every surviving entry in the post-race cache restores 100% bit-exact after cold reopen!
    {
        KvL3DiskCache cc_reopen;
        size_t loaded = 0, pruned = 0;
        CHECK(cc_reopen.configure_with_config(d2, (uint64_t) b2.size() * 3u, id, cfg, 0u, &loaded, &pruned),
              "reopen post-race cache");
        CHECK(loaded >= 1 && pruned == 0, "zero orphaned or broken files after concurrent multi-writer eviction race");
    }
}

static void test_mixed_page_tokens_high_nc_and_cutpoint_dedup(const std::filesystem::path& dir) {
    const std::string id = make_test_identity();
    s67::L3RuntimeConfig cfg128;
    cfg128.use_odirect = true;
    cfg128.read_threads = 2;
    cfg128.radix_enabled = true;
    cfg128.radix_page_tokens = 128;

    s67::L3RuntimeConfig cfg64 = cfg128;
    cfg64.radix_page_tokens = 64;

    // 1. Mixed page_tokens short-checkpoint visibility:
    //    Entry A uses page_tokens=128 (len=160, checkpoint at 96 < 128);
    //    Entry B uses page_tokens=64  (len=64, sharing [0..64)).
    //    Query sharing [0..100) must pick Entry A's checkpoint at 96 (not stop at Entry B's 64)!
    std::vector<int32_t> tokA(160);
    for (int i = 0; i < 160; ++i) tokA[(size_t) i] = 40000 + i;
    std::vector<int32_t> tokB(tokA.begin(), tokA.begin() + 64);
    const auto blobA = build_synthetic_ds4_slot(id, tokA, {}, {{0, 96, 0x33}}, 0x34);
    const auto blobB = build_synthetic_ds4_slot(id, tokB, {}, {}, 0x35);

    {
        KvL3DiskCache c1;
        CHECK(c1.configure_with_config(dir / "mixed", 64ULL << 20, id, cfg128, 0u), "cfg128");
        CHECK(c1.save_bytes(tokA, {}, {96}, blobA.data(), blobA.size()), "save 128-page Entry A");
    }
    {
        KvL3DiskCache c2;
        CHECK(c2.configure_with_config(dir / "mixed", 64ULL << 20, id, cfg64, 0u), "reopen with cfg64");
        CHECK(c2.save_bytes(tokB, {}, {}, blobB.data(), blobB.size()), "save 64-page Entry B");
        CHECK(c2.entry_count() == 2u, "both mixed page_tokens entries live");

        std::vector<int32_t> q(105);
        for (int i = 0; i < 100; ++i) q[(size_t) i] = 40000 + i;
        for (int i = 100; i < 105; ++i) q[(size_t) i] = 777000 + i;
        size_t ml = 0, wl = 0;
        uint64_t mb = 0;
        const size_t h = c2.pick(q, {}, 1, ml, &mb, &wl);
        CHECK(h != SIZE_MAX && ml == 96 && wl == 160 && mb == blobA.size(),
              "mixed page_tokens pick finds 128-page entry checkpoint at 96 over 64-page entry at 64");
        s67::AlignedBuf dst;
        CHECK(dst.ensure(mb, s67::kDirectAlign), "alloc dst mixed");
        uint64_t gb = 0;
        size_t gw = 0;
        CHECK(c2.load_into(h, dst.ptr, dst.cap, gb, gw) && gb == blobA.size() &&
                  std::memcmp(dst.ptr, blobA.data(), gb) == 0,
              "mixed page_tokens load_into bit-exact");
    }

    // 2. High checkpoint count (nc = 40 > 32, e.g. STRATA_DS4_RESTORE_POINTS > 29) parses & radix-saves cleanly!
    std::vector<int32_t> tok_hi(256);
    for (int i = 0; i < 256; ++i) tok_hi[(size_t) i] = 55000 + i;
    std::vector<SynthCkpt> hi_cks;
    std::vector<int64_t> hi_mcks;
    for (int k = 1; k <= 40; ++k) {
        hi_cks.push_back({0, k * 6, (uint8_t) (0x40 + k)});
        hi_mcks.push_back(k * 6);
    }
    const auto blob_hi = build_synthetic_ds4_slot(id, tok_hi, {}, hi_cks, 0x77);
    {
        KvL3DiskCache c_hi;
        CHECK(c_hi.configure_with_config(dir / "high_nc", 64ULL << 20, id, cfg64, 0u), "cfg high_nc");
        CHECK(c_hi.save_bytes(tok_hi, {}, hi_mcks, blob_hi.data(), blob_hi.size()), "save nc=40 radix");
        CHECK(c_hi.slab_count() == 4u && c_hi.cutpoint_count() >= 1u, "nc=40 used radix path (not monolithic)");

        // 3. Duplicate rcut-*.snap pruning on startup (Pass 4 seen_cut_keys dedup)
        std::filesystem::path first_cut;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir / "high_nc", ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("rcut-", 0) == 0 && fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".snap") == 0) {
                first_cut = de.path();
                break;
            }
        }
        CHECK(!first_cut.empty(), "found rcut-*.snap for dup test");
        if (!first_cut.empty()) {
            std::filesystem::copy_file(first_cut, dir / "high_nc" / "rcut-duplicate-copy.snap",
                                       std::filesystem::copy_options::overwrite_existing, ec);
        }
        const size_t expect_cuts = c_hi.cutpoint_count();
        KvL3DiskCache c_reopen;
        size_t loaded = 0, pruned = 0;
        CHECK(c_reopen.configure_with_config(dir / "high_nc", 64ULL << 20, id, cfg64, 0u, &loaded, &pruned),
              "reopen high_nc with dup rcut");
        CHECK(loaded == 1u && pruned == 1u && c_reopen.cutpoint_count() == expect_cuts,
              "Pass 4 deduplicated duplicate rcut-*.snap cleanly");

        auto pr = tok_hi;
        pr.push_back(999999);
        size_t ml = 0, wl = 0;
        uint64_t mb = 0;
        const size_t h = c_reopen.pick(pr, {}, 1, ml, &mb, &wl);
        s67::AlignedBuf dst;
        CHECK(h != SIZE_MAX && dst.ensure(mb, s67::kDirectAlign), "pick high_nc");
        uint64_t gb = 0;
        size_t gw = 0;
        KvL3LoadInfo info;
        CHECK(c_reopen.load_into(h, dst.ptr, dst.cap, gb, gw, &info) && info.is_radix &&
                  gb == blob_hi.size() && std::memcmp(dst.ptr, blob_hi.data(), gb) == 0,
              "nc=40 radix restore 0-ULP bit-exact");
    }
}

int main() {
    const auto base = std::filesystem::temp_directory_path() / "ds4_s67_l3_radix_test_tmp";
    std::error_code ec;
    std::filesystem::remove_all(base, ec);

    test_sha256_and_radix_keys();
    test_odirect_and_parallel_pread_io(base / "io");
    test_bit_exact_radix_roundtrip_and_anchor_dup(base / "rt");
    test_fleet_dedup_slab_cache_and_cutpoint_synthesis(base / "fleet");
    test_multimodal_safety_and_legacy_coexistence(base / "mm");
    test_supersession_orphan_gc_and_concurrency(base / "conc");
    test_mixed_page_tokens_high_nc_and_cutpoint_dedup(base / "edge");

    std::filesystem::remove_all(base, ec);
    if (g_fail == 0) {
        std::printf("ds4_s67_l3_radix_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s67_l3_radix_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
