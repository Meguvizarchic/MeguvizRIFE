// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#include <meguviz/rife.h>
#include <meguviz/backend_ncnn_sdk.hpp>
#include "backends/ncnn/legacy/frame_engine.h"
#include "backends/ncnn/legacy/graph_opt.h"
#include "backends/ncnn/legacy/upstream/rife_warp.h"
#include "private/catalog.hpp"
#include "private/data.hpp"

#include <datareader.h>
#include <mat.h>
#include <net.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace legacy = meguviz::rife::legacy;
using namespace mgr_detail;

namespace {

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

std::uint16_t f32ToF16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4u);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant = bits & 0x007fffffu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

void appendU32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    const std::size_t pos = buf.size();
    buf.resize(pos + 4u);
    std::memcpy(buf.data() + pos, &v, 4u);
}

void appendF32(std::vector<std::uint8_t>& buf, float v) {
    const std::size_t pos = buf.size();
    buf.resize(pos + 4u);
    std::memcpy(buf.data() + pos, &v, 4u);
}

void appendF16(std::vector<std::uint8_t>& buf, float v) {
    const std::uint16_t h = f32ToF16(v);
    const std::size_t pos = buf.size();
    buf.resize(pos + 2u);
    std::memcpy(buf.data() + pos, &h, 2u);
}

void pad4(std::vector<std::uint8_t>& buf) {
    while ((buf.size() & 3u) != 0u) buf.push_back(0u);
}

MgcHash hexToHash(const std::string& s) {
    MgcHash h{};
    for (std::size_t i = 0; i < 32; ++i) {
        h.bytes[i] = static_cast<std::uint8_t>(std::stoul(s.substr(i * 2, 2), nullptr, 16));
    }
    return h;
}

class MemoryReader final : public ncnn::DataReader {
public:
    MemoryReader(const std::uint8_t* ptr, std::size_t len) : ptr_(ptr), len_(len) {}
    std::size_t read(void* dst, std::size_t n) const override {
        if (n > len_ - off_ || (n != 0 && !dst)) return 0;
        if (n != 0) std::memcpy(dst, ptr_ + off_, n);
        off_ += n;
        return n;
    }
    std::size_t reference(std::size_t, const void**) const override { return 0; }
private:
    const std::uint8_t* ptr_;
    std::size_t len_;
    mutable std::size_t off_ = 0;
};

int testSyntheticBetaFolding() {
    // Convolution(2 -> 4, 1x1, bias=1, FP16 weights) -> BinaryOp(Mul) with MemoryData(1x1x4 beta) -> BinaryOp(Add) -> ReLU(0.2)
    const std::string param =
        "7767517\n"
        "7 8\n"
        "Input in0 0 1 in0\n"
        "Input skip 0 1 skip\n"
        "MemoryData beta 0 1 b0 0=1 1=1 2=4\n"
        "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=1 6=8\n"
        "BinaryOp mul 2 1 c0 b0 m0 0=2\n"
        "BinaryOp add 2 1 m0 skip a0 0=0\n"
        "ReLU act 1 1 a0 out0 0=0.2\n";

    const float betas[4] = {0.5f, -0.25f, 1.5f, 0.0005f};
    const float rawW[8] = {1.0f, -2.0f, 0.5f, 0.25f, -1.0f, 3.0f, 2.0f, -0.5f};
    const float rawB[4] = {0.1f, -0.2f, 0.3f, -0.4f};

    std::vector<std::uint8_t> weights;
    for (float b : betas) appendF32(weights, b);
    appendU32(weights, 0x01306B47u); // FP16 tag
    for (float w : rawW) appendF16(weights, w);
    pad4(weights);
    for (float b : rawB) appendF32(weights, b);

    legacy::GraphOptConfig cfg;
    cfg.foldConvBeta = true;
    cfg.fuseAddLeaky = true;
    auto res = legacy::optimizeGraph(param, weights.data(), weights.size(), cfg);
    CHECK(res.weightsRewritten, "beta folding must rewrite weights");
    CHECK(res.stats.foldedBetaBlocks == 1, "expected 1 folded beta block");
    CHECK(res.stats.fusedAddLeakyBlocks == 1, "expected 1 fused AddLeaky block");
    CHECK(res.param.find("MemoryData") == std::string::npos, "folded MemoryData should be dropped");
    CHECK(res.param.find("rife.AddLeaky") != std::string::npos, "expected rife.AddLeaky after folding");

    // Verify rewritten weights are FP32 tag (0x00000000) and mathematically exact.
    CHECK(res.weights.size() == 4u + 8u * 4u + 4u * 4u, "unexpected folded weight byte size");
    std::uint32_t tag = 0xffffffffu;
    std::memcpy(&tag, res.weights.data(), 4u);
    CHECK(tag == 0x00000000u, "folded weights must emit raw FP32 tag");
    for (int c = 0; c < 4; ++c) {
        for (int k = 0; k < 2; ++k) {
            float got = 0.f;
            std::memcpy(&got, res.weights.data() + 4u + std::size_t(c * 2 + k) * 4u, 4u);
            const float expected = rawW[c * 2 + k] * betas[c];
            CHECK(std::fabs(got - expected) < 1e-4f, "folded weight value mismatch");
        }
        float gotB = 0.f;
        std::memcpy(&gotB, res.weights.data() + 4u + 8u * 4u + std::size_t(c) * 4u, 4u);
        const float expectedB = rawB[c] * betas[c];
        CHECK(std::fabs(gotB - expectedB) < 1e-6f, "folded bias value mismatch");
    }

    // Fail-closed: non-finite beta must throw.
    std::vector<std::uint8_t> badWeights = weights;
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(badWeights.data(), &nanVal, 4u);
    bool threw = false;
    try {
        (void)legacy::optimizeGraph(param, badWeights.data(), badWeights.size(), cfg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "non-finite beta must fail closed");

    // Fail-closed: truncated weight stream must throw.
    threw = false;
    try {
        (void)legacy::optimizeGraph(param, weights.data(), weights.size() - 4u, cfg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "truncated weights must fail closed");

    // Activation-fused convolution (9=1) must NOT fold beta.
    const std::string fusedConvParam =
        "7767517\n"
        "5 6\n"
        "Input in0 0 1 in0\n"
        "MemoryData beta 0 1 b0 0=1 1=1 2=4\n"
        "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=1 6=8 9=1\n"
        "BinaryOp mul 2 1 c0 b0 out0 0=2\n"
        "Noop keep 1 1 out0 out1\n";
    legacy::GraphOptConfig betaOnly;
    betaOnly.foldConvBeta = true;
    auto skipped = legacy::optimizeGraph(fusedConvParam, weights.data(), weights.size(), betaOnly);
    CHECK(skipped.stats.foldedBetaBlocks == 0, "activation-fused conv must not fold beta");
    CHECK(!skipped.weightsRewritten, "skipped beta folding should not rewrite weights");

    // Non-adjacent single-consumer BinaryOp(Add) followed by an unrelated node and then ReLU(0.2) must still fuse.
    const std::string nonAdjacentParam =
        "7767517\n"
        "7 8\n"
        "Input in0 0 1 in0\n"
        "Input skip 0 1 skip\n"
        "Input side 0 1 side\n"
        "BinaryOp add0 2 1 in0 skip a0 0=0\n"
        "Noop unrelated 1 1 side s1\n"
        "ReLU act0 1 1 a0 r0 0=0.2\n"
        "BinaryOp out_join 2 1 r0 s1 out0 0=0\n";
    legacy::GraphOptConfig addLeakyOnly;
    addLeakyOnly.fuseAddLeaky = true;
    auto nonAdj = legacy::optimizeGraph(nonAdjacentParam, nullptr, 0, addLeakyOnly);
    CHECK(nonAdj.stats.fusedAddLeakyBlocks == 1, "non-adjacent single-consumer Add+LeakyReLU must fuse");
    CHECK(nonAdj.param.find("rife.AddLeaky act0 2 1 in0 skip r0 0=0.2") != std::string::npos,
          "fused non-adjacent AddLeaky must preserve output blob and slope");

    // Broadcasting BinaryOp(Add) + ReLU (MemoryData, Split(MemoryData), in2, or 1-ch Crop with multi-ch Conv)
    // must NOT fuse into rife.AddLeaky (which requires identical operand shapes/packing).
    const std::string broadcastMemParam =
        "7767517\n"
        "5 6\n"
        "Input in0 0 1 in0\n"
        "MemoryData bias 0 1 b0 0=1 1=1 2=4\n"
        "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=0 6=8\n"
        "BinaryOp add_b 2 1 c0 b0 a0 0=0\n"
        "ReLU act_b 1 1 a0 out0 0=0.2\n";
    auto bcastMem = legacy::optimizeGraph(broadcastMemParam, nullptr, 0, addLeakyOnly);
    CHECK(bcastMem.stats.fusedAddLeakyBlocks == 0, "MemoryData broadcast Add+LeakyReLU must not fuse");

    const std::string broadcastSplitMemParam =
        "7767517\n"
        "6 8\n"
        "Input in0 0 1 in0\n"
        "MemoryData bias 0 1 b0 0=1 1=1 2=4\n"
        "Split sp_b 1 2 b0 b0_a b0_b\n"
        "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=0 6=8\n"
        "BinaryOp add_b 2 1 c0 b0_a a0 0=0\n"
        "ReLU act_b 1 1 a0 out0 0=0.2\n";
    auto bcastSplitMem = legacy::optimizeGraph(broadcastSplitMemParam, nullptr, 0, addLeakyOnly);
    CHECK(bcastSplitMem.stats.fusedAddLeakyBlocks == 0, "Split(MemoryData) broadcast Add+LeakyReLU must not fuse");

    const std::string broadcastIn2Param =
        "7767517\n"
        "5 6\n"
        "Input in0 0 1 in0\n"
        "Input in2 0 1 in2\n"
        "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=0 6=8\n"
        "BinaryOp add_t 2 1 c0 in2 a0 0=0\n"
        "ReLU act_t 1 1 a0 out0 0=0.2\n";
    auto bcastIn2 = legacy::optimizeGraph(broadcastIn2Param, nullptr, 0, addLeakyOnly);
    CHECK(bcastIn2.stats.fusedAddLeakyBlocks == 0, "in2 broadcast Add+LeakyReLU must not fuse");

    const std::string broadcastCropParam =
        "7767517\n"
        "6 7\n"
        "Input in0 0 1 in0\n"
        "Split sp0 1 2 in0 in0_a in0_b\n"
        "Crop c1 1 1 in0_a s1 -23309=1,0 -23310=1,1 -23311=1,0\n"
        "Convolution conv 1 1 in0_b c0 0=4 1=1 2=1 3=1 4=0 5=0 6=8\n"
        "BinaryOp add_c 2 1 c0 s1 a0 0=0\n"
        "ReLU act_c 1 1 a0 out0 0=0.2\n";
    auto bcastCrop = legacy::optimizeGraph(broadcastCropParam, nullptr, 0, addLeakyOnly);
    CHECK(bcastCrop.stats.fusedAddLeakyBlocks == 0, "1-ch Crop + multi-ch Conv Add+LeakyReLU must not fuse");

    const std::string matchingCropParam =
        "7767517\n"
        "6 7\n"
        "Input in0 0 1 in0\n"
        "Input in1 0 1 in1\n"
        "Crop c0 1 1 in0 s0 -23309=1,0 -23310=1,1 -23311=1,0\n"
        "Crop c1 1 1 in1 s1 -23309=1,0 -23310=1,1 -23311=1,0\n"
        "BinaryOp add_s 2 1 s0 s1 a0 0=0\n"
        "ReLU act_s 1 1 a0 out0 0=0.2\n";
    auto matchCrop = legacy::optimizeGraph(matchingCropParam, nullptr, 0, addLeakyOnly);
    CHECK(matchCrop.stats.fusedAddLeakyBlocks == 1, "matching 1-ch + 1-ch Add+LeakyReLU should still fuse");
    return 0;
}

int testSyntheticIdentityAndDeconvTrim() {
    // Tests:
    // - 1x Interp identity pruned
    // - [0, 3) Crop on in0 pruned
    // - 4-layer timestep broadcast pruned (Crop[0,1)->Mul(0)->Add(1)->Mul(in2))
    // - Deconvolution(52) -> PixelShuffle(mode=0, r=2) -> Split -> Crop[0,4) (572) + Crop[4,5) (585) trimmed 52->20
    // - Unused tail BinaryOp -> out0 pruned
    // - Non-identity Interp(0.5) kept
    const std::string param =
        "7767517\n"
        "17 20\n"
        "Input in0 0 1 in0\n"
        "Input in1 0 1 in1\n"
        "Input in2 0 1 in2\n"
        "Split sp0 1 2 in0 in0_a in0_b\n"
        "Crop idcrop 1 1 in0_a c_rgb -23309=1,0 -23310=1,3 -23311=1,0\n"
        "Crop tcrop 1 1 in0_b t0 -23309=1,0 -23310=1,1 -23311=1,0\n"
        "BinaryOp tmul0 1 1 t0 t1 0=2 1=1 2=0.0\n"
        "BinaryOp tadd1 1 1 t1 t2 0=0 1=1 2=1.0\n"
        "BinaryOp tmul2 2 1 t2 in2 t3 0=2\n"
        "Concat cat 3 1 c_rgb in1 t3 feat 0=0\n"
        "Interp idinterp 1 1 feat feat_id 0=2\n"
        "Deconvolution dec 1 1 feat_id d0 0=52 1=1 2=1 3=1 4=0 5=1 6=364\n"
        "PixelShuffle ps 1 1 d0 p0 0=2 1=0\n"
        "Split sp_ps 1 2 p0 p_flow p_mask\n"
        "Crop get_flow 1 1 p_flow 572 -23309=1,0 -23310=1,4 -23311=1,0\n"
        "Crop get_mask 1 1 p_mask 585 -23309=1,4 -23310=1,5 -23311=1,0\n"
        "BinaryOp tail_unused 2 1 572 585 out0 0=0\n";

    // Build FP16 Deconvolution weights: 52 outputs * 7 inputs * 1 * 1 = 364 weights + 52 biases.
    std::vector<std::uint8_t> weights;
    appendU32(weights, 0x01306B47u);
    for (int i = 0; i < 364; ++i) appendF16(weights, float(i % 17) * 0.0625f);
    pad4(weights);
    for (int i = 0; i < 52; ++i) appendF32(weights, float(i) * 0.01f);

    legacy::GraphOptConfig cfg;
    cfg.flowBlob = "572";
    cfg.maskBlob = "585";
    cfg.pruneUnusedTail = true;
    cfg.pruneIdentityOps = true;

    auto res = legacy::optimizeGraph(param, weights.data(), weights.size(), cfg);
    CHECK(res.weightsRewritten, "deconv trim must rewrite weights");
    CHECK(res.stats.prunedTailLayers >= 1, "unused tail must be pruned");
    CHECK(res.stats.prunedIdentityLayers >= 6, "identity interp, rgb crop, and 4-op time broadcast must be pruned");
    CHECK(res.stats.trimmedDeconvChannels == 32, "52 -> 20 must trim 32 channels");
    CHECK(res.param.find("0=20 ") != std::string::npos, "trimmed deconv must declare 0=20");
    CHECK(res.param.find("6=140") != std::string::npos, "trimmed deconv must declare 6=140");
    CHECK(res.param.find("tail_unused") == std::string::npos, "unused tail must be absent");
    CHECK(res.param.find("idinterp") == std::string::npos, "identity interp must be absent");
    CHECK(res.param.find("idcrop") == std::string::npos, "identity rgb crop must be absent");
    CHECK(res.param.find("tmul2") == std::string::npos, "redundant timestep broadcast must be absent");

    // Verify trimmed weights and biases are exact prefix of original records.
    const std::size_t expectedBytes = 4u + 140u * 2u + 20u * 4u;
    CHECK(res.weights.size() == expectedBytes, "unexpected trimmed deconv byte count");
    CHECK(std::memcmp(res.weights.data(), weights.data(), 4u + 140u * 2u) == 0, "trimmed weight prefix mismatch");
    const std::size_t origBiasOff = 4u + 364u * 2u;
    CHECK(std::memcmp(res.weights.data() + 4u + 140u * 2u, weights.data() + origBiasOff, 20u * 4u) == 0, "trimmed bias prefix mismatch");

    // Verify PixelShuffle mode=1 is NOT trimmed.
    std::string mode1Param = param;
    const auto pos = mode1Param.find("0=2 1=0");
    CHECK(pos != std::string::npos, "mode=0 pattern missing");
    mode1Param.replace(pos, 7, "0=2 1=1");
    auto resMode1 = legacy::optimizeGraph(mode1Param, weights.data(), weights.size(), cfg);
    CHECK(resMode1.stats.trimmedDeconvChannels == 0, "PixelShuffle mode=1 must never be trimmed");

    // Verify Deconvolution param 19 (output_pad_bottom) is NOT misclassified as dynamic_weight (28).
    std::string deconvPadParam = param;
    const auto dpos = deconvPadParam.find("6=364");
    CHECK(dpos != std::string::npos, "deconv weight size pattern missing");
    deconvPadParam.replace(dpos, 5, "6=364 19=1");
    auto resDeconvPad = legacy::optimizeGraph(deconvPadParam, weights.data(), weights.size(), cfg);
    CHECK(resDeconvPad.stats.trimmedDeconvChannels == 32, "deconv output_pad_bottom=1 must keep static weight parsing and trim");

    // Verify duplicate param keys in a row fail closed.
    std::string dupKeyParam = param;
    dupKeyParam.replace(dpos, 5, "6=364 6=364");
    bool threwDup = false;
    try {
        (void)legacy::optimizeGraph(dupKeyParam, weights.data(), weights.size(), cfg);
    } catch (const std::runtime_error&) {
        threwDup = true;
    }
    CHECK(threwDup, "duplicate param keys must fail closed");
    return 0;
}

int testPublicAbiContracts() {
    CHECK(MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH == 5, "mixed precision enum value mismatch");
    CHECK(MGR_OPT_FOLD_CONV_BETA == 8, "FOLD_CONV_BETA bit mismatch");
    CHECK(MGR_OPT_PRUNE_IDENTITY_OPS == 16, "PRUNE_IDENTITY_OPS bit mismatch");

    MgcRuntime* runtime = nullptr;
    MgcRuntimeDesc rd{};
    rd.header = MGC_HEADER_INIT(MgcRuntimeDesc);
    rd.provider = MGC_PROVIDER_NCNN_CPU;
    rd.memory_budget_bytes = 64u * 1024u * 1024u;
    CHECK(mgc_runtime_create(&rd, &runtime) == MGC_SUCCESS, "CPU runtime create failed");

    MgcDomain* domain = nullptr;
    MgcDomainDesc dd{};
    dd.header = MGC_HEADER_INIT(MgcDomainDesc);
    dd.private_sdk_fingerprint = hexToHash(meguviz::private_sdk_fingerprint());
    CHECK(mgc_domain_acquire(runtime, &dd, &domain) == MGC_SUCCESS, "CPU domain acquire failed");

    MgrCapabilities caps{};
    caps.header = MGC_HEADER_INIT(MgrCapabilities);
    CHECK(mgr_query_capabilities(domain, &caps) == MGC_SUCCESS, "mgr_query_capabilities failed");
    CHECK((caps.precision_profiles & (1u << MGR_PRECISION_FP32_REFERENCE)) != 0, "CPU must support FP32_REFERENCE");
    CHECK((caps.precision_profiles & (1u << MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH)) == 0,
          "CPU domain must not advertise VULKAN_FP16_STORAGE_FP32_MATH");
    CHECK(caps.workload_qualified == MGR_QUALIFICATION_UNVERIFIED, "workload must remain UNVERIFIED");

    mgc_domain_release(domain);
    CHECK(mgc_runtime_close(runtime) == MGC_SUCCESS, "CPU runtime close failed");
    mgc_runtime_release(runtime);
    return 0;
}

struct SyncCompletion {
    MgcStatus status = MGC_INTERNAL_ERROR;
    MgrResult* result = nullptr;
    int calls = 0;
};

void onDone(void* ctx, uint64_t, MgcStatus status, MgrResult* result) {
    auto& c = *static_cast<SyncCompletion*>(ctx);
    c.status = status;
    c.result = result;
    c.calls++;
}

int runRealModelTests(const std::filesystem::path& v422Dir,
                      const std::filesystem::path& v422ManifestPath,
                      const std::filesystem::path& v46Dir,
                      const std::filesystem::path& v46ManifestPath) {
    const std::string v422Manifest = read(v422ManifestPath, 65536);
    const std::string v422Param = read(v422Dir / "flownet.param", 1024 * 1024);
    const std::string v422Weights = read(v422Dir / "flownet.bin", 32 * 1024 * 1024);

    // 1. Verify full optimization pass suite on real rife-v4.22-lite graph.
    {
        legacy::GraphOptConfig allCfg;
        allCfg.flowBlob = "572";
        allCfg.maskBlob = "585";
        allCfg.pruneUnusedTail = true;
        allCfg.pruneIdentityOps = true;
        allCfg.foldConvBeta = true;
        allCfg.fuseAddLeaky = true;
        auto fullOpt = legacy::optimizeGraph(v422Param,
                                             reinterpret_cast<const std::uint8_t*>(v422Weights.data()),
                                             v422Weights.size(), allCfg);
        CHECK(fullOpt.weightsRewritten, "real v4.22-lite must rewrite weights");
        CHECK(fullOpt.stats.foldedBetaBlocks == 32, "real v4.22-lite must fold all 32 beta blocks");
        CHECK(fullOpt.stats.fusedAddLeakyBlocks == 32, "real v4.22-lite must fuse all 32 AddLeaky blocks");
        CHECK(fullOpt.stats.trimmedDeconvChannels == 32, "real v4.22-lite must trim ConvTranspose_386 52->20");
        CHECK(fullOpt.stats.prunedIdentityLayers >= 11, "real v4.22-lite must prune >= 11 identity layers");
        CHECK(fullOpt.stats.outputLayers == 198, "real v4.22-lite full-opt must produce 198 layers");

        // Compare CPU light_mode=true flow ("572") and mask ("585") without AddLeaky (CPU ncnn has no custom AddLeaky CPU path).
        legacy::GraphOptConfig cpuFlowCfg = allCfg;
        cpuFlowCfg.fuseAddLeaky = false;
        auto cpuOpt = legacy::optimizeGraph(v422Param,
                                            reinterpret_cast<const std::uint8_t*>(v422Weights.data()),
                                            v422Weights.size(), cpuFlowCfg);
        CHECK(cpuOpt.stats.outputLayers == 230, "real v4.22-lite CPU-opt must produce 230 layers");

        auto runFlowMask = [&](const std::string& p, const std::uint8_t* w, std::size_t ws,
                               ncnn::Mat& outFlow, ncnn::Mat& outMask) -> bool {
            ncnn::Net net;
            net.opt.use_vulkan_compute = false;
            net.opt.num_threads = 2;
            net.opt.lightmode = true;
            if (net.register_custom_layer("rife.Warp", legacy::detail::createWarp) != 0) return false;
            if (net.load_param_mem(p.c_str()) != 0) return false;
            MemoryReader rd(w, ws);
            if (net.load_model(rd) != 0) return false;
            ncnn::Mat i0(64, 64, 3), i1(64, 64, 3), t(64, 64, 1);
            for (int c = 0; c < 3; ++c) {
                float* p0 = i0.channel(c);
                float* p1 = i1.channel(c);
                for (int y = 0; y < 64; ++y) {
                    for (int x = 0; x < 64; ++x) {
                        p0[y * 64 + x] = float((x * 3 + y * 5 + c * 17) % 255) / 255.f;
                        p1[y * 64 + x] = float(((x + 2) * 3 + (y + 1) * 5 + c * 17) % 255) / 255.f;
                    }
                }
            }
            t.fill(0.5f);
            ncnn::Extractor ex = net.create_extractor();
            ex.set_light_mode(true);
            return ex.input("in0", i0) == 0 && ex.input("in1", i1) == 0 && ex.input("in2", t) == 0 &&
                   ex.extract("572", outFlow) == 0 && ex.extract("585", outMask) == 0;
        };

        ncnn::Mat refFlow, refMask, optFlow, optMask;
        CHECK(runFlowMask(v422Param, reinterpret_cast<const std::uint8_t*>(v422Weights.data()),
                          v422Weights.size(), refFlow, refMask), "baseline v4.22-lite flow/mask extract failed");
        CHECK(runFlowMask(cpuOpt.param, cpuOpt.weights.data(), cpuOpt.weights.size(),
                          optFlow, optMask), "optimized v4.22-lite flow/mask extract failed");
        CHECK(refFlow.w == optFlow.w && refFlow.h == optFlow.h && refFlow.c == 4 && optFlow.c == 4, "flow shape mismatch");
        CHECK(refMask.w == optMask.w && refMask.h == optMask.h && refMask.c == 1 && optMask.c == 1, "mask shape mismatch");
        float maxFlowDiff = 0.f, maxMaskDiff = 0.f;
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < refFlow.w * refFlow.h; ++i)
                maxFlowDiff = std::max(maxFlowDiff, std::fabs(refFlow.channel(c)[i] - optFlow.channel(c)[i]));
        for (int i = 0; i < refMask.w * refMask.h; ++i)
            maxMaskDiff = std::max(maxMaskDiff, std::fabs(refMask.channel(0)[i] - optMask.channel(0)[i]));
        std::printf("real_v422_flow_mask maxFlowDiff=%.6e maxMaskDiff=%.6e\n", maxFlowDiff, maxMaskDiff);
        CHECK(maxFlowDiff < 1e-4f && maxMaskDiff < 5e-4f, "optimized v4.22-lite flow/mask drifted beyond tolerance");
    }

    // 2. End-to-end public C ABI execution on real rife-v4.22-lite (and rife-v4.6 if provided).
    MgcRuntime* runtime = nullptr;
    MgcRuntimeDesc rd{};
    rd.header = MGC_HEADER_INIT(MgcRuntimeDesc);
    rd.provider = MGC_PROVIDER_NCNN_CPU;
    rd.memory_budget_bytes = 256u * 1024u * 1024u;
    CHECK(mgc_runtime_create(&rd, &runtime) == MGC_SUCCESS, "runtime create failed");

    MgcDomain* domain = nullptr;
    MgcDomainDesc dd{};
    dd.header = MGC_HEADER_INIT(MgcDomainDesc);
    dd.private_sdk_fingerprint = hexToHash(meguviz::private_sdk_fingerprint());
    CHECK(mgc_domain_acquire(runtime, &dd, &domain) == MGC_SUCCESS, "domain acquire failed");

    auto loadModel = [&](const std::string& mJson, const std::string& pBytes, const std::string& wBytes) -> MgrModel* {
        const auto m = Parser(mJson).parse();
        MgrModelDesc md{};
        md.header = MGC_HEADER_INIT(MgrModelDesc);
        md.manifest_utf8 = reinterpret_cast<const std::uint8_t*>(mJson.data());
        md.manifest_size = mJson.size();
        md.graph_data = reinterpret_cast<const std::uint8_t*>(pBytes.data());
        md.graph_size = pBytes.size();
        md.weights_data = reinterpret_cast<const std::uint8_t*>(wBytes.data());
        md.weights_size = wBytes.size();
        md.graph_sha256 = hexToHash(m.at("graph").text("sha256"));
        md.weights_sha256 = hexToHash(m.at("weights").text("sha256"));
        md.private_sdk_fingerprint = dd.private_sdk_fingerprint;
        MgrModel* out = nullptr;
        if (mgr_model_create(domain, &md, &out) != MGC_SUCCESS) return nullptr;
        return out;
    };

    MgrModel* m422 = loadModel(v422Manifest, v422Param, v422Weights);
    CHECK(m422 != nullptr, "mgr_model_create failed for rife-v4.22-lite");

    // Verify rejected flags on CPU.
    {
        MgrPlan* badPlan = nullptr;
        MgrPlanDesc bad{};
        bad.header = MGC_HEADER_INIT(MgrPlanDesc);
        bad.width = 64; bad.height = 64;
        bad.input_format = MGC_FORMAT_RGB8;
        bad.flow_scale = 1;
        bad.precision_profile = MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH;
        CHECK(mgr_plan_create(m422, &bad, &badPlan) == MGC_UNSUPPORTED_CAPABILITY && !badPlan,
              "mixed Vulkan profile must be rejected on CPU domain");
        bad.precision_profile = MGR_PRECISION_FP32_REFERENCE;
        bad.optimization_flags = MGR_OPT_PRUNE_UNUSED_TAIL;
        CHECK(mgr_plan_create(m422, &bad, &badPlan) == MGC_INVALID_ARGUMENT && !badPlan,
              "PRUNE_UNUSED_TAIL at flow_scale=1 must be rejected");
        bad.optimization_flags = MGR_OPT_FUSE_ADD_LEAKY;
        CHECK(mgr_plan_create(m422, &bad, &badPlan) == MGC_INVALID_ARGUMENT && !badPlan,
              "FUSE_ADD_LEAKY at flow_scale=1 must be rejected");
    }

    auto makeInput = [&](int shift) -> MgcLease* {
        const uint32_t w = 64, h = 64;
        MgcResourceDesc rdesc{};
        rdesc.header = MGC_HEADER_INIT(MgcResourceDesc);
        rdesc.width = w; rdesc.height = h; rdesc.format = MGC_FORMAT_RGB8;
        rdesc.row_stride_bytes = w * 3; rdesc.capacity_bytes = w * h * 3;
        MgcResource* res = nullptr;
        if (mgc_resource_create(domain, &rdesc, &res) != MGC_SUCCESS) return nullptr;
        MgcLeaseDesc ld{};
        ld.header = MGC_HEADER_INIT(MgcLeaseDesc);
        ld.byte_length = rdesc.capacity_bytes; ld.access = MGC_ACCESS_WRITE; ld.content_id = uint64_t(shift + 1);
        MgcLease* wr = nullptr;
        if (mgc_lease_create(res, &ld, &wr) != MGC_SUCCESS) { mgc_resource_release(res); return nullptr; }
        void* ptr = nullptr; uint64_t sz = 0;
        mgc_lease_map(wr, &ptr, &sz);
        auto* px = static_cast<std::uint8_t*>(ptr);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                for (uint32_t c = 0; c < 3; ++c)
                    px[(y * w + x) * 3 + c] = static_cast<std::uint8_t>(((x + shift) * 5 + y * 3 + c * 41) % 256);
        mgc_lease_unmap(wr);
        mgc_lease_release(wr);
        ld.access = MGC_ACCESS_READ;
        MgcLease* rdLease = nullptr;
        mgc_lease_create(res, &ld, &rdLease);
        mgc_resource_release(res);
        return rdLease;
    };

    MgcLease* left = makeInput(0);
    MgcLease* right = makeInput(2);
    CHECK(left && right, "input lease creation failed");

    auto runPlan = [&](MgrModel* model, uint32_t optFlags, MgrPlanInfo& infoOut,
                       std::string& execJsonOut, std::vector<std::uint8_t>& outRgb) -> bool {
        MgrPlanDesc pd{};
        pd.header = MGC_HEADER_INIT(MgrPlanDesc);
        pd.width = 64; pd.height = 64;
        pd.input_format = MGC_FORMAT_RGB8;
        pd.flow_scale = 1;
        pd.precision_profile = MGR_PRECISION_FP32_REFERENCE;
        pd.optimization_flags = optFlags;
        pd.num_threads = 1;
        MgrPlan* plan = nullptr;
        if (mgr_plan_create(model, &pd, &plan) != MGC_SUCCESS) return false;
        infoOut = {};
        infoOut.header = MGC_HEADER_INIT(MgrPlanInfo);
        if (mgr_plan_describe(plan, &infoOut) != MGC_SUCCESS) { mgr_plan_release(plan); return false; }
        const char* txt = nullptr; uint64_t sz = 0;
        if (mgr_plan_execution_info(plan, &txt, &sz) != MGC_SUCCESS) { mgr_plan_release(plan); return false; }
        execJsonOut.assign(txt, size_t(sz));

        MgcSessionDesc sd{};
        sd.header = MGC_HEADER_INIT(MgcSessionDesc);
        sd.max_in_flight = 1;
        MgrSession* sess = nullptr;
        if (mgr_session_create(plan, &sd, &sess) != MGC_SUCCESS) { mgr_plan_release(plan); return false; }

        SyncCompletion comp;
        MgrRequest req{};
        req.header = MGC_HEADER_INIT(MgrRequest);
        req.request_id = 1;
        req.alpha = 0.5;
        req.left = left; req.right = right;
        mgc_lease_retain(left); mgc_lease_retain(right);
        req.output.header = MGC_HEADER_INIT(MgrOutputSpec);
        req.output.width = 64; req.output.height = 64;
        req.output.format = MGC_FORMAT_RGB8; req.output.row_stride_bytes = 64 * 3;
        MgcTicket* ticket = nullptr;
        auto st = mgr_submit(sess, &req, onDone, &comp, nullptr, nullptr, &ticket);
        if (st != MGC_ACCEPTED) {
            mgc_lease_release(left); mgc_lease_release(right);
            mgr_session_close(sess); mgr_plan_release(plan);
            return false;
        }
        mgr_drain(sess, UINT64_MAX);
        mgc_ticket_release(ticket);
        bool ok = comp.calls == 1 && comp.status == MGC_SUCCESS && comp.result != nullptr;
        if (ok) {
            MgrResultInfo ri{};
            ri.header = MGC_HEADER_INIT(MgrResultInfo);
            ok = mgr_result_describe(comp.result, &ri) == MGC_SUCCESS && ri.output != nullptr;
            if (ok) {
                void* p = nullptr; uint64_t n = 0;
                ok = mgc_lease_map(ri.output, &p, &n) == MGC_SUCCESS;
                if (ok) {
                    outRgb.assign(static_cast<const std::uint8_t*>(p), static_cast<const std::uint8_t*>(p) + n);
                    mgc_lease_unmap(ri.output);
                }
            }
        }
        mgr_result_release(comp.result);
        mgr_session_close(sess);
        mgr_plan_release(plan);
        return ok;
    };

    MgrPlanInfo piBase{}, piId{}, piBoth{};
    std::string execBase, execId, execBoth;
    std::vector<std::uint8_t> rgbBase, rgbId, rgbBoth;
    CHECK(runPlan(m422, 0, piBase, execBase, rgbBase), "v4.22-lite baseline run failed");
    CHECK(runPlan(m422, MGR_OPT_PRUNE_IDENTITY_OPS, piId, execId, rgbId), "v4.22-lite PRUNE_IDENTITY_OPS run failed");
    CHECK(runPlan(m422, MGR_OPT_FOLD_CONV_BETA | MGR_OPT_PRUNE_IDENTITY_OPS, piBoth, execBoth, rgbBoth),
          "v4.22-lite FOLD_CONV_BETA|PRUNE_IDENTITY_OPS run failed");

    CHECK(Parser(execBase).parse().text("model_id") == "rife-v4.22-lite", "execution_info must report rife-v4.22-lite");
    CHECK(rgbBase == rgbId, "PRUNE_IDENTITY_OPS must be bit-exact on RGB8 output");
    int maxPixDiff = 0;
    for (std::size_t i = 0; i < rgbBase.size(); ++i) {
        maxPixDiff = std::max(maxPixDiff, std::abs(int(rgbBase[i]) - int(rgbBoth[i])));
    }
    std::printf("real_v422_rgb8 opt=24 maxPixDiff=%d\n", maxPixDiff);
    CHECK(maxPixDiff <= 1, "FOLD_CONV_BETA|PRUNE_IDENTITY_OPS RGB8 diff must be <= 1");
    CHECK(std::memcmp(piBase.runtime_graph_hash.bytes, piBoth.runtime_graph_hash.bytes, 32) != 0,
          "runtime_graph_hash must change when graph/weights are optimized");
    CHECK(std::memcmp(piBase.effective_options_hash.bytes, piBoth.effective_options_hash.bytes, 32) != 0,
          "effective_options_hash must change with optimization_flags");

    if (!v46Dir.empty() && !v46ManifestPath.empty()) {
        const std::string v46Manifest = read(v46ManifestPath, 65536);
        const std::string v46Param = read(v46Dir / "flownet.param", 1024 * 1024);
        const std::string v46Weights = read(v46Dir / "flownet.bin", 32 * 1024 * 1024);
        MgrModel* m46 = loadModel(v46Manifest, v46Param, v46Weights);
        CHECK(m46 != nullptr, "mgr_model_create failed for rife-v4.6");

        MgrPlanInfo pi46{}, pi46Opt{};
        std::string exec46, exec46Opt;
        std::vector<std::uint8_t> rgb46, rgb46Opt;
        CHECK(runPlan(m46, 0, pi46, exec46, rgb46), "v4.6 baseline run failed");
        CHECK(runPlan(m46, MGR_OPT_PRUNE_IDENTITY_OPS, pi46Opt, exec46Opt, rgb46Opt), "v4.6 PRUNE_IDENTITY_OPS run failed");
        CHECK(Parser(exec46).parse().text("model_id") == "rife-v4.6", "execution_info must report rife-v4.6");
        CHECK(rgb46 == rgb46Opt, "v4.6 PRUNE_IDENTITY_OPS must be bit-exact");

        // Verify frozen v4.6 reference_options hash is preserved and NEVER collides with v4.22-lite or optimized plans.
        const MgcHash frozenRef = hexToHash(sha256(std::string(meguviz::rife::reference_options)));
        CHECK(std::memcmp(pi46.effective_options_hash.bytes, frozenRef.bytes, 32) == 0,
              "rife-v4.6 FP32 reference hash must remain frozen");
        CHECK(std::memcmp(pi46.effective_options_hash.bytes, piBase.effective_options_hash.bytes, 32) != 0,
              "rife-v4.22-lite must NEVER collide with rife-v4.6 options hash");
        CHECK(std::memcmp(pi46.effective_options_hash.bytes, pi46Opt.effective_options_hash.bytes, 32) != 0,
              "optimized rife-v4.6 must NEVER collide with frozen reference options hash");

        // Verify v4.6 tail prune + structural deconv trim (24 -> 20) + AddLeaky is bit-exact on 327/332.
        legacy::GraphOptConfig v46Cfg;
        v46Cfg.flowBlob = "327";
        v46Cfg.maskBlob = "332";
        v46Cfg.pruneUnusedTail = true;
        v46Cfg.fuseAddLeaky = true;
        auto v46Res = legacy::optimizeGraph(v46Param,
                                            reinterpret_cast<const std::uint8_t*>(v46Weights.data()),
                                            v46Weights.size(), v46Cfg);
        CHECK(v46Res.weightsRewritten && v46Res.stats.trimmedDeconvChannels == 4,
              "v4.6 tail prune should structurally trim deconv_63 24->20");
        CHECK(v46Res.stats.prunedTailLayers > 0 && v46Res.stats.fusedAddLeakyBlocks > 0,
              "v4.6 tail prune & AddLeaky expected");

        legacy::GraphOptConfig v46CpuCfg = v46Cfg;
        v46CpuCfg.fuseAddLeaky = false;
        auto v46CpuRes = legacy::optimizeGraph(v46Param,
                                               reinterpret_cast<const std::uint8_t*>(v46Weights.data()),
                                               v46Weights.size(), v46CpuCfg);
        auto runV46FlowMask = [&](const std::string& p, const std::uint8_t* w, std::size_t ws,
                                  ncnn::Mat& outFlow, ncnn::Mat& outMask) -> bool {
            ncnn::Net net;
            net.opt.use_vulkan_compute = false;
            net.opt.num_threads = 2;
            net.opt.lightmode = true;
            if (net.register_custom_layer("rife.Warp", legacy::detail::createWarp) != 0) return false;
            if (net.load_param_mem(p.c_str()) != 0) return false;
            MemoryReader rd(w, ws);
            if (net.load_model(rd) != 0) return false;
            ncnn::Mat i0(64, 64, 3), i1(64, 64, 3), t(64, 64, 1);
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < 64 * 64; ++i) {
                    i0.channel(c)[i] = float((i * 3 + c * 17) % 255) / 255.f;
                    i1.channel(c)[i] = float((i * 5 + c * 29) % 255) / 255.f;
                }
            t.fill(0.5f);
            ncnn::Extractor ex = net.create_extractor();
            ex.set_light_mode(true);
            return ex.input("in0", i0) == 0 && ex.input("in1", i1) == 0 && ex.input("in2", t) == 0 &&
                   ex.extract("327", outFlow) == 0 && ex.extract("332", outMask) == 0;
        };
        ncnn::Mat f46Ref, m46Ref, f46Opt, m46Opt;
        CHECK(runV46FlowMask(v46Param, reinterpret_cast<const std::uint8_t*>(v46Weights.data()), v46Weights.size(), f46Ref, m46Ref),
              "v4.6 baseline flow/mask failed");
        CHECK(runV46FlowMask(v46CpuRes.param, v46CpuRes.weights.data(), v46CpuRes.weights.size(), f46Opt, m46Opt),
              "v4.6 trimmed flow/mask failed");
        float v46MaxFlow = 0.f, v46MaxMask = 0.f;
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < f46Ref.w * f46Ref.h; ++i)
                v46MaxFlow = std::max(v46MaxFlow, std::fabs(f46Ref.channel(c)[i] - f46Opt.channel(c)[i]));
        for (int i = 0; i < m46Ref.w * m46Ref.h; ++i)
            v46MaxMask = std::max(v46MaxMask, std::fabs(m46Ref.channel(0)[i] - m46Opt.channel(0)[i]));
        std::printf("real_v46_trim_flow_mask maxFlowDiff=%.6e maxMaskDiff=%.6e\n", v46MaxFlow, v46MaxMask);
        CHECK(v46MaxFlow == 0.f && v46MaxMask == 0.f, "v4.6 deconv trim must be bit-exact");
        mgr_model_release(m46);
    }

    // 3. Edge-case hardening checks on real model: stride overflow bounds, 1x1 & 7x9 shapes,
    //    multi-session shared-plan concurrency, and output_pool_capacity=1 shape eviction.
    {
        MgrPlanDesc dp{};
        dp.header = MGC_HEADER_INIT(MgrPlanDesc);
        dp.input_format = MGC_FORMAT_RGB8;
        dp.flow_scale = 1;
        dp.precision_profile = MGR_PRECISION_FP32_REFERENCE;
        dp.execution_flags = MGR_EXECUTION_DYNAMIC_SHAPE;
        dp.max_pixels = 64u * 64u;
        dp.num_threads = 1;
        dp.output_pool_capacity = 1;
        MgrPlan* dynPlan = nullptr;
        CHECK(mgr_plan_create(m422, &dp, &dynPlan) == MGC_SUCCESS && dynPlan, "dynamic plan create failed");
        MgcSessionDesc sd{};
        sd.header = MGC_HEADER_INIT(MgcSessionDesc);
        sd.max_in_flight = 1;
        MgrSession* s1 = nullptr;
        MgrSession* s2 = nullptr;
        CHECK(mgr_session_create(dynPlan, &sd, &s1) == MGC_SUCCESS && s1, "s1 create failed");
        CHECK(mgr_session_create(dynPlan, &sd, &s2) == MGC_SUCCESS && s2, "s2 create failed");

        auto makeLease = [&](uint32_t w, uint32_t h, uint64_t stride, uint64_t cap, uint64_t cid, uint8_t seed) -> MgcLease* {
            MgcResourceDesc rdesc{};
            rdesc.header = MGC_HEADER_INIT(MgcResourceDesc);
            rdesc.width = w; rdesc.height = h; rdesc.format = MGC_FORMAT_RGB8;
            rdesc.row_stride_bytes = stride; rdesc.capacity_bytes = cap;
            MgcResource* res = nullptr;
            if (mgc_resource_create(domain, &rdesc, &res) != MGC_SUCCESS) return nullptr;
            MgcLeaseDesc ld{};
            ld.header = MGC_HEADER_INIT(MgcLeaseDesc);
            ld.byte_length = cap; ld.access = MGC_ACCESS_WRITE; ld.content_id = cid;
            MgcLease* wr = nullptr;
            if (mgc_lease_create(res, &ld, &wr) != MGC_SUCCESS) { mgc_resource_release(res); return nullptr; }
            void* ptr = nullptr; uint64_t sz = 0;
            if (mgc_lease_map(wr, &ptr, &sz) == MGC_SUCCESS) {
                std::memset(ptr, seed, size_t(sz));
                mgc_lease_unmap(wr);
            }
            mgc_lease_release(wr);
            ld.access = MGC_ACCESS_READ;
            MgcLease* rdL = nullptr;
            mgc_lease_create(res, &ld, &rdL);
            mgc_resource_release(res);
            return rdL;
        };

        // Reject 1x1 leases with overflow/huge row_stride_bytes synchronously in mgr_submit.
        for (uint64_t badStride : {UINT64_MAX - 2u, uint64_t(INT32_MAX) + 1u, uint64_t(1ULL << 32)}) {
            MgcLease* bad = makeLease(1, 1, badStride, 3, 100 + (badStride & 7), 0x42);
            CHECK(bad != nullptr, "bad stride lease create failed");
            MgrRequest req{};
            req.header = MGC_HEADER_INIT(MgrRequest);
            req.request_id = 500;
            req.alpha = 0.5;
            req.left = bad; req.right = bad;
            req.output.header = MGC_HEADER_INIT(MgrOutputSpec);
            req.output.width = 1; req.output.height = 1;
            req.output.format = MGC_FORMAT_RGB8; req.output.row_stride_bytes = 3;
            SyncCompletion comp;
            MgcTicket* t = nullptr;
            CHECK(mgr_submit(s1, &req, onDone, &comp, nullptr, nullptr, &t) == MGC_INVALID_ARGUMENT && !t && comp.calls == 0,
                  "1x1 huge row_stride_bytes must be rejected synchronously");
            mgc_lease_release(bad);
        }

        // Valid 1x1 padded stride + 7x9 odd shape eviction on output_pool_capacity=1.
        auto runShape = [&](MgrSession* sess, uint32_t w, uint32_t h, uint64_t stride, uint64_t cap, uint64_t id) -> bool {
            MgcLease* l0 = makeLease(w, h, stride, cap, id * 2 + 1, 0x20);
            MgcLease* l1 = makeLease(w, h, stride, cap, id * 2 + 2, 0x80);
            if (!l0 || !l1) { mgc_lease_release(l0); mgc_lease_release(l1); return false; }
            MgrRequest req{};
            req.header = MGC_HEADER_INIT(MgrRequest);
            req.request_id = id;
            req.alpha = 0.5;
            req.left = l0; req.right = l1;
            mgc_lease_retain(l0); mgc_lease_retain(l1);
            req.output.header = MGC_HEADER_INIT(MgrOutputSpec);
            req.output.width = w; req.output.height = h;
            req.output.format = MGC_FORMAT_RGB8; req.output.row_stride_bytes = uint64_t(w) * 3u;
            SyncCompletion comp;
            MgcTicket* t = nullptr;
            auto st = mgr_submit(sess, &req, onDone, &comp, nullptr, nullptr, &t);
            if (st != MGC_ACCEPTED) { mgc_lease_release(l0); mgc_lease_release(l1); mgc_lease_release(l0); mgc_lease_release(l1); return false; }
            mgr_drain(sess, UINT64_MAX);
            mgc_ticket_release(t);
            const bool ok = comp.calls == 1 && comp.status == MGC_SUCCESS && comp.result != nullptr;
            mgr_result_release(comp.result);
            mgc_lease_release(l0); mgc_lease_release(l1);
            return ok;
        };
        CHECK(runShape(s1, 1, 1, 64, 64, 601), "1x1 padded stride inference failed");
        CHECK(runShape(s1, 7, 9, 24, 24 * 9, 602), "7x9 shape-eviction inference failed");
        CHECK(runShape(s2, 1, 1, 3, 3, 603), "1x1 tight second-session eviction failed");

        // Concurrent multi-session inference on one shared MgrPlan (output_pool_capacity=2).
        mgr_session_close(s1); mgr_session_close(s2); mgr_plan_release(dynPlan);
        dp.output_pool_capacity = 2;
        CHECK(mgr_plan_create(m422, &dp, &dynPlan) == MGC_SUCCESS && dynPlan, "shared plan create failed");
        CHECK(mgr_session_create(dynPlan, &sd, &s1) == MGC_SUCCESS && s1, "shared s1 create failed");
        CHECK(mgr_session_create(dynPlan, &sd, &s2) == MGC_SUCCESS && s2, "shared s2 create failed");
        MgcLease* c0 = makeLease(32, 32, 96, 32 * 96, 701, 0x10);
        MgcLease* c1 = makeLease(32, 32, 96, 32 * 96, 702, 0x90);
        MgcLease* c2 = makeLease(32, 32, 96, 32 * 96, 703, 0x10);
        MgcLease* c3 = makeLease(32, 32, 96, 32 * 96, 704, 0x90);
        CHECK(c0 && c1 && c2 && c3, "shared inputs failed");
        SyncCompletion comp1, comp2;
        MgcTicket *t1 = nullptr, *t2 = nullptr;
        auto submitOne = [&](MgrSession* sess, MgcLease* aL, MgcLease* bL, uint64_t rid, SyncCompletion& comp, MgcTicket** t) -> bool {
            MgrRequest req{};
            req.header = MGC_HEADER_INIT(MgrRequest);
            req.request_id = rid; req.alpha = 0.5;
            req.left = aL; req.right = bL;
            mgc_lease_retain(aL); mgc_lease_retain(bL);
            req.output.header = MGC_HEADER_INIT(MgrOutputSpec);
            req.output.width = 32; req.output.height = 32;
            req.output.format = MGC_FORMAT_RGB8; req.output.row_stride_bytes = 96;
            auto st = mgr_submit(sess, &req, onDone, &comp, nullptr, nullptr, t);
            if (st != MGC_ACCEPTED) { mgc_lease_release(aL); mgc_lease_release(bL); return false; }
            return true;
        };
        CHECK(submitOne(s1, c0, c1, 710, comp1, &t1) && submitOne(s2, c2, c3, 711, comp2, &t2), "concurrent shared-plan submit failed");
        CHECK(mgr_drain(s1, UINT64_MAX) == MGC_SUCCESS && mgr_drain(s2, UINT64_MAX) == MGC_SUCCESS, "concurrent drain failed");
        CHECK(comp1.calls == 1 && comp1.status == MGC_SUCCESS && comp1.result != nullptr, "concurrent s1 failed");
        CHECK(comp2.calls == 1 && comp2.status == MGC_SUCCESS && comp2.result != nullptr, "concurrent s2 failed");
        mgr_result_release(comp1.result); mgr_result_release(comp2.result);
        mgc_ticket_release(t1); mgc_ticket_release(t2);
        mgc_lease_release(c0); mgc_lease_release(c1);
        mgc_lease_release(c2); mgc_lease_release(c3);
        CHECK(mgr_session_close(s1) == MGC_SUCCESS && mgr_session_close(s2) == MGC_SUCCESS, "shared sessions close failed");
        mgr_plan_release(dynPlan);

        // Direct Engine::processRgb8 rejects 1x1 stride > INT32_MAX cleanly.
        legacy::Options engOpts;
        engOpts.backend = legacy::Backend::Cpu;
        engOpts.modelId = "rife-v4.22-lite";
        engOpts.flowBlob = "572";
        engOpts.maskBlob = "585";
        engOpts.padding = 32;
        auto eng = legacy::Engine::create(engOpts);
        CHECK(eng && eng->load({reinterpret_cast<const std::uint8_t*>(v422Param.data()), v422Param.size(),
                                reinterpret_cast<const std::uint8_t*>(v422Weights.data()), v422Weights.size()}).ok(),
              "direct Engine load failed");
        std::uint8_t px[4]{1, 2, 3, 4}, outPx[4]{};
        const std::size_t hugeStride = std::size_t(std::numeric_limits<int>::max()) + 1u;
        CHECK(eng->processRgb8({px, 1, 1, hugeStride, 3}, {px, 1, 1, 3, 3}, 0.5, {outPx, 1, 1, 3, 3}).code == legacy::Code::InvalidArgument,
              "direct Engine must reject 1x1 stride > INT32_MAX");
    }

    mgc_lease_release(left);
    mgc_lease_release(right);
    mgr_model_release(m422);
    mgc_domain_release(domain);
    CHECK(mgc_runtime_close(runtime) == MGC_SUCCESS, "runtime close failed");
    mgc_runtime_release(runtime);
    return 0;
}

int testHardeningUnitContracts() {
    // P2-2: Engine::create must reject padding < 2 (flowW == 1 GLSL clamp UB guard).
    legacy::Options opts;
    opts.backend = legacy::Backend::Cpu;
    opts.padding = 1;
    legacy::Status st{};
    CHECK(!legacy::Engine::create(opts, &st) && st.code == legacy::Code::InvalidArgument,
          "Engine::create must reject padding < 2");
    opts.padding = 2;
    CHECK(legacy::Engine::create(opts, &st) != nullptr && st.ok(),
          "Engine::create must accept padding == 2");

    // P2-1: Code::Backpressure string name check.
    CHECK(std::strcmp(legacy::Status{legacy::Code::Backpressure}.name(), "backpressure") == 0,
          "Code::Backpressure name mismatch");

    // P2-4: Streaming Sha256 must match one-shot sha256 across all block boundary lengths and chunk splits.
    for (std::size_t len : {std::size_t(0), std::size_t(1), std::size_t(55), std::size_t(56),
                            std::size_t(63), std::size_t(64), std::size_t(65), std::size_t(127),
                            std::size_t(128), std::size_t(129), std::size_t(1000)}) {
        std::string payload(len, '\0');
        for (std::size_t i = 0; i < len; ++i) payload[i] = static_cast<char>((i * 31 + 7) & 0xff);
        const std::string expected = sha256(payload);
        for (std::size_t step : {std::size_t(1), std::size_t(7), std::size_t(64), std::size_t(137)}) {
            Sha256 streaming;
            for (std::size_t pos = 0; pos < len; pos += step)
                streaming.update(payload.data() + pos, std::min(step, len - pos));
            CHECK(streaming.finish() == expected, "streaming Sha256 mismatch");
        }
    }

    // P1-5 / R2 P2-3: within() edge cases (NUL, trailing slashes, self-symlink, ELOOP, non-existent trailing-slash root).
    bool threwNul = false;
    try {
        std::string nulRel = "a";
        nulRel.push_back('\0');
        nulRel += "b";
        (void)within(std::filesystem::temp_directory_path(), nulRel);
    } catch (const Error&) {
        threwNul = true;
    }
    CHECK(threwNul, "within() must reject embedded NUL");

    {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path() / "mgr_r2_within_unit_probe";
        struct Cleanup {
            fs::path dir;
            ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
        } guard{base};
        std::error_code ec;
        fs::remove_all(base, ec);
        fs::create_directories(base / "sub", ec);
        CHECK(!ec, "within() test dir create failed");

        // Trailing slash on rel must fail with mgr_detail::Error.
        bool threwRelSlash = false;
        try { (void)within(base, "sub/"); } catch (const Error&) { threwRelSlash = true; }
        CHECK(threwRelSlash, "within() must reject trailing slash in rel");

        // Non-existent root with trailing slash must still allow a valid relative child.
        const fs::path missingRootWithSlash( (base / "missing_root").string() + "/" );
        const fs::path child = within(missingRootWithSlash, "file.txt");
        CHECK(child.filename() == "file.txt", "within() must accept valid child under trailing-slash non-existent root");

        // Symlink self-reference (self -> .) and symlink loop (ELOOP) must throw mgr_detail::Error, never escape or uncaught filesystem_error.
        fs::create_symlink(".", base / "self_link", ec);
        if (!ec) {
            bool threwSelf = false;
            try { (void)within(base, "self_link"); } catch (const Error&) { threwSelf = true; }
            CHECK(threwSelf, "within() must reject symlink resolving to root itself");

            fs::create_symlink("loop_b", base / "loop_a", ec);
            fs::create_symlink("loop_a", base / "loop_b", ec);
            if (!ec) {
                bool threwLoop = false;
                try { (void)within(base, "loop_a"); } catch (const Error&) { threwLoop = true; }
                CHECK(threwLoop, "within() must convert ELOOP into mgr_detail::Error");
            }
        }
    }

    // R2 P1-2: Padding with per_channel_pad_data_size (param 6 > 0) must be parsed accurately in parseWeightStream().
    {
        const std::string padConvParam =
            "7767517\n"
            "5 6\n"
            "Input in0 0 1 in0\n"
            "MemoryData beta 0 1 b0 0=1 1=1 2=2\n"
            "Padding pad 1 1 in0 p0 0=1 1=1 2=1 3=1 4=0 6=4\n"
            "Convolution conv 1 1 p0 c0 0=2 1=1 2=1 3=1 4=0 5=1 6=4\n"
            "BinaryOp mul 2 1 c0 b0 out0 0=2\n";
        std::vector<std::uint8_t> padWeights;
        appendF32(padWeights, 2.0f); appendF32(padWeights, -3.0f); // MemoryData beta (2)
        const float padVals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        for (float v : padVals) appendF32(padWeights, v);          // Padding per_channel_pad_data (4)
        appendU32(padWeights, 0x00000000u);                        // Conv raw FP32 tag
        for (float w : {0.5f, 1.0f, -0.5f, 2.0f}) appendF32(padWeights, w);
        appendF32(padWeights, 0.25f); appendF32(padWeights, -0.5f);

        legacy::GraphOptConfig betaCfg;
        betaCfg.foldConvBeta = true;
        auto padRes = legacy::optimizeGraph(padConvParam, padWeights.data(), padWeights.size(), betaCfg);
        CHECK(padRes.weightsRewritten && padRes.stats.foldedBetaBlocks == 1,
              "Padding(6=4) + Conv beta folding must succeed");
        // Output weights must start with Padding's 4 intact floats (16 bytes), followed by Conv's FP32 tag + 4 folded weights + 2 folded biases.
        CHECK(padRes.weights.size() == 16u + 4u + 16u + 8u, "Padding(6=4) rewritten weight byte size mismatch");
        for (int i = 0; i < 4; ++i) {
            float got = 0.f;
            std::memcpy(&got, padRes.weights.data() + std::size_t(i) * 4u, 4u);
            CHECK(got == padVals[i], "Padding per-channel weights must be preserved verbatim");
        }
        float foldedW0 = 0.f;
        std::memcpy(&foldedW0, padRes.weights.data() + 16u + 4u, 4u);
        CHECK(std::fabs(foldedW0 - 1.0f) < 1e-6f, "Conv weight after Padding(6=4) must fold accurately");

        // Negative per_channel_pad_data_size must fail closed.
        const std::string badPadParam =
            "7767517\n"
            "2 2\n"
            "Input in0 0 1 in0\n"
            "Padding pad 1 1 in0 out0 0=1 1=1 2=1 3=1 4=0 6=-1\n";
        bool threwPad = false;
        try {
            (void)legacy::optimizeGraph(badPadParam, padWeights.data(), padWeights.size(), betaCfg);
        } catch (const std::runtime_error&) {
            threwPad = true;
        }
        CHECK(threwPad, "negative Padding param 6 must fail closed");
    }

    // R2 P2-5a: 1-channel Convolution + multi-channel Convolution Add+LeakyReLU must NOT fuse.
    {
        const std::string conv1ChBroadcast =
            "7767517\n"
            "5 6\n"
            "Input in0 0 1 in0\n"
            "Convolution c4 1 1 in0 a 0=4 1=1 2=1 3=1 4=0 5=0 6=12\n"
            "Convolution c1 1 1 in0 b 0=1 1=1 2=1 3=1 4=0 5=0 6=3\n"
            "BinaryOp add_bc 2 1 a b s 0=0\n"
            "ReLU act_bc 1 1 s out0 0=0.2\n";
        legacy::GraphOptConfig fuseCfg;
        fuseCfg.fuseAddLeaky = true;
        auto res = legacy::optimizeGraph(conv1ChBroadcast, nullptr, 0, fuseCfg);
        CHECK(res.stats.fusedAddLeakyBlocks == 0, "1-ch Convolution + 4-ch Convolution Add+LeakyReLU must not fuse");
    }

    // R2 P2-5b: Non-topological .param inputs must fail closed before rewriting in foldConvBeta / ensureLightModeSplits.
    {
        std::vector<std::uint8_t> nonTopoW;
        for (int i = 0; i < 4; ++i) appendF32(nonTopoW, 1.5f);
        appendU32(nonTopoW, 0x00000000u);
        for (int i = 0; i < 8; ++i) appendF32(nonTopoW, 0.5f);
        for (int i = 0; i < 4; ++i) appendF32(nonTopoW, 0.1f);
        const std::string nonTopoBeta =
            "7767517\n"
            "4 5\n"
            "Input in0 0 1 in0\n"
            "MemoryData beta 0 1 b0 0=1 1=1 2=4\n"
            "BinaryOp mul 2 1 c0 b0 out0 0=2\n"
            "Convolution conv 1 1 in0 c0 0=4 1=1 2=1 3=1 4=0 5=1 6=8\n";
        legacy::GraphOptConfig betaCfg;
        betaCfg.foldConvBeta = true;
        bool threwTopoBeta = false;
        try {
            (void)legacy::optimizeGraph(nonTopoBeta, nonTopoW.data(), nonTopoW.size(), betaCfg);
        } catch (const std::runtime_error&) {
            threwTopoBeta = true;
        }
        CHECK(threwTopoBeta, "non-topological foldConvBeta must fail closed");

        const std::string nonTopoSplit =
            "7767517\n"
            "4 5\n"
            "BinaryOp b1 2 1 x x y 0=0\n"
            "Input in0 0 1 in0\n"
            "Interp id 1 1 in0 x 0=2\n"
            "Noop n 1 1 y out0\n";
        legacy::GraphOptConfig idCfg;
        idCfg.pruneIdentityOps = true;
        bool threwTopoSplit = false;
        try {
            (void)legacy::optimizeGraph(nonTopoSplit, nullptr, 0, idCfg);
        } catch (const std::runtime_error&) {
            threwTopoSplit = true;
        }
        CHECK(threwTopoSplit, "non-topological ensureLightModeSplits must fail closed");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (testSyntheticBetaFolding() != 0) return 1;
        if (testSyntheticIdentityAndDeconvTrim() != 0) return 1;
        if (testPublicAbiContracts() != 0) return 1;
        if (testHardeningUnitContracts() != 0) return 1;
        if (argc >= 3) {
            const std::filesystem::path v422Dir = argv[1];
            const std::filesystem::path v422Manifest = argv[2];
            const std::filesystem::path v46Dir = argc >= 5 ? std::filesystem::path(argv[3]) : std::filesystem::path();
            const std::filesystem::path v46Manifest = argc >= 5 ? std::filesystem::path(argv[4]) : std::filesystem::path();
            if (runRealModelTests(v422Dir, v422Manifest, v46Dir, v46Manifest) != 0) return 1;
        }
        std::puts("{\"result\":\"PASS\",\"scope\":\"v4.22-lite graph optimizer, ABI contracts, and optional real-model CPU checks\"}");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 2;
    }
}
