// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#include "graph_opt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace meguviz::rife::legacy {
namespace {

constexpr std::uint32_t kTagRawFp32 = 0x00000000u;
constexpr std::uint32_t kTagFp16 = 0x01306B47u;
constexpr std::uint32_t kTagBf16 = 0x01348B83u;
constexpr std::uint32_t kTagInt8 = 0x000D4B38u;
constexpr std::uint32_t kTagLegacyFp32 = 0x0002C056u;

std::size_t align4(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 3u) throw std::runtime_error("weight_overflow");
    return (bytes + 3u) & ~std::size_t(3u);
}

std::size_t checkedMul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) throw std::runtime_error("weight_overflow");
    return a * b;
}

std::size_t checkedAdd(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) throw std::runtime_error("weight_overflow");
    return a + b;
}

std::uint32_t readU32(const std::uint8_t* data, std::size_t size, std::size_t offset) {
    if (offset > size || size - offset < 4u) throw std::runtime_error("weight_truncated");
    std::uint32_t v = 0;
    std::memcpy(&v, data + offset, 4u);
    return v;
}

float parseClassicFloat(const std::string& text) {
    std::istringstream ss(text);
    ss.imbue(std::locale::classic());
    double v = 0.0;
    char extra = 0;
    if (!(ss >> v) || (ss >> extra) || !std::isfinite(v)) throw std::runtime_error("param_float");
    return static_cast<float>(v);
}

int parseClassicInt(const std::string& text) {
    std::istringstream ss(text);
    ss.imbue(std::locale::classic());
    long long v = 0;
    char extra = 0;
    if (!(ss >> v) || (ss >> extra) ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::runtime_error("param_int");
    }
    return static_cast<int>(v);
}

float f16ToF32(std::uint16_t h) noexcept {
    const std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t e = (h >> 10) & 0x1fu;
    std::uint32_t m = h & 0x03ffu;
    std::uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &f, 4u);
    return out;
}

void consumeTaggedBlob(const std::uint8_t* data, std::size_t size, std::size_t& offset, std::size_t elemCount) {
    const std::uint32_t tag = readU32(data, size, offset);
    offset = checkedAdd(offset, 4u);
    std::size_t payload = 0;
    if (tag == kTagRawFp32 || tag == kTagLegacyFp32) {
        payload = checkedMul(elemCount, 4u);
    } else if (tag == kTagFp16 || tag == kTagBf16) {
        payload = align4(checkedMul(elemCount, 2u));
    } else if (tag == kTagInt8) {
        payload = align4(elemCount);
    } else {
        // 8-bit quantized LUT: 256 FP32 entries + aligned byte indices.
        payload = checkedAdd(256u * 4u, align4(elemCount));
    }
    if (payload > size - offset) throw std::runtime_error("weight_truncated");
    offset += payload;
}

void consumeRawFp32Blob(std::size_t size, std::size_t& offset, std::size_t elemCount) {
    const std::size_t payload = checkedMul(elemCount, 4u);
    if (payload > size - offset) throw std::runtime_error("weight_truncated");
    offset += payload;
}

struct Node {
    std::string type;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<std::pair<int, std::string>> params;
    std::size_t binOffset = 0;
    std::size_t binSize = 0;
    bool hasCustomBin = false;
    std::vector<std::uint8_t> customBin;
    bool dropped = false;

    bool hasParam(int key) const {
        for (const auto& kv : params) if (kv.first == key) return true;
        return false;
    }

    const std::string* findParam(int key) const {
        for (const auto& kv : params) if (kv.first == key) return &kv.second;
        return nullptr;
    }

    int paramInt(int key, int fallback = 0) const {
        const auto* p = findParam(key);
        return p ? parseClassicInt(*p) : fallback;
    }

    float paramFloat(int key, float fallback = 0.f) const {
        const auto* p = findParam(key);
        return p ? parseClassicFloat(*p) : fallback;
    }

    void setParam(int key, const std::string& val) {
        for (auto& kv : params) {
            if (kv.first == key) {
                kv.second = val;
                return;
            }
        }
        params.emplace_back(key, val);
    }
};

// Strictly parses an ncnn array parameter such as "1,0" -> {0}.
bool parseSingleIntArrayParam(const std::string& value, int& outVal) {
    const auto comma = value.find(',');
    if (comma == std::string::npos || value.find(',', comma + 1) != std::string::npos) return false;
    try {
        if (parseClassicInt(value.substr(0, comma)) != 1) return false;
        outVal = parseClassicInt(value.substr(comma + 1));
        return true;
    } catch (...) {
        return false;
    }
}

// Validates that a Crop node is strictly a single-axis channel slice along axis 0
// with no legacy offset or expression parameters.
bool parseChannelCrop(const Node& n, int& outStart, int& outEnd) {
    if (n.type != "Crop" || n.inputs.size() != 1 || n.outputs.size() != 1) return false;
    if (n.params.size() != 3) return false;
    bool hasStart = false, hasEnd = false, hasAxis = false;
    int start = 0, end = 0, axis = -1;
    for (const auto& kv : n.params) {
        if (kv.first == -23309) {
            hasStart = parseSingleIntArrayParam(kv.second, start);
        } else if (kv.first == -23310) {
            hasEnd = parseSingleIntArrayParam(kv.second, end);
        } else if (kv.first == -23311) {
            hasAxis = parseSingleIntArrayParam(kv.second, axis);
        } else {
            return false;
        }
    }
    if (!hasStart || !hasEnd || !hasAxis || axis != 0 || start < 0 || end <= start) return false;
    outStart = start;
    outEnd = end;
    return true;
}

bool isIdentityInterp(const Node& n) {
    if (n.type != "Interp" || n.inputs.size() != 1 || n.outputs.size() != 1) return false;
    for (const auto& kv : n.params) {
        // Reject any explicit scale, target size, dynamic target, or size_expr.
        if ((kv.first >= 1 && kv.first <= 5) || kv.first == 9) return false;
    }
    return true;
}

void parseWeightStream(std::vector<Node>& nodes, const std::uint8_t* rawWeights, std::size_t rawWeightsSize) {
    std::size_t offset = 0;
    for (auto& n : nodes) {
        n.binOffset = offset;
        if (n.type == "Input" || n.type == "Split" || n.type == "Concat" || n.type == "Crop" ||
            n.type == "BinaryOp" || n.type == "UnaryOp" || n.type == "Eltwise" || n.type == "ReLU" ||
            n.type == "Sigmoid" || n.type == "Interp" || n.type == "PixelShuffle" || n.type == "Pooling" ||
            n.type == "Reshape" || n.type == "Permute" || n.type == "Flatten" ||
            n.type == "Slice" || n.type == "Softmax" || n.type == "Cast" || n.type == "Packing" ||
            n.type == "Noop" || n.type == "rife.Warp" || n.type == "rife.AddLeaky") {
            n.binSize = 0;
            continue;
        }
        if (n.type == "Padding") {
            const int perCh = n.paramInt(6, 0);
            if (perCh < 0) throw std::runtime_error("padding_shape");
            if (perCh > 0) consumeRawFp32Blob(rawWeightsSize, offset, std::size_t(perCh));
            n.binSize = offset - n.binOffset;
            continue;
        }
        if (n.type == "MemoryData") {
            const int w = n.paramInt(0, 0);
            const int h = n.paramInt(1, 0);
            const int d = n.paramInt(11, 0);
            const int c = n.paramInt(2, 0);
            const int loadType = n.paramInt(21, 1);
            if (w < 0 || h < 0 || d < 0 || c < 0) throw std::runtime_error("memorydata_shape");
            std::size_t count = 0;
            if (d != 0) count = checkedMul(checkedMul(std::size_t(w), std::size_t(h)), checkedMul(std::size_t(d), std::size_t(c)));
            else if (c != 0) count = checkedMul(checkedMul(std::size_t(w), std::size_t(h)), std::size_t(c));
            else if (h != 0) count = checkedMul(std::size_t(w), std::size_t(h));
            else if (w != 0) count = std::size_t(w);
            if (count > 0) {
                if (loadType == 1) consumeRawFp32Blob(rawWeightsSize, offset, count);
                else if (loadType == 0) consumeTaggedBlob(rawWeights, rawWeightsSize, offset, count);
                else throw std::runtime_error("memorydata_load_type");
            }
            n.binSize = offset - n.binOffset;
            continue;
        }
        if (n.type == "Convolution" || n.type == "Deconvolution" ||
            n.type == "ConvolutionDepthWise" || n.type == "DeconvolutionDepthWise") {
            const bool isDeconv = (n.type == "Deconvolution" || n.type == "DeconvolutionDepthWise");
            const int dynamicWeight = n.paramInt(isDeconv ? 28 : 19, 0);
            if (dynamicWeight != 0) {
                n.binSize = 0;
                continue;
            }
            const int numOutput = n.paramInt(0, 0);
            const int biasTerm = n.paramInt(5, 0);
            const int weightDataSize = n.paramInt(6, 0);
            const int int8ScaleTerm = isDeconv ? 0 : n.paramInt(8, 0);
            if (numOutput <= 0 || weightDataSize <= 0) throw std::runtime_error("conv_shape");
            consumeTaggedBlob(rawWeights, rawWeightsSize, offset, std::size_t(weightDataSize));
            if (biasTerm != 0) consumeRawFp32Blob(rawWeightsSize, offset, std::size_t(numOutput));
            if (int8ScaleTerm != 0) {
                if (int8ScaleTerm != 1 && int8ScaleTerm != 2 &&
                    int8ScaleTerm != 101 && int8ScaleTerm != 102) {
                    throw std::runtime_error("unsupported_int8_scale_term");
                }
                std::size_t wScales = std::size_t(numOutput);
                if (n.type == "ConvolutionDepthWise") {
                    const int group = n.paramInt(7, 1);
                    if (group <= 0) throw std::runtime_error("conv_group");
                    wScales = (int8ScaleTerm == 2 || int8ScaleTerm == 102) ? 1u : std::size_t(group);
                }
                consumeRawFp32Blob(rawWeightsSize, offset, wScales);
                consumeRawFp32Blob(rawWeightsSize, offset, 1u);
                if (int8ScaleTerm > 100) consumeRawFp32Blob(rawWeightsSize, offset, 1u);
            }
            n.binSize = offset - n.binOffset;
            continue;
        }
        throw std::runtime_error("unsupported_weighted_layer:" + n.type);
    }
    if (offset != rawWeightsSize) throw std::runtime_error("weight_stream_mismatch");
}

struct GraphMaps {
    std::map<std::string, std::size_t> producer;
    std::map<std::string, int> consumers;
};

GraphMaps buildMaps(const std::vector<Node>& nodes) {
    GraphMaps maps;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].dropped) continue;
        for (const auto& o : nodes[i].outputs) {
            if (!maps.producer.emplace(o, i).second) throw std::runtime_error("graph_output_dup");
        }
        for (const auto& inp : nodes[i].inputs) {
            maps.consumers[inp]++;
        }
    }
    return maps;
}

void verifyTopologicalOrder(const std::vector<Node>& nodes, const GraphMaps& maps) {
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].dropped) continue;
        for (const auto& inp : nodes[i].inputs) {
            const auto it = maps.producer.find(inp);
            if (it != maps.producer.end() && it->second >= i) {
                throw std::runtime_error("graph_topology");
            }
        }
    }
}

void aliasBlob(std::vector<Node>& nodes, const std::string& oldBlob, const std::string& newBlob) {
    for (auto& n : nodes) {
        if (n.dropped) continue;
        for (auto& inp : n.inputs) {
            if (inp == oldBlob) inp = newBlob;
        }
    }
}

void cleanupSplits(std::vector<Node>& nodes, const std::set<std::string>& protectedBlobs, std::size_t& prunedCount) {
    bool changed = true;
    while (changed) {
        changed = false;
        const auto maps = buildMaps(nodes);
        for (auto& n : nodes) {
            if (n.dropped || n.type != "Split" || n.inputs.size() != 1) continue;
            std::vector<std::string> live;
            for (const auto& o : n.outputs) {
                const auto it = maps.consumers.find(o);
                if ((it != maps.consumers.end() && it->second > 0) || protectedBlobs.count(o)) {
                    live.push_back(o);
                }
            }
            if (live.empty()) {
                n.dropped = true;
                prunedCount++;
                changed = true;
            } else if (live.size() == 1 && !protectedBlobs.count(live[0])) {
                const auto itIn = maps.consumers.find(n.inputs[0]);
                const auto itOut = maps.consumers.find(live[0]);
                const int inCons = itIn != maps.consumers.end() ? itIn->second : 0;
                const int outCons = itOut != maps.consumers.end() ? itOut->second : 0;
                // Only collapse a 1-output Split when doing so cannot leave its input with >1 consumer.
                if (inCons == 1 && outCons <= 1) {
                    aliasBlob(nodes, live[0], n.inputs[0]);
                    n.dropped = true;
                    prunedCount++;
                    changed = true;
                } else if (live.size() != n.outputs.size()) {
                    n.outputs = std::move(live);
                    changed = true;
                }
            } else if (live.size() != n.outputs.size()) {
                n.outputs = std::move(live);
                changed = true;
            }
        }
    }
}

void ensureLightModeSplits(std::vector<Node>& nodes, const std::set<std::string>& protectedBlobs, std::size_t& insertedSplits) {
    const auto maps = buildMaps(nodes);
    verifyTopologicalOrder(nodes, maps);
    std::set<std::string> usedBlobNames;
    std::set<std::string> usedLayerNames;
    for (const auto& n : nodes) {
        if (n.dropped) continue;
        usedLayerNames.insert(n.name);
        for (const auto& b : n.inputs) usedBlobNames.insert(b);
        for (const auto& b : n.outputs) usedBlobNames.insert(b);
    }

    // Collect blobs that have >1 direct consumers (ncnn light_mode requires a Split).
    std::vector<std::string> multiBlobs;
    for (const auto& kv : maps.consumers) {
        if (kv.second > 1) multiBlobs.push_back(kv.first);
    }
    if (multiBlobs.empty()) return;

    int splitCounter = 0;
    auto uniqueLayerName = [&](const std::string& base) {
        std::string cand;
        do {
            cand = "mgr_split_" + base + "_" + std::to_string(splitCounter++);
        } while (usedLayerNames.count(cand));
        usedLayerNames.insert(cand);
        return cand;
    };
    auto uniqueBlobName = [&](const std::string& base, int idx) {
        std::string cand = base + "_mgrsplit_" + std::to_string(idx);
        while (usedBlobNames.count(cand) || protectedBlobs.count(cand)) {
            cand += "_x";
        }
        usedBlobNames.insert(cand);
        return cand;
    };

    for (const auto& blob : multiBlobs) {
        // Locate producer index so the Split is inserted right after it.
        const auto prodIt = maps.producer.find(blob);
        if (prodIt == maps.producer.end()) throw std::runtime_error("split_missing_producer");
        std::size_t prodIdx = prodIt->second;
        // Re-locate by producer output name because earlier insertions may have shifted indices.
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].dropped) continue;
            if (std::find(nodes[i].outputs.begin(), nodes[i].outputs.end(), blob) != nodes[i].outputs.end()) {
                prodIdx = i;
                break;
            }
        }
        // Gather every consumer input slot referencing `blob` after prodIdx.
        std::vector<std::pair<std::size_t, std::size_t>> refs;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].dropped) continue;
            for (std::size_t j = 0; j < nodes[i].inputs.size(); ++j) {
                if (nodes[i].inputs[j] == blob) refs.emplace_back(i, j);
            }
        }
        if (refs.size() <= 1) continue;
        Node splitNode;
        splitNode.type = "Split";
        splitNode.name = uniqueLayerName(blob);
        splitNode.inputs.push_back(blob);
        for (std::size_t k = 0; k < refs.size(); ++k) {
            const std::string branch = uniqueBlobName(blob, int(k));
            splitNode.outputs.push_back(branch);
            nodes[refs[k].first].inputs[refs[k].second] = branch;
        }
        nodes.insert(nodes.begin() + std::ptrdiff_t(prodIdx + 1), std::move(splitNode));
        insertedSplits++;
    }
}

void trimDeadDeconvPixelShuffleHead(std::vector<Node>& nodes,
                                   const std::uint8_t* rawWeights,
                                   std::size_t rawWeightsSize,
                                   const std::set<std::string>& protectedBlobs,
                                   bool& weightsRewritten,
                                   std::size_t& trimmedChannels) {
    const auto maps = buildMaps(nodes);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        auto& deconv = nodes[i];
        if (deconv.dropped || deconv.type != "Deconvolution" || deconv.inputs.size() != 1 || deconv.outputs.size() != 1) continue;
        if (deconv.hasCustomBin || deconv.paramInt(28, 0) != 0) continue;
        const std::string& dOut = deconv.outputs[0];
        if (protectedBlobs.count(dOut)) continue;
        const auto consIt = maps.consumers.find(dOut);
        if (consIt == maps.consumers.end() || consIt->second != 1) continue;

        // Find the single consumer; require PixelShuffle(mode=0, upscale_factor=r>=1).
        std::size_t psIdx = nodes.size();
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            if (!nodes[j].dropped && nodes[j].inputs.size() == 1 && nodes[j].inputs[0] == dOut) {
                psIdx = j;
                break;
            }
        }
        if (psIdx == nodes.size()) continue;
        const auto& ps = nodes[psIdx];
        if (ps.type != "PixelShuffle" || ps.outputs.size() != 1) continue;
        if (ps.paramInt(1, 0) != 0) continue; // require mode == 0 (CRD)
        const int r = ps.paramInt(0, 1);
        if (r < 1 || r > 16) continue;
        const int r2 = r * r;
        const int oldNumOut = deconv.paramInt(0, 0);
        const int oldWs = deconv.paramInt(6, 0);
        const int biasTerm = deconv.paramInt(5, 0);
        if (oldNumOut <= 0 || oldWs <= 0 || oldNumOut % r2 != 0 || oldWs % oldNumOut != 0) continue;
        const int origOutC = oldNumOut / r2;
        if (protectedBlobs.count(ps.outputs[0])) continue;

        // Walk all transitive consumers of PixelShuffle through Split and 1x identity Interp.
        // Every leaf consumer must be a strictly validated axis-0 channel Crop.
        int maxEnd = 0;
        bool validCrops = true;
        int leafCount = 0;
        std::set<std::string> visited;
        std::function<void(const std::string&)> inspectBlob = [&](const std::string& b) {
            if (!validCrops) return;
            if (protectedBlobs.count(b)) { validCrops = false; return; }
            if (!visited.insert(b).second) return;
            bool foundAny = false;
            for (const auto& c : nodes) {
                if (c.dropped) continue;
                bool uses = false;
                for (const auto& inp : c.inputs) if (inp == b) uses = true;
                if (!uses) continue;
                foundAny = true;
                if (c.type == "Split" && c.inputs.size() == 1 && c.inputs[0] == b) {
                    for (const auto& o : c.outputs) inspectBlob(o);
                } else if (isIdentityInterp(c) && c.inputs[0] == b) {
                    inspectBlob(c.outputs[0]);
                } else {
                    int s = 0, e = 0;
                    if (!parseChannelCrop(c, s, e) || e > origOutC) {
                        validCrops = false;
                        return;
                    }
                    maxEnd = std::max(maxEnd, e);
                    leafCount++;
                }
            }
            if (!foundAny) validCrops = false;
        };
        inspectBlob(ps.outputs[0]);
        if (!validCrops || leafCount == 0 || maxEnd <= 0 || maxEnd >= origOutC) continue;

        const int newNumOut = maxEnd * r2;
        if (newNumOut <= 0 || newNumOut >= oldNumOut || newNumOut % 4 != 0) continue;
        const std::size_t perOut = std::size_t(oldWs / oldNumOut);
        const std::size_t newWs = checkedMul(std::size_t(newNumOut), perOut);
        if (newWs > std::size_t(std::numeric_limits<int>::max())) continue;

        // Slice Deconvolution's weight record (exact prefix [0 .. newNumOut) in ncnn [num_output, num_input, kh, kw] layout).
        const std::uint32_t tag = readU32(rawWeights, rawWeightsSize, deconv.binOffset);
        const std::size_t dataStart = checkedAdd(deconv.binOffset, 4u);
        std::size_t oldWeightBytes = 0;
        std::size_t newWeightBytes = 0;
        std::size_t copyBytes = 0;
        if (tag == kTagFp16 || tag == kTagBf16) {
            oldWeightBytes = align4(checkedMul(std::size_t(oldWs), 2u));
            copyBytes = checkedMul(newWs, 2u);
            newWeightBytes = align4(copyBytes);
        } else if (tag == kTagRawFp32 || tag == kTagLegacyFp32) {
            oldWeightBytes = checkedMul(std::size_t(oldWs), 4u);
            copyBytes = checkedMul(newWs, 4u);
            newWeightBytes = copyBytes;
        } else {
            continue;
        }
        const std::size_t oldBiasOffset = checkedAdd(dataStart, oldWeightBytes);
        const std::size_t newBiasBytes = biasTerm ? checkedMul(std::size_t(newNumOut), 4u) : 0u;
        const std::size_t oldBiasBytes = biasTerm ? checkedMul(std::size_t(oldNumOut), 4u) : 0u;
        if (checkedAdd(oldBiasOffset, oldBiasBytes) != checkedAdd(deconv.binOffset, deconv.binSize)) {
            throw std::runtime_error("deconv_trim_layout");
        }
        deconv.customBin.assign(checkedAdd(checkedAdd(4u, newWeightBytes), newBiasBytes), 0u);
        std::memcpy(deconv.customBin.data(), &tag, 4u);
        std::memcpy(deconv.customBin.data() + 4u, rawWeights + dataStart, copyBytes);
        if (biasTerm) {
            std::memcpy(deconv.customBin.data() + 4u + newWeightBytes, rawWeights + oldBiasOffset, newBiasBytes);
        }
        deconv.hasCustomBin = true;
        deconv.setParam(0, std::to_string(newNumOut));
        deconv.setParam(6, std::to_string(int(newWs)));
        weightsRewritten = true;
        trimmedChannels += std::size_t(oldNumOut - newNumOut);
    }
}

} // namespace

GraphOptResult optimizeGraph(const std::string& rawParam,
                             const std::uint8_t* rawWeights,
                             std::size_t rawWeightsSize,
                             const GraphOptConfig& config) {
    std::istringstream source(rawParam);
    source.imbue(std::locale::classic());
    int magic = 0, declaredLayers = 0, declaredBlobs = 0;
    if (!(source >> magic >> declaredLayers >> declaredBlobs) || magic != 7767517 ||
        declaredLayers <= 0 || declaredLayers > 1024 || declaredBlobs <= 0 || declaredBlobs > 8192) {
        throw std::runtime_error("graph_header");
    }
    std::string line;
    std::getline(source, line);
    std::vector<Node> nodes;
    nodes.reserve(std::size_t(declaredLayers));
    while (std::getline(source, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        Node n;
        int inCount = 0, outCount = 0;
        if (!(row >> n.type >> n.name >> inCount >> outCount) ||
            inCount < 0 || outCount < 0 || inCount > 32 || outCount > 32) {
            throw std::runtime_error("graph_shape");
        }
        std::string tok;
        for (int i = 0; i < inCount; ++i) {
            if (!(row >> tok)) throw std::runtime_error("graph_input");
            n.inputs.push_back(std::move(tok));
        }
        for (int i = 0; i < outCount; ++i) {
            if (!(row >> tok)) throw std::runtime_error("graph_output");
            n.outputs.push_back(std::move(tok));
        }
        while (row >> tok) {
            const auto eq = tok.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) throw std::runtime_error("graph_param");
            const int key = parseClassicInt(tok.substr(0, eq));
            if (n.findParam(key) != nullptr) throw std::runtime_error("graph_param_dup");
            n.params.emplace_back(key, tok.substr(eq + 1));
        }
        nodes.push_back(std::move(n));
    }
    if (int(nodes.size()) != declaredLayers) throw std::runtime_error("graph_layers");

    const bool needWeightStream = config.pruneUnusedTail || config.foldConvBeta;
    if (needWeightStream) {
        if (rawWeights == nullptr || rawWeightsSize == 0) throw std::runtime_error("weight_missing");
        parseWeightStream(nodes, rawWeights, rawWeightsSize);
    }

    GraphOptStats stats{};
    stats.inputLayers = nodes.size();
    bool weightsRewritten = false;

    std::set<std::string> protectedBlobs = {"in0", "in1", "in2"};
    if (config.pruneUnusedTail) {
        protectedBlobs.insert(config.flowBlob);
        protectedBlobs.insert(config.maskBlob);
    } else {
        protectedBlobs.insert("out0");
        protectedBlobs.insert(config.flowBlob);
        protectedBlobs.insert(config.maskBlob);
    }

    // Pass 1: PRUNE_UNUSED_TAIL (keep ancestors of manifest flowBlob & maskBlob).
    if (config.pruneUnusedTail) {
        const auto maps = buildMaps(nodes);
        std::set<std::size_t> keep;
        std::function<void(const std::string&)> visit = [&](const std::string& blob) {
            const auto found = maps.producer.find(blob);
            if (found == maps.producer.end()) throw std::runtime_error("graph_dependency");
            if (!keep.insert(found->second).second) return;
            for (const auto& inp : nodes[found->second].inputs) visit(inp);
        };
        visit(config.flowBlob);
        visit(config.maskBlob);
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (!keep.count(i)) {
                const auto& t = nodes[i].type;
                if (t != "Split" && t != "BinaryOp" && t != "Crop" && t != "rife.Warp" && t != "MemoryData") {
                    throw std::runtime_error("weighted_tail");
                }
                if (nodes[i].binSize > 0) weightsRewritten = true;
                nodes[i].dropped = true;
                stats.prunedTailLayers++;
            }
        }
        cleanupSplits(nodes, protectedBlobs, stats.prunedTailLayers);
    }

    // Pass 2: PRUNE_IDENTITY_OPS (fixed-point loop).
    if (config.pruneIdentityOps) {
        bool changed = true;
        while (changed) {
            changed = false;
            // 2a. 1x identity Interp.
            for (auto& n : nodes) {
                if (n.dropped || !isIdentityInterp(n) || protectedBlobs.count(n.outputs[0])) continue;
                aliasBlob(nodes, n.outputs[0], n.inputs[0]);
                n.dropped = true;
                stats.prunedIdentityLayers++;
                changed = true;
            }
            // 2b. Full-channel [0, 3) Crop on direct RGB inputs (in0/in1 or Splits thereof).
            std::set<std::string> rgbBlobs = {"in0", "in1"};
            bool grow = true;
            while (grow) {
                grow = false;
                for (const auto& n : nodes) {
                    if (!n.dropped && n.type == "Split" && n.inputs.size() == 1 && rgbBlobs.count(n.inputs[0])) {
                        for (const auto& o : n.outputs) {
                            if (rgbBlobs.insert(o).second) grow = true;
                        }
                    }
                }
            }
            for (auto& n : nodes) {
                if (n.dropped || n.type != "Crop" || n.inputs.size() != 1 || !rgbBlobs.count(n.inputs[0])) continue;
                if (protectedBlobs.count(n.outputs[0])) continue;
                int s = 0, e = 0;
                if (parseChannelCrop(n, s, e) && s == 0 && e == 3) {
                    aliasBlob(nodes, n.outputs[0], n.inputs[0]);
                    n.dropped = true;
                    stats.prunedIdentityLayers++;
                    changed = true;
                }
            }
            // 2c. Redundant timestep spatial broadcast: Crop(in0/in1, 0..1) -> Mul(0) -> Add(1) -> Mul(in2).
            std::set<std::string> timeBlobs = {"in2"};
            grow = true;
            while (grow) {
                grow = false;
                for (const auto& n : nodes) {
                    if (!n.dropped && n.type == "Split" && n.inputs.size() == 1 && timeBlobs.count(n.inputs[0])) {
                        for (const auto& o : n.outputs) {
                            if (timeBlobs.insert(o).second) grow = true;
                        }
                    }
                }
            }
            const auto maps = buildMaps(nodes);
            for (auto& mulIn2 : nodes) {
                if (mulIn2.dropped || mulIn2.type != "BinaryOp" || mulIn2.inputs.size() != 2 || mulIn2.outputs.size() != 1) continue;
                if (mulIn2.paramInt(0, 0) != 2 || mulIn2.paramInt(1, 0) != 0) continue;
                if (protectedBlobs.count(mulIn2.outputs[0])) continue;
                int timeIdx = -1;
                if (timeBlobs.count(mulIn2.inputs[1])) timeIdx = 1;
                else if (timeBlobs.count(mulIn2.inputs[0])) timeIdx = 0;
                if (timeIdx < 0) continue;
                const std::string& addBlob = mulIn2.inputs[1 - timeIdx];
                const std::string& timeSrc = mulIn2.inputs[timeIdx];
                const auto itAdd = maps.producer.find(addBlob);
                if (itAdd == maps.producer.end()) continue;
                auto& add1 = nodes[itAdd->second];
                if (add1.dropped || add1.type != "BinaryOp" || add1.inputs.size() != 1 || add1.outputs.size() != 1) continue;
                if (add1.paramInt(0, 0) != 0 || add1.paramInt(1, 0) != 1 || add1.paramFloat(2, 0.f) != 1.f) continue;
                if (maps.consumers.at(add1.outputs[0]) != 1 || protectedBlobs.count(add1.outputs[0])) continue;

                const auto itMul0 = maps.producer.find(add1.inputs[0]);
                if (itMul0 == maps.producer.end()) continue;
                auto& mul0 = nodes[itMul0->second];
                if (mul0.dropped || mul0.type != "BinaryOp" || mul0.inputs.size() != 1 || mul0.outputs.size() != 1) continue;
                if (mul0.paramInt(0, 0) != 2 || mul0.paramInt(1, 0) != 1 || mul0.paramFloat(2, 0.f) != 0.f) continue;
                if (maps.consumers.at(mul0.outputs[0]) != 1 || protectedBlobs.count(mul0.outputs[0])) continue;

                const auto itCrop = maps.producer.find(mul0.inputs[0]);
                if (itCrop == maps.producer.end()) continue;
                auto& crop = nodes[itCrop->second];
                if (crop.dropped || !rgbBlobs.count(crop.inputs.empty() ? std::string() : crop.inputs[0])) continue;
                int cs = 0, ce = 0;
                if (!parseChannelCrop(crop, cs, ce) || cs != 0 || ce != 1) continue;
                if (maps.consumers.at(crop.outputs[0]) != 1 || protectedBlobs.count(crop.outputs[0])) continue;

                aliasBlob(nodes, mulIn2.outputs[0], timeSrc);
                crop.dropped = true;
                mul0.dropped = true;
                add1.dropped = true;
                mulIn2.dropped = true;
                stats.prunedIdentityLayers += 4;
                changed = true;
            }
            const std::size_t beforeSplits = stats.prunedIdentityLayers;
            cleanupSplits(nodes, protectedBlobs, stats.prunedIdentityLayers);
            if (stats.prunedIdentityLayers != beforeSplits) changed = true;
        }
    }

    // Pass 3: PRUNE_UNUSED_TAIL structural Deconvolution -> PixelShuffle(mode=0) dead-channel trim.
    if (config.pruneUnusedTail) {
        trimDeadDeconvPixelShuffleHead(nodes, rawWeights, rawWeightsSize, protectedBlobs,
                                       weightsRewritten, stats.trimmedDeconvChannels);
    }

    // Pass 4: FOLD_CONV_BETA (fold 1x1xC MemoryData beta into preceding activationless Convolution).
    if (config.foldConvBeta) {
        auto maps = buildMaps(nodes);
        verifyTopologicalOrder(nodes, maps);
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            auto& mul = nodes[i];
            if (mul.dropped || mul.type != "BinaryOp" || mul.inputs.size() != 2 || mul.outputs.size() != 1) continue;
            if (mul.paramInt(0, 0) != 2 || mul.paramInt(1, 0) != 0) continue;

            std::size_t convIdx = nodes.size(), memIdx = nodes.size();
            for (int side = 0; side < 2; ++side) {
                const auto itA = maps.producer.find(mul.inputs[side]);
                const auto itB = maps.producer.find(mul.inputs[1 - side]);
                if (itA == maps.producer.end() || itB == maps.producer.end()) continue;
                if (nodes[itA->second].type == "Convolution" && nodes[itB->second].type == "MemoryData") {
                    convIdx = itA->second;
                    memIdx = itB->second;
                    break;
                }
            }
            if (convIdx == nodes.size() || memIdx == nodes.size()) continue;
            auto& conv = nodes[convIdx];
            auto& mem = nodes[memIdx];
            if (conv.dropped || mem.dropped || conv.hasCustomBin || conv.outputs.size() != 1 || mem.outputs.size() != 1) continue;
            if (protectedBlobs.count(conv.outputs[0])) continue;
            const auto convCons = maps.consumers.find(conv.outputs[0]);
            if (convCons == maps.consumers.end() || convCons->second != 1) continue;
            if (conv.paramInt(9, 0) != 0 || conv.paramInt(8, 0) != 0 || conv.paramInt(19, 0) != 0) continue;

            const int numOut = conv.paramInt(0, 0);
            const int ws = conv.paramInt(6, 0);
            const int biasTerm = conv.paramInt(5, 0);
            if (numOut <= 0 || ws <= 0 || ws % numOut != 0) continue;
            if (mem.paramInt(0, 0) != 1 || mem.paramInt(1, 0) != 1 || mem.paramInt(11, 0) != 0 ||
                mem.paramInt(2, 0) != numOut || mem.paramInt(21, 1) != 1) {
                continue;
            }
            if (mem.binSize != checkedMul(std::size_t(numOut), 4u)) throw std::runtime_error("beta_size");

            std::vector<float> beta(static_cast<std::size_t>(numOut));
            std::memcpy(beta.data(), rawWeights + mem.binOffset, mem.binSize);
            for (float v : beta) if (!std::isfinite(v)) throw std::runtime_error("beta_nonfinite");

            std::size_t o = conv.binOffset;
            const std::uint32_t tag = readU32(rawWeights, rawWeightsSize, o);
            o = checkedAdd(o, 4u);
            std::vector<float> weights(static_cast<std::size_t>(ws));
            if (tag == kTagFp16) {
                const std::size_t rawBytes = checkedMul(std::size_t(ws), 2u);
                if (align4(rawBytes) > rawWeightsSize - o) throw std::runtime_error("conv_weight_truncated");
                for (int k = 0; k < ws; ++k) {
                    std::uint16_t h = 0;
                    std::memcpy(&h, rawWeights + o + std::size_t(k) * 2u, 2u);
                    weights[std::size_t(k)] = f16ToF32(h);
                }
                o += align4(rawBytes);
            } else if (tag == kTagRawFp32 || tag == kTagLegacyFp32) {
                const std::size_t rawBytes = checkedMul(std::size_t(ws), 4u);
                if (rawBytes > rawWeightsSize - o) throw std::runtime_error("conv_weight_truncated");
                std::memcpy(weights.data(), rawWeights + o, rawBytes);
                o += rawBytes;
            } else {
                continue;
            }
            std::vector<float> bias(biasTerm ? std::size_t(numOut) : 0u);
            if (biasTerm) {
                const std::size_t bBytes = checkedMul(std::size_t(numOut), 4u);
                if (bBytes > rawWeightsSize - o) throw std::runtime_error("conv_bias_truncated");
                std::memcpy(bias.data(), rawWeights + o, bBytes);
                o += bBytes;
            }
            if (o != checkedAdd(conv.binOffset, conv.binSize)) throw std::runtime_error("conv_record_mismatch");

            const std::size_t perCh = std::size_t(ws / numOut);
            for (int c = 0; c < numOut; ++c) {
                const double scale = double(beta[std::size_t(c)]);
                for (std::size_t k = 0; k < perCh; ++k) {
                    const double folded = double(weights[std::size_t(c) * perCh + k]) * scale;
                    const float outVal = static_cast<float>(folded);
                    if (!std::isfinite(outVal)) throw std::runtime_error("folded_weight_nonfinite");
                    weights[std::size_t(c) * perCh + k] = outVal;
                }
                if (biasTerm) {
                    const double foldedB = double(bias[std::size_t(c)]) * scale;
                    const float outB = static_cast<float>(foldedB);
                    if (!std::isfinite(outB)) throw std::runtime_error("folded_bias_nonfinite");
                    bias[std::size_t(c)] = outB;
                }
            }

            const std::size_t wBytes = checkedMul(std::size_t(ws), 4u);
            const std::size_t bBytes = biasTerm ? checkedMul(std::size_t(numOut), 4u) : 0u;
            conv.customBin.resize(checkedAdd(checkedAdd(4u, wBytes), bBytes));
            std::memcpy(conv.customBin.data(), &kTagRawFp32, 4u);
            std::memcpy(conv.customBin.data() + 4u, weights.data(), wBytes);
            if (biasTerm) std::memcpy(conv.customBin.data() + 4u + wBytes, bias.data(), bBytes);
            conv.hasCustomBin = true;

            // Preserve Mul's output blob name (even if protected).
            maps.producer.erase(conv.outputs[0]);
            conv.outputs[0] = mul.outputs[0];
            maps.producer[conv.outputs[0]] = convIdx;
            mul.dropped = true;
            maps.consumers[mem.outputs[0]]--;
            if (maps.consumers[mem.outputs[0]] <= 0 && !protectedBlobs.count(mem.outputs[0])) {
                mem.dropped = true;
            }
            weightsRewritten = true;
            stats.foldedBetaBlocks++;
        }
    }

    // Pass 5: FUSE_ADD_LEAKY (topological single-consumer BinaryOp(Add) + ReLU(slope > 0)).
    if (config.fuseAddLeaky) {
        const auto maps = buildMaps(nodes);
        auto resolveSource = [&](std::string blob) -> const Node* {
            for (int hops = 0; hops < 64; ++hops) {
                const auto it = maps.producer.find(blob);
                if (it == maps.producer.end()) return nullptr;
                const auto& prod = nodes[it->second];
                if (prod.type == "Split" && prod.inputs.size() == 1) {
                    blob = prod.inputs[0];
                    continue;
                }
                return &prod;
            }
            return nullptr;
        };
        auto staticChannels = [&](const Node* node) -> int {
            if (!node) return -1;
            if (node->type == "Input" && node->outputs.size() == 1) {
                if (node->outputs[0] == "in2") return 1;
                if (node->outputs[0] == "in0" || node->outputs[0] == "in1") return 3;
            }
            int cs = 0, ce = 0;
            if (parseChannelCrop(*node, cs, ce) && ce > cs) return ce - cs;
            if (node->type == "Convolution" || node->type == "Deconvolution" ||
                node->type == "ConvolutionDepthWise" || node->type == "DeconvolutionDepthWise") {
                const int outCh = node->paramInt(0, 0);
                if (outCh > 0) return outCh;
            }
            return -1;
        };
        auto isBroadcastOperand = [&](const std::string& blob, const std::string& otherBlob) -> bool {
            const Node* src = resolveSource(blob);
            if (!src) return false;
            if (src->type == "MemoryData") return true;
            if (src->type == "Input" && src->outputs.size() == 1 && src->outputs[0] == "in2") return true;
            const int srcCh = staticChannels(src);
            const Node* other = resolveSource(otherBlob);
            const int otherCh = staticChannels(other);
            if (srcCh == 1) {
                if (otherCh == 1) return false;
                if (other != nullptr) return true;
            }
            if (srcCh > 0 && otherCh > 0 && srcCh != otherCh) return true;
            return false;
        };
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            auto& a = nodes[i];
            if (a.dropped || a.type != "BinaryOp" || a.inputs.size() != 2 || a.outputs.size() != 1) continue;
            if (protectedBlobs.count(a.outputs[0])) continue;
            const auto consIt = maps.consumers.find(a.outputs[0]);
            if (consIt == maps.consumers.end() || consIt->second != 1) continue;
            if (!(a.params.empty() || (a.params.size() == 1 && a.params[0].first == 0 && a.params[0].second == "0"))) continue;
            // rife.AddLeaky requires identical operand shapes/packing (no broadcasting).
            if (isBroadcastOperand(a.inputs[0], a.inputs[1]) || isBroadcastOperand(a.inputs[1], a.inputs[0])) continue;
            // Find the unique downstream consumer node. Because ReLU is unary and
            // consumes only a.outputs[0] (already ready at index i), placing the
            // fused node at index i preserves topological order for all downstream consumers.
            std::size_t consumerIdx = nodes.size();
            for (std::size_t j = i + 1; j < nodes.size(); ++j) {
                if (nodes[j].dropped) continue;
                for (const auto& inp : nodes[j].inputs) {
                    if (inp == a.outputs[0]) { consumerIdx = j; break; }
                }
                if (consumerIdx != nodes.size()) break;
            }
            if (consumerIdx >= nodes.size()) continue;
            auto& b = nodes[consumerIdx];
            if (b.type == "ReLU" && b.inputs.size() == 1 && b.outputs.size() == 1 && b.inputs[0] == a.outputs[0] &&
                b.params.size() == 1 && b.params[0].first == 0) {
                const float slope = parseClassicFloat(b.params[0].second);
                if (std::isfinite(slope) && slope > 0.f) {
                    a.type = "rife.AddLeaky";
                    a.name = b.name;
                    a.outputs[0] = b.outputs[0];
                    a.params = b.params;
                    b.dropped = true;
                    stats.fusedAddLeakyBlocks++;
                }
            }
        }
    }

    // Ensure no blob has >1 direct consumers so ncnn light_mode=true stays safe.
    if (config.pruneIdentityOps || config.pruneUnusedTail) {
        ensureLightModeSplits(nodes, protectedBlobs, stats.insertedSplits);
    }

    // Serialize final param & weight buffer.
    GraphOptResult result;
    std::ostringstream body;
    body.imbue(std::locale::classic());
    std::set<std::string> allBlobs;
    std::size_t keptLayers = 0;

    if (weightsRewritten) {
        std::size_t totalBytes = 0;
        for (const auto& n : nodes) {
            if (n.dropped) continue;
            totalBytes = checkedAdd(totalBytes, n.hasCustomBin ? n.customBin.size() : n.binSize);
        }
        if (totalBytes > config.maxWeightBytes) throw std::runtime_error("rewritten_weights_too_large");
        result.weights.reserve(totalBytes);
    }

    for (const auto& n : nodes) {
        if (n.dropped) continue;
        keptLayers++;
        body << n.type << ' ' << n.name << ' ' << n.inputs.size() << ' ' << n.outputs.size();
        for (const auto& inp : n.inputs) {
            body << ' ' << inp;
            allBlobs.insert(inp);
        }
        for (const auto& o : n.outputs) {
            body << ' ' << o;
            allBlobs.insert(o);
        }
        for (const auto& kv : n.params) {
            body << ' ' << kv.first << '=' << kv.second;
        }
        body << '\n';
        if (weightsRewritten) {
            if (n.hasCustomBin) {
                result.weights.insert(result.weights.end(), n.customBin.begin(), n.customBin.end());
            } else if (n.binSize > 0) {
                result.weights.insert(result.weights.end(), rawWeights + n.binOffset, rawWeights + n.binOffset + n.binSize);
            }
        }
    }

    if (keptLayers == 0 || keptLayers > 1024 || allBlobs.size() > 8192) throw std::runtime_error("rewritten_graph_bounds");
    result.param = "7767517\n" + std::to_string(keptLayers) + " " + std::to_string(allBlobs.size()) + "\n" + body.str();
    result.weightsRewritten = weightsRewritten;
    stats.outputLayers = keptLayers;
    result.stats = stats;
    return result;
}

} // namespace meguviz::rife::legacy
