// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace meguviz::rife::legacy {

struct GraphOptConfig {
    std::string flowBlob = "327";
    std::string maskBlob = "332";
    bool pruneUnusedTail = false;
    // Requires callers to feed in2 already sized (W, H, 1) matching in0/in1.
    bool pruneIdentityOps = false;
    bool foldConvBeta = false;
    bool fuseAddLeaky = false;
    std::size_t maxWeightBytes = 32u * 1024u * 1024u;
};

struct GraphOptStats {
    std::size_t inputLayers = 0;
    std::size_t outputLayers = 0;
    std::size_t prunedTailLayers = 0;
    std::size_t prunedIdentityLayers = 0;
    std::size_t trimmedDeconvChannels = 0;
    std::size_t foldedBetaBlocks = 0;
    std::size_t fusedAddLeakyBlocks = 0;
    std::size_t insertedSplits = 0;
};

struct GraphOptResult {
    std::string param;
    std::vector<std::uint8_t> weights;
    bool weightsRewritten = false;
    GraphOptStats stats{};
};

// Rewrites an ncnn param text and weight buffer in memory using a unified
// node + per-node weight-record IR. Throws std::runtime_error on malformed
// graphs, truncated/corrupt weight streams, non-finite values, or invariant
// violations so callers fail closed without loading partial graphs.
GraphOptResult optimizeGraph(const std::string& rawParam,
                             const std::uint8_t* rawWeights,
                             std::size_t rawWeightsSize,
                             const GraphOptConfig& config);

} // namespace meguviz::rife::legacy
