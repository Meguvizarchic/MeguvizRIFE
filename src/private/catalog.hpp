// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#pragma once
#include <array>
#include <cstdint>
#include <cstring>

namespace meguviz::rife {

inline constexpr const char* catalog_manifest = R"mgr({"distribution":"external research weights; not bundled in SDK/APK","geometry":{"flow_blob":"327","fullres_history_required":true,"mask_blob":"332","padding":32},"graph":{"file":"flownet.param","sha256":"724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c","size_bytes":16532},"input_encoding":"top-to-bottom RGB8 / 255","inputs":["in0","in1","in2"],"model_id":"rife-v4.6","output":"out0","reference_profile":"CPU FP32 full graph; not legacy Vulkan reduced-flow oracle","schema_version":1,"source_revision":"a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7","weights":{"file":"flownet.bin","sha256":"f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958","size_bytes":10614320}})mgr";

inline constexpr const char* catalog_manifest_rife422lite = R"mgr({"distribution":"external research weights; not bundled in SDK/APK","geometry":{"flow_blob":"572","fullres_history_required":true,"mask_blob":"585","padding":32},"graph":{"file":"flownet.param","sha256":"091119e19a5891a5477de8f90b3c9e979baece5ee57c27d4e4138a6cc2552cc3","size_bytes":28965},"input_encoding":"top-to-bottom RGB8 / 255","inputs":["in0","in1","in2"],"model_id":"rife-v4.22-lite","output":"out0","reference_profile":"CPU FP32 full graph; not legacy Vulkan reduced-flow oracle","schema_version":1,"source_revision":"ad851b02847f180dc63b0c04dc1ac381196f7736","weights":{"file":"flownet.bin","sha256":"792da5d62937199886bf8bb781ab8e0eddf663854d57e4a43cd7b32e4e81b29b","size_bytes":9759728}})mgr";

inline constexpr const char* reference_options = "ncnn=7e36d25cb153092ba87a60530455c7376fedf452;provider=cpu;threads=1;flow_scale=1;fp16_packed=0;fp16_storage=0;fp16_arithmetic=0;bf16_storage=0;int8_inference=0;remaining_options=pinned_ncnn_defaults;guards=cpu_full_graph_finite;encoding=rgb8_top_down_div255";

struct CatalogEntry {
    const char* model_id;
    const char* manifest_json;
    const char* flow_blob;
    const char* mask_blob;
    int padding;
    const char* graph_file;
    const char* graph_sha256;
    std::uint64_t graph_size;
    const char* weights_file;
    const char* weights_sha256;
    std::uint64_t weights_size;
};

inline constexpr std::array<CatalogEntry, 2> catalog_entries = {{
    {
        "rife-v4.6",
        catalog_manifest,
        "327",
        "332",
        32,
        "flownet.param",
        "724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c",
        16532u,
        "flownet.bin",
        "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958",
        10614320u,
    },
    {
        "rife-v4.22-lite",
        catalog_manifest_rife422lite,
        "572",
        "585",
        32,
        "flownet.param",
        "091119e19a5891a5477de8f90b3c9e979baece5ee57c27d4e4138a6cc2552cc3",
        28965u,
        "flownet.bin",
        "792da5d62937199886bf8bb781ab8e0eddf663854d57e4a43cd7b32e4e81b29b",
        9759728u,
    },
}};

inline const CatalogEntry* find_catalog_by_model_id(const char* model_id) noexcept {
    if (!model_id) return nullptr;
    for (const auto& entry : catalog_entries) {
        if (std::strcmp(entry.model_id, model_id) == 0) return &entry;
    }
    return nullptr;
}

inline const CatalogEntry* find_catalog_by_graph_sha256(const char* sha256) noexcept {
    if (!sha256) return nullptr;
    for (const auto& entry : catalog_entries) {
        if (std::strcmp(entry.graph_sha256, sha256) == 0) return &entry;
    }
    return nullptr;
}

} // namespace meguviz::rife
