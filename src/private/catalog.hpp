// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#pragma once
namespace meguviz::rife { inline constexpr const char* catalog_manifest = R"mgr({"distribution":"external research weights; not bundled in SDK/APK","geometry":{"flow_blob":"327","fullres_history_required":true,"mask_blob":"332","padding":32},"graph":{"file":"flownet.param","sha256":"724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c","size_bytes":16532},"input_encoding":"top-to-bottom RGB8 / 255","inputs":["in0","in1","in2"],"model_id":"rife-v4.6","output":"out0","reference_profile":"CPU FP32 full graph; not legacy Vulkan reduced-flow oracle","schema_version":1,"source_revision":"a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7","weights":{"file":"flownet.bin","sha256":"f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958","size_bytes":10614320}})mgr"; }
namespace meguviz::rife { inline constexpr const char* reference_options = "ncnn=7e36d25cb153092ba87a60530455c7376fedf452;provider=cpu;threads=1;flow_scale=1;fp16_packed=0;fp16_storage=0;fp16_arithmetic=0;bf16_storage=0;int8_inference=0;remaining_options=pinned_ncnn_defaults;guards=cpu_full_graph_finite;encoding=rgb8_top_down_div255"; }
