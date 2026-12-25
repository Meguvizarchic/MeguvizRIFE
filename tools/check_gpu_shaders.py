# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Compile RIFE's raw GPU resource kernels with the pinned host ShaderTools."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

project = Path(__file__).resolve().parents[1]


def detect_mgst():
    if os.environ.get("MGST_EXE"):
        p = Path(os.environ["MGST_EXE"])
        if p.is_file():
            return p
    found = shutil.which("mgst")
    if found:
        return Path(found)
    exe = "mgst.exe" if platform.system().lower() == "windows" else "mgst"
    for rel in ("build/host-linux-release/bin", "build/host-windows-release/bin", "build/host/bin", "build/bin"):
        cand = project.parent / "MeguvizShaderTools" / rel / exe
        if cand.is_file():
            return cand
    return project.parent / "MeguvizShaderTools/build/host-linux-release/bin" / exe


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mgst", type=Path, default=detect_mgst())
parser.add_argument("--out-dir", type=Path)
args = parser.parse_args()
tool = args.mgst.resolve()
out = args.out_dir.resolve() if args.out_dir else (project / "artifacts/implementation" / ("shaders-" + str(time.time_ns())))
out.mkdir(parents=True, exist_ok=True)
version = subprocess.run([str(tool), "--version-json"], capture_output=True, check=True)
(out / "tool-version.json").write_bytes(version.stdout)
parsed_ver = json.loads(version.stdout)
lock = parsed_ver.get("result", parsed_ver)["toolchain_lock_hash"]
records = []
local_sizes = {
    "frame_gpu_unpack": (64, 1, 1),
    "frame_gpu_image_read": (64, 1, 1),
    "frame_gpu_statistics": (8, 8, 1),
    "frame_gpu_statistics_grouped": (8, 8, 1),
    "frame_gpu_patch": (64, 1, 1),
    "frame_gpu_image_write": (8, 8, 1),
}
sources = []
for source in sorted((project / "src/backends/ncnn/legacy").glob("frame_gpu_*.comp")):
    text = source.read_text(encoding="utf-8")
    if source.stem in local_sizes and "local_size_x" not in text:
        lx, ly, lz = local_sizes[source.stem]
        pos = text.find("layout")
        if pos == -1:
            raise RuntimeError(f"Missing layout declaration in {source}")
        text = text[:pos] + f"layout(local_size_x={lx},local_size_y={ly},local_size_z={lz}) in;\n" + text[pos:]
    sources.append((source, source.stem, text.encode("utf-8"), {}))
add = project / "src/backends/ncnn/legacy/frame_add_leaky.comp"
for pack in [0, 1]:
    for precision, options in [("fp32", {}), ("fp16", {"use_fp16_storage": True, "use_fp16_arithmetic": True, "use_fp16_packed": True}),
                              ("packed", {"use_fp16_storage": False, "use_fp16_arithmetic": False, "use_fp16_packed": True})]:
        text = add.read_text(encoding="utf-8").replace("#version 450", "#version 450\n#define MGR_PACK4 " + str(pack))
        if "local_size_x" not in text:
            pos = text.find("layout")
            if pos == -1:
                raise RuntimeError(f"Missing layout declaration in {add}")
            text = text[:pos] + "layout(local_size_x=64,local_size_y=1,local_size_z=1) in;\n" + text[pos:]
        sources.append((add, add.stem + "-pack" + str(4 if pack else 1) + "-" + precision, text.encode("utf-8"), options))
for source, name, payload, options in sources:
    case = out / name
    if case.exists():
        raise SystemExit(f"Immutable shader output already exists: {case}; pass a fresh --out-dir")
    case.mkdir()
    (case / "shader.comp").write_bytes(payload)
    request = {"schema_version": 1, "logical_shader_id": "rife/" + source.stem,
        "owner": {"repository": "MeguvizRIFE", "revision": "working-tree"},
        "source": {"path": "shader.comp", "sha256": hashlib.sha256(payload).hexdigest()},
        "includes": [], "profile_id": "ncnn-compat", "profile_version": "20261020",
        "entry_point": "main", "target_env": "vulkan1.0", "effective_options": options,
        "numeric_profile": "rgb8-exact-integer-summary", "toolchain_lock_hash": lock,
        "required_flags": [], "optimization_passes": [], "resource_recipe": "ncnn-20261020",
        "ncnn_revision": "7e36d25cb153092ba87a60530455c7376fedf452",
        "target_facts": {"provenance": "synthetic", "maintenance4_enabled": False,
            "support_fp16_storage": bool(options.get("use_fp16_storage")), "shader_int64": False, "shader_int16": False,
            "moltenvk": False, "device_defines": []}}
    (case / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    p = subprocess.run([str(tool), "compile", "--request", str(case / "request.json"), "--out-dir", str(case / "compiled")], capture_output=True)
    (case / "stdout.json").write_bytes(p.stdout)
    (case / "stderr.log").write_bytes(p.stderr)
    records.append({"shader": name, "sha256": hashlib.sha256(payload).hexdigest(), "exit_code": p.returncode})
    print(name, p.returncode, p.stdout.decode(errors="replace")[-1800:] if p.returncode else "", flush=True)
(out / "summary.json").write_text(json.dumps({"scope": "host shader compilation/ABI only; no GPU numerical qualification", "records": records}, indent=2) + "\n")
print(out, flush=True)
raise SystemExit(any(item["exit_code"] for item in records))
