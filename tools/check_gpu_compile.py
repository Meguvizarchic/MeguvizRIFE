# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Compile-only check against the current Compute source SDK; no device run."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

project = Path(__file__).resolve().parents[1]
root = project.parent


def _ver_key(name):
    return tuple(int(part) if part.isdigit() else 0 for part in name.replace("-", ".").split("."))


def detect_sdk():
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            p = Path(os.environ[var])
            if p.is_dir():
                return p
    cands = [Path("/opt/android-sdk"), Path("/usr/local/lib/android/sdk"),
             Path.home() / "Android/Sdk", Path.home() / "Library/Android/sdk"]
    if os.environ.get("LOCALAPPDATA"):
        cands.append(Path(os.environ["LOCALAPPDATA"]) / "Android/Sdk")
    for cand in cands:
        if cand.is_dir():
            return cand
    return Path("/opt/android-sdk")


def detect_ndk(sdk, allow_env=True):
    if allow_env:
        for var in ("MEGUVIZ_NDK_ROOT", "ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
            if os.environ.get(var):
                p = Path(os.environ[var])
                if p.is_dir():
                    return p
    pinned = sdk / "ndk/30.0.16248370"
    if pinned.is_dir():
        return pinned
    ndks = sorted((p for p in (sdk / "ndk").glob("*") if p.is_dir()), key=lambda p: _ver_key(p.name)) if (sdk / "ndk").is_dir() else []
    return ndks[-1] if ndks else pinned


def detect_cmake(sdk):
    exe = "cmake.exe" if platform.system().lower() == "windows" else "cmake"
    pinned = sdk / "cmake/4.1.2/bin" / exe
    if pinned.is_file():
        return pinned
    found = shutil.which("cmake")
    return Path(found) if found else pinned


def llvm_prebuilt_tag(ndk):
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "windows-x86_64"
    if sys_name == "darwin":
        for tag in ("darwin-arm64", "darwin-x86_64"):
            if (ndk / "toolchains/llvm/prebuilt" / tag).is_dir():
                return tag
        return "darwin-x86_64"
    return "linux-x86_64"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sdk", type=Path)
parser.add_argument("--ndk", type=Path)
parser.add_argument("--cmake", type=Path)
parser.add_argument("--out-dir", type=Path)
args = parser.parse_args()
sdk = (args.sdk or detect_sdk()).resolve()
ndk = (args.ndk or detect_ndk(sdk, allow_env=(args.sdk is None))).resolve()
cmake = args.cmake or detect_cmake(sdk)
build = project / "build/android-arm64-api27"
out = args.out_dir.resolve() if args.out_dir else (project / "artifacts/implementation" / ("compile-" + str(time.time_ns())))
out.mkdir(parents=True, exist_ok=True)
records = []


def run(name, argv):
    result = subprocess.run(list(map(str, argv)), cwd=project, capture_output=True)
    (out / (name + ".stdout.log")).write_bytes(result.stdout)
    (out / (name + ".stderr.log")).write_bytes(result.stderr)
    records.append({"name": name, "argv": list(map(str, argv)), "exit_code": result.returncode})
    (out / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
    print(name, result.returncode, flush=True)
    if result.returncode:
        print(result.stderr.decode(errors="replace")[-12000:])
        raise SystemExit(result.returncode)


legacy = project / "src/backends/ncnn/legacy"
for source in legacy.rglob("*.comp"):
    run("embed-" + source.stem, [cmake, "-DSOURCE=" + str(source),
        "-DOUTPUT=" + str(build / "generated" / (source.name + ".hex.h")),
        "-P", legacy / "embed_shader.cmake"])
prebuilt = ndk / "toolchains/llvm/prebuilt" / llvm_prebuilt_tag(ndk)
exe_ext = ".exe" if platform.system().lower() == "windows" else ""
compiler = prebuilt / ("bin/clang++" + exe_ext)
includes = [project / "include", project / "src", build / "generated",
    root / "MeguvizCompute/include", root / "MeguvizCompute/private",
    root / "MeguvizCompute/build/install/android-arm64-api27/include/ncnn"]
for source in [project / "src/core/rife.cpp", project / "src/cli/main.cpp", legacy / "frame_engine.cpp", legacy / "add_leaky.cpp"]:
    run("syntax-" + source.stem, [compiler, "--target=aarch64-none-linux-android27", "--sysroot=" + str(prebuilt / "sysroot"),
        "-std=c++17", "-fsyntax-only", "-fexceptions", "-fno-rtti", "-DMGR_ENABLE_GROUPED_STATISTICS=1", "-Wall", "-Wextra"] +
        ["-I" + str(path) for path in includes] + [source])
print(out, flush=True)
