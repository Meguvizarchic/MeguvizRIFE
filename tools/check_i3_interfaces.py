# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Necessary I3 frontend/configuration checks; no model, GPU or benchmark run."""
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


def detect_sdk_tool(sdk, rel_dir, name):
    exe = name + (".exe" if platform.system().lower() == "windows" else "")
    pinned = sdk / rel_dir / exe
    if pinned.is_file():
        return pinned
    found = shutil.which(name)
    return Path(found) if found else pinned


def detect_javac():
    is_win = platform.system().lower() == "windows"
    exe = "javac.exe" if is_win else "javac"
    if os.environ.get("JAVA_HOME"):
        cand = Path(os.environ["JAVA_HOME"]) / "bin" / exe
        if cand.is_file():
            return cand
    found = shutil.which("javac")
    if found:
        return Path(found)
    if is_win:
        return Path(r"C:\Program Files\Android\Android Studio\jbr\bin\javac.exe")
    return None


def detect_android_jar(sdk):
    pinned = sdk / "platforms/android-37.2/android.jar"
    if pinned.is_file():
        return pinned
    jars = sorted((p for p in (sdk / "platforms").glob("android-*/android.jar") if p.is_file()),
                  key=lambda p: _ver_key(p.parent.name)) if (sdk / "platforms").is_dir() else []
    return jars[-1] if jars else pinned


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
parser.add_argument("--ninja", type=Path)
parser.add_argument("--javac", type=Path)
parser.add_argument("--out-dir", type=Path)
args = parser.parse_args()
sdk = (args.sdk or detect_sdk()).resolve()
ndk = (args.ndk or detect_ndk(sdk, allow_env=(args.sdk is None))).resolve()
cmake = args.cmake or detect_sdk_tool(sdk, "cmake/4.1.2/bin", "cmake")
ninja = args.ninja or detect_sdk_tool(sdk, "cmake/4.1.2/bin", "ninja")
javac = args.javac or detect_javac()
if not javac or not javac.is_file():
    raise SystemExit("javac not found; set JAVA_HOME or pass --javac")
out = args.out_dir.resolve() if args.out_dir else (project / "artifacts/implementation" / ("i3-interfaces-" + str(time.time_ns())))
out.mkdir(parents=True, exist_ok=True)
records = []


def run(name, argv, expected=0):
    p = subprocess.run(list(map(str, argv)), cwd=root, capture_output=True)
    (out / (name + ".stdout.log")).write_bytes(p.stdout)
    (out / (name + ".stderr.log")).write_bytes(p.stderr)
    records.append({"name": name, "argv": list(map(str, argv)), "exit_code": p.returncode,
                    "expected_exit_code": expected, "device_executed": False})
    (out / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
    print(name, p.returncode, flush=True)
    if p.returncode != expected:
        print(p.stdout.decode(errors="replace")[-4000:])
        print(p.stderr.decode(errors="replace")[-10000:])
        raise SystemExit(1)


manifest_v46 = (project / "models/catalog/rife46.manifest.json").read_text(encoding="utf-8")
manifest_v422 = (project / "models/catalog/rife422lite.manifest.json").read_text(encoding="utf-8")
m46 = json.loads(manifest_v46)
m422 = json.loads(manifest_v422)
(out / "model_catalog.h").write_text(
    '#pragma once\n'
    '#include <cstddef>\n'
    '#include <cstdint>\n'
    'inline constexpr const char* mgm_model_catalog = R"mgm(' + manifest_v46 + ')mgm";\n'
    'inline constexpr const char* mgm_model_catalog_rife422lite = R"mgm(' + manifest_v422 + ')mgm";\n'
    'inline constexpr bool mgm_rife422lite_compiled = true;\n'
    'struct MgmCatalogEntry {\n'
    '    const char* model_id;\n'
    '    const char* manifest_json;\n'
    '    uint64_t graph_size;\n'
    '    const char* graph_sha256;\n'
    '    uint64_t weights_size;\n'
    '    const char* weights_sha256;\n'
    '    bool supported;\n'
    '};\n'
    'inline constexpr MgmCatalogEntry mgm_model_catalogs[] = {\n'
    f'    {{"{m46["model_id"]}", mgm_model_catalog, {m46["graph"]["size_bytes"]}ULL, "{m46["graph"]["sha256"]}", '
    f'{m46["weights"]["size_bytes"]}ULL, "{m46["weights"]["sha256"]}", true}},\n'
    f'    {{"{m422["model_id"]}", mgm_model_catalog_rife422lite, {m422["graph"]["size_bytes"]}ULL, "{m422["graph"]["sha256"]}", '
    f'{m422["weights"]["size_bytes"]}ULL, "{m422["weights"]["sha256"]}", mgm_rife422lite_compiled}},\n'
    '};\n'
    'inline constexpr size_t mgm_model_catalog_count = sizeof(mgm_model_catalogs) / sizeof(mgm_model_catalogs[0]);\n',
    encoding="utf-8",
)
prebuilt = ndk / "toolchains/llvm/prebuilt" / llvm_prebuilt_tag(ndk)
exe_ext = ".exe" if platform.system().lower() == "windows" else ""
compiler = prebuilt / ("bin/clang++" + exe_ext)
for name, source in [("media-frame-jni", "distribution/android/frame_jni.cpp"),
                     ("media-cadence-core", "src/core/cadence.cpp"),
                     ("media-cadence-jni", "distribution/android/cadence_jni.cpp")]:
    run(name + "-syntax", [compiler, "--target=aarch64-none-linux-android27",
        "--sysroot=" + str(prebuilt / "sysroot"), "-std=c++17",
        "-fsyntax-only", "-fexceptions", "-Wall", "-Wextra", "-I" + str(out),
        "-I" + str(project / "include"), "-I" + str(root / "MeguvizCompute/include"),
        "-I" + str(root / "MeguvizMedia/include"), root / "MeguvizMedia" / source])
sources = sorted((root / "MeguvizMedia/bindings/android/src/main/java").rglob("*.java"))
run("media-api-javac", [javac, "-source", "8", "-target", "8", "-encoding", "UTF-8",
    "-classpath", detect_android_jar(sdk), "-d", out / "java"] + sources)

# Isolated CMake contract fixture. A target-only fake dependency never executes
# Compute or RIFE and does not stand in for an inference/provider success gate.
for label, actual, expected in [("matching", "a" * 64, 0), ("mismatch", "b" * 64, 1)]:
    case = out / label
    dep = case / "compute"
    rife = case / "rife"
    dep.mkdir(parents=True)
    rife.mkdir()
    (dep / "MeguvizComputeConfig.cmake").write_text('add_library(MeguvizCompute::backend_ncnn_sdk INTERFACE IMPORTED)\nset_property(TARGET MeguvizCompute::backend_ncnn_sdk PROPERTY INTERFACE_MGC_PRIVATE_SDK_FINGERPRINT "' + actual + '")\n')
    (dep / "MeguvizComputeConfigVersion.cmake").write_text('set(PACKAGE_VERSION "1.2.2")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n')
    template = (project / "cmake/MeguvizRIFEConfig.cmake.in").read_text()
    configured = template.replace("@PACKAGE_INIT@", "macro(check_required_components name)\nendmacro()").replace("@MGR_PRIVATE_FP@", "a" * 64)
    (rife / "MeguvizRIFEConfig.cmake").write_text(configured)
    (rife / "MeguvizRIFETargets.cmake").write_text('file(WRITE "${CMAKE_BINARY_DIR}/targets-loaded.txt" "loaded")\n')
    (case / "CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.31)\nproject(fingerprint_contract NONE)\nset(MeguvizCompute_DIR "' + dep.as_posix() + '")\nfind_package(MeguvizRIFE REQUIRED CONFIG PATHS "' + rife.as_posix() + '" NO_DEFAULT_PATH)\n')
    run("cmake-" + label, [cmake, "-S", case, "-B", case / "build", "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=" + str(ninja)], expected)
    assert (case / "build/targets-loaded.txt").exists() == (label == "matching")
print(out, flush=True)
