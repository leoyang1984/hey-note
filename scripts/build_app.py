#!/usr/bin/env python3
"""Build a lightweight ad-hoc signed macOS menu bar bundle: HeyNote.app.

Embeds libpython in-process via dlopen so macOS LaunchServices and MenuBarAgent
preserve HeyNote.app's real bundle identity (required for NSStatusItem visibility).
"""

from __future__ import annotations

from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "HeyNote.app"
CONTENTS_DIR = APP_DIR / "Contents"
MACOS_DIR = CONTENTS_DIR / "MacOS"
BIN_DIR = PROJECT_ROOT / "bin"
AUDIO_BRIDGE_SRC = PROJECT_ROOT / "scripts" / "audio_bridge.swift"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python3"
LOG_PATH = Path.home() / "Library" / "Logs" / "hey-note.log"


SWIFT_LAUNCHER = r"""import Foundation
import Darwin

let projectRoot = "__PROJECT_ROOT__"
let pythonHome = "__PYTHON_HOME__"
let libPythonPath = "__LIB_PYTHON_PATH__"
let venvPython = "__VENV_PYTHON__"
let sitePackages = "__SITE_PACKAGES__"
let srcDir = "__SRC_DIR__"
let logPath = "__LOG_PATH__"

let fileManager = FileManager.default
fileManager.changeCurrentDirectoryPath(projectRoot)

let logURL = URL(fileURLWithPath: logPath)
let logDir = logURL.deletingLastPathComponent()
try? fileManager.createDirectory(at: logDir, withIntermediateDirectories: true)
if !fileManager.fileExists(atPath: logPath) {
    fileManager.createFile(atPath: logPath, contents: nil)
}

let fd = open(logPath, O_WRONLY | O_CREAT | O_APPEND, 0o644)
if fd >= 0 {
    dup2(fd, STDOUT_FILENO)
    dup2(fd, STDERR_FILENO)
    close(fd)
}

setenv("PYTHONUNBUFFERED", "1", 1)
setenv("PYTHONHOME", pythonHome, 1)
let homeBrew = "\(NSHomeDirectory())/.brew/bin"
let currentPath = ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin"
let extraPath = "/opt/homebrew/bin:\(homeBrew):/usr/local/bin:" + currentPath
setenv("PATH", extraPath, 1)

guard let handle = dlopen(libPythonPath, RTLD_NOW | RTLD_GLOBAL) else {
    let msg = String(cString: dlerror())
    fputs("[Launcher] dlopen failed: \(msg)\n", stderr)
    exit(1)
}

typealias PyInitializeFn = @convention(c) () -> Void
typealias PyRunSimpleStringFn = @convention(c) (UnsafePointer<CChar>) -> Int32
typealias PyFinalizeFn = @convention(c) () -> Void

guard let initSym = dlsym(handle, "Py_Initialize"),
      let runSym = dlsym(handle, "PyRun_SimpleString") else {
    fputs("[Launcher] Missing Python C API symbols\n", stderr)
    exit(1)
}

let pyInitialize = unsafeBitCast(initSym, to: PyInitializeFn.self)
let pyRunSimpleString = unsafeBitCast(runSym, to: PyRunSimpleStringFn.self)

pyInitialize()

func pyEsc(_ s: String) -> String {
    return s.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
}

let bootstrap =
    "import sys, os\n" +
    "sys.path[:0] = [\"" + pyEsc(srcDir) + "\", \"" + pyEsc(sitePackages) + "\"]\n" +
    "sys.argv = [\"hey-note\"]\n" +
    "sys.executable = \"" + pyEsc(venvPython) + "\"\n" +
    "from hey_note.menubar import main\n" +
    "main()\n"

let rc = bootstrap.withCString { pyRunSimpleString($0) }
if let finSym = dlsym(handle, "Py_Finalize") {
    let pyFinalize = unsafeBitCast(finSym, to: PyFinalizeFn.self)
    pyFinalize()
}
exit(rc)
"""


def main() -> int:
    if not VENV_PYTHON.is_file():
        raise FileNotFoundError(f"Missing venv Python at {VENV_PYTHON}; run `uv sync` first.")

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    python_home = Path(sys.base_prefix)
    libpython_path = python_home / "lib" / f"libpython{ver}.dylib"
    site_packages = PROJECT_ROOT / ".venv" / "lib" / f"python{ver}" / "site-packages"
    src_dir = PROJECT_ROOT / "src"

    if not libpython_path.is_file():
        raise FileNotFoundError(f"Missing libpython dylib at {libpython_path}")
    if not site_packages.is_dir():
        raise FileNotFoundError(f"Missing venv site-packages at {site_packages}")

    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)

    MACOS_DIR.mkdir(parents=True, exist_ok=True)

    info = {
        "CFBundleDevelopmentRegion": "zh_CN",
        "CFBundleDisplayName": "Hey Note",
        "CFBundleExecutable": "HeyNote",
        "CFBundleIdentifier": "com.local.heynote",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "Hey Note",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "0.1.0",
        "CFBundleVersion": "1",
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": "Hey Note 需要麦克风权限来监听唤醒词 hey note、进行本地语音识别与语音输入。",
        "NSAppleEventsUsageDescription": "Hey Note 需要辅助权限来启动本机应用和向当前输入框粘贴文字。",
    }
    with (CONTENTS_DIR / "Info.plist").open("wb") as f:
        plistlib.dump(info, f)

    swift_src = (
        SWIFT_LAUNCHER.replace("__PROJECT_ROOT__", str(PROJECT_ROOT))
        .replace("__PYTHON_HOME__", str(python_home))
        .replace("__LIB_PYTHON_PATH__", str(libpython_path))
        .replace("__VENV_PYTHON__", str(VENV_PYTHON))
        .replace("__SITE_PACKAGES__", str(site_packages))
        .replace("__SRC_DIR__", str(src_dir))
        .replace("__LOG_PATH__", str(LOG_PATH))
    )
    tmp_swift = PROJECT_ROOT / ".tmp_launcher.swift"
    tmp_swift.write_text(swift_src, encoding="utf-8")
    bin_path = MACOS_DIR / "HeyNote"
    try:
        subprocess.run(
            ["/usr/bin/swiftc", "-O", "-o", str(bin_path), str(tmp_swift)],
            check=True,
        )
    finally:
        tmp_swift.unlink(missing_ok=True)

    # Build native hardware-AEC audio bridge (VoiceProcessingIO) into bin/ and HeyNote.app
    if AUDIO_BRIDGE_SRC.is_file():
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        bridge_bin = BIN_DIR / "HeyNoteAudioBridge"
        app_bridge_bin = MACOS_DIR / "HeyNoteAudioBridge"
        subprocess.run(
            [
                "/usr/bin/swiftc",
                "-O",
                "-framework",
                "AVFoundation",
                "-framework",
                "Foundation",
                "-o",
                str(bridge_bin),
                str(AUDIO_BRIDGE_SRC),
            ],
            check=True,
        )
        shutil.copy2(bridge_bin, app_bridge_bin)
        print(f"Built audio bridge: {bridge_bin}")

    subprocess.run(
        ["codesign", "--force", "--deep", "--sign", "-", str(APP_DIR)],
        check=True,
    )
    subprocess.run(
        ["codesign", "--verify", "--verbose=1", str(APP_DIR)],
        check=True,
    )
    print(f"Built & verified: {APP_DIR}")
    print(f"Logs will write to: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
