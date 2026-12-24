#!/usr/bin/env python3
"""Build a lightweight ad-hoc signed macOS menu bar bundle: HeyNote.app."""

from __future__ import annotations

from pathlib import Path
import plistlib
import shutil
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "HeyNote.app"
CONTENTS_DIR = APP_DIR / "Contents"
MACOS_DIR = CONTENTS_DIR / "MacOS"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python3"
LOG_PATH = Path.home() / "Library" / "Logs" / "hey-note.log"


SWIFT_LAUNCHER = r"""import Foundation
import Darwin

let projectRoot = "__PROJECT_ROOT__"
let pythonPath = "__PYTHON_PATH__"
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
let currentPath = ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin"
let homeBrew = "\(NSHomeDirectory())/.brew/bin"
let extraPath = "/opt/homebrew/bin:\(homeBrew):/usr/local/bin:" + currentPath
setenv("PATH", extraPath, 1)

let args: [UnsafeMutablePointer<CChar>?] = [
    strdup(pythonPath),
    strdup("-m"),
    strdup("hey_note.menubar"),
    nil
]
execv(pythonPath, args)
fputs("Failed to execv hey_note.menubar\n", stderr)
exit(1)
"""


def main() -> int:
    if not VENV_PYTHON.is_file():
        raise FileNotFoundError(f"Missing venv Python at {VENV_PYTHON}; run `uv sync` first.")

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
        .replace("__PYTHON_PATH__", str(VENV_PYTHON))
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
