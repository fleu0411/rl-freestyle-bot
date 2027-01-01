#!/usr/bin/env python3
"""Apply minimal Linux GCC/C++20 and headless-server patches to upstream ZealanL/GigaLearnCPP-Leak."""
import sys
from pathlib import Path

PATCHES = [
    (
        "GigaLearnCPP/RLGymCPP/src/RLGymCPP/CommonValues.h",
        '#include "../Framework.h"',
        '#include "Framework.h"',
    ),
    (
        "GigaLearnCPP/RLGymCPP/src/RLGymCPP/EnvSet/EnvSet.h",
        '#include "../OBSBuilders/OBSBuilder.h"',
        '#include "../ObsBuilders/ObsBuilder.h"',
    ),
    (
        "GigaLearnCPP/src/public/GigaLearnCPP/Util/Timer.h",
        "std::chrono::high_resolution_clock::now()",
        "std::chrono::steady_clock::now()",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/Util/Models.h",
        "typename Model*",
        "Model*",
    ),
    (
        "GigaLearnCPP/src/public/GigaLearnCPP/Util/KeyPressDetector.cpp",
        "char GGL::KeyPressDetector::GetPressedChar() {\n\t// https://stackoverflow.com",
        "char GGL::KeyPressDetector::GetPressedChar() {\n\tif (!isatty(0)) { pause(); return 0; }\n\t// https://stackoverflow.com",
    ),
]


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: patch_gigalearn.py <path-to-GigaLearnCPP-Leak>")
        return 1
    root = Path(sys.argv[1])
    changed = 0
    for rel, old, new in PATCHES:
        p = root / rel
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        txt = p.read_text(encoding="utf-8")
        if old in txt:
            p.write_text(txt.replace(old, new), encoding="utf-8")
            print(f"[patched] {rel}")
            changed += 1
        else:
            print(f"[ok] {rel} already patched")
    print(f"Done ({changed} files modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
