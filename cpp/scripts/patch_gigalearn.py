#!/usr/bin/env python3
"""Apply minimal Linux GCC/C++20, headless-server, and custom-model/KL-guard patches to upstream ZealanL/GigaLearnCPP-Leak."""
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
        "GigaLearnCPP/src/private/GigaLearnCPP/Util/Models.h",
        "\t\tModel* MakeEmptyClone() {",
        "\t\tvirtual Model* MakeEmptyClone() {",
    ),
    (
        "GigaLearnCPP/src/public/GigaLearnCPP/Util/KeyPressDetector.cpp",
        "char GGL::KeyPressDetector::GetPressedChar() {\n\t// https://stackoverflow.com",
        "char GGL::KeyPressDetector::GetPressedChar() {\n\tif (!isatty(0)) { pause(); return 0; }\n\t// https://stackoverflow.com",
    ),
    (
        "GigaLearnCPP/src/public/GigaLearnCPP/PPO/PPOLearnerConfig.h",
        "\t\tfloat clipRange = 0.2f;",
        "\t\tfloat clipRange = 0.2f;\n\t\tfloat targetKL = 0.0f; // Early-stop remaining PPO epochs if mean KL exceeds this (0 = disabled)",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/PPO/PPOLearner.h",
        "\t\tstatic void MakeModels(",
        """\t\tusing CustomModelFactoryFn = std::function<bool(
\t\t\tbool makeCritic,
\t\t\tint obsSize, int numActions,
\t\t\tPartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
\t\t\ttorch::Device device,
\t\t\tModelSet& outModels
\t\t)>;
\t\tstatic CustomModelFactoryFn customModelFactory;

\t\tstatic void MakeModels(""",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/PPO/PPOLearner.cpp",
        "void GGL::PPOLearner::MakeModels(",
        """GGL::PPOLearner::CustomModelFactoryFn GGL::PPOLearner::customModelFactory = nullptr;

void GGL::PPOLearner::MakeModels(""",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/PPO/PPOLearner.cpp",
        "\tModelConfig fullPolicyConfig = policyConfig;",
        """\tif (customModelFactory && customModelFactory(makeCritic, obsSize, numActions, sharedHeadConfig, policyConfig, criticConfig, device, outModels))
\t\treturn;

\tModelConfig fullPolicyConfig = policyConfig;""",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/PPO/PPOLearner.cpp",
        """\t\t\tif (trainPolicy)
\t\t\t\tnn::utils::clip_grad_norm_(models["policy"]->parameters(), 0.5f);
\t\t\tif (trainCritic)
\t\t\t\tnn::utils::clip_grad_norm_(models["critic"]->parameters(), 0.5f);

\t\t\tif (trainSharedHead)
\t\t\t\tnn::utils::clip_grad_norm_(models["shared_head"]->parameters(), 0.5f);

\t\t\tmodels.StepOptims();""",
        """\t\t\tif (trainPolicy) {
\t\t\t\tnn::utils::clip_grad_norm_(models["policy"]->parameters(), 0.5f);
\t\t\t\tmodels["policy"]->StepOptim();
\t\t\t}
\t\t\tif (trainCritic) {
\t\t\t\tnn::utils::clip_grad_norm_(models["critic"]->parameters(), 0.5f);
\t\t\t\tmodels["critic"]->StepOptim();
\t\t\t}
\t\t\tif (trainSharedHead) {
\t\t\t\tnn::utils::clip_grad_norm_(models["shared_head"]->parameters(), 0.5f);
\t\t\t\tmodels["shared_head"]->StepOptim();
\t\t\t}""",
    ),
    (
        "GigaLearnCPP/src/private/GigaLearnCPP/PPO/PPOLearner.cpp",
        """\t// Compute magnitude of updates made to the policy and value estimator""",
        """\t\tif (trainPolicy && config.targetKL > 0.0f && avgDivergence.Get() > config.targetKL) {
\t\t\tbreak;
\t\t}
\t} // end-epoch-kl-guard-sentinel
\t// Compute magnitude of updates made to the policy and value estimator""",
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
        # Special handling for the KL guard which needs to sit INSIDE the epoch loop
        if "end-epoch-kl-guard-sentinel" in new:
            needle = "\t\t}\n\t}\n\n\t// Compute magnitude of updates made to the policy and value estimator"
            repl = (
                "\t\t}\n\n"
                "\t\tif (trainPolicy && config.targetKL > 0.0f && avgDivergence.Get() > config.targetKL)\n"
                "\t\t\tbreak;\n"
                "\t}\n\n"
                "\t// Compute magnitude of updates made to the policy and value estimator"
            )
            if "config.targetKL > 0.0f" in txt:
                print(f"[ok] {rel} (KL guard) already patched")
            elif needle in txt:
                p.write_text(txt.replace(needle, repl, 1), encoding="utf-8")
                print(f"[patched] {rel} (KL guard)")
                changed += 1
            else:
                print(f"[warn] {rel} KL guard needle not found")
            continue
        if new in txt:
            print(f"[ok] {rel} already patched")
        elif old in txt:
            p.write_text(txt.replace(old, new, 1), encoding="utf-8")
            print(f"[patched] {rel}")
            changed += 1
        else:
            print(f"[warn] {rel} pattern not found")
    print(f"Done ({changed} files modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
