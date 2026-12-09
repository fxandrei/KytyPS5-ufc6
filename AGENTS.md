# Kyty / UFC 6 development continuity

- Continue the existing investigation; do not restart the project analysis.
- Read `HANDOFF_CURRENT.txt` and `docs/ufc6-rendering-investigation.md` first. The detailed local history, test matrix, logs and captures are in `D:\Projects\kyty-dev\handoff\2026-11-13\HANDOFF.txt` and `investigation.json`. Later dates in that directory are continuations of the same investigation.
- Inspect `git status`, HEAD and the current diff before editing. Preserve user uploads and existing work. The uploaded UFC build/patch directories and the architecture guide are user files.
- Put new build artifacts, captures, downloads and TEMP/TMP on **D:**. Use the existing `_Build/diagnostics/upstream-20261107` helpers; they enforce C: >= 5 GiB and D: >= 10 GiB before starting another task. Windows/driver dumps may still use C:; monitor free space. Do not perform broad cleanup of user/system files.
- Preserve facts, hypotheses, failed attempts and unverified limitations separately. Record executable SHA, source revision/diff, cache provenance, settings, phase and evidence for live controls.
- A functional CTest pass is not proof of a clean Vulkan validation run. Existing full-suite validation caveats are documented. Validate affected isolated GPU cases separately.
- Do not claim an FPS improvement from validation, shader compilation, diagnostic logging or a visibly corrupted frame. Round-clock mode is Accelerated; it is not a wall-clock physics measurement.
- Do not re-run rejected memo/speculation/batching experiments without new evidence. Prior performance attribution and the user's architecture guide are linked in the handoff.
- Update the repository summary and detailed local handoff after significant milestones, including work left in the working tree. Do not deploy an experimental emulator or push changes unless authorized for that action.

## Models and technical references

- Prefer GPT-6.2-Astra Extra High for deep analysis, cross-module debugging, architecture, reverse engineering, complex optimization and final audits. Prefer Astra High for reviews, hypothesis validation and regression analysis.
- Prefer GPT-6.2-Sol High for focused implementation and debugging under an established plan. Prefer Sol Medium for small edits and routine verification.
- Review complexity, affected subsystems and regression risk before a substantial phase. Ask the user to switch only when the current model or effort is insufficient. Give the exact model and effort, the reason and whether the switch is needed now or for a later phase.
- Establish the evidence and validate the hypothesis before implementing. Verify correctness and benchmark the change under reproducible conditions before choosing the next bottleneck. Keep the latest evidence, tests, open questions and next task in the handoff.
- Include [RyGT](https://github.com/RyGT-Team/RyGT) and its renderer as technical references where relevant. Record the reviewed revisions and verify applicability to the PS5 path before adapting anything.
