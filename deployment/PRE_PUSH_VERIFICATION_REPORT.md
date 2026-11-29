# SmartWaste AI — Final Pre-Push Verification Report

**Verdict:** **NO-GO for immediate public GitHub push** (Code & clean-clone build/test checks **PASS**, blocked solely by unresolved licensing/notice decisions documented below).

**Git State:** Uncommitted & unpushed (`master` has 0 commits; `origin` configured to `https://github.com/Kanishkar008/SmartWaste-AI.git`).

---

## 1. Executive Summary

| Verification Gate | Status | Summary |
| --- | --- | --- |
| **Phase 1 — License & Notice Audit** | **BLOCKED (User Decision Needed)** | Upstream base models (`google/siglip2-base-patch16-224`, `introvoyz045/Trash-Net`) are `Apache-2.0`. RealWaste exhibits a license discrepancy (`CC BY-NC-SA 4.0` in source `README.md` vs. `CC BY 4.0` on UCI/MDPI). No root `LICENSE` or `THIRD_PARTY_NOTICES.md` exists yet. Detailed in [LICENSE_VERIFICATION_REPORT.md](LICENSE_VERIFICATION_REPORT.md). |
| **Phase 2A — Clean-Clone Python Install & `pytest`** | **PASS** | `pip install -r requirements-dev.txt` succeeded cleanly in an isolated venv (`Python 3.11.0`, `pytest 8.4.2`, `torch 2.15.0`, `transformers 5.24.1`, `fastapi 0.165.0`). After fixing 4 `.gitignore`-excluded artifact assumptions, clean-clone `pytest -v` achieved **65 passed, 2 skipped, 0 failed** (84.86s). |
| **Phase 2B — Clean-Clone Frontend Install, Test & Build** | **PASS** | `npm ci` (163 packages), `npm test` (`vitest`: **5 passed / 5**), and `npm run build` (`tsc --noEmit && vite build`: 28 modules built in 1.58s) all succeeded with exit code 0. |
| **Local Workspace Regression & Artifact Integrity** | **PASS** | Full local `pytest` suite passed (**66 passed, 1 skipped, 0 failed** in 181.11s). `best_five_class_head.pt` and `locked_thresholds.json` SHA-256 hashes remain byte-for-byte unchanged. |

---

## 2. Phase 1 — License Findings & Unresolved Questions

Full analysis is recorded in [LICENSE_VERIFICATION_REPORT.md](LICENSE_VERIFICATION_REPORT.md). Summary of findings:

1. **Base Models (`google/siglip2-base-patch16-224` & `introvoyz045/Trash-Net`):**
   - Both declare **Apache License 2.0** (`apache-2.0`) in their Hugging Face model cards (`introvoyz045/Trash-Net` was fine-tuned on `garythung/trashnet`, which carries an upstream **MIT** license).
   - SmartWaste AI downloads base weights dynamically from Hugging Face Hub rather than committing them to Git.
2. **Dataset (`UCI RealWaste`, Dataset 908 / *Information* 2023 `10.3390/info14120633`):**
   - **Discrepancy:** Local `realwaste-main/README.md` explicitly declares **`CC BY-NC-SA 4.0`** (NonCommercial, ShareAlike), while the UCI repository metadata and MDPI paper show **`CC BY 4.0`**.
   - **Conservative Treatment:** Until clarified with the authors (`Sam Single`, `Saeid Iranmanesh`, `Raad Raad`), `CC BY-NC-SA 4.0` governs RealWaste imagery (`data/realwaste/`, already excluded via `.gitignore`).
3. **Unresolved Pre-Push Licensing Decisions:**
   - **No blanket root `LICENSE` added:** Applying a single Apache-2.0/MIT `LICENSE` over the whole repository would misstate terms for RealWaste-derived assets.
   - **Dataset-derived artifacts currently in `.gitignore` track scope:**
     - `training/outputs/five_class_head/best_five_class_head.pt` (`0.39 MB`, trained on RealWaste features).
     - `evaluation/results/five_categories_audit_gallery.png`, `evaluation/results/misclassified_gallery.png`, and `evaluation/results/ood_detection/textile_error_gallery.png` (contain RealWaste photo thumbnails).
   - **Recommended resolution before first commit/push:**
     - Add a dual-scope `LICENSE` (e.g., `Apache-2.0` for original code only) + `THIRD_PARTY_NOTICES.md` clearly marking `best_five_class_head.pt` and the 3 photo gallery PNGs as `CC BY-NC-SA 4.0` (NonCommercial / Research only) — **OR** exclude the checkpoint/photo galleries from the Apache-2.0 public release unless/until RealWaste authors confirm `CC BY 4.0`.

---

## 3. Phase 2 — Clean-Clone Verification Results

### 3.1 Clean-Clone Setup

- Copied the `.gitignore`-filtered repository surface (without `data/realwaste/`, `training/cache/`, `training/pilot_cache/`, `node_modules/`, host-path-containing local files in `evaluation/results/`, or `.venv`) into an isolated temporary folder (`%LOCALAPPDATA%\Temp\smartwaste_clean_verify\repo`) paired with a fresh Python virtual environment (`%LOCALAPPDATA%\Temp\smartwaste_clean_verify\venv`).
- Note: Hugging Face model loading ran with `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` against the standard cache after dependency installation.

### 3.2 Initial Clean-Clone Failures Discovered & Clean Fixes Applied

The initial clean-clone `pytest -v` run exposed **4 failures** (all caused by test assertions assuming `.gitignore`-excluded local workspace artifacts were present):

1. `api/tests/test_api.py::test_production_app_with_real_siglip_and_five_class_checkpoint` (`FileNotFoundError` checking excluded `evaluation/results/ood_detection/locked_thresholds.json` SHA-256 after real FastAPI `/health` + `/predict` assertions had passed).
2. `test_five_class_inference.py::test_low_confidence_warning_and_existing_artifacts_unchanged` (`FileNotFoundError` checking excluded `evaluation/results/ood_detection/locked_thresholds.json` SHA-256).
3. `training/test_textile_dataset_schema.py::test_production_checkpoint_and_thresholds_remain_unmodified` (`AssertionError` on excluded `locked_thresholds.json.exists()`).
4. `evaluation/test_analyze_textile_ood.py::test_real_workspace_calibration_manifest_strict_disjointness` (`FileNotFoundError` resolving `data/realwaste/realwaste-main/RealWaste/Food Organics/Food Organics_1.jpg`).

**Clean Fixes Applied & Documented:**
- Updated [api/tests/test_api.py](../api/tests/test_api.py), [test_five_class_inference.py](../test_five_class_inference.py), and [training/test_textile_dataset_schema.py](../training/test_textile_dataset_schema.py) to always verify the release-included sanitized file [evaluation/results/release_sanitized/locked_thresholds.json](../evaluation/results/release_sanitized/locked_thresholds.json) (existence + locked `checkpoint.sha256`), while continuing to verify the original host `locked_thresholds.json` SHA-256 whenever present locally.
- Updated [evaluation/test_analyze_textile_ood.py](../evaluation/test_analyze_textile_ood.py) to decorate `test_real_workspace_calibration_manifest_strict_disjointness` with `@pytest.mark.skipif` when `data/realwaste/realwaste-main/RealWaste` is absent (explicitly documenting the clean-clone dataset exclusion).
- Updated clean-clone copy with these 4 fixed test files and repeated clean-clone `pytest -v`. **No dependencies were modified.**

### 3.3 Repeated Clean-Clone Python Verification (`PASS`)

- **Command:** `pip install -r requirements-dev.txt` -> exit code `0`
- **Command:** `pytest -v` (in isolated clean clone + fresh venv, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) -> exit code `0`
- **Results:** **65 passed, 2 skipped, 0 failed** (12 warnings, `84.86s`)
  - Skipped case 1: `test_model.py::test_cuda_inference_works_when_available` (CPU-only environment; CUDA not available).
  - Skipped case 2: `evaluation/test_analyze_textile_ood.py::test_real_workspace_calibration_manifest_strict_disjointness` (`data/realwaste/` excluded from public release `.gitignore`).

### 3.4 Clean-Clone Frontend Verification (`PASS`)

Inside `frontend/` of the isolated clean clone:
- **`npm ci`:** exit code `0` (installed 163 packages cleanly from `package-lock.json`).
- **`npm test` (`vitest run`):** exit code `0` — **Test Files: 1 passed (1), Tests: 5 passed (5)** (`src/App.test.tsx`).
- **`npm run build` (`tsc --noEmit && vite build`):** exit code `0` — TypeScript typecheck clean; 28 modules bundled into `dist/index.html`, `dist/assets/index-DVxJLSSB.css`, and `dist/assets/index-uC8QMIgU.js` in `1.58s`.

---

## 4. Local Regression & Artifact Integrity Verification (`PASS`)

Executed in the workspace after the final test edits:
- **Command:** `pytest test_model.py test_five_class_inference.py api/ evaluation/ training/ -v`
- **Results:** **66 passed, 1 skipped, 0 failed** (11 warnings, `181.11s`) — includes `test_real_workspace_calibration_manifest_strict_disjointness` passing against local RealWaste data; skipped only `test_cuda_inference_works_when_available`.
- **Protected Artifacts (Verified Unchanged via `certutil -hashfile`):**
  - `training\outputs\five_class_head\best_five_class_head.pt` SHA-256:
    `ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64`
  - `evaluation\results\ood_detection\locked_thresholds.json` SHA-256:
    `c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7`

---

## 5. Remaining Release Blockers Before First Commit & Push

1. **Missing `LICENSE` and `THIRD_PARTY_NOTICES.md`:** Add after deciding between Dual-Scope licensing (code `Apache-2.0`, checkpoint & galleries marked `CC BY-NC-SA 4.0`) vs. excluding `best_five_class_head.pt` and the 3 photo gallery PNGs from the Apache-2.0 public repo until RealWaste authors clarify `CC BY 4.0` vs. `CC BY-NC-SA 4.0`.
2. **README Update (after license decision):** Document the chosen license scope, dataset download instructions (`RealWaste`) for users who wish to re-run workspace dataset tests or retrain, and proper academic/model citations.
3. **Git Commit & Push Approval:** Currently 0 commits on `master`; awaiting user approval once licensing files are finalized.
