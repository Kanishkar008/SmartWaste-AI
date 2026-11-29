# SmartWaste AI — Phase 6, Step 2 Final Regression Verification Report

> **Verification Scope:** Complete repository regression check following implementation of the separate five-class inference module (`utils/five_class_prediction.py` and `test_five_class_inference.py`).  
> **Modification Policy:** Zero edits to source code, trained checkpoints, locked OOD thresholds, evaluation artifacts, or existing test suites.

---

## 1. Execution Summary

- **Command Executed:**
  ```bash
  pytest test_model.py test_five_class_inference.py training/ evaluation/ -v
  ```
  *(Executed on CPU-only host with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` reusing local Hugging Face Hub cache.)*
- **Total Collected:** `56` tests
- **Passed:** **`55`**
- **Failed:** **`0`**
- **Skipped:** **`1`** (`test_model.py::test_cuda_inference_works_when_available` — expected skip on CPU-only host with no CUDA device)
- **Duration:** `113.07s` (`0:01:53`)

---

## 2. Suite-by-Suite Breakdown

| Test Suite / Scope | Passed | Failed | Skipped | Notes |
| --- | ---: | ---: | ---: | --- |
| [test_model.py](../test_model.py) (Phase 1 6-class suite) | `9` | `0` | `1` | Unchanged; CUDA test skipped cleanly (`CUDA is not available on this machine.`) |
| [test_five_class_inference.py](../test_five_class_inference.py) (Phase 6 Step 2 5-class suite) | `7` | `0` | `0` | Strict checkpoint validation, CPU inference, `(1, 5)` shape & softmax sum `~1.0`, error handling |
| `training/` (`5` test modules) | `17` | `0` | `0` | Classifier head (`3`), feature extraction (`5`), textile dataset schema (`5`), head training (`2`), cache verification (`2`) |
| `evaluation/` (`9` test modules) | `22` | `0` | `0` | Error analysis (`3`), textile OOD (`3`), mapping audit (`1`), corrected baseline (`3`), evaluate (`4`), final test (`2`), OOD audit (`2`), OOD calibration (`3`), readiness audit (`1`) |
| **Total (`56` items)** | **`55`** | **`0`** | **`1`** | **Zero regressions observed** |

*(Pytest emitted 11 existing `DeprecationWarning` notices from Pillow's `Image.Image.getdata` inside `training/test_feature_extraction.py`, plus the standard `pytest_asyncio` loop-scope startup notice.)*

---

## 3. Integrity & Artifact Invariance Verification

Verified directly via SHA-256 digest inspection after the complete test run:

| Artifact | Verified SHA-256 | Status |
| --- | --- | --- |
| [best_five_class_head.pt](../training/outputs/five_class_head/best_five_class_head.pt) | `ba1e59f30465d8b183f1e4a3cefba94360d0ecf8f654efc746930e2e4145ad64` | **Matches exact expected digest (unchanged)** |
| [locked_thresholds.json](../evaluation/results/ood_detection/locked_thresholds.json) | `c4351425e1dfe8cd76ac67bdcc3fda3a8c2f5e35423a62210c8bb657c000f1c7` | **Unchanged** |
| [test_model.py](../test_model.py) | `c3fbc1f6d0735105c04a874ad7f02cac479b52f8d65aa2b3f33b03c8977957c0` | **Unchanged** |
| [main.py](../main.py) | `e14729d2ad6be089ab31493d4ba94a8f33162298c4793427154db14e52860646` | **Unchanged** |
| [model.py](../model.py) | `129591a7e4200d729f9fc2ca78b05f43f52cb59a7b90a7df821686c252ce6cd3` | **Unchanged** |
| [config.py](../config.py) | `0daf792c1b5b3cd338b305f02b51dbfa3a24f526b12a422ebe27b6fd280da060` | **Unchanged** |
| [utils/preprocessing.py](../utils/preprocessing.py) | `3eb88bb9b65066b39e8d7a51aebadae3bc04cd00d725f9ca159fa8f3e1748982` | **Unchanged** |
| [utils/prediction.py](../utils/prediction.py) | `be9ddac7949de2c3ea5e2e6550358e4bfa99c4daacd148040bd66730abd44254` | **Unchanged** |

---

## 4. Conclusion

The separate five-class inference pipeline passes all 7 dedicated tests while preserving all Phase 1 six-class tests (`9 passed, 1 CUDA-skipped`), all training tests (`17 passed`), all evaluation tests (`22 passed`), and exact cryptographic invariance of the trained checkpoint and locked OOD thresholds.
