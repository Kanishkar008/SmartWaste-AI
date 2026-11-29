# SmartWaste AI — Phase 1 License Verification Report

> **Status:** Complete (no root `LICENSE` invented or written automatically).  
> **Key Finding:** Upstream base models (`google/siglip2-base-patch16-224` and `introvoyz045/Trash-Net`) are declared **Apache-2.0**, whereas the **RealWaste** dataset exhibits a license discrepancy between the authors' source archive README (**`CC BY-NC-SA 4.0`**) and UCI ML Repository metadata (**`CC BY 4.0`**). Blanket open-commercial licensing cannot be assumed until resolved.

---

## 1. Inspected Sources & Official Licensing Terms

| Asset | Official Sources Inspected | Declared License | Key Findings & Uncertainty |
| --- | --- | --- | --- |
| **`google/siglip2-base-patch16-224`** | Hugging Face Model Card (`HfApi().model_info` + `README.md` YAML tag) | **Apache License 2.0** (`apache-2.0`) | Permissive license allowing use, modification, and redistribution with attribution, license text retention, and notice of changes. Pretrained on WebLI. No standalone `LICENSE` text file is committed in the HF repo; declared via model card metadata. |
| **`introvoyz045/Trash-Net`** | Hugging Face Model Card (`HfApi().model_info` + `README.md` YAML metadata, sibling file list) | **Apache License 2.0** (`apache-2.0`) | Fine-tuned from `google/siglip2-base-patch16-224` (`Apache-2.0`) on `garythung/trashnet` (`MIT` license in `garythung/trashnet/blob/master/LICENSE`); mirrors `prithivMLmods/Trash-Net` (`Apache-2.0`). Declared via HF YAML `license: apache-2.0`; no separate `LICENSE` file in HF siblings. |
| **UCI RealWaste Dataset (`Dataset 908`)** | 1) Local source archive README (`realwaste-main/README.md`)<br>2) UCI ML Repository listing (`archive.ics.uci.edu/dataset/908/realwaste`)<br>3) Introductory MDPI paper (*Information*, 2023, `10.3390/info14120633`) | **Discrepancy:** **`CC BY-NC-SA 4.0`** (source archive `README.md`) vs. **`CC BY 4.0`** (UCI listing metadata & MDPI paper license) | The authors' own dataset `README.md` (`realwaste-main/README.md`) explicitly states: *"Please note, this dataset is licenced under CC BY-NC-SA 4.0."* Meanwhile, the MDPI paper itself is open-access `CC BY 4.0` and UCI catalog metadata displays `CC BY 4.0`. Until the authors clarify, the stricter **`CC BY-NC-SA 4.0`** (NonCommercial, ShareAlike) must be treated as binding. |

---

## 2. Redistribution & Derived Artifact Matrix

| Question | Determination | Reasoning & Conditions |
| --- | --- | --- |
| **Can base model weights (`introvoyz045/Trash-Net` / `SigLIP2`) be redistributed?** | **Yes (Permitted under Apache-2.0, not needed in repo)** | Apache-2.0 allows redistribution with full license text, copyright/notice retention, and statement of modifications. SmartWaste AI already fetches `introvoyz045/Trash-Net` dynamically from Hugging Face Hub rather than committing `~350+ MB` weights to Git. |
| **Can dataset-derived model checkpoints (`best_five_class_head.pt`) be redistributed?** | **Uncertain / Restricted under `CC BY-NC-SA 4.0` (Safest: NonCommercial + ShareAlike or obtain author clarification)** | `best_five_class_head.pt` (`0.39 MB`) was trained exclusively on features extracted from RealWaste (`cardboard`, `glass`, `metal`, `paper`, `plastic`). Under a conservative reading of `realwaste-main/README.md` (`CC BY-NC-SA 4.0`), weights trained directly on `NC-SA` imagery may be considered Adapted Material subject to **NonCommercial** and **ShareAlike (`CC BY-NC-SA 4.0`)** restrictions — incompatible with a plain commercial MIT/Apache-2.0 blanket license. |
| **Can RealWaste dataset images be redistributed?** | **Do NOT redistribute** | Raw `data/realwaste/` (`4,752` photos, `~1.31 GB`) is already excluded by `.gitignore`. **Important additional flag:** `evaluation/results/five_categories_audit_gallery.png`, `misclassified_gallery.png`, and `ood_detection/textile_error_gallery.png` contain rendered thumbnails of RealWaste photos and therefore inherit RealWaste (`CC BY-NC-SA 4.0`) image redistribution constraints. |
| **Are attribution or additional notices required?** | **Yes (Mandatory for all 3 sources)** | 1) **RealWaste:** Cite Single, S., Iranmanesh, S., & Raad, R., *"RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning"*, *Information*, 14(12), 633, 2023 (`doi:10.3390/info14120633`), link the CC license (`CC BY-NC-SA 4.0`), and state modifications (5-class filtering & OOD split).<br>2) **SigLIP 2 / Trash-Net:** Preserve `Apache-2.0` attribution, `NOTICE`/license text, and state modifications (backbone frozen + 5-class head attached).<br>3) **`garythung/trashnet` (upstream of Trash-Net):** Preserve MIT copyright/license attribution context documented upstream. |

---

## 3. Compatibility & Unresolved Legal Questions

1. **Apache-2.0 Code vs. `CC BY-NC-SA 4.0` Data/Artifacts:**  
   Apache-2.0 permits commercial use, whereas `CC BY-NC-SA 4.0` forbids commercial use and requires adaptations to carry `CC BY-NC-SA 4.0`. Applying a single MIT or Apache-2.0 root `LICENSE` to the entire repository without separating code vs. RealWaste-derived weights/galleries creates an inaccurate license claim.
2. **UCI (`CC BY 4.0`) vs. Source README (`CC BY-NC-SA 4.0`):**  
   Which license accurately reflects the dataset creators' legal intent has not yet been confirmed directly with the authors (`Sam Single`, `Saeid Iranmanesh`, `Raad Raad`).

---

## 4. Recommended Safest Public Release Approach

1. **Scope Code License Separately from Artifacts (`NOTICE` + Dual-Scope Documentation):**  
   Use a permissive OSS license (such as **Apache-2.0**, aligning cleanly with Hugging Face `google/siglip2-base-patch16-224` and `introvoyz045/Trash-Net`) strictly for **original source code** (`api/`, `frontend/`, `utils/`, `training/*.py`, `evaluation/*.py`, `*.py` — zero RealWaste images), alongside a `THIRD_PARTY_NOTICES.md` / `NOTICE` file.
2. **Handle `best_five_class_head.pt` Conservatively Until Clarified:**  
   - **Option 1 (Safest before clarification):** Keep `best_five_class_head.pt` and the RealWaste photo montages (`five_categories_audit_gallery.png`, `misclassified_gallery.png`, `textile_error_gallery.png`) explicitly marked **`CC BY-NC-SA 4.0` (Research / Non-Commercial Only)** in a dedicated model/artifact license notice, **OR** exclude both the checkpoint and image collages from the public Apache-2.0 repo and publish the reproducible training scripts so users download RealWaste under its official license and train locally in `< 15 min`.
   - **Option 2 (If commercial/unified release is desired):** Contact the RealWaste authors citing `10.3390/info14120633` to obtain written confirmation whether UCI's `CC BY 4.0` supersedes `realwaste-main/README.md`'s `CC BY-NC-SA 4.0`, or retrain the head exclusively on permissively licensed (`CC BY 4.0` / `CC0`) waste imagery.
