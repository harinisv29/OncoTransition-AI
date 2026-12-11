# OncoTransition AI

OncoTransition AI is a local research workspace for extracting oncology information from documents, reviewing its evidence, and exploring explainable treatment-transition predictions for fictional patients. Oncology notes often describe treatments, response, performance status, and laboratory measurements across several formats. This project brings those inputs into one review workflow while preserving missing values, disagreements, and source passages.

**Research only.** The FT-Transformer was trained and evaluated on synthetic data. Real clinical assessments remain unscored. No results have been clinically validated. Second-line treatment initiation is a distinct endpoint from treatment failure.

## Application

| Workspace | Document upload | AI assistant |
|---|---|---|
| ![Oncology Intelligence Workspace showing an empty assessment list](docs/screenshots/release/home.png) | ![PDF and DOCX upload and drop zone](docs/screenshots/release/new-assessment.png) | ![Local assistant with no conversation or assessment selected](docs/screenshots/release/assistant-empty.png) |

The screenshots show an empty workspace. Uploaded documents, saved assessment previews, conversations, and exported reports stay on the local machine.

## System architecture

```mermaid
flowchart LR
    UI["React workspace"] --> API["FastAPI on loopback"]
    API --> Parse["PDF and DOCX parsing"]
    Parse --> Rules["Clinical rules and lab tables"]
    Parse --> Qwen["Ollama · Qwen2.5 7B"]
    Rules --> Review["Source validation and human verification"]
    Qwen --> Review
    Review --> DB["Local SQLite"]
    DB --> Gate["Verified fictional research case"]
    Gate --> Model["Frozen FT-Transformer"]
    Model --> Results["Competing-risk curves and SHAP"]
    Results --> UI
    API --> Retrieve["Sentence Transformers and FAISS"]
    Retrieve --> Qwen
    DB --> Qwen
    Qwen --> UI
    DB --> PDF["Local PDF report"]
    Results --> PDF
```

### Document extraction and review

The upload workflow accepts text-based PDF and DOCX files. pypdf preserves PDF text layout where possible, and the DOCX parser retains Word table rows. Python rules normalize supported units, resolve dated lab columns, and calculate documented changes and durations. Qwen interprets clinical terminology and returns structured suggestions. The validator maps each accepted suggestion to a source passage, checks category values and negation, and flags contradictory results. Reviewers confirm or correct the extracted fields before saving. The app does not fill undocumented findings.

### Prediction and explainability

The original FT-Transformer embeds numeric values with explicit missingness and maps unknown categories to dedicated embeddings. A class token and transformer encoder aggregate the verified features. The prediction head emits three conditional outcomes per ten-day interval. These are event-free, second-line initiation, and competing mortality. The application derives cumulative incidence and displays it at 30, 60, and 90 days. Scoring requires an eligible verified fictional case and explicit user action.

Additive permutation SHAP measures each input's contribution to the fictional day-90 estimate on the probability scale. It uses a frozen training background and checks additivity before returning results. Attribution is a property of the model and cannot establish causality.

### Local assistant and retrieval

Ollama runs Qwen2.5 7B locally for extraction and the assistant. Assistant responses use matching document passages, saved assessment fields, stored model outputs, and cited literature. Sentence Transformers embeddings and FAISS support local semantic retrieval. The included literature registry contains citations and authored summaries. An embedding model supplied locally enables FAISS. Without local embeddings, retrieval uses the registry's lexical search.

### Synthetic data

The [generator](transition_data.py) creates a 50,000-person primary synthetic cohort and an 8,000-person shifted cohort using fixed seeds. It simulates demographics, molecular subtypes, metastatic sites, treatment histories, repeated assessments, missing values, competing outcomes, and loss to follow-up. One eligible first-line landmark is selected per patient, and time starts at that landmark. Published cohort summaries inform selected assumptions. Source patient-level data is excluded.

### Technology stack

- React, TypeScript, Vite, Tailwind CSS, Radix UI, and Recharts
- FastAPI, Uvicorn, SQLite, pypdf, and ReportLab
- PyTorch FT-Transformer and additive permutation SHAP
- Ollama Qwen2.5 7B, Sentence Transformers, and FAISS
- Playwright browser verification

## Run on Windows

Install Git, Python **3.11**, Node.js **22.22.0** or later in the 22.x series, and Ollama. From Windows PowerShell:

```powershell
git clone https://github.com/harinisv29/OncoTransition-AI.git
Set-Location .\OncoTransition-AI
& .\scripts\setup-windows.ps1
ollama pull qwen2.5:7b
```

Start Ollama from its desktop application or use `ollama serve` in a separate terminal if it is not already running. Then start the application:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn transition_app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [localhost:8000](http://127.0.0.1:8000). Set `ONCORISK_DB` in PowerShell to use a private database path. See [.env.example](.env.example). Use fictional documents for demonstrations and browser tests.

**Frozen model assets.** The public source does not include the checkpoint or other private model artifacts. Document review and the assistant can run without the FT-Transformer. For prediction, obtain an authorized copy of the original artifacts and run:

```powershell
& .\scripts\import-model-assets.ps1 -SourceProject (Read-Host 'Path to the authorized private workspace')
```

The importer checks the original checkpoint SHA-256 and the matching evaluation and split manifest. It preserves conflicting local files. See [asset setup and redistribution notes](docs/model-assets.md) for FAISS setup and reproducibility details.

## Evaluation

### Synthetic prediction

The frozen **4,376-patient synthetic test split** was evaluated at 30, 60, and 90 days. These are 90-day estimates using inverse probability of censoring weights. Classification metrics reuse the original research audit cutoff of **0.25**. The deployed interface displays probabilities.

| Metric | 90-day estimate |
|---|---:|
| Accuracy | **84.00%** |
| Balanced accuracy | 69.45% |
| AUROC | **0.736** |
| AUPRC | 0.565 |
| Precision | **72.31%** |
| Recall | **43.58%** |
| Specificity | **95.32%** |
| F1 | 0.544 |
| Brier score | 0.1271 |
| Majority-class accuracy | 78.11% |

The [accuracy audit](docs/final-accuracy-audit.md) includes confidence intervals, confusion matrices, checkpoint provenance, and methods.

### Document extraction

The rule-based pipeline achieved **99.48% F1**, **100% precision**, and **98.97% recall** on 390 documented model-feature targets across 24 frozen held-out fictional PDF and DOCX fixtures. This is a document-extraction result, measured separately from prediction. It excludes Qwen inference. Complete held-out Qwen hybrid accuracy remains unmeasured.

## Limitations and future work

- The simulator and fictional document fixtures cannot establish clinical generalization. Real-world assessment would require independently governed, external validation before any clinical use.
- Extraction depends on readable document text and can miss information in scanned files, unfamiliar formats, or ambiguous timelines. OCR, broader layout benchmarks, and independent human review would expand coverage.
- The 90-day audit missed more than half of IPCW-weighted positive cases at the research cutoff. SHAP cannot turn those associations into treatment recommendations.
- The literature registry has limited coverage. Additional source review, licensing checks, and live held-out Qwen and GPU benchmarks remain future work.
- This project is a loopback research application. Shared clinical deployments would require authentication, access controls, and a separate security and privacy review.

See [asset and licensing notes](docs/model-assets.md) for source attribution and redistribution boundaries.

## License

The [MIT License](LICENSE) applies only to the author's original source code in this repository. Third-party materials, dependencies, models, datasets, and cited publications retain their own licensing and attribution requirements.
