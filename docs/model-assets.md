# Model assets and redistribution

The original FT-Transformer checkpoint is 441,409 bytes. Its location in an authorized private workspace is `artifacts/onco-transition-v1/transition-ft.pt`.

| Asset | SHA-256 |
|---|---|
| Original FT-Transformer checkpoint | `70906a241fcaae3dd756e2bbdf7b9121f64067925e255695b6022466f8d91775` |
| Frozen split manifest | `9e4bf5bd01b30494aa1b104f3ff0c8280b5d6bb9d12bef79ce37515c89be0c2d` |
| Frozen processed test source CSV | `e44aa40f601a65c351746a8759681b5dbf15c9debeaabb59b1d14080e77fa82e` |

The checkpoint was trained on the project's synthetic cohort. A redistribution grant for the binary checkpoint was not found during release preparation, so it is excluded from the public tree. Import an authorized copy using [the importer](../scripts/import-model-assets.ps1). It copies the checkpoint, evaluation manifest, split manifest, and SHAP background from the existing private workspace. It does not copy patient documents, assessment databases, or third-party PDFs. Copy the matching synthetic CSV and generation manifest privately as well if you need to reproduce the frozen accuracy audit.

## Regenerate fictional data

From a fresh working copy with dependencies installed:

```powershell
& .\.venv\Scripts\python.exe .\transition_data.py --patients 50000
```

This writes synthetic files and metadata under the ignored `data/synth_mbc` directory. Use a fresh copy because the generator writes its outputs in place. Seeds 42 and 9841 define the primary and shifted cohorts. The archived [training source](../train_transition.py) documents the original CUDA model selection and audit. Regenerating data or training a new model cannot substitute for the evaluated checkpoint. Use the frozen artifact hashes when reproducing the published audit.

## Enable FAISS retrieval

Install the embedding model locally after reviewing its model card and terms. The original workspace uses `sentence-transformers/all-MiniLM-L6-v2`.

```powershell
& .\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('data/synth_mbc/literature/embedding_model')"
```

The app reads the local embedding model and creates an in-memory FAISS index from the included paraphrased registry when no prebuilt index exists. The optional [index builder](../build_transition_kb.py) additionally requires an authorized local copy of the Courtinard et al. PDF at `data/synth_mbc/literature/courtinard-2023.pdf`. It writes the expanded corpus locally. Keep the PDF, source exports, local indexes, and model downloads out of Git. [Embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Courtinard et al. article](https://link.springer.com/article/10.1186/s12916-023-02754-5)

## Publication boundaries

The source release contains bibliographic information and authored summaries. It excludes upstream patient-level datasets, publisher PDFs and supplements, model weights, and third-party dependency binaries. Third-party software and models retain their respective terms. The [MIT License](../LICENSE) applies only to the author’s original source code. It does not grant rights to third-party materials, model weights, or datasets.
