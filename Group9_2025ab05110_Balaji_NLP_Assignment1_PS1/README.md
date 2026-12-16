# Group 9 - NLP Applications Assignment 1, PS1: Agentic, Evidence-Grounded QA

**Team:** Balaji Sekhar G (2025ab05110), Suresh Babu V (2025ab05129), Duggina Mohitha (2025ab05269), DHAVALE ALISHA SATISH (2025aa05370)

A working QA pipeline over a **simulated** academic-regulations corpus for the fictional Northbridge Institute of Technology, WILP M.Tech. The corpus has 10 versioned documents and 4 CSV tables. The notebook compares three systems: Direct LLM, RAG (BM25 + FAISS hybrid) and Agentic Verified QA (router, three tools, bounded loop, NLI claim verifier, self-correction).

## Folder layout
All paths below are relative to the project folder `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/`. The notebook locates this folder automatically (it looks for `data/corpus` in the working directory, its parents, or a `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1` subfolder), so it can be opened from `notebook/` or from the project root. Set the environment variable `QA_ROOT` to override.

| Path | Contents |
|---|---|
| `notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb` | Single executed notebook covering Tasks 1-5 |
| `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.pdf` | PDF export of the same executed notebook |
| `data/corpus/` | 10 source documents (YAML front-matter: id, version, date, authority, status) |
| `data/tables/` | course_catalog, fee_schedule, other_fees, academic_calendar (CSV) |
| `data/benchmark/` | `gold_benchmark.csv` (frozen 20 questions, 4 per category) and `stress_tests.csv` (8 adversarial inputs) |
| `outputs/` | All results: `t1_*` corpus/index, `t2_*` baselines, `t3_agent_traces.jsonl`, `t4_*` verification/stress/security, `t5_*` comparison/ablations/errors, plots |
| `src/` | Notebook source (jupytext percent format) and `build_notebook.sh` |
| `evidence/screenshots/` | Remote Lab screenshots (captured by the group) |
| `docs/` | AI-use disclosure, contribution table |
| `setup_windows.bat` | One-click clean conda environment for Windows/Anaconda |

## Windows / Anaconda setup (recommended: clean environment)
Do **not** install into the Anaconda `base` environment. Mixing pip's torch with conda packages, or running `pip install` while a kernel already has torch imported, gives errors such as
`AttributeError: partially initialized module 'torch' has no attribute 'library' (most likely due to a circular import)`.
1. Open **Anaconda Prompt** in this folder and run `setup_windows.bat`. It does the following:
   `conda create -n nlpqa python=3.10 -y`, `conda activate nlpqa`, `pip install torch --index-url https://download.pytorch.org/whl/cpu`, `pip install -r requirements.txt` and registers the Jupyter kernel `Python (nlpqa)`.
2. Run `conda activate nlpqa` and then `jupyter notebook`. Open the notebook in `notebook/`, choose **Kernel > Change kernel > Python (nlpqa)**, then **Restart & Run All**.
3. If torch is already broken in `base`, you don't need to repair it. Use the new `nlpqa` environment. Running `pip uninstall torch -y` and then reinstalling with the CPU command above also fixes `base`.

## Reproduce
1. `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r requirements.txt` (Python 3.10-3.12, CPU only; no API keys or secrets needed). The first run downloads about 4 GB of open models from Hugging Face.
2. Optionally rebuild the notebook from source: `bash src/build_notebook.sh`.
3. From the project root, run `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb`, or use *Run All* in Jupyter. A full run takes about 1-2 hours on an 8-core CPU, because every question goes through a 1.5B-parameter LLM several times.
4. Export the PDF: `jupyter nbconvert --to pdf notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb`.
5. Add the Remote Lab screenshots to `evidence/screenshots/`, then zip the whole folder as `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.zip`.

Decoding is greedy (`do_sample=False`) and seeds are fixed, so results are deterministic for a fixed library and hardware stack. Small numeric differences can occur on different CPUs or library versions.
