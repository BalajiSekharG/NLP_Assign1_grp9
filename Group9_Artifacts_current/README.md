# Group 9 - NLP Applications Assignment 1, PS1: Agentic, Evidence-Grounded QA

**Team:** Balaji Sekhar G (2025ab05110), Suresh Babu V (2025ab05129), Duggina Mohitha (2025ab05269), DHAVALE ALISHA SATISH (2025aa05370)

A working QA pipeline over a **simulated** academic-regulations corpus for the fictional Northbridge Institute of Technology, WILP M.Tech. The corpus has 10 versioned documents and 4 CSV tables. The notebook compares three systems: Direct LLM, RAG (BM25 + FAISS hybrid) and Agentic Verified QA (router, three tools, bounded loop, NLI claim verifier, self-correction).

## Folder layout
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

## Reproduce
1. `pip install -r requirements.txt` (Python 3.10+, CPU only; no API keys or secrets needed). The first run downloads about 4 GB of open models from Hugging Face.
2. Optionally rebuild the notebook from source: `bash src/build_notebook.sh`.
3. Run it from the `notebook/` folder: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb`, or use *Run All* in Jupyter. A full run takes about 2-3 hours on an 8-core CPU, because every question goes through a 1.5B-parameter LLM several times.
4. Export the PDF: `jupyter nbconvert --to pdf notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb`.
5. Add the Remote Lab screenshots to `evidence/screenshots/`, then zip the whole folder as `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.zip`.

Decoding is greedy (`do_sample=False`) and seeds are fixed, so results are deterministic for a fixed library and hardware stack. Small numeric differences can occur on different CPUs or library versions.
