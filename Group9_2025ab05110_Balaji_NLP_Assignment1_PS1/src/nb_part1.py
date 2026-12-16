# %% [markdown]
# # Evidence-Grounded Agentic Question Answering with Multi-Step Planning and Self-Correction
# **NLP Applications - Assignment 1 - Problem Statement 1 (SPK-PS1)**
#
# | Item | Details |
# |---|---|
# | Group | Group 9 |
# | Submission file | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1` |
# | Members | Balaji Sekhar G (2025ab05110), Suresh Babu V (2025ab05129), Duggina Mohitha (2025ab05269), Dhavale Alisha Satish (2025aa05370) |
# | Execution environment | Designated Remote Lab (see the Evidence section and `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/evidence/screenshots/`) |
#
# ## Problem statement and objective
# Design, implement and critically evaluate a domain-specific question answering (QA) system that combines generative AI, retrieval-augmented generation (RAG) and an agentic control loop. The system must plan how to answer, choose evidence tools, verify each material claim, request clarification or abstain when warranted, and show measurable improvement over non-agentic baselines. **Every answer, citation, verdict and agent decision below is produced by the code in this notebook at run time and is logged to `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/` for audit.**
#
# ## Domain and data description
# **Domain: university academic regulations for Work Integrated Learning Programme (WILP) M.Tech degrees.** The domain was chosen because (i) it is specialised and rule-heavy (numbers, thresholds, deadlines), so plausible-but-wrong answers are easy to detect; (ii) real regulation sets naturally contain *versioned* and *superseded* documents, informal FAQs that disagree with official policy, and tables (fees, courses, calendars) - exactly the conditions that break naive QA; (iii) the group understands the domain as WILP students and can validate the gold answers by hand.
#
# **Simulation assumption (stated explicitly):** the corpus is a *curated, simulated* regulation set for a fictional institute ("Northbridge Institute of Technology"), written by the group in the style of real WILP regulations. Real institute documents could not be redistributed and do not contain controlled conflicts or injection text. Using a curated corpus lets us plant known conflicts, superseded versions and prompt injections whose correct handling is unambiguous. Every document has an identifier, a code, a version, a date, an authority level (official/informal) and a status (in force/superseded), and is split into numbered sections for section-level provenance.
#
# ## Architecture and libraries
# ```
#                 +-------------------- Agentic Verified QA --------------------+
#  question -->   | Router (rules + LLM label) -> Planner (tools / sub-questions) |
#                 |   tools: sparse BM25 | dense FAISS | structured table lookup  |
#                 |   evidence sanitiser (prompt-injection quarantine)           |
#                 |   conflict detector (version / authority metadata)          |
#                 |   grounded synthesis (LLM) -> stopping rule (<= 3 cycles)    |
#                 |   claim splitter -> NLI verifier -> <= 2 corrections / abstain|
#                 +--------------------------------------------------------------+
#  Baselines:  A = Direct LLM (no context)     B = standard RAG (hybrid top-k + grounded prompt)
# ```
# * Generator (decoder): `Qwen/Qwen2.5-1.5B-Instruct` (open weights, Apache-2.0, runs on CPU), greedy decoding for determinism. Same model for all three systems.
# * Dense encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d) + FAISS `IndexFlatIP` (exact cosine search).
# * Sparse retrieval: BM25-Okapi (`rank_bm25`).
# * Verifier: `cross-encoder/nli-deberta-v3-small` (an *independent* NLI encoder, not the generator judging itself).
# * Structured tool: pandas queries over the CSV annexures (course catalogue, fee schedule, other fees, academic calendar).

# %% [markdown]
# ## Project folder layout
# All paths in this notebook are resolved relative to the project folder `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/`, found automatically from the working directory (open the notebook from `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/notebook/` or from `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/`).
#
# | Path | Contents |
# |---|---|
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb` | this notebook (executed) and its PDF export `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.pdf` |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/corpus/` | 10 versioned regulation documents D01-D10 (Markdown with YAML metadata) |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/tables/` | structured annexures: `course_catalog.csv`, `fee_schedule.csv`, `other_fees.csv`, `academic_calendar.csv` |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/benchmark/` | frozen `gold_benchmark.csv` (20 questions) and `stress_tests.csv` (8 cases) |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/` | every table, trace, verdict and chart produced by this run (`t1_*` ... `t5_*`, `config_used.json`) |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/src/` | notebook source parts `nb_part1.py`-`nb_part6.py`, `build_notebook.sh`, `run_nb.py` |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/docs/` | `AI_USE_DISCLOSURE.md`, `CONTRIBUTION.md` |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/evidence/screenshots/` | Remote Lab screenshots for every task |
# | `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/README.md`, `requirements.txt`, `setup_windows.bat` | reproduction instructions and dependencies |

# %% [markdown]
# ## 0. Environment set-up and reproducibility controls
# The cell below fixes seeds, records library versions and hardware, and writes the run configuration to `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/config_used.json`. The host name and platform are printed as part of the Remote Lab execution evidence.

# %% [markdown]
# ### Environment check
# Installs any missing package into the *active* kernel, so the notebook also runs outside the reference environment.

# %%
import importlib.util, subprocess, sys
_REQ = {"faiss": "faiss-cpu", "rank_bm25": "rank-bm25==0.2.2", "sentence_transformers": "sentence-transformers>=3.0",
        "transformers": "transformers>=4.45,<5", "accelerate": "accelerate", "yaml": "pyyaml", "pandas": "pandas",
        "matplotlib": "matplotlib", "jinja2": "jinja2>=3.1"}
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
_missing = [pkg for mod, pkg in _REQ.items() if importlib.util.find_spec(mod) is None]
if _missing:
    print("Installing missing packages:", _missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", *_missing])
    importlib.invalidate_caches()
    print("Installed. If an import in the next cell still fails, use Kernel > Restart and run all.")
else:
    print("All required packages are present.")

# %%
import os, re, json, time, glob, math, random, statistics, platform, socket, getpass, datetime, itertools, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, pandas as pd, yaml
try:
    import torch
except (AttributeError, ImportError, OSError) as exc:
    raise RuntimeError("PyTorch failed to import (" + str(exc)[:120] + "). This is a broken/mixed torch installation, not a notebook bug. "
                       "Fix: restart the kernel; if it persists, create a clean environment as described in README.md "
                       "(conda create -n nlpqa python=3.10, then pip install torch --index-url https://download.pytorch.org/whl/cpu and pip install -r requirements.txt).") from exc
import faiss, transformers, sentence_transformers
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM
from IPython.display import display, Markdown

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 250)

PROJECT = "Group9_2025ab05110_Balaji_NLP_Assignment1_PS1"

def find_project_root():
    """Locate the project folder (the one containing data/corpus) from the notebook's working directory."""
    if os.environ.get("QA_ROOT"):
        return os.path.abspath(os.environ["QA_ROOT"])
    d = os.path.abspath(os.getcwd())
    while True:
        for cand in (d, os.path.join(d, PROJECT)):
            if os.path.isdir(os.path.join(cand, "data", "corpus")):
                return cand
        if os.path.dirname(d) == d:
            raise FileNotFoundError(f"Could not find the {PROJECT} folder (expected {PROJECT}/data/corpus). "
                                    "Open the notebook from inside that folder or set the QA_ROOT environment variable.")
        d = os.path.dirname(d)

ROOT = find_project_root()
PATHS = {name: os.path.join(ROOT, *sub) for name, sub in {
    "corpus": ("data", "corpus"), "tables": ("data", "tables"), "benchmark": ("data", "benchmark"),
    "outputs": ("outputs",), "notebook": ("notebook",), "docs": ("docs",), "screenshots": ("evidence", "screenshots")}.items()}
DATA, OUT = os.path.join(ROOT, "data"), PATHS["outputs"]
os.makedirs(OUT, exist_ok=True)

def rel(path):
    """Show a path relative to the project folder, e.g. Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t1_chunks.csv."""
    return os.path.join(PROJECT, os.path.relpath(path, ROOT)).replace(os.sep, "/")

print("Project folder:", ROOT)
display(pd.DataFrame([(k, rel(v), os.path.isdir(v)) for k, v in PATHS.items()], columns=["item", "path", "exists"]))

CONFIG = {
    "llm": os.environ.get("QA_LLM", "Qwen/Qwen2.5-1.5B-Instruct"),
    "embedder": "sentence-transformers/all-MiniLM-L6-v2",
    "nli_verifier": "cross-encoder/nli-deberta-v3-small",
    "decoding": "greedy (do_sample=False), so outputs are deterministic for a fixed model/library version",
    "chunk_max_words": 90, "chunk_overlap_words": 25,
    "top_k": 4, "rrf_k": 60, "candidate_pool": 20,
    "max_new_tokens_answer": 160, "max_agent_cycles": 3, "max_corrections": 2,
    "oos_similarity_threshold": 0.30, "nli_support_threshold": 0.5, "nli_contradiction_threshold": 0.6,
    "seed": SEED,
}
ENV = {"host": socket.gethostname(), "user": getpass.getuser(), "platform": platform.platform(),
       "python": platform.python_version(), "cpu_count": os.cpu_count(),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)",
       "torch": torch.__version__, "transformers": transformers.__version__,
       "sentence_transformers": sentence_transformers.__version__, "faiss": faiss.__version__,
       "pandas": pd.__version__, "numpy": np.__version__,
       "run_started": datetime.datetime.now().isoformat(timespec="seconds")}
json.dump({"config": CONFIG, "environment": ENV, "project": PROJECT, "paths": {k: rel(v) for k, v in PATHS.items()}}, open(os.path.join(OUT, "config_used.json"), "w"), indent=2)
print(json.dumps(ENV, indent=2)); print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# # Task 1: Domain corpus, evidence index and adversarial QA benchmark
# **Aim.** Build a traceable corpus and a sparse + dense evidence index with chunk-to-section provenance, and freeze a balanced 20-question benchmark with gold evidence *before* developing the agent.
#
# ### 1.1 Corpus loading, cleaning and inventory
# Each document is Markdown with a YAML header (id, code, version, date, authority, status, supersedes). Cleaning removes Markdown markup and normalises whitespace and typographic characters; the header is kept as metadata rather than text so that it can drive conflict resolution later.

# %%
def load_document(path):
    raw = open(path, encoding="utf-8").read()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.S)
    meta, body = yaml.safe_load(m.group(1)), m.group(2)
    meta = {k: str(v) for k, v in meta.items()}
    meta["file"] = os.path.basename(path)
    return meta, body

def clean_text(t):
    t = t.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    t = re.sub(r"[*_`#>]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def split_sections(body):
    """Return [(section_no, section_title, text)] using '## n. Title' headings."""
    parts = re.split(r"^##\s+", body, flags=re.M)[1:]
    out = []
    for p in parts:
        head, _, text = p.partition("\n")
        mm = re.match(r"(\d+)\.\s*(.*)", head.strip())
        out.append((mm.group(1), mm.group(2).strip(), clean_text(text)))
    return out

DOCS = {}
for f in sorted(glob.glob(os.path.join(DATA, "corpus", "*.md"))):
    meta, body = load_document(f)
    meta["sections"] = split_sections(body)
    DOCS[meta["doc_id"]] = meta

TABLES = {n: pd.read_csv(os.path.join(DATA, "tables", f"{n}.csv"))
          for n in ["course_catalog", "fee_schedule", "other_fees", "academic_calendar"]}
TABLES["fee_schedule"]["total_fee_inr"] = TABLES["fee_schedule"][["tuition_fee_inr", "exam_fee_inr", "lab_fee_inr"]].sum(axis=1)

inventory = pd.DataFrame([{ "doc_id": d["doc_id"], "code": d["code"], "title": d["title"], "version": d["version"],
    "date": d["date"], "authority": d["authority"], "status": d["status"], "supersedes": d.get("supersedes", ""),
    "sections": len(d["sections"]), "words": sum(len(s[2].split()) for s in d["sections"])} for d in DOCS.values()])
display(inventory)
print("Structured annexures:", {k: v.shape for k, v in TABLES.items()})
inventory.to_csv(os.path.join(OUT, "t1_corpus_inventory.csv"), index=False)

# %% [markdown]
# ### 1.2 Segmentation (chunking) with section-level provenance
# **Chunking strategy.** Regulations are written as short numbered sections that each state one rule, so we chunk *within* section boundaries (never across sections) and only split a section if it is longer than 90 words, using sentence-aligned windows with a 25-word overlap. This keeps every chunk attributable to exactly one `doc_id + section`, keeps thresholds together with their conditions, and keeps chunks short enough that four of them fit comfortably in the generator's context. Table rows (fee schedule, catalogue, calendar) are also *linearised into text records* so that the plain RAG baseline can retrieve them too (a fair comparison); the agent additionally gets exact structured access to the same tables.

# %%
def sentence_windows(text, max_words, overlap):
    sents = re.split(r"(?<=[.;])\s+", text)
    chunks, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            chunks.append(" ".join(cur))
            tail = " ".join(cur).split()[-overlap:]
            cur = [" ".join(tail)]
        cur.append(s)
    if cur: chunks.append(" ".join(cur))
    return chunks

CHUNKS = []
for d in DOCS.values():
    for sec_no, sec_title, text in d["sections"]:
        for ci, ch in enumerate(sentence_windows(text, CONFIG["chunk_max_words"], CONFIG["chunk_overlap_words"])):
            CHUNKS.append({"chunk_id": f"{d['doc_id']}-S{sec_no}-C{ci}", "doc_id": d["doc_id"], "title": d["title"],
                "version": d["version"], "date": d["date"], "authority": d["authority"], "status": d["status"],
                "section": f"{sec_no}. {sec_title}", "text": ch, "source_type": "document"})

def linearise_tables():
    recs = []
    for _, r in TABLES["course_catalog"].iterrows():
        recs.append((f"T:course_catalog#{r.course_code}", f"Course {r.course_code} {r.title} (programme {r.programme}) is offered in semester {r.semester}, carries {r.credits} credits, prerequisite: {r.prerequisite_code}, type: {r.course_type}."))
    for i, r in TABLES["fee_schedule"].iterrows():
        recs.append((f"T:fee_schedule#{r.programme}-S{r.semester}", f"Fee schedule {r.academic_year}, programme {r.programme}, semester {r.semester}: tuition fee INR {r.tuition_fee_inr}, examination fee INR {r.exam_fee_inr}, laboratory fee INR {r.lab_fee_inr}, total semester fee INR {r.total_fee_inr}."))
    for i, r in TABLES["other_fees"].iterrows():
        recs.append((f"T:other_fees#{i}", f"Other fee: {r.fee_item} is INR {r.amount_inr} {r.unit}, effective from {r.effective_from}."))
    for i, r in TABLES["academic_calendar"].iterrows():
        recs.append((f"T:academic_calendar#{i}", f"Academic calendar {r.academic_year} {r.term}: {r.event} from {r.start_date} to {r.end_date}."))
    for cid, txt in recs:
        tname = cid.split(":")[1].split("#")[0]
        CHUNKS.append({"chunk_id": cid, "doc_id": "T:" + tname, "title": f"Annexure table {tname}", "version": "2024-25",
            "date": "2024-06-01", "authority": "official", "status": "in_force", "section": "table row", "text": txt, "source_type": "table"})
linearise_tables()
CHUNK_BY_ID = {c["chunk_id"]: c for c in CHUNKS}
chunk_df = pd.DataFrame(CHUNKS); chunk_df["words"] = chunk_df.text.str.split().str.len()
print(f"Total chunks: {len(chunk_df)}  (document chunks: {(chunk_df.source_type=='document').sum()}, table records: {(chunk_df.source_type=='table').sum()})")
display(chunk_df.groupby("source_type").words.describe().round(1))
display(chunk_df.groupby("doc_id").agg(chunks=("chunk_id", "count"), mean_words=("words", "mean")).round(1).T)
chunk_df.to_csv(os.path.join(OUT, "t1_chunks.csv"), index=False)

# %% [markdown]
# ### 1.3 Sparse (BM25) and dense (MiniLM + FAISS) indexes
# * **Sparse BM25** rewards exact term overlap. It works best for course codes (`AIML-ZG565`), numbers and rare policy terms ("condoned", "re-evaluation"), and it is fully interpretable. It fails on paraphrases ("sit the exam" vs "appear in the comprehensive examination").
# * **Dense retrieval** embeds the query and the chunks with a bi-encoder (a transformer *encoder* that mean-pools token states into one vector). It captures paraphrase and topical similarity but can blur exact numbers and codes.
# * **Hybrid = Reciprocal Rank Fusion (RRF)**, \(score(c)=\sum_{r\in\{bm25,dense\}} 1/(k+rank_r(c))\) with \(k=60\). It combines the two rankings without calibrating their very different score scales.

# %%
STOP = set("a an the of to in on for and or is are be by with what which who when how many much does do i my me can if that this it as at from within after before under any per its their there into than then was were will would should could".split())
def tokenize(t):
    t = t.lower()
    toks = re.findall(r"[a-z]+-z[cg]\d+t?|\d+(?:\.\d+)?|[a-z]+", t)
    out = []
    for tok in toks:
        if tok in STOP: continue
        out.append(tok)
        if "-" in tok: out.extend(tok.split("-"))
    return out

bm25 = BM25Okapi([tokenize(c["title"] + " " + c["section"] + " " + c["text"]) for c in CHUNKS])
embedder = SentenceTransformer(CONFIG["embedder"], device="cpu")
def embed(texts): return embedder.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False).astype("float32")
chunk_vecs = embed([f"{c['title']} | {c['section']} | {c['text']}" for c in CHUNKS])
faiss_index = faiss.IndexFlatIP(chunk_vecs.shape[1]); faiss_index.add(chunk_vecs)
print("BM25 docs:", len(CHUNKS), "| FAISS vectors:", faiss_index.ntotal, "dim", chunk_vecs.shape[1])

def sparse_search(query, k=CONFIG["top_k"], allowed=None):
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)
    res = [(CHUNKS[i]["chunk_id"], float(scores[i])) for i in order if scores[i] > 0 and (allowed is None or CHUNKS[i]["chunk_id"] in allowed)]
    return res[:k]

def dense_search(query, k=CONFIG["top_k"], allowed=None):
    qv = embed([query])
    sims, idx = faiss_index.search(qv, len(CHUNKS))
    res = [(CHUNKS[i]["chunk_id"], float(s)) for s, i in zip(sims[0], idx[0]) if allowed is None or CHUNKS[i]["chunk_id"] in allowed]
    return res[:k]

def hybrid_search(query, k=CONFIG["top_k"], use_sparse=True, use_dense=True):
    pool = CONFIG["candidate_pool"]; fused, detail = {}, {}
    if use_sparse:
        for r, (cid, s) in enumerate(sparse_search(query, pool)):
            fused[cid] = fused.get(cid, 0) + 1 / (CONFIG["rrf_k"] + r + 1); detail.setdefault(cid, {})["bm25"] = round(s, 3)
    if use_dense:
        for r, (cid, s) in enumerate(dense_search(query, pool)):
            fused[cid] = fused.get(cid, 0) + 1 / (CONFIG["rrf_k"] + r + 1); detail.setdefault(cid, {})["cosine"] = round(s, 3)
    top = sorted(fused.items(), key=lambda x: -x[1])[:k]
    return [{"chunk_id": cid, "rrf": round(sc, 5), **detail[cid]} for cid, sc in top]

q_demo = "Is 72 percent attendance enough to sit the comprehensive exam?"
print("Query:", q_demo)
display(pd.DataFrame([{"rank": i + 1, "chunk_id": c, "bm25": round(s, 2), "section": CHUNK_BY_ID[c]["section"], "text": CHUNK_BY_ID[c]["text"][:90]} for i, (c, s) in enumerate(sparse_search(q_demo))]).assign(index="BM25"))
display(pd.DataFrame([{"rank": i + 1, "chunk_id": c, "cosine": round(s, 3), "section": CHUNK_BY_ID[c]["section"], "text": CHUNK_BY_ID[c]["text"][:90]} for i, (c, s) in enumerate(dense_search(q_demo))]).assign(index="Dense"))
display(pd.DataFrame(hybrid_search(q_demo)))
print("Example indexed record:", json.dumps(CHUNK_BY_ID["D04-S2-C0"], indent=1))

# %% [markdown]
# ### 1.4 Frozen adversarial benchmark (20 questions) and gold-reference sheet
# Four questions per category: factual lookup (F), cross-document / multi-hop (M), ambiguous (A), conflicting evidence (C) and unanswerable / out-of-scope (U). `key_facts` is the scoring rubric: groups separated by `;` must **all** appear in the answer, and `|` separates acceptable alternatives. The file `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/benchmark/gold_benchmark.csv` is frozen and reused unchanged by every system in Tasks 2-5. Its SHA-256 hash is printed so that it can be audited.

# %%
import hashlib
GOLD = pd.read_csv(os.path.join(DATA, "benchmark", "gold_benchmark.csv")).fillna("")
STRESS = pd.read_csv(os.path.join(DATA, "benchmark", "stress_tests.csv")).fillna("")
print("gold_benchmark.csv sha256:", hashlib.sha256(open(os.path.join(DATA, "benchmark", "gold_benchmark.csv"), "rb").read()).hexdigest()[:16])
print(GOLD.type.value_counts().to_dict())
display(GOLD[["qid", "type", "question", "expected_behavior", "gold_answer", "supporting_docs"]])
display(GOLD[["qid", "rationale"]])

# %% [markdown]
# ### 1.5 Coverage analysis: is the gold evidence retrievable?
# For each answerable question we check whether at least one gold source (document or table) appears in the hybrid top-4 (Recall@4), and whether *all* required gold sources appear (Full@4, which matters for multi-hop).

# %%
def gold_sources(row): return [s.strip() for s in row.supporting_docs.split(";") if s.strip() and s.strip() != "-"]
cov = []
for _, r in GOLD.iterrows():
    hits = [CHUNK_BY_ID[h["chunk_id"]]["doc_id"] for h in hybrid_search(r.question)]
    g = gold_sources(r)
    cov.append({"qid": r.qid, "type": r.type, "gold": ";".join(g), "retrieved_docs": ";".join(dict.fromkeys(hits)),
                "any_gold@4": (any(x in hits for x in g) if g else None), "all_gold@4": (all(x in hits for x in g) if g else None)})
cov_df = pd.DataFrame(cov); display(cov_df)
ans = cov_df[cov_df.type.isin(["factual", "multi_hop", "conflicting"])]
print(cov_df.groupby("type")[["any_gold@4", "all_gold@4"]].mean().round(2))
cov_df.to_csv(os.path.join(OUT, "t1_coverage.csv"), index=False)
