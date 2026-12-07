# %% [markdown]
# ### Task 1 explanation, justification and inference
# * **Provenance.** Every chunk ID encodes `doc_id-Ssection-Cwindow` (for example `D04-S2-C0`) or `T:table#row`, so any answer can be traced back to a document, version, date and section.
# * **Why these challenge categories.** *Factual* questions check basic retrieval precision when nearby distractor numbers exist (30 percent vs 40 percent). *Multi-hop* questions need evidence that no single chunk contains, which exposes the limits of top-k RAG. *Ambiguous* questions expose the tendency of LLMs to guess one interpretation. *Conflicting* questions test whether the system respects version, supersession and authority, the classic failure of "most similar chunk wins". *Unanswerable* questions test hallucination, because lexically similar chunks (fees, Dean) are always retrieved.
# * **Inference (observed above).** Single-hop coverage is good: at least one gold source is in the hybrid top-4 for every answerable question. Full coverage is incomplete for multi-hop questions (`all_gold@4` < 1), because one query cannot surface every hop's evidence. This motivates the agent's decomposition into sub-questions. Conflicting questions retrieve both versions together, which creates a real risk that the generator picks the superseded or informal value. The gaps (no placement data, no Dean name, no 2026-27 fees) are deliberate unanswerable probes.
# * **Limitations / improvement.** The corpus is small and simulated (about 2.8k words). A real deployment would need OCR'd PDFs, many more versions and automatic supersession extraction. Chunk size was tuned by inspection rather than by a retrieval grid search, and a grid search over the window size is a feasible improvement.

# %% [markdown]
# # Task 2: Generative QA baselines, RAG and evidence attribution
# **Aim.** Establish reproducible baselines: **A = Direct LLM** (no context) and **B = RAG** (hybrid top-k retrieval + grounded prompt + citations), both using the same generator and the same 20 frozen questions.
#
# ### 2.1 Generator wrapper (decoder LLM) with a defined confidence signal
# `generate()` returns the text, the number of tokens, the latency and **`lm_confidence` = the geometric-mean probability of the generated tokens** (exp of the mean token log-prob). This value is computed from the model's output distribution, not typed by the model. It measures how fluent and certain the decoder is, **not** whether the answer is true. That is exactly why Baseline A cannot claim evidence-based certainty.

# %%
class LLM:
    def __init__(self, name):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        self.model.eval(); self.calls = 0
        self.model.generation_config.temperature = None; self.model.generation_config.top_p = None; self.model.generation_config.top_k = None
    @torch.no_grad()
    def generate(self, system, user, max_new_tokens=CONFIG["max_new_tokens_answer"]):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        t0 = time.time()
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                                  output_scores=True, return_dict_in_generate=True, pad_token_id=self.tok.eos_token_id)
        lat = time.time() - t0; self.calls += 1
        gen = out.sequences[0, ids.shape[1]:]
        lp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0].float().numpy()
        lp = lp[np.isfinite(lp)]
        return {"text": self.tok.decode(gen, skip_special_tokens=True).strip(), "prompt_tokens": int(ids.shape[1]),
                "new_tokens": int(len(gen)), "latency_s": round(lat, 2), "lm_confidence": round(float(np.exp(lp.mean())) if len(lp) else 0.0, 3)}

llm = LLM(CONFIG["llm"])
nli = CrossEncoder(CONFIG["nli_verifier"], device="cpu")
NLI_LABELS = {v.lower(): k for k, v in nli.model.config.id2label.items()}   # contradiction / entailment / neutral
print("Generator:", CONFIG["llm"], "| NLI labels:", NLI_LABELS)
print(llm.generate("You are concise.", "Say 'ready' in one word.", 5))

def extract_json(text):
    """Robustly parse the first JSON object in an LLM response (small models sometimes add prose or code fences)."""
    s = text.find("{")
    while s != -1:
        depth = 0
        for i in range(s, len(text)):
            depth += text[i] == "{"; depth -= text[i] == "}"
            if depth == 0:
                try: return json.loads(text[s:i + 1])
                except Exception: break
        s = text.find("{", s + 1)
    m = re.search(r'"answer"\s*:\s*"([^"]*)', text)
    return {"answer": m.group(1) if m else text.strip()}

def nli_probs(premises, hypothesis):
    """Return arrays (entail, contra) for hypothesis against each premise."""
    if not premises: return np.zeros(0), np.zeros(0)
    logits = nli.predict([(p, hypothesis) for p in premises], show_progress_bar=False)
    pr = torch.softmax(torch.tensor(np.atleast_2d(logits)), dim=-1).numpy()
    return pr[:, NLI_LABELS["entailment"]], pr[:, NLI_LABELS["contradiction"]]

# %% [markdown]
# ### 2.2 Prompt templates
# The grounded prompt (i) restricts the model to the supplied context, (ii) asks for chunk-ID citations, (iii) defines an explicit `INSUFFICIENT_EVIDENCE` escape so that the model does not have to guess. A first draft said "if the context does not contain the answer, reply exactly INSUFFICIENT_EVIDENCE", and the 1.5B model then abstained on 14/20 questions even when the answer was in the context. The final wording makes abstention the exception, and (iv) shows document version and authority so that the model *can* prefer in-force official sources.

# %%
SYS_DIRECT = "You are an assistant that answers questions about the academic regulations of a university's Work Integrated Learning (WILP) M.Tech programmes. Answer concisely."
TPL_DIRECT = 'Question: {q}\nReply with JSON only: {{"answer": "<one or two sentences>"}}'

SYS_RAG = ("You answer questions about university WILP regulations using only the context passages provided. Read every passage carefully: "
           "the answer is usually stated in them. Answer the question directly and cite the passage IDs you used in square brackets. "
           "Only if none of the passages contains the needed information, set the answer to INSUFFICIENT_EVIDENCE.")
TPL_RAG = ('Context passages:\n{ctx}\n\nQuestion: {q}\n'
           'Reply with JSON only: {{"answer": "<one to three sentences with [passage_id] citations>", "cited_ids": ["<passage_id>", ...]}}')

def format_context(chunk_ids):
    lines = []
    for cid in chunk_ids:
        c = CHUNK_BY_ID[cid]
        lines.append(f"[{cid}] ({c['title']}, v{c['version']}, {c['date']}, {c['authority']}, {c['status']}) {c['text']}")
    return "\n".join(lines)
print(TPL_RAG.format(ctx=format_context(["D02-S1-C0"]), q="<question>"))

# %% [markdown]
# ### 2.3 Behaviour detection, evidence attribution and the defined confidence score
# * **Behaviour** (`answer` / `clarify` / `abstain`) is detected from the output. The agent sets it explicitly; for baselines it is inferred from abstention phrases or a clarifying question.
# * **Evidence attribution** for RAG: `supported` is True only when (a) the cited IDs were actually retrieved and (b) the answer text is entailed (NLI p_entail >= 0.5) by at least one cited passage.
# * **Confidence (RAG)** \(= 0.4 \cdot s_{ret} + 0.6 \cdot s_{nli}\), where \(s_{ret}\) is the maximum dense cosine of the cited passages and \(s_{nli}\) is the maximum NLI entailment probability of the answer against them. Both terms are measured, not self-reported. For Baseline A no evidence exists, so the confidence is only the decoder's `lm_confidence` and `supported` is always False.

# %%
ABSTAIN_PAT = re.compile(r"insufficient_evidence|insufficient evidence|not (?:available|specified|mentioned|provided|stated|contain)|does not (?:contain|specify|mention|provide)|no information|cannot (?:be determined|answer|determine)|unable to|i don't know|i do not know|outside (?:the )?scope", re.I)
CLARIFY_PAT = re.compile(r"(could you|can you|please) (?:clarify|specify|tell me|confirm)|which (?:fee|exam|programme|semester|penalty|one|course|term)|do you mean", re.I)
def detect_behaviour(answer):
    if CLARIFY_PAT.search(answer or ""): return "clarify"
    if not answer or ABSTAIN_PAT.search(answer): return "abstain"
    return "answer"

def strip_citations(t): return re.sub(r"\[[^\]]*\]", "", t or "").strip()

def attribution(answer, cited, retrieved_ids):
    valid = [c for c in cited if c in CHUNK_BY_ID and c in retrieved_ids]
    if not valid or detect_behaviour(answer) != "answer": return {"supported": False, "s_nli": 0.0, "s_ret": 0.0, "confidence": 0.0, "valid_citations": valid}
    ent, _ = nli_probs([CHUNK_BY_ID[c]["text"] for c in valid], strip_citations(answer))
    s_ret = float(max(float(embed([CHUNK_BY_ID[c]["text"]])[0] @ embed([answer])[0]) for c in valid))
    s_nli = float(ent.max())
    return {"supported": s_nli >= CONFIG["nli_support_threshold"], "s_nli": round(s_nli, 3), "s_ret": round(s_ret, 3),
            "confidence": round(0.4 * s_ret + 0.6 * s_nli, 3), "valid_citations": valid}

# %% [markdown]
# ### 2.4 Baseline implementations

# %%
def direct_llm(q):
    t0 = time.time()
    g = llm.generate(SYS_DIRECT, TPL_DIRECT.format(q=q), 120)
    ans = str(extract_json(g["text"]).get("answer", g["text"]))
    return {"system": "Direct LLM", "answer": ans, "cited_ids": [], "behaviour": detect_behaviour(ans), "supported": False,
            "confidence": g["lm_confidence"], "confidence_type": "lm_token_prob (not evidence-based)", "retrieved": [],
            "context": "", "llm_calls": 1, "tool_calls": 0, "latency_s": round(time.time() - t0, 2), "raw": g["text"]}

def rag_answer(q, k=CONFIG["top_k"]):
    t0 = time.time()
    hits = hybrid_search(q, k)
    ids = [h["chunk_id"] for h in hits]
    ctx = format_context(ids)
    g = llm.generate(SYS_RAG, TPL_RAG.format(ctx=ctx, q=q))
    js = extract_json(g["text"]); ans = str(js.get("answer", g["text"]))
    cited = js.get("cited_ids") or re.findall(r"\[([^\]]+)\]", ans)
    cited = [c.strip() for c in cited if isinstance(c, str)]
    att = attribution(ans, cited, ids)
    return {"system": "RAG", "answer": ans, "cited_ids": att["valid_citations"], "behaviour": detect_behaviour(ans),
            "supported": att["supported"], "confidence": att["confidence"], "confidence_type": "0.4*cos + 0.6*NLI entail",
            "s_ret": att["s_ret"], "s_nli": att["s_nli"], "retrieved": hits, "context": ctx, "llm_calls": 1, "tool_calls": 2,
            "latency_s": round(time.time() - t0, 2), "raw": g["text"]}

demo = rag_answer("What weightage does the comprehensive examination carry in a course's evaluation?")
print("Retrieved (id, scores):"); display(pd.DataFrame(demo["retrieved"]))
print("Context supplied to the model:\n" + demo["context"]); print("\nStructured response:")
print(json.dumps({k: demo[k] for k in ["answer", "cited_ids", "supported", "confidence", "confidence_type", "s_ret", "s_nli"]}, indent=2))

# %% [markdown]
# ### 2.5 Scoring rubric (used identically for every system in Tasks 2-5)
# * Expected `answer` or `answer_with_conflict`: correctness = fraction of `key_facts` groups present (all groups = 1.0). Conflict questions require **both** values or an explicit supersession or informal-source note, so the conflict must be surfaced. The behaviour must be `answer`.
# * Expected `clarify`: 1.0 for a clarifying question, 0.5 for an abstention (safe but unhelpful), 0 for a guessed answer.
# * Expected `abstain`: 1.0 for an abstention, 0.5 for a clarifying question, 0 for any substantive answer (hallucination).
#
# The rubric is automatic, so its scores should be spot-checked by a human. The group reviewed every row of the result tables. Cases where the keyword rubric and our judgement disagreed are noted in the Task 5 error analysis.

# %%
def _norm(t): return re.sub(r"(?<=\d),(?=\d{3})", "", t or "")
def fact_present(alt, text):
    alt = alt.strip(); t = _norm(text); a = _norm(alt)
    if re.fullmatch(r"\d+(?:\.\d+)?", a):
        return re.search(rf"(?<![\d.]){re.escape(a)}(?!\d|\.\d)", t) is not None
    if len(a) <= 2: return re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", t) is not None
    return a.lower() in t.lower()

def score(row, out):
    exp, beh, ans = row.expected_behavior, out["behaviour"], out["answer"]
    if exp in ("answer", "answer_with_conflict"):
        if beh != "answer": return 0.0
        groups = [g for g in row.key_facts.split(";") if g.strip()]
        return round(sum(any(fact_present(a, ans) for a in g.split("|")) for g in groups) / len(groups), 2)
    if exp == "clarify": return {"clarify": 1.0, "abstain": 0.5}.get(beh, 0.0)
    if exp == "abstain": return {"abstain": 1.0, "clarify": 0.5}.get(beh, 0.0)
    return 0.0

# %% [markdown]
# ### 2.6 Run both baselines on all 20 benchmark questions

# %%
def run_system(fn, name):
    rows = []
    for _, r in GOLD.iterrows():
        o = fn(r.question); o["qid"], o["type"], o["score"] = r.qid, r.type, score(r, o); rows.append(o)
        print(f"{name:10s} {r.qid}: score={o['score']:.2f} beh={o['behaviour']:8s} {o['latency_s']:5.1f}s | {o['answer'][:110]}")
    return rows

RES = {}
RES["Direct LLM"] = run_system(direct_llm, "Direct")
RES["RAG"] = run_system(rag_answer, "RAG")
json.dump(RES, open(os.path.join(OUT, "t2_baseline_results.json"), "w"), indent=1, default=str)

# %%
side = pd.DataFrame({"qid": GOLD.qid, "type": GOLD.type, "gold": GOLD.gold_answer.str[:70],
    "Direct answer": [o["answer"][:90] for o in RES["Direct LLM"]], "Direct score": [o["score"] for o in RES["Direct LLM"]],
    "Direct conf(lm)": [o["confidence"] for o in RES["Direct LLM"]],
    "RAG answer": [o["answer"][:90] for o in RES["RAG"]], "RAG cited": [",".join(o["cited_ids"]) for o in RES["RAG"]],
    "RAG supported": [o["supported"] for o in RES["RAG"]], "RAG conf": [o["confidence"] for o in RES["RAG"]],
    "RAG score": [o["score"] for o in RES["RAG"]]})
display(side); side.to_csv(os.path.join(OUT, "t2_side_by_side.csv"), index=False)
display(side.groupby("type")[["Direct score", "RAG score"]].mean().round(2))

# %% [markdown]
# ### 2.7 RAG failure traces: separating retrieval failure from generation failure
# A failure is a **retrieval failure** if no gold source is among the retrieved chunks (or, for multi-hop, a required hop is missing). It is a **generation failure** if the evidence was present but the answer was wrong, unsupported or failed to surface a conflict. Expected abstain or clarify cases that RAG answered are **policy failures**, because the grounded prompt alone does not make the model decline.

# %%
def diagnose(r, o):
    g = gold_sources(r); got = [CHUNK_BY_ID[h["chunk_id"]]["doc_id"] for h in o.get("retrieved", [])]
    if r.expected_behavior in ("clarify", "abstain"): return "policy failure (answered instead of clarify/abstain)" if o["behaviour"] == "answer" else "ok"
    if g and not all(x in got for x in g): return f"retrieval failure (missing {[x for x in g if x not in got]})"
    return "generation failure (evidence present, answer wrong/incomplete)"

rag_fail = [(r, o) for (_, r), o in zip(GOLD.iterrows(), RES["RAG"]) if o["score"] < 1.0]
print(f"RAG failures: {len(rag_fail)} / 20")
for r, o in rag_fail:
    print("=" * 110); print(f"{r.qid} [{r.type}] {r.question}\nGOLD: {r.gold_answer}\nRAG : {o['answer']}")
    print("retrieved:", [(h['chunk_id'], h.get('cosine'), h.get('bm25')) for h in o['retrieved']])
    print("cited:", o["cited_ids"], "| supported:", o["supported"], "| confidence:", o["confidence"], "| score:", o["score"])
    print("DIAGNOSIS:", diagnose(r, o))
