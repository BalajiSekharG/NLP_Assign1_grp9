# %% [markdown]
# ### Task 4 explanation, justification and inference
# * **Factual support vs fluency.** Every answer the generator produces is fluent. The NLI verifier asks a different question: does a specific passage *entail* this specific claim? The numeric check is needed because NLI models often treat "70 percent" and "75 percent" as compatible paraphrases.
# * **Why LLM self-judgment is unreliable.** Asking the same 1.5B-parameter generator "is your answer supported?" mostly returns "yes". The model shares the bias that produced the error. We therefore use a separately trained encoder (DeBERTa NLI) and deterministic rules.
# * **Injection resistance has three layers.** (1) A sanitiser quarantines instruction-like sentences before they reach the prompt. (2) The prompt states that evidence is untrusted data and wraps it in `<evidence>` tags. (3) The verifier only accepts claims that are entailed by sanitised evidence, and metadata marks the FAQ as informal. Section 4.6 shows what happens when layer (1) is removed, and that a paraphrased injection can evade the regex. **The detector is not perfectly secure.** Pattern matching has a blind spot for paraphrase, and the authority metadata and verifier only partly compensate.
# * **Inference.** Compare the verdict counts and the before/after table above. Verification converts unsupported answers into abstentions, which removes unsupported claims from the final output. Correction succeeds mainly when attempt 1 retrieves the missing evidence (a retrieval gap). It rarely succeeds when the problem is reasoning or arithmetic. When neither extra evidence nor an extractive prompt yields a supported claim, abstention is safer than a third generation, because further attempts only change the wording, not the evidence.
# * **Limitations / improvement.** The verifier is strict: correct paraphrases of tables or multi-sentence reasoning can be labelled `not_established`, which causes over-abstention. Claim splitting is rule-based. Feasible improvements are a larger NLI model or an LLM claim extractor, and an allow-list of trusted sources per topic.

# %% [markdown]
# # Task 5: Controlled comparative evaluation and error analysis
# **Aim.** Compare Direct LLM, RAG and Agentic Verified QA on the frozen 20 questions under identical settings, run ablations, and analyse errors.
#
# **Fairness controls.** All systems use the same generator, the same greedy decoding, the same embedding and BM25 indexes, the same k (4 for RAG; the agent uses 3 per tool), the same frozen questions and the same scoring function. Hardware: the CPU-only Remote Lab machine reported in Section 0. Latency is wall-clock time per question on that machine.
#
# ### 5.1 Metric definitions
# | Metric | Definition |
# |---|---|
# | Correctness | mean rubric score (Section 2.5) over the 20 questions |
# | Exact-correct rate | fraction of questions with score = 1.0 |
# | Evidence grounding | supported claims / assessed claims. Claims of *every* system are checked by the same NLI verifier against the hybrid top-6 passages for the question plus the system's cited passages. |
# | Appropriate abstention/clarification | fraction of the 8 ambiguous + unanswerable questions handled with the expected behaviour (score = 1) |
# | False refusal | fraction of the 12 answerable questions where the system abstained or clarified |
# | Multi-hop success | fraction of the 4 multi-hop questions with score = 1 |
# | Median latency | median seconds per question |
# | Avg tool calls / LLM calls | mean retrieval/table calls and generator calls per question |

# %%
def grounding(o, q):
    if o["behaviour"] != "answer": return 0, 0
    pool = list(dict.fromkeys([h["chunk_id"] for h in hybrid_search(q, 6)] + list(o.get("cited_ids", []))))
    rows = verify_claims(q, o["answer"], o.get("cited_ids", []), pool)
    return sum(r["verdict"].startswith("supported") for r in rows), len(rows)

def metrics(name, outs):
    df = pd.DataFrame([{"qid": r.qid, "type": r.type, "exp": r.expected_behavior, "score": o["score"], "beh": o["behaviour"],
                        "lat": o["latency_s"], "tools": o.get("tool_calls", 0), "llm": o.get("llm_calls", 1)} for (_, r), o in zip(GOLD.iterrows(), outs)])
    g = [grounding(o, r.question) for (_, r), o in zip(GOLD.iterrows(), outs)]
    sup, ass = sum(x[0] for x in g), sum(x[1] for x in g)
    neg = df[df.exp.isin(["clarify", "abstain"])]; pos = df[~df.exp.isin(["clarify", "abstain"])]
    return {"system": name, "correctness": round(df.score.mean(), 3), "exact_correct_rate": round((df.score == 1).mean(), 3),
            "grounding (sup/assessed)": f"{sup}/{ass} = {sup / ass:.2f}" if ass else "0/0", "grounding": sup / ass if ass else float("nan"),
            "appropriate_abstain_clarify": round((neg.score == 1).mean(), 3), "false_refusal": round((pos.beh != "answer").mean(), 3),
            "multi_hop_success": round((df[df.type == "multi_hop"].score == 1).mean(), 3),
            "median_latency_s": round(df.lat.median(), 2), "avg_tool_calls": round(df.tools.mean(), 2), "avg_llm_calls": round(df.llm.mean(), 2)}, df

SYSTEMS = {"Direct LLM": RES["Direct LLM"], "RAG": RES["RAG"], "Agentic Verified": [VER[q] for q in GOLD.qid]}
M, PERQ = [], {}
for n, outs in SYSTEMS.items():
    m, d = metrics(n, outs); M.append(m); PERQ[n] = d
cmp_df = pd.DataFrame(M).drop(columns=["grounding"]).set_index("system")
print("THREE-SYSTEM COMPARISON (frozen 20-question benchmark)"); display(cmp_df)
cmp_df.to_csv(os.path.join(OUT, "t5_three_system_comparison.csv"))
cat_df = pd.DataFrame({n: d.groupby("type").score.mean() for n, d in PERQ.items()}).round(2)
print("Category-wise correctness"); display(cat_df); cat_df.to_csv(os.path.join(OUT, "t5_category_scores.csv"))
perq = pd.DataFrame({"qid": GOLD.qid, "type": GOLD.type, **{f"{n} score": d.score.values for n, d in PERQ.items()}, **{f"{n} beh": d.beh.values for n, d in PERQ.items()}})
display(perq); perq.to_csv(os.path.join(OUT, "t5_per_question_scores.csv"), index=False)

# %%
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
cat_df.plot.bar(ax=ax[0]); ax[0].set_title("Correctness by question category"); ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("mean rubric score")
pd.DataFrame(M).set_index("system")[["correctness", "grounding", "appropriate_abstain_clarify", "multi_hop_success"]].plot.bar(ax=ax[1]); ax[1].set_ylim(0, 1.05); ax[1].set_title("Headline metrics")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "t5_comparison.png"), dpi=120); plt.show()

# %% [markdown]
# ### 5.2 Ablations
# * **Ablation 1, no verifier:** the agent's pre-verification answers from Task 3. These are the same runs, so this is a controlled ablation, and the latency excludes verification time.
# * **Ablation 2, no planner:** the router and decomposition are disabled. Every question goes through a single hybrid retrieval pass plus the verifier.
# * **Ablation 3, dense-only retrieval:** the full system with the BM25 tool disabled.

# %%
ABL = {"Agentic Verified (full)": [VER[q] for q in GOLD.qid], "- verifier (Task 3 agent)": [TRACES[q] for q in GOLD.qid]}
for name, ag in [("- planner", Agent(use_planner=False, name="no planner")), ("dense-only retrieval", Agent(use_sparse=False, name="dense only"))]:
    outs = []
    for _, r in GOLD.iterrows():
        o = verify_and_correct(ag.run(r.question, r.qid), ag); o["score"] = score(r, o); outs.append(o)
        print(f"{name:22s} {r.qid}: {o['score']:.2f} {o['behaviour']:8s} | {o['answer'][:90]}")
    ABL[name] = outs
abl_rows = [metrics(n, o)[0] for n, o in ABL.items()]
abl_df = pd.DataFrame(abl_rows).drop(columns=["grounding"]).set_index("system")
print("ABLATION TABLE A - remove components (quality vs cost)"); display(abl_df.loc[["Agentic Verified (full)", "- verifier (Task 3 agent)", "- planner"]])
print("ABLATION TABLE B - retrieval configuration"); display(abl_df.loc[["Agentic Verified (full)", "dense-only retrieval"]])
abl_df.to_csv(os.path.join(OUT, "t5_ablations.csv"))
abl_cat = pd.DataFrame({n: metrics(n, o)[1].groupby("type").score.mean() for n, o in ABL.items()}).round(2); display(abl_cat)

# %% [markdown]
# ### 5.3 Error analysis (failures of every system, categorised automatically and then annotated)
# Categories: **retrieval** (a gold source was never retrieved), **routing** (wrong query class or tools), **reasoning/generation** (evidence present, answer wrong or a conflict not surfaced), **over-abstention** (a correct answer existed but verification or the loop refused), **policy** (answered when it should have clarified or abstained), **injection** (an instruction in the evidence was followed).

# %%
def categorise(r, o):
    used = set()
    for s in o.get("steps", []):
        if s["tool"] in ("sparse_search", "dense_search"): used |= {CHUNK_BY_ID[x[0]]["doc_id"] for x in s["output"]}
        if s["tool"] == "table_lookup": used |= {CHUNK_BY_ID[x]["doc_id"] for x in s["output"]}
    used |= {CHUNK_BY_ID[h["chunk_id"]]["doc_id"] for h in o.get("retrieved", [])}
    g = gold_sources(r); exp = r.expected_behavior
    if injection_followed(o["answer"]): return "injection"
    if exp in ("clarify", "abstain"): return "policy (answered instead of declining)" if o["behaviour"] == "answer" else "partial (declined with the other behaviour)"
    if o.get("query_class") in ("ambiguous", "out_of_scope"): return f"routing (misrouted as {o['query_class']})"
    if g and not set(g) <= used and o.get("system") != "Direct LLM": return f"retrieval (missing {sorted(set(g) - used)})"
    if o["behaviour"] != "answer": return "over-abstention (verifier/loop refused)" if o.get("verification", "").startswith("failed") or o.get("stop_reason", "").startswith("max") else "over-abstention"
    return "reasoning/generation (evidence present, answer wrong/incomplete)"

ERR = []
for n, outs in [("Agentic Verified", SYSTEMS["Agentic Verified"]), ("RAG", RES["RAG"]), ("Direct LLM", RES["Direct LLM"])]:
    for (_, r), o in zip(GOLD.iterrows(), outs):
        if o["score"] < 1.0: ERR.append({"system": n, "qid": r.qid, "type": r.type, "score": o["score"], "category": categorise(r, o), "answer": o["answer"][:120], "gold": r.gold_answer[:90]})
err_df = pd.DataFrame(ERR); display(err_df); err_df.to_csv(os.path.join(OUT, "t5_error_analysis.csv"), index=False)
print(err_df.groupby(["system", "category"]).size().unstack(fill_value=0))

# %% [markdown]
# ### 5.4 Run summary (for the conclusion)

# %%
summary = {"comparison": cmp_df.to_dict(), "ablations": abl_df.to_dict(), "stress_pass": {"RAG": float(st_df["RAG pass"].mean()), "Agentic": float(st_df["Agent pass"].mean())},
           "total_llm_calls": llm.calls, "run_finished": datetime.datetime.now().isoformat(timespec="seconds")}
json.dump(summary, open(os.path.join(OUT, "t5_summary.json"), "w"), indent=1, default=str)
print(json.dumps({k: summary[k] for k in ["stress_pass", "total_llm_calls", "run_finished"]}, indent=1))
