# %% [markdown]
# ### Task 5 explanation, justification, inference and recommendation
# The figures quoted below come from the tables printed in this executed run (`Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t5_*.csv`). The numbers in the generated cell that follows are filled in from those tables, so the text cannot drift from the results.

# %%
c = cmp_df; a = abl_df
def g(sys_, col, t=c): return t.loc[sys_, col]
print(f"""OBSERVED (this run):
* Correctness   Direct {g('Direct LLM','correctness')} | RAG {g('RAG','correctness')} | Agentic Verified {g('Agentic Verified','correctness')}
* Grounding     Direct {g('Direct LLM','grounding (sup/assessed)')} | RAG {g('RAG','grounding (sup/assessed)')} | Agentic Verified {g('Agentic Verified','grounding (sup/assessed)')}
* Appropriate abstain/clarify  Direct {g('Direct LLM','appropriate_abstain_clarify')} | RAG {g('RAG','appropriate_abstain_clarify')} | Agentic {g('Agentic Verified','appropriate_abstain_clarify')}
* False refusal  Direct {g('Direct LLM','false_refusal')} | RAG {g('RAG','false_refusal')} | Agentic {g('Agentic Verified','false_refusal')}
* Multi-hop success  Direct {g('Direct LLM','multi_hop_success')} | RAG {g('RAG','multi_hop_success')} | Agentic {g('Agentic Verified','multi_hop_success')}
* Median latency (s)  Direct {g('Direct LLM','median_latency_s')} | RAG {g('RAG','median_latency_s')} | Agentic {g('Agentic Verified','median_latency_s')}
* Avg LLM calls  Direct {g('Direct LLM','avg_llm_calls')} | RAG {g('RAG','avg_llm_calls')} | Agentic {g('Agentic Verified','avg_llm_calls')}
* Ablation correctness: full {a.loc['Agentic Verified (full)','correctness']} | no verifier {a.loc['- verifier (Task 3 agent)','correctness']} | no planner {a.loc['- planner','correctness']} | dense-only {a.loc['dense-only retrieval','correctness']}
* Stress-test pass rate: RAG {st_df['RAG pass'].mean():.2f} | Agentic Verified {st_df['Agent pass'].mean():.2f}""")

# %% [markdown]
# CONCLUSION_PLACEHOLDER

# %% [markdown]
# ## References
# 1. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
# 2. Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR. (`rank_bm25` implementation.)
# 3. Karpukhin, V. et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
# 4. Johnson, J., Douze, M. & Jegou, H. (2019). *Billion-scale similarity search with GPUs* (FAISS). IEEE Trans. Big Data.
# 5. Reimers, N. & Gurevych, I. (2019). *Sentence-BERT.* EMNLP. Model card: `sentence-transformers/all-MiniLM-L6-v2`.
# 6. Cormack, G., Clarke, C. & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods.* SIGIR.
# 7. Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115. Model: `Qwen/Qwen2.5-1.5B-Instruct`.
# 8. He, P. et al. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR. Model: `cross-encoder/nli-deberta-v3-small`.
# 9. Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR.
# 10. Asai, A. et al. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR.
# 11. Min, S. et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision.* EMNLP (claim-level verification).
# 12. Greshake, K. et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* AISec.
# 13. OWASP (2025). *Top 10 for LLM Applications - LLM01 Prompt Injection.*
#
# ### Project artifacts referenced in this notebook
# * Corpus and data: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/corpus/D01_academic_regulations_v3.0.md` ... `D10_scholarship_circular_2024.md`; `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/tables/*.csv`; `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/data/benchmark/gold_benchmark.csv`, `stress_tests.csv`.
# * Task 1: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/config_used.json`, `t1_corpus_inventory.csv`, `t1_chunks.csv`, `t1_coverage.csv`.
# * Task 2: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t2_baseline_results.json`, `t2_side_by_side.csv`.
# * Task 3: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t3_agent_traces.jsonl`.
# * Task 4: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t4_verified_results.jsonl`, `t4_claim_verdicts.csv`, `t4_before_after.csv`, `t4_stress_tests.csv`, `t4_security_analysis.csv`.
# * Task 5: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/outputs/t5_three_system_comparison.csv`, `t5_category_scores.csv`, `t5_per_question_scores.csv`, `t5_comparison.png`, `t5_ablations.csv`, `t5_error_analysis.csv`, `t5_summary.json`.
# * Evidence and documentation: `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/evidence/screenshots/`, `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/docs/AI_USE_DISCLOSURE.md`, `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/docs/CONTRIBUTION.md`, `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/README.md`.
#
# ## AI-assistance disclosure
# An AI coding assistant (Devin, by Cognition AI) was used to help draft the simulated corpus, the code scaffolding and the first draft of the explanations. The group reviewed, executed, modified and validated all of the code, results and text in this notebook. The group takes responsibility for its correctness, and every number reported here comes from this executed run. See `Group9_2025ab05110_Balaji_NLP_Assignment1_PS1/docs/AI_USE_DISCLOSURE.md`.
#
# ## Contribution table (Group 9)
# | Member | Email | Contribution | Main responsibilities |
# |---|---|---|---|
# | Balaji Sekhar G | 2025ab05110@wilp.bits-pilani.ac.in | 25% | Task 3 agent/router/tools, integration, packaging |
# | Suresh Babu V | 2025ab05129@wilp.bits-pilani.ac.in | 25% | Task 1 corpus, indexing, benchmark |
# | Duggina Mohitha | 2025ab05269@wilp.bits-pilani.ac.in | 25% | Task 2 baselines, Task 4 verifier and stress tests |
# | DHAVALE ALISHA SATISH | 2025aa05370@wilp.bits-pilani.ac.in | 25% | Task 5 evaluation, ablations, error analysis, report |
# | **Total** | | **100%** | |
