# AI-assistance disclosure - Group 9, NLP Applications Assignment 1 (PS1)

**Tool used:** Devin (AI software-engineering assistant by Cognition AI).

**What it was used for**
- Drafting the simulated corpus (10 fictional regulation documents and 4 CSV tables for the fictional "Northbridge Institute of Technology"). The documents are deliberately synthetic. They contain planted version conflicts, an informal FAQ and two prompt-injection passages for testing.
- Drafting the code scaffolding for indexing, the baselines, the agent, the verifier and the evaluation, plus first drafts of the explanatory markdown.
- Debugging. Example: the first RAG prompt caused over-abstention, and the prompt was revised after we inspected the outputs.

**What the group did**
- Reviewed and edited all code and text, executed the notebook on the designated Remote Lab and captured the execution screenshots.
- Checked the automatic rubric scores against the model outputs, row by row.
- Takes full responsibility for the submitted content. All reported numbers come from the executed notebook, not from the AI assistant.

**Models used inside the pipeline (open-source, run locally):** Qwen/Qwen2.5-1.5B-Instruct (generator), sentence-transformers/all-MiniLM-L6-v2 (embeddings), cross-encoder/nli-deberta-v3-small (verifier).
