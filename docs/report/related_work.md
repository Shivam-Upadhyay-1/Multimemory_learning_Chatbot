# Related work (draft — verify every reference against the original before submission)

**Retrieval-augmented generation.** Retrieval-augmented generation (Lewis et al., 2020) conditions a frozen
generator on retrieved passages; this project's Baseline B is such a system over the user's past messages.
Conventional RAG stores raw chunks and has no notion of memory type, change over time or forgetting.

**Memory for LLM agents.** MemGPT (Packer et al., 2023) treats the context window like virtual memory, with the LLM
moving information between a main context and external storage. Generative Agents (Park et al., 2023) keep a
memory stream scored by recency, importance and relevance and periodically reflect on it to form higher-level
observations. Mem0 (Chhikara et al., 2025) extracts salient facts from conversations and updates them with
add / update / delete operations; Zep (Rasmussen et al., 2025) stores memory as a temporal knowledge graph with
validity periods. This project shares the extraction-and-update idea (typed episodic / semantic / procedural
records, supersession with history, a relationship graph) and adds parametric learning outside the LLM.

**Benchmarks.** LongMemEval (Wu et al., 2024) tests information extraction, multi-session reasoning, temporal
reasoning, knowledge updates and abstention over long chat histories — the same abilities as this project's
scenario categories; a subset is listed as future work.

**Fast weights and complementary learning systems.** Fast weights store recent information in rapidly changing
connection strengths (Ba et al., 2016); linear attention can be read as a fast-weight programmer with a delta-rule
update (Schlag, Irie and Schmidhuber, 2021), which motivated this project's delta rule. Complementary learning
systems theory (McClelland, McNaughton and O'Reilly, 1995; Kumaran, Hassabis and McClelland, 2016) holds that a
fast hippocampal system learns specifics and a slow neocortical system integrates them through replay; the project's
sleep cycle distils fast associations into a slow query adapter in the same spirit, as an engineering analogy.

**Forgetting.** Memory strength decays exponentially with time since use (Ebbinghaus, 1885) and repetition slows
the decay; the retention engine uses this form, with importance and use as safeguards.

References (to verify):
- Ba, J., Hinton, G., Mnih, V., Leibo, J. Z., Ionescu, C. (2016). Using Fast Weights to Attend to the Recent Past. NeurIPS.
- Chhikara, P., et al. (2025). Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. arXiv.
- Ebbinghaus, H. (1885). Über das Gedächtnis.
- Kumaran, D., Hassabis, D., McClelland, J. L. (2016). What Learning Systems do Intelligent Agents Need? Trends in Cognitive Sciences.
- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
- McClelland, J. L., McNaughton, B. L., O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. Psychological Review.
- Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. arXiv.
- Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. UIST.
- Rasmussen, P., et al. (2025). Zep: A Temporal Knowledge Graph Architecture for Agent Memory. arXiv.
- Schlag, I., Irie, K., Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers. ICML.
- Wu, D., et al. (2024). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. arXiv / ICLR 2025.
