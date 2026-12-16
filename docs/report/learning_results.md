# The learning half — offline results (draft)

Source: `python eval/learning_eval.py all` → `eval/reports/learning_20261216_152526.json`; charts
`eval/reports/learning.html` (`python eval/plots.py --learning`). Embedder all-MiniLM-L6-v2; no LLM is involved, so
the experiments are deterministic and free to repeat.

## Setup

The memory store holds 40 memories written through the system's real write path (memory gate, conflict policy, cue
generation, indexing) by a scripted extractor: 24 ordinary facts and events about one user, and 16 *target*
memories. Each target is asked about in five **indirect** wordings that do not restate it — for "The user is
allergic to penicillin": "the doctor wants to prescribe amoxicillin, is that okay for me?", "which medicines should
I avoid?", and so on. The rank of a target is its position among the scored candidates of a real retrieval (after
every learned adjustment). "Using" a memory is what the runtime does after an answer that cites it: the retrieval
trace is labelled with the memory and the fast weights are updated.

The rule-based retrieval (no learning) ranks the right memory first for 48 % of the 80 wordings (recall@5 84 %,
MRR 0.62). Every result is therefore reported on all queries and on the *hard* subset the rules do not rank first;
the wordings were not edited to make the baseline fail.

## Results

**Fast adaptation.** Each target's five wordings are asked in turn and the target is used after each answer.
With fast weights on, recall@1 on the hard queries goes 0, 0, 0.70, 0.38, 0.70 over repetitions 1–5, and the first
wording asked again at the end is answered from rank 1 every time (1.00). With fast weights off it stays at 0.
The fast weights carry over to *new* wordings after about two uses, and the memory reaches the model's context far
more often (repetition 2: 94 % vs 56 %).

**Generalisation to unseen wordings.** After a usage phase (three wordings per target, plus one ordinary question
per distractor, in shuffled order), the two remaining wordings of each target — never seen in training — are tested:

| Condition | recall@1 | recall@5 | MRR | in context | recall@1, hard (18) |
|---|---|---|---|---|---|
| Rules only | 0.44 | 0.72 | 0.57 | 0.38 | 0.00 |
| + fast weights | 0.63 | 0.84 | 0.70 | 0.72 | 0.39 |
| + learned ranker | 0.44 | 0.72 | 0.57 | 0.38 | 0.00 |
| + representation adapter | 0.44 | 0.72 | 0.57 | 0.38 | 0.00 |
| + all | 0.63 | 0.84 | 0.70 | 0.72 | 0.39 |

**Gated slow learners.** The learned ranker and the representation adapter are switched on only if they beat the
rules on held-out data by a significant margin. Neither did: the ranker's held-out selection F1 was 0.963 for both
the rules and the learned residual (its labels are partly the rules' own selections, so the rules are hard to
beat), and the adapter improved held-out MRR by 0.0016 (needed: 0.02). Both stayed off, so retrieval was exactly
the rule baseline — the safety property the gate is designed for. This is a negative result for these two learners
on this data, not a failure of the system.

**Interference.** The fast-weight memory alone learns one set of associations, then a second, and the first is
re-tested. With 12 associations (the planned test) both update rules keep the trained set perfectly (1.0 → 1.0);
with 48 associations the delta rule keeps 0.75 of the first set and the plain Hebbian rule 0.92 (held-out wordings
0.38 vs 0.50). On this data the delta rule — chosen earlier for *less* interference — forgets more. A likely
cause is that the embedder's question vectors are strongly correlated, so each delta update overwrites its
neighbours.

## What learning adds, and where it does not help

Fast weights are the part of the learning half that measurably changes behaviour: they lift held-out recall@1 by
19 points and double how often the right memory is in the context, from a few uses, without touching the LLM or the
embedder. The two slow learners did not earn activation on this data, and the delta-rule choice is not supported
by the interference test. A small cost was also seen: before a target was ever used, other targets' associations
displaced it from rank 1 once in 16 cases.

Limits of these results: 16 targets, wordings written by the developer, one embedder, one deterministic run, and a
retrieval-stage measure (whether the final answer improves needs the Phase 3 runs).
