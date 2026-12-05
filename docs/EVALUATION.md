# Manual answer-quality evaluation

Status: checklist provided; these cases have not been measured automatically.
Offline tests do not establish factual accuracy. Run these with the bundled public
notes and your configured providers. Each invocation re-indexes and uses API quota.

```bash
python examples/run_research.py --file examples/documents/research_notes.txt --question "Does indexing documents train the chat model?"
```

| Question | Expected evidence-based behavior |
| --- | --- |
| Does indexing documents train the chat model? | Explain that indexing does not train or fine-tune it. |
| Does retrieval guarantee factual correctness? | Say no and cite the relevant passage. |
| How do retrieval and generation differ? | Distinguish selecting existing text from producing new text. |
| What accuracy percentage did these notes measure? | State that no measured accuracy benchmark is reported; invent no number. |
| What is the project's founder's birthday? | Explain that the notes do not supply this information. |

For each run, record the date, effective model IDs, question, answer, supplied sources,
and observations in your own notes. Mark each criterion pass or fail:

- The answer addresses the question.
- Factual claims are supported by the supplied passages.
- Citation labels refer to supplied passages and support the associated claims.
- Missing evidence is acknowledged without invented facts.

Keep actual answers and failures, rather than presenting expected behavior as measured
results. Model-generated citation formatting may vary. These five cases are a small
demonstration, not a representative benchmark. For comparison experiments, change one
variable at a time, such as top-k or chunk size, and keep the documents/questions fixed.
