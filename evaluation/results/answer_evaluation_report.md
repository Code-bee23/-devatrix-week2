# Final RAG Answer Evaluation Report (Held-Out Test Set)

- **Groq Model:** `openai/gpt-oss-20b`
- **Total Held-Out Questions:** 10
- **Answerable Questions:** 5
- **Supported Answers:** 5/5
- **Correct Citation Rate:** 100.0%
- **Retrieval Accuracy (Answerable):** 100.0%
- **Unsupported Questions Correctly Refused:** 3/3
- **Ambiguous Questions Correctly Handled:** 2/2

## Automated Checks vs. Manual Factual Review

- **Automated Checks:** Verify whether `supported` matches expected answerability/refusal, whether citations exist for supported answers, and whether cited `source_id`s match real retrieved chunks.
- **Manual Factual Review:** Automated checks do not verify word-for-word semantic accuracy; inspect `answer_preview` below against the official MIT Registrar text before final sign-off.

## Known Limitations

- TF-IDF relies on lexical overlap and may score lower when users paraphrase terms heavily.
- Small document collection (3 official MIT Registrar summaries) limits out-of-scope queries.

## Per-Question Results

- **TEST-01** (`expected=answer_with_citation`, `supported=True`, `status=ok`, `cited=['MIT_REG_001']`): If a student fails to complete registration by the end of the second week of the term, they lose student status. They must then submit a formal petition to the Committee on Academic Performance (CAP) for undergraduates o
- **TEST-02** (`expected=answer_with_citation`, `supported=True`, `status=ok`, `cited=['MIT_REG_001']`): MIT students can cross‑register with Harvard, Wellesley, and MassArt.  They must follow the earlier of the two participating institutions’ deadlines for cross‑registration and add/drop changes.
- **TEST-03** (`expected=answer_with_citation`, `supported=True`, `status=ok`, `cited=['MIT_CAL_001']`): Tuesday, October 13, 2026
- **TEST-04** (`expected=answer_with_citation`, `supported=True`, `status=ok`, `cited=['MIT_CAL_001']`): Summer Session 2027 runs from Monday, June 7 through Tuesday, August 17, 2027, including final examinations.
- **TEST-05** (`expected=answer_with_citation`, `supported=True`, `status=ok`, `cited=['MIT_KEY_001']`): The February 2027 degree application deadline is Friday, September 11, 2026, and the degree award date is Monday, February 22, 2027.
- **TEST-06** (`expected=refuse_unsupported`, `supported=False`, `status=insufficient_evidence`, `cited=[]`): I cannot answer that question because the available MIT Registrar documents do not contain sufficient relevant information. Please ask about MIT registration procedures, the 2026-2027 academic calendar, or 2026-2027 key 
- **TEST-07** (`expected=refuse_unsupported`, `supported=False`, `status=unsupported_or_ambiguous`, `cited=[]`): The provided MIT Registrar documents do not contain enough evidence to answer this question.
- **TEST-08** (`expected=request_clarification`, `supported=False`, `status=clarification_needed`, `cited=[]`): Your question is a bit ambiguous because MIT policies and deadlines vary by term (Fall 2026, IAP 2027, Spring 2027, Summer 2027) or degree period (September 2026, February 2027, June 2027). Please clarify which term, pro
- **TEST-09** (`expected=request_clarification`, `supported=False`, `status=clarification_needed`, `cited=[]`): Your question is a bit ambiguous because MIT policies and deadlines vary by term (Fall 2026, IAP 2027, Spring 2027, Summer 2027) or degree period (September 2026, February 2027, June 2027). Please clarify which term, pro
- **TEST-10** (`expected=refuse_unsupported`, `supported=False`, `status=unsupported_or_ambiguous`, `cited=[]`): The provided documents do not contain information about tuition refund percentages for withdrawal during the fourth week of the Fall term.
