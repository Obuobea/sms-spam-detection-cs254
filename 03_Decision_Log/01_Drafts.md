# Drafts and Earlier Versions

**Proposal (12 November 2026)** — Approved proposal document: `INTRO TO AI PROPOSAL.docx` (Spam and Scam SMS Detection Using Naive Bayes Text Classification). Outlined objectives O1–O5, UCI SMS Spam Collection, 150 synthetic local messages, Naive Bayes + Logistic Regression, and Flask demo.
**Data preparation and synthetic set v1 (21 December 2026)** — `02_local_messages.py` initially split synthetic messages randomly (`train_test_split`). Changed to template-level splitting after noticing near-identical template messages could appear in both train and test sets.
**Evaluation pipeline v1 (21 December 2026)** — `03_train_evaluate.py` initially compared models on UCI test set only; updated to evaluate both UCI test and local synthetic test sets, across Experiment A (UCI only) and Experiment B (UCI + local).
**Final report draft** — Maintained by Vanessa Tetteh (will be added to `05_Final_Product` as final PDF once completed).