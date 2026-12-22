# Decision Log

| Date | Decision | Options considered | Reason and evidence | Decided by |
|---|---|---|---|---|
| 12 Nov 2026 | Submit proposal using Naive Bayes with Logistic Regression baseline on UCI SMS Spam Collection | Naive Bayes vs SVM vs deep learning | Course scope and lightweight CPU training; literature baseline (Almeida et al., 2011) | Both members |
| 21 Dec 2026 | Remove 414 duplicate messages before splitting (5,572 → 5,158 messages) | Keep raw 5,572 vs drop exact duplicates | Avoid identical messages leaking into both train and test splits; `01_data_prep.py` output | Both members |
| 21 Dec 2026 | Split synthetic local messages by template rather than randomly | Random row split vs template-level split; two-labeler kappa | Random split leaked near-identical template messages across train and test; switched to template-level split to prevent leakage | Both members |
| 21 Dec 2026 | Drop deep learning and Twi/Pidgin support | Multinomial NB + LR vs neural models; English-only vs multilingual | 2-day timeline and CPU-only laptops; keeps project within approved scope | Both members |
| 22 Dec 2026 | Add standalone latency script (`measurable_latency.py`) | Rely only on Flask UI timer vs 100-message benchmark | O5 requires "under one second" measurable; 100-message test gives median 1.53 ms, p95 3.36 ms | Both members |