# Final Product

## Code and Run Instructions
- Full code and README: https://github.com/Obuobea/sms-spam-detection-cs254
- Scripts: `01_data_prep.py`, `02_local_messages.py`, `03_train_evaluate.py`, `04_app.py`, `measurable_latency.py`
- Dataset description: UCI SMS Spam Collection (5,572 raw messages; 414 duplicates removed → 5,158; stratified 80/20 split) + 290 synthetic local messages (170 spam, 120 ham) split by template.

## Final Report
- File: Team##_CS254_FinalReport.pdf (to be added here once completed by Vanessa Tetteh)

## Demo Video
- YouTube link (Unlisted): [paste link here after upload]

## Results Summary
- See `results/metrics.csv` and `results/*.png` in the repository root.
- Latency test: median 1.53 ms, p95 3.36 ms, max 43.22 ms over 100 messages.