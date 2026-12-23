# Spam and Scam SMS Detection Using Naive Bayes

**CS254 Introduction to Artificial Intelligence — Final Project**

## Team
- Gift Obuobia Ansah Larbi (80252028)
- Vanessa Tetteh (03232028)

## Problem
SMS is still used in Ghana for MoMo prompts, bank alerts, and network notices, making it a target for scammers (fake reversal requests, fake prizes, phishing links). We train a TF-IDF + Multinomial Naive Bayes classifier (with Logistic Regression baseline) to classify SMS as ham or spam/scam, and compare training on UCI data only vs UCI + synthetic local Ghana-style messages.

## How to run
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows CMD: .venv\Scripts\activate.bat
pip install -r requirements.txt

python 01_data_prep.py
python 02_local_messages.py
python 03_train_evaluate.py
python 04_app.py              # Flask demo at http://127.0.0.1:5000
python measurable_latency




## Links
- **Demo video (YouTube, unlisted):** https://youtu.be/ZNulW9xsm3c
- **Project code & portfolio:** https://github.com/Obuobea/sms-spam-detection-cs254
