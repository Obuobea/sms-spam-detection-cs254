"""O5 - Web demo: paste an SMS, get a label + confidence in well under a second.

Run:  python 04_app.py   then open http://127.0.0.1:5000
"""
import time

import joblib
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
model = joblib.load("models/demo_model.joblib")

PAGE = """
<!doctype html>
<title>SMS Scam Detector</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px}
 textarea{width:100%;height:120px;font-size:16px;padding:8px}
 button{padding:10px 20px;font-size:16px;margin-top:8px;cursor:pointer}
 #out{margin-top:20px;padding:16px;border-radius:8px;display:none;font-size:18px}
 .spam{background:#fde8e8;border:1px solid #e02424}
 .ham{background:#e6f4ea;border:1px solid #1e8e3e}
 small{color:#555}
</style>
<h1>SMS Spam / Scam Detector</h1>
<p>Paste a text message below. Do not paste anyone's private information.</p>
<textarea id="msg" placeholder="e.g. Congratulations! You have won GHS 10000..."></textarea><br>
<button onclick="check()">Check message</button>
<div id="out"></div>
<script>
async function check(){
  const r = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:document.getElementById('msg').value})});
  const d = await r.json();
  const o = document.getElementById('out');
  o.style.display='block';
  if(d.error){o.className='';o.textContent=d.error;return;}
  o.className = d.label;
  o.innerHTML = '<b>' + (d.label==='spam' ? 'SPAM / SCAM' : 'LOOKS GENUINE (ham)') + '</b> - '
    + (d.confidence*100).toFixed(1) + '% confidence<br><small>Processed in '
    + d.ms.toFixed(1) + ' ms</small>';
}
</script>
"""


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.post("/predict")
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Please enter a message.")
    t0 = time.perf_counter()
    proba = model.predict_proba([text])[0]  # [P(ham), P(spam)]
    ms = (time.perf_counter() - t0) * 1000
    label = "spam" if proba[1] >= 0.5 else "ham"
    return jsonify(label=label, confidence=float(max(proba)), p_spam=float(proba[1]), ms=ms)


if __name__ == "__main__":
    app.run(debug=False)
