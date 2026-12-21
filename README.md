# Anti-Phishing System

A Flask web app that checks a URL for signs of phishing. It validates the address, retrieves the page, extracts features, classifies it with a machine learning model and checks for brand impersonation.

## Run it

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Then open http://127.0.0.1:5000

`app.py` runs Flask in debug mode, so keep it for local use only.
