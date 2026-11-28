# Digit Recognizer (Streamlit)

A small neural network (64 → 32 → 10) written from scratch with NumPy, trained on the
scikit-learn digits dataset, with a Streamlit drawing UI.

## Run locally
```
pip install -r requirements.txt
python train.py          # optional: creates model.npz (the app trains one itself if missing)
streamlit run app.py
```

## Files
- `digits_nn.py` – network, training, prediction, image preprocessing
- `train.py` – trains and saves `model.npz`
- `app.py` – Streamlit UI