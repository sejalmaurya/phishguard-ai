# PhishGuard AI

An explainable email risk triage tool using NLP instead of black-box labels.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## How it works

TF-IDF features feed logistic regression; each message gets a risk score and influential suspicious terms. The score threshold is adjustable. The dashboard also reports holdout performance.

## Data and evaluation

The bundled CSV contains synthetic demonstration data, not personal or production data. Results on it are for illustration only.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations and responsible use

Do not treat predictions as proof of phishing or safety. Messages are processed locally; do not upload confidential text to a public deployment. No links are opened.

## Repository structure

- `app.py`: interactive Streamlit dashboard
- `model.py`: reusable analytical engine
- `data/sample.csv`: reproducible example data
- `tests/`: automated checks
- `docs/DESIGN.md`: data schema and design notes

Built as an educational AI portfolio project. Review and understand the code before using it in a real application.
