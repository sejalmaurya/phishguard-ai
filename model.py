from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

def load_data():
    return pd.read_csv(Path(__file__).parent / "data/sample.csv")

def train(frame=None):
    data = load_data() if frame is None else frame
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True), LogisticRegression(random_state=42))
    return pipe.fit(data["text"], data["label"])

def evaluate():
    data = load_data()
    a,b = train_test_split(data, test_size=0.33, random_state=42, stratify=data.label)
    pred = train(a).predict(b.text)
    return {"accuracy": accuracy_score(b.label,pred), "f1": f1_score(b.label,pred), "holdout":len(b)}

def inspect(pipe, message, threshold=0.5):
    if not isinstance(message,str) or not message.strip():
        raise ValueError("Enter a non-empty message")
    vec, clf = pipe.steps[0][1], pipe.steps[1][1]
    features = vec.transform([message])
    contributions = features.toarray()[0]*clf.coef_[0]
    names = vec.get_feature_names_out()
    top = sorted(((names[i],float(v)) for i,v in enumerate(contributions) if v>0), key=lambda x:x[1], reverse=True)[:8]
    probability = float(pipe.predict_proba([message])[0,1])
    return probability, probability>=threshold, top
