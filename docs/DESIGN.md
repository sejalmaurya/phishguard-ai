# Design
Input: text; labels 0 (ordinary) and 1 (phishing-like).
Data → TF-IDF bigrams → logistic regression → probability + weighted feature contributions.
Contributions are additive log-odds terms, not causal explanations.
A stratified holdout demonstrates metrics; the dashboard model is trained on all sample records.
Production improvements: larger consented corpus, temporal validation, calibration, and adversarial evaluation.
