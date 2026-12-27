| Taxonomy | Method | Macro-F1 | Accuracy | Tuned settings |
|---|---|---|---|---|
| emotion (28) | majority | 0.018 | 0.350 | none |
| emotion (28) | bm25 | 0.362 | 0.520 | k=40, balance=0.25 |
| emotion (28) | dense | 0.254 | 0.461 | k=80, balance=0.5 |
| emotion (28) | hybrid | 0.373 | 0.506 | k=80, balance=0.5, lexical_weight=0.7 |
| emotion (28) | logistic_regression | 0.414 | 0.463 | C=3.0 |
| ekman (7) | majority | 0.074 | 0.350 | none |
| ekman (7) | bm25 | 0.502 | 0.573 | k=80, balance=0.5 |
| ekman (7) | dense | 0.321 | 0.528 | k=80, balance=0.5 |
| ekman (7) | hybrid | 0.498 | 0.578 | k=80, balance=0.5, lexical_weight=0.7 |
| ekman (7) | logistic_regression | 0.552 | 0.609 | C=3.0 |
| sentiment (4) | majority | 0.130 | 0.350 | none |
| sentiment (4) | bm25 | 0.531 | 0.585 | k=80, balance=0.5 |
| sentiment (4) | dense | 0.487 | 0.533 | k=80, balance=0.75 |
| sentiment (4) | hybrid | 0.533 | 0.587 | k=80, balance=0.5, lexical_weight=0.7 |
| sentiment (4) | logistic_regression | 0.602 | 0.637 | C=1.0 |
