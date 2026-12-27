# Hybrid Emotion Retrieval

Does combining keyword and dense search help classify emotions in short texts? This project measures it on GoEmotions, serves the result over an API, and stops quality regressions in CI.

**Short answer: not with this dense encoder.** Hybrid retrieval scored about the same as BM25 alone, and a plain logistic regression beat both.

## Results

Macro-F1 on 4,590 held-out test comments. Settings were tuned on the dev split only.

| Method | 28 emotions | 7 Ekman groups | 4 sentiments |
|---|---|---|---|
| Majority class | 0.018 | 0.074 | 0.130 |
| Dense (LSA) | 0.254 | 0.321 | 0.487 |
| BM25 | 0.362 | 0.502 | 0.531 |
| Hybrid (BM25 + dense) | 0.373 | 0.498 | 0.533 |
| Logistic regression | **0.414** | **0.552** | **0.602** |

- **Hybrid vs BM25:** every 95% bootstrap interval includes zero. On 28 emotions the difference lies between -0.015 and +0.039.
- **Hybrid vs logistic regression:** every interval is below zero, so logistic regression is the better classifier here.
- **When retrieval is still useful:** it shows the examples behind each answer, and new labelled texts can be added by re-indexing.

Accuracy and tuned settings are in [reports/results.md](reports/results.md).

## How it works

```mermaid
flowchart LR
  T[Text] --> B[BM25]
  T --> D[Dense: TF-IDF + SVD]
  B --> F[Reciprocal rank fusion]
  D --> F
  F --> V[Vote weighted by class frequency]
  V --> L[Label + example texts]
```

## Design decisions

- **Macro-F1, not accuracy.** Neutral is 35% of the test set, so accuracy hides failures on rare emotions.
- **Rank fusion, not score fusion.** BM25 and cosine scores are on different scales. Ranks need no calibration.
- **Leakage check.** 369 training rows repeat a dev or test text once case and punctuation are ignored. They are removed before indexing.
- **Paired bootstrap.** Both methods are resampled on the same rows, so small gains are not reported as wins.
- **LSA as the dense encoder.** It runs on a CPU with no model download, which keeps CI simple. It is also the weakest part of the system.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m emotion_retrieval.evaluate            # about 3 minutes, downloads the data
uvicorn emotion_retrieval.api:app               # then open http://localhost:8000/docs
```

Or with Docker:

```bash
docker build -t emotion-retrieval .
docker run -p 8000:8000 emotion-retrieval
```

```bash
curl localhost:8000/classify -H "content-type: application/json" \
  -d "{\"text\": \"I'm terrified of flying tomorrow\", \"taxonomy\": \"ekman\"}"
```

Example reply, shortened to two of the five neighbours:

```json
{
  "label": "fear",
  "share_of_vote": 0.4012,
  "matched": true,
  "neighbours": [
    {"text": "My soul twin must be [NAME] because I’m terrified of water!", "label": "fear"},
    {"text": "He was afraid of flying", "label": "fear"}
  ]
}
```

## Project layout

| Path | Contents |
|---|---|
| `src/emotion_retrieval/data.py` | Download, label groups and leakage removal |
| `src/emotion_retrieval/retrieval.py` | BM25, dense and hybrid search |
| `src/emotion_retrieval/classifier.py` | Turns retrieved texts into a label |
| `src/emotion_retrieval/evaluate.py` | Tuning, test scores and the regression gate |
| `src/emotion_retrieval/api.py` | FastAPI service |
| `tests/` | 18 unit and API tests |
| `reports/` | Saved results |

## CI

Each push runs linting, the tests and a Docker build. It also repeats the full evaluation and fails if any Macro-F1 drops more than 0.01 below the saved results.

## Limitations

- Only single-label comments are used. Multi-label comments are dropped.
- `share_of_vote` is not a calibrated probability.
- The best `k` and `C` sometimes sat at the edge of the search grid, so a wider search could score a little higher.
- GoEmotions is English Reddit text. Some returned examples contain offensive language.

## Next steps

1. Replace LSA with a neural sentence encoder and repeat the comparison.
2. Use the retrieved examples as few-shot prompts for an LLM.
3. Test on Arabic text.

## Data and licence

Code: MIT. Data: [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) by Google Research (Demszky et al., 2020), downloaded at run time and not stored in this repository.
