# Mann-o-meter

**A free, private mental-wellness companion.** Ask mental-health questions, check your stress from everyday habits, and reach Indian helplines in one tap.

![Mann-o-meter home page](static/og-image.jpg)

## What it does

| Feature | What the user gets |
|---|---|
| **Mental-health chatbot** | Answers quoted word-for-word from a 98-question mental-health FAQ. Each reply shows which question it matched, plus related questions to tap. When nothing matches well enough, it says so instead of guessing. |
| **Crisis detection** | Messages about suicide, self-harm or harming others (English, plus a few common Hinglish phrases) bring up verified Indian helplines with tap-to-call links. |
| **One-minute stress check** | Estimated stress level from sleep, activity, heart rate and blood pressure. Shows how you compare with your age group, where each metric sits against its healthy range, and practical next steps. |
| **Insights** | How sleep, age and stress relate across the dataset, and what drives the estimate. |

Every page is mobile-first and scores 100 for Lighthouse accessibility, best practices and SEO.

## Built to be trustworthy

- **No made-up answers.** The chatbot only retrieves, never generates. Retrieval was tuned on a labelled set of 50 paraphrased questions and 20 off-topic ones (see `test_app.py`):

  | | Correct | Confidently wrong | Declined | Off-topic answered |
  |---|---|---|---|---|
  | Original version | 42 / 50 | 6 | 2 | 3 / 20 |
  | **Now** | **47 / 50** | **2** | 1 | **0 / 20** |

  For both remaining mistakes, the right question appears under "Related".
- **Verified helplines** (checked December 2026 against each service's own site and Govt. of India sources): Tele-MANAS 14416, Vandrevala Foundation +91 99996 66555, iCall +91 91529 87821, emergency 112. They are defined once in `chatbot.py` (`HELPLINES`). **Re-check them every year.**
- **Honest stress estimates.** The model was trained on a small dataset of adults aged 27–59. When someone's numbers fall outside what it has seen, or they skip optional fields, the results page says the estimate is rough. Accuracy is measured on people the model never saw, keeping duplicate rows out of the test set: mean error 0.18 points on the 1–10 scale, R² 0.95.
- **Medical guidance cited.** Healthy ranges follow the AHA (blood pressure) and WHO (activity: 150 min/week). Every page carries a not-medical-advice notice.
- **Private by design.** No accounts. Chat messages and health answers are never stored or logged on the server: logs record only the reply type. Brand fonts are self-hosted, so there are no Google Fonts requests. Bootstrap and its icons load from jsDelivr, with integrity hashes.

## How it works

- **Retrieval:** a hybrid of BM25, TF-IDF and Sentence-BERT (`all-MiniLM-L6-v2`, run on ONNX Runtime rather than PyTorch). An answer is shown only when the semantic match clears a confidence threshold chosen from the evaluation above.
- **Stress model:** a scikit-learn random forest over gender, age, sleep, activity, resting heart rate and blood pressure. The category (Low / Moderate / High) comes from the predicted level, using the same bands as the dataset's labels, so the number, badge and advice always agree.
- **Charts:** plain HTML/CSS bars. Every value is printed as text, with colours checked for colour-blind safety and contrast. No chart library, and no server-side image rendering.

## Run it locally

Requires Python 3.12.

```bash
git clone https://github.com/lucifier950/Mann-o-meter.git
cd Mann-o-meter
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                      # http://127.0.0.1:8000  (FLASK_DEBUG=1 for auto-reload)
```

The first start downloads the language model (~90 MB) and two small NLTK data packages. Later starts take about a second.

### Tests

```bash
pip install pytest
python -m pytest -q
```

The 57 tests cover:

- crisis detection, including false-alarm cases like "photoshoot" or "this homework is killing me"
- the retrieval quality bar
- input validation, so bad input never causes a 500 error
- the complete stress-check flow
- security headers

## Deploy

The app is stateless: sessions live in signed cookies, and nothing is written to disk. That means it scales horizontally behind any load balancer.

**Docker** (works on Render, Railway, Fly.io, Google Cloud Run, Azure and others):

```bash
docker build -t mannometer .
docker run -p 8000:8000 -e SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')" mannometer
```

The image bakes in the model and NLTK data, so containers start without downloading anything. It runs as a non-root user and includes a `HEALTHCHECK` on `/healthz`.

**Without Docker** (Render, Railway or Heroku Python buildpacks): the `Procfile` and `.python-version` are already set up. Use `pip install -r requirements.txt` as the build command.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | random per start | **Set this in production.** It signs session cookies. Every instance must share the same value. |
| `SECURE_COOKIES` | off | Set to `1` when served over HTTPS. |
| `WEB_CONCURRENCY` | `2` | Gunicorn worker processes. |
| `THREADS` | `4` | Threads per worker. |
| `PORT` | `8000` | Listening port. |
| `LOG_LEVEL` | `INFO` | Logging level. |

**Logs:** on cloud VMs, ONNX Runtime may print one yellow `GetPciBusId ... Skipping pci_bus_id` warning when it starts. It is probing for a GPU, which this app doesn't use, and it is harmless.

**Memory:** about 400 MB per instance. Workers share the model, because gunicorn runs with `--preload`. On a 512 MB plan, set `WEB_CONCURRENCY=1`.

## Project structure

```
app.py              Flask routes, validation, security headers
chatbot.py          Crisis detection, helplines, hybrid retrieval
stress_model.py     Stress model, health ranges, recommendations, insights
templates/          Jinja pages (base, index, chatbot, analyzer, results, insights, error)
static/             CSS, JS, self-hosted fonts (SIL OFL), favicon, social preview image
data/               Mental_Health_FAQ.csv, Sleep_health_and_lifestyle_dataset.csv
test_app.py         Behaviour tests and the retrieval evaluation set
```

## Data and limitations

- **FAQ** (`data/Mental_Health_FAQ.csv`): 98 questions. 43 answers come from a Canadian (British Columbia) resource and mention services there. The chatbot flags those answers and points Indian users to Tele-MANAS. If you edit this file, update the labelled row numbers in `test_app.py`.
- **Lifestyle data** (`data/Sleep_health_and_lifestyle_dataset.csv`): 374 rows, but only 106 distinct, covering ages 27–59 and 5.8–8.5 hours of sleep. Stress is self-reported on a 1–10 scale. The estimate is educational, not clinical.
- Mann-o-meter does not diagnose or treat anything and is not a substitute for a professional.
