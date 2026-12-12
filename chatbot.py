"""Mental-health FAQ chatbot: crisis detection + grounded hybrid retrieval.

Every reply is a crisis response, a short greeting, a verbatim FAQ answer, or an
honest "I don't know". Nothing is generated, so nothing is made up.

Ranking blends BM25 (max-normalised), TF-IDF and Sentence-BERT cosine. An answer
is shown only when the top match's BERT cosine clears MIN_CONFIDENCE. Weights and
threshold come from the labelled set in test_app.py: off-topic questions scored
at most 0.24 there, correct matches at least 0.40.

Sentence-BERT (all-MiniLM-L6-v2) runs on ONNX Runtime instead of PyTorch: identical
embeddings (max difference 3e-7) at a fraction of the memory and start-up time.
"""
import logging
import os
import re
from pathlib import Path

import nltk
import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from tokenizers import Tokenizer

log = logging.getLogger(__name__)
ort.set_default_logger_severity(3)  # errors only: hides harmless GPU-probe warnings on CPU-only cloud VMs

FAQ_PATH = Path(__file__).parent / "data" / "Mental_Health_FAQ.csv"
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # pinned commit: same weights on every deploy
MODEL_MAX_TOKENS = 256
WEIGHTS = (0.25, 0.25, 0.5)  # BM25, TF-IDF, BERT
MIN_CONFIDENCE = 0.35
MAX_QUERY_CHARS = 500
# Porter stemming scored the same as WordNet lemmatisation on the labelled set, without WordNet's ~170 MB of RAM.
NLTK_CHECKS = {
    "punkt_tab": lambda: word_tokenize("check"),
    "stopwords": lambda: stopwords.words("english"),
}
EMBED_BATCH = 16  # small batches keep ONNX Runtime's peak buffers (and so the process's memory) small
SYNONYMS = {"depressed": "depression", "anxious": "anxiety", "stressed": "stress"}

# Checked against each service's own site / Govt. of India (PIB) in Dec 2026. Re-check yearly.
HELPLINES = [
    {"name": "Tele-MANAS (Govt. of India)", "number": "14416", "tel": "14416",
     "hours": "Free, 24×7, 20 languages · also 1-800-891-4416"},
    {"name": "Vandrevala Foundation", "number": "+91 99996 66555", "tel": "+919999666555",
     "hours": "Free, 24×7 · call or WhatsApp"},
    {"name": "iCall (TISS)", "number": "+91 91529 87821", "tel": "+919152987821", "hours": "Mon–Sat, 10 AM–8 PM"},
    {"name": "Emergency services", "number": "112", "tel": "112", "hours": "24×7"},
]

# Exact FAQ questions, so tapping one always finds its answer.
SUGGESTIONS = [
    "What's the difference between anxiety and stress?",
    "How can I challenge thinking traps?",
    "How can I manage grief?",
    "What are some of the warning signs of mental illness?",
]

# Run on _normalise()d text: lower-case, apostrophes dropped ("don't" -> "dont").
# Self-harm patterns are deliberately broad: a false alarm costs a helpline card, a miss costs far more.
CRISIS = re.compile("|".join([
    r"\bsuicid",
    r"\b(kill|killing|hang|hanging|hurt|hurting|harm|harming|cut|cutting|burn|burning|starve|starving) ?my ?self\b",
    r"\bself ?-?harm",
    r"\bkms\b",
    r"\b(end|ending|ended) (my|it) (own )?(life|all)\b",
    r"\b(take|taking) my (own )?life\b",
    r"\b(want|wanna|wish|ready|deserve) (to )?die\b",
    r"\b(wish|want) (i was|i were|to be) dead\b",
    r"\bbetter off (dead|without me)\b",
    r"\b(dont|do not|no longer) want to (live|be alive|exist|wake up)\b",
    r"\bno (reason|point) (to|in) (live|living|going on)\b",
    r"\b(cant|cannot|can not) (go on|take it anymore)\b",
    r"\boverdos",
    r"\bjump(ing)? (off|from) (a|the|my) (bridge|building|roof|terrace|balcony|cliff)\b",
    r"\b(khudkushi|aatmahatya|atmahatya)\b",
    r"\bmar(na)? (jaana|jana|jaun|jaunga|jaungi|jau|chahta|chahti)\b",
    r"\b(kill|murder|shoot|stab) (someone|somebody|people|everyone)\b",
    r"\b(want to|wanna|going to|gonna|will|plan to|planning to|feel like) (kill|murder|hurt|harm|shoot|stab|attack) "
    r"(someone|somebody|people|everyone|him|her|them|my \w+)\b",
]))
GREETING = re.compile(r"(hi+|hello+|hey+|namaste|good (morning|afternoon|evening))[\s!.]*")
THANKS = re.compile(r"(thanks?|thank you( so much)?|thx|ty|ok(ay)?|cool)[\s!.]*")
CANADA = re.compile(r"\bB\.?C\b|\bMSP\b|HealthLink|British Columbia|Canad")

CRISIS_TEXT = ("It sounds like you're going through something really painful, and you don't have to face it alone. "
               "Please reach out to one of these free, confidential helplines now:")
CRISIS_FOOTER = "If you are in immediate danger, call 112 or go to the nearest hospital emergency department."
GREETING_TEXT = ("Hi! I can answer questions about mental health: conditions like anxiety and depression, "
                 "treatment options, coping skills, and supporting someone you care about. What's on your mind?")
THANKS_TEXT = "You're welcome. Take care of yourself, and come back any time you have a question."
REGION_NOTE = ("Note: this answer comes from a Canadian (British Columbia) resource, so services and phone numbers it "
               "mentions may not apply in India. For help in India, call Tele-MANAS on 14416.")
FALLBACK_TEXT = ("I couldn't find a reliable answer to that in my mental-health library, and I'd rather say so than guess. "
                 "Try rephrasing, or ask about anxiety, depression, stress, therapy, or supporting someone. "
                 "If you'd like to talk to a person, Tele-MANAS (14416) is free and open 24×7.")


def _normalise(text):
    text = text.lower().replace("’", "'").replace("‘", "'").replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def is_crisis(text):
    return bool(CRISIS.search(_normalise(text)))


def crisis_reply():
    return {"type": "crisis", "text": CRISIS_TEXT, "helplines": HELPLINES, "footer": CRISIS_FOOTER}


def ensure_nltk_data():
    """Fetch the NLTK data the preprocessor needs, if missing (the Docker image bakes it in)."""
    for package, check in NLTK_CHECKS.items():
        try:
            check()
        except LookupError:
            log.info("Downloading NLTK package %s", package)
            nltk.download(package, quiet=True, download_dir=os.environ.get("NLTK_DATA"))
            check()  # still missing: fail at boot, not on the first request


def model_files():
    """Paths to the pinned tokenizer and ONNX model (downloaded once, then read from the Hugging Face cache)."""
    return tuple(hf_hub_download(MODEL_REPO, f, revision=MODEL_REVISION) for f in ("tokenizer.json", "onnx/model.onnx"))


def download_assets():
    """Used by the Dockerfile to bake every download into the image."""
    ensure_nltk_data()
    model_files()


class MentalHealthChatbot:
    def __init__(self, faq_path=FAQ_PATH):
        ensure_nltk_data()
        self._stop = set(stopwords.words("english"))
        self._stem = PorterStemmer().stem
        faq = pd.read_csv(faq_path, usecols=["Questions", "Answers"]).dropna().drop_duplicates()
        self.questions = faq["Questions"].str.strip().tolist()
        self.answers = faq["Answers"].str.strip().tolist()

        docs = [self._preprocess(q) for q in self.questions]
        self.tfidf = TfidfVectorizer()
        self.tfidf_matrix = self.tfidf.fit_transform(docs)
        self.bm25 = BM25Okapi([d.split() for d in docs])

        tokenizer_path, model_path = model_files()
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(MODEL_MAX_TOKENS)  # configured once: concurrent encodes are then thread-safe
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # ~1 ms per query; more threads only oversubscribe small containers
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.embeddings = self._encode(self.questions)
        log.info("Chatbot ready: %d FAQ entries", len(self.questions))

    def _preprocess(self, text):
        tokens = word_tokenize(text.lower())
        return " ".join(self._stem(SYNONYMS.get(t, t)) for t in tokens if t.isalpha() and t not in self._stop)

    def _encode(self, texts):
        """Sentence-BERT embedding: mean of token vectors over the attention mask, L2-normalised."""
        out = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = self.tokenizer.encode_batch(texts[start:start + EMBED_BATCH])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            tokens = self.session.run(None, feeds)[0]
            weights = mask[..., None].astype(np.float32)
            vectors = (tokens * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            out.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
        return np.vstack(out)

    def search(self, query, related=3):
        """Return (best index, its BERT confidence, related questions above the threshold)."""
        q = self._preprocess(query)
        bm25 = self.bm25.get_scores(q.split())
        if bm25.max() > 0:
            bm25 = bm25 / bm25.max()
        tfidf = linear_kernel(self.tfidf.transform([q]), self.tfidf_matrix).ravel()  # rows are L2-normalised: cosine
        with np.errstate(all="ignore"):  # macOS Accelerate BLAS raises spurious float32 matmul warnings; values verified exact
            bert = self.embeddings @ self._encode([query])[0]
        order = np.argsort(WEIGHTS[0] * bm25 + WEIGHTS[1] * tfidf + WEIGHTS[2] * bert)[::-1]
        best = int(order[0])

        seen, others = {re.sub(r"\W", "", self.questions[best].lower())}, []
        for i in order[1:]:
            key = re.sub(r"\W", "", self.questions[i].lower())  # the FAQ repeats a few questions with different punctuation
            if bert[i] >= MIN_CONFIDENCE and key not in seen:
                seen.add(key)
                others.append(self.questions[i])
            if len(others) == related:
                break
        return best, float(bert[best]), others

    def reply(self, query):
        text = query.strip()
        if is_crisis(text):
            return crisis_reply()
        norm = _normalise(text)
        if GREETING.fullmatch(norm):
            return {"type": "greeting", "text": GREETING_TEXT}
        if THANKS.fullmatch(norm):
            return {"type": "greeting", "text": THANKS_TEXT}

        best, confidence, related = self.search(text)
        if confidence < MIN_CONFIDENCE:
            return {"type": "fallback", "text": FALLBACK_TEXT, "confidence": round(confidence, 2)}
        if is_crisis(self.questions[best]):  # the FAQ's suicide entry lists Canadian numbers; show Indian ones
            return crisis_reply()
        answer = self.answers[best]
        return {"type": "answer", "text": answer, "matched": self.questions[best], "confidence": round(confidence, 2),
                "related": related, "note": REGION_NOTE if CANADA.search(answer) else None}
