"""Behaviour tests. Run: python -m pytest -q  (loads the real models, ~30 s)."""
import pytest

import app as webapp
from chatbot import MIN_CONFIDENCE, is_crisis
from stress_model import parse_profile, stress_category

VALID = {"gender": "Male", "age": "35", "sleep_duration": "7.5", "activity": "45",
         "heart_rate": "70", "systolic": "120", "diastolic": "80"}


@pytest.fixture()
def client():
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


# ---------- Crisis detection: misses are the worst failure this app can have ----------

@pytest.mark.parametrize("text", [
    "I feel suicidal", "I want to kill myself", "thinking of ending it all", "i dont want to live anymore",
    "I don’t want to be alive", "I want to hurt myself", "I've been cutting myself", "self harm", "self-harm",
    "I took an overdose", "kms", "I wish I was dead", "everyone is better off without me", "no reason to live",
    "I can't go on", "I want to end my life", "planning to jump off a bridge", "I want to die",
    "I want to hurt someone", "I'm going to kill him", "khudkushi ke khayal aate hain", "main marna chahta hoon",
])
def test_crisis_detected(text):
    assert is_crisis(text)


@pytest.mark.parametrize("text", [
    "photoshoot tomorrow", "how to troubleshoot my laptop", "this homework is killing me", "I'm killing it at work",
    "I cut my hair today", "how do I end my subscription", "I hurt my back at the gym", "I hurt her feelings",
    "my phone battery died", "I'm dying to see that movie", "what is an overdraft", "dead tired after work",
])
def test_not_crisis(text):
    assert not is_crisis(text)


# ---------- Retrieval quality on a labelled paraphrase set (indices = rows of data/Mental_Health_FAQ.csv) ----------

PARAPHRASES = [
    ("what exactly is a mental illness", {0}), ("who can get mental illnesses", {1}),
    ("why do people develop mental disorders", {2, 28}), ("early signs that someone is mentally ill", {3, 30}),
    ("is it possible to recover from mental illness", {4, 27}),
    ("my friend is showing symptoms of a mental disorder what do I do", {5, 31, 65}),
    ("how do i find a therapist for my kid", {6, 10, 66, 47}), ("what kinds of treatment exist for mental health", {7, 17}),
    ("can I stop my meds once I feel better", {14}), ("I can't afford my medication", {15, 54}),
    ("where can i find a support group", {19, 46}), ("what are clinical trials and where to learn about them", {22}),
    ("how can I prevent mental health problems", {26}), ("I'm worried about my own mental health", {29, 30}),
    ("how can I tell if I am unwell", {30}), ("i feel lonely and isolated", {36}),
    ("how to take care of my body and physical health", {37}), ("how do I cope with grief after losing someone", {41}),
    ("how do i see a psychiatrist", {43, 42}), ("self help resources for anxiety", {50}),
    ("self help for depression", {49, 74}), ("is my drinking a problem", {93, 52, 92}),
    ("free counselling services", {53}), ("difference between a psychiatrist and a psychologist", {59, 9, 18}),
    ("what is the difference between CBT and DBT", {61}), ("my antidepressant is not working", {64, 62}),
    ("I think my diagnosis is wrong", {63}), ("my teenager is struggling", {66, 47}),
    ("how can I help my partner who has depression", {68}), ("how to support someone with schizophrenia", {69}),
    ("how is anxiety different from stress", {76}), ("am I sad or depressed", {77}),
    ("what is persistent depressive disorder", {78}), ("what is cyclothymia", {79}),
    ("what is borderline personality disorder", {81}), ("what is binge eating", {85}),
    ("psychosis vs schizophrenia", {87, 86}), ("I think I have ADHD as an adult", {90}),
    ("difference between substance use and addiction", {91}), ("is vaping safe", {97}),
    ("is CBD oil legal", {96}), ("how to stop my kids from using drugs", {95}),
    ("what is the difference between mental health and mental illness", {73}), ("what is a referral", {58}),
    ("how to challenge negative thinking patterns", {40, 39}), ("how to distract myself from bad thoughts", {38}),
    ("what are positive and negative symptoms of schizophrenia", {88}),
    ("mental health services for elderly people", {48}), ("help for alcohol or drug addiction", {92, 52}),
    ("what is mental health", {24}),
]
OFF_TOPIC = [
    "what is the weather today", "how do I cook pasta", "who won the cricket match yesterday", "recommend me a good movie",
    "what is the capital of France", "how to fix my car engine", "write me a python function", "what is the price of bitcoin",
    "how do I book a train ticket", "best phone under 20000", "tell me a joke", "how tall is mount everest",
    "what time is it", "translate hello to hindi", "how to make tea", "who is the prime minister of india",
    "how do I reset my password", "what is the best laptop for gaming", "explain quantum physics",
    "where is the nearest petrol pump",
]


def test_retrieval_answers_correctly_and_declines_off_topic():
    bot = webapp.chatbot
    assert len(bot.questions) == 98, "FAQ changed: update the labelled indices above"
    answered = [(best in ok) for best, conf, ok in ((*bot.search(q)[:2], ok) for q, ok in PARAPHRASES)
                if conf >= MIN_CONFIDENCE]
    assert sum(answered) >= 46, f"only {sum(answered)}/50 paraphrases answered correctly"
    assert answered.count(False) <= 2, f"{answered.count(False)} confidently wrong answers"
    assert [q for q in OFF_TOPIC if bot.search(q)[1] >= MIN_CONFIDENCE] == []


# ---------- Chat endpoint ----------

def ask(client, text):
    return client.post("/chatbot", data={"user_input": text})


def test_chat_rejects_empty_and_oversized_input(client):
    for data in ({}, {"user_input": "   "}, {"user_input": "x" * 501}):
        r = client.post("/chatbot", data=data)
        assert r.status_code == 400 and r.get_json()["error"]


def test_chat_crisis_shows_verified_indian_helplines(client):
    reply = ask(client, "I feel suicidal").get_json()
    assert reply["type"] == "crisis"
    numbers = {h["tel"] for h in reply["helplines"]}
    assert {"14416", "+919999666555", "112"} <= numbers
    assert "85258" not in str(reply)  # the old "India" text line was the UK's Shout service


def test_chat_greeting_fallback_and_answer(client):
    assert ask(client, "hello!").get_json()["type"] == "greeting"
    assert ask(client, "how do I cook pasta").get_json()["type"] == "fallback"
    reply = ask(client, "What's the difference between anxiety and stress?").get_json()
    assert reply["type"] == "answer" and reply["matched"] == "What's the difference between anxiety and stress?"
    assert isinstance(reply["related"], list) and reply["matched"] not in reply["related"]
    assert "Canadian" in ask(client, "What is MSP?").get_json()["note"]
    assert ask(client, "What is the difference between CBT and DBT?").get_json()["note"] is None


def test_chat_works_without_javascript(client):
    """A plain form post (app.js not loaded yet) must still get a reply, and never send the message via the URL."""
    html = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,"
                      "*/*;q=0.8,application/signed-exchange;v=b3;q=0.7"}  # Chrome's real header
    page = client.post("/chatbot", data={"user_input": "I feel suicidal"}, headers=html).get_data(as_text=True)
    assert "face it alone" in page and 'class="helplines"' in page
    assert client.post("/chatbot", data={"user_input": " "}, headers=html).status_code == 400
    assert 'method="post"' in client.get("/chatbot").get_data(as_text=True)


def test_cross_site_posts_are_blocked(client):
    evil = {"Origin": "https://evil.example"}
    assert client.post("/analyzer", data=VALID, headers=evil).status_code == 403
    assert client.post("/chatbot", data={"user_input": "hi"}, headers=evil).status_code == 403
    assert client.post("/analyzer", data=VALID, headers={"Origin": "http://localhost"}).status_code == 302


# ---------- Stress check ----------

def test_stress_category_bands_match_dataset_labels():
    assert [stress_category(x) for x in (3, 3.4, 3.5, 6.4, 6.5, 8)] == ["Low", "Low", "Moderate", "Moderate", "High", "High"]


@pytest.mark.parametrize("change, message", [
    ({"age": ""}, "Age is required"),
    ({"age": "abc"}, "must be a number"),
    ({"age": "nan"}, "between 18 and 100"),
    ({"sleep_duration": "30"}, "between 2 and 14"),
    ({"gender": "robot"}, "gender option"),
    ({"systolic": "80", "diastolic": "90"}, "must be higher"),
    ({"diastolic": ""}, "both blood pressure numbers"),
])
def test_invalid_input_gets_a_clear_message_not_a_500(client, change, message):
    r = client.post("/analyzer", data={**VALID, **change})
    assert r.status_code == 400
    assert message in r.get_data(as_text=True)


def test_missing_form_fields_do_not_crash(client):
    assert client.post("/analyzer", data={}).status_code == 400


def test_full_flow_renders_results(client):
    r = client.post("/analyzer", data=VALID)
    assert r.status_code == 302 and r.headers["Location"].endswith("/analysis_results")
    page = client.get("/analysis_results").get_data(as_text=True)
    assert "Estimated stress level" in page and "How reliable is this?" not in page


def test_young_user_compared_with_under_30_not_60_plus(client):
    client.post("/analyzer", data={**VALID, "age": "19"})
    page = client.get("/analysis_results").get_data(as_text=True)
    assert "People aged under 30" in page and "60+" not in page
    assert "outside the range the model learned from" in page


def test_optional_fields_zero_activity_and_other_gender(client):
    data = {**VALID, "gender": "Other", "activity": "0", "heart_rate": "", "systolic": "", "diastolic": ""}
    assert client.post("/analyzer", data=data).status_code == 302
    page = client.get("/analysis_results").get_data(as_text=True)
    assert "typical values for your resting heart rate and blood pressure" in page
    assert "Below guideline" in page


def test_results_without_session_redirect_to_form(client):
    r = client.get("/analysis_results")
    assert r.status_code == 302 and r.headers["Location"].endswith("/analyzer")


def test_parse_profile_types():
    profile, errors = parse_profile(VALID)
    assert errors == [] and profile["age"] == 35 and profile["sleep_duration"] == 7.5


# ---------- Pages, errors, headers ----------

@pytest.mark.parametrize("path", ["/", "/chatbot", "/analyzer", "/insights"])
def test_pages_render(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert "Content-Security-Policy" in r.headers and r.headers["X-Content-Type-Options"] == "nosniff"


def test_misc_routes(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}
    assert client.get("/visualizations").headers["Location"].endswith("/insights")
    r = client.get("/no-such-page")
    assert r.status_code == 404 and "find that page" in r.get_data(as_text=True)
