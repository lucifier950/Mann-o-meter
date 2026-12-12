"""Mann-o-meter web app: routes, input validation and HTTP hardening."""
import logging
import os
from datetime import date
from urllib.parse import urlsplit

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from chatbot import HELPLINES, MAX_QUERY_CHARS, SUGGESTIONS, MentalHealthChatbot
from stress_model import FIELDS, GENDERS, StressAnalyzer, parse_profile

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("mannometer")

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # real scheme/host/IP behind Render, Heroku, nginx
if not os.environ.get("SECRET_KEY"):
    log.warning("SECRET_KEY is not set: using a random key, so sessions reset on every restart and are not shared "
                "between separate instances. Set SECRET_KEY in production.")
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or os.urandom(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SECURE_COOKIES") == "1",
    MAX_CONTENT_LENGTH=32 * 1024,
)

chatbot = MentalHealthChatbot()
analyzer = StressAnalyzer()

CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' https://cdn.jsdelivr.net",
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
    "font-src 'self' https://cdn.jsdelivr.net",
    "img-src 'self' data:",
    "connect-src 'self' https://cdn.jsdelivr.net",  # DevTools fetches Bootstrap's source map from the CDN
    "frame-ancestors 'none'",
    "base-uri 'self'",
    "form-action 'self'",
])
ERROR_MESSAGES = {403: "That request came from another website, so we blocked it.", 404: "We couldn't find that page.",
                  500: "Something went wrong on our side. Please try again."}


def wants_html():
    """True for a plain form post (JavaScript hasn't loaded); app.js asks for JSON."""
    return request.accept_mimetypes.best_match(["application/json", "text/html"]) == "text/html"


@app.context_processor
def inject_globals():
    return {"helplines": HELPLINES, "year": date.today().year}


@app.after_request
def security_headers(response):
    response.headers.setdefault("Content-Security-Policy", CSP)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


@app.before_request
def reject_cross_site_posts():
    """CSRF guard without tokens: browsers always send Origin on cross-site POSTs."""
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and urlsplit(origin).netloc != request.host:
        abort(403)


@app.errorhandler(HTTPException)
def http_error(e):
    if request.method == "POST" and request.endpoint == "chatbot_interface" and not wants_html():
        return jsonify(error=ERROR_MESSAGES.get(e.code, e.description)), e.code
    return render_template("error.html", code=e.code, message=ERROR_MESSAGES.get(e.code, e.description)), e.code


@app.get("/")
def home():
    return render_template("index.html", active_page="home")


@app.route("/chatbot", methods=["GET", "POST"])
def chatbot_interface():
    page = dict(active_page="chatbot", max_chars=MAX_QUERY_CHARS, suggestions=SUGGESTIONS)
    if request.method == "GET":
        return render_template("chatbot.html", **page)
    text = (request.form.get("user_input") or "").strip()
    error = ("Please type a message." if not text else
             f"Please keep messages under {MAX_QUERY_CHARS} characters." if len(text) > MAX_QUERY_CHARS else None)
    if error:
        if wants_html():
            flash(error, "danger")
            return render_template("chatbot.html", **page), 400
        return jsonify(error=error), 400
    reply = chatbot.reply(text)
    log.info("chat reply type=%s confidence=%s", reply["type"], reply.get("confidence"))  # never log the message
    if wants_html():
        return render_template("chatbot.html", reply=reply, asked=text, **page)
    return jsonify(reply)


@app.route("/analyzer", methods=["GET", "POST"])
def stress_analyzer():
    form_args = dict(active_page="analyzer", fields=FIELDS, genders=GENDERS)
    if request.method == "GET":
        return render_template("analyzer.html", values=session.get("profile", {}), **form_args)
    profile, errors = parse_profile(request.form)
    if errors:
        for error in errors:
            flash(error, "danger")
        return render_template("analyzer.html", values=request.form, **form_args), 400
    session["profile"] = profile
    return redirect(url_for("analysis_results"))


@app.get("/analysis_results")
def analysis_results():
    # Re-validate: the cookie may come from an older version of the form.
    stored = session.get("profile") or {}
    profile, errors = parse_profile({k: "" if v is None else v for k, v in stored.items()})
    if errors:
        flash("Fill in the stress check first to see your results.", "info")
        return redirect(url_for("stress_analyzer"))
    return render_template("results.html", active_page="analyzer", r=analyzer.analyze(profile))


@app.get("/insights")
def insights():
    return render_template("insights.html", active_page="insights", data=analyzer.insights)


app.add_url_rule("/visualizations", endpoint="old_insights", redirect_to="/insights")
app.add_url_rule("/favicon.ico", endpoint="favicon", redirect_to="/static/favicon.svg")  # browsers that skip <link rel=icon>


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


if __name__ == "__main__":
    # Not 5000: macOS AirPlay Receiver listens there.
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", 8000)))
