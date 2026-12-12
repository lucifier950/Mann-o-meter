// Mann-o-meter front end. No framework: one small script, loaded on every page.
(() => {
  "use strict";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text; // textContent only: replies are never parsed as HTML
    return node;
  };

  // Ambient particles in the home-page hero.
  const particles = document.getElementById("particles");
  if (particles && !reduceMotion) {
    for (let i = 0; i < 40; i++) {
      const p = el("span", "particle");
      const size = Math.random() * 4 + 2;
      Object.assign(p.style, {
        width: `${size}px`, height: `${size}px`,
        left: `${Math.random() * 100}%`, top: `${Math.random() * 100}%`,
        animationDuration: `${Math.random() * 10 + 10}s`, animationDelay: `${Math.random() * 5}s`,
      });
      particles.appendChild(p);
    }
  }

  // Print buttons (inline onclick handlers are blocked by the Content-Security-Policy).
  document.querySelectorAll("[data-print]").forEach((b) => b.addEventListener("click", () => window.print()));

  // Bootstrap-style validation feedback on the stress-check form.
  document.querySelectorAll("form.needs-validation").forEach((form) => {
    form.addEventListener("submit", (e) => {
      if (!form.checkValidity()) {
        e.preventDefault();
        form.querySelector(":invalid")?.focus();
      }
      form.classList.add("was-validated");
    });
  });

  // Chat.
  const chatForm = document.getElementById("chat-form");
  if (!chatForm) return;
  const log = document.getElementById("chat-log");
  const input = document.getElementById("user-input");
  const send = document.getElementById("send-btn");
  let busy = false;

  const scroll = () => { log.scrollTop = log.scrollHeight; };
  const addMessage = (className, ...children) => {
    const m = el("div", `msg ${className}`);
    m.append(...children);
    log.appendChild(m);
    scroll();
    return m;
  };
  const chip = (question) => {
    const b = el("button", "chip", question);
    b.type = "button";
    b.addEventListener("click", () => ask(question));
    return b;
  };

  function renderAnswer(r) {
    const parts = [el("p", "msg-meta", `From the FAQ: “${r.matched}”`)];
    const body = el("div", "msg-body", r.text);
    parts.push(body);
    if (r.text.length > 700) {
      body.classList.add("clamped");
      const more = el("button", "btn btn-link btn-sm p-0 mt-1", "Show the full answer");
      more.type = "button";
      more.addEventListener("click", () => { body.classList.remove("clamped"); more.remove(); });
      parts.push(more);
    }
    if (r.note) parts.push(el("p", "msg-note", r.note));
    if (r.related && r.related.length) {
      const wrap = el("div", "related");
      wrap.append(el("span", "msg-meta", "Related:"), ...r.related.map(chip));
      parts.push(wrap);
    }
    return parts;
  }

  function renderCrisis(r) {
    const list = el("ul", "helplines");
    r.helplines.forEach((h) => {
      const li = el("li");
      const a = el("a", null, `${h.name}: ${h.number}`);
      a.href = `tel:${h.tel}`;
      li.append(a, el("span", "d-block small", h.hours));
      list.append(li);
    });
    return [el("p", "fw-semibold mb-1", r.text), list, el("p", "small mb-0", r.footer)];
  }

  async function ask(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true;
    send.disabled = true;
    addMessage("user", el("span", null, text));
    input.value = "";
    const typing = addMessage("bot typing", el("span", "visually-hidden", "Mann-o-meter is typing"),
      el("span", "dot"), el("span", "dot"), el("span", "dot"));
    try {
      const res = await fetch(chatForm.dataset.endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded", Accept: "application/json" },
        body: new URLSearchParams({ user_input: text }),
      });
      const data = await res.json().catch(() => ({}));
      typing.remove();
      if (!res.ok) addMessage("bot error", el("span", null, data.error || "Something went wrong. Please try again."));
      else if (data.type === "crisis") addMessage("bot crisis", ...renderCrisis(data));
      else if (data.type === "answer") addMessage("bot", ...renderAnswer(data));
      else addMessage("bot", el("span", null, data.text));
    } catch {
      typing.remove();
      addMessage("bot error", el("span", null, "Can't reach Mann-o-meter. Check your connection and try again."));
    } finally {
      busy = false;
      send.disabled = false;
      input.focus();
    }
  }

  chatForm.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
  document.querySelectorAll("#suggestions .chip").forEach((b) => b.addEventListener("click", () => ask(b.dataset.question)));
})();
