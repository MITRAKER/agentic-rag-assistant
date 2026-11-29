// The chat page: send a question, read the stream of events, draw the answer.
//
// Everything that comes from the server (answers, quotes, titles, the agent's steps)
// goes onto the page through textContent, never innerHTML. A document or web page
// that contains "<script>" shows those characters; nothing runs.

const $ = (id) => document.getElementById(id);

const chat = $("chat");
const form = $("ask");
const question = $("question");
const agentBox = $("agent");
const agentLabel = $("agent-label");
const send = $("send");
const statusLine = $("status");

let replies = 0; // numbers each reply, so the ids of its sources are unique on the page

// How each kind of step reads while the agent works. A Map, not an object, so a step
// named "constructor" or "__proto__" can't reach anything it shouldn't.
const STEP_TEXT = new Map([
  ["search_documents", (s) => `Searched your documents for “${s.input}”`],
  ["lookup_python_package", (s) => `Looked up ${s.input} on PyPI`],
  ["web_search", (s) => `Searched the web for “${s.input}”`],
  ["web_fetch", (s) => `Read ${s.input}`],
  ["self_check", () => "Checked the answer against its sources"],
  ["fallback", (s) => `${s.input} declined, so another model took over`],
  ["revision", (s) => `Tried a revision: ${s.outcome}`],
]);

const VERDICTS = new Map([
  ["supported", ["ok", "✓ Self-check: every statement is supported by its sources"]],
  ["no_answer", ["ok", "✓ Self-check: the sources don't cover this, and the answer says so"]],
  ["partly_supported", ["warn", "⚠ Self-check: some statements aren't supported by their sources"]],
  ["unsupported", ["bad", "✗ Self-check: the answer isn't supported by its sources"]],
]);

/** Make an element. `text` sets its textContent; other props become attributes. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

function scrollDown() {
  chat.scrollTop = chat.scrollHeight;
}

function setBusy(busy) {
  send.disabled = busy;
  send.textContent = busy ? "Working…" : "Ask";
}

function describeStep(step) {
  const text = STEP_TEXT.get(step.tool);
  return text ? text(step) : `${step.tool}: ${step.input}`;
}

/** Only http and https addresses become links: never javascript: or data:. */
function isWebLink(address) {
  try {
    const url = new URL(address);
    return url.protocol === "https:" || url.protocol === "http:";
  } catch {
    return false;
  }
}

// ---- reading server-sent events from a fetch() response ----------------------------

/** Each event in the response body, as {name, data}. Comment lines (":") are skipped. */
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end = buffer.indexOf("\n\n");
    while (end >= 0) {
      const event = parseEvent(buffer.slice(0, end));
      buffer = buffer.slice(end + 2);
      if (event) yield event;
      end = buffer.indexOf("\n\n");
    }
  }
}

function parseEvent(frame) {
  let name = "message";
  const data = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  return data.length ? { name, data: JSON.parse(data.join("\n")) } : null;
}

/** A readable message from a failed response: FastAPI sends {"detail": ...}. */
async function errorText(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ");
    }
  } catch {
    // not JSON: fall through to the status code
  }
  return `The server answered with HTTP ${response.status}.`;
}

// ---- drawing an answer ----------------------------------------------------------------

function renderAnswer(data, id) {
  const quoteBox = el("div", { class: "quote-slot" });
  const nodes = [renderText(data, id, quoteBox), quoteBox];
  nodes.push(checkBadge(data.check, data.complete));
  if (data.check && !data.check.passed && data.check.unsupported_claims.length) {
    nodes.push(el("ul", { class: "claims" },
      ...data.check.unsupported_claims.map((c) => el("li", { text: `Not supported: ${c}` }))));
  }
  if (data.notes.length) {
    nodes.push(el("ul", { class: "notes" }, ...data.notes.map((n) => el("li", { text: n }))));
  }
  if (data.sources.length) {
    nodes.push(el("h3", { class: "sources-title", text: "Sources" }));
    nodes.push(el("ol", { class: "sources" }, ...data.sources.map((s) => renderSource(s, id))));
  }
  if (data.uncited.length) {
    nodes.push(el("details", { class: "more" },
      el("summary", { text: `Retrieved but not cited (${data.uncited.length})` }),
      el("ul", {}, ...data.uncited.map((s) => el("li", { text: sourceLine(s) })))));
  }
  if (data.steps.length) {
    nodes.push(el("details", { class: "more" },
      el("summary", { text: `How it found this (${data.steps.length} steps)` }),
      el("ol", {}, ...data.steps.map(renderStep))));
  }
  nodes.push(el("p", { class: "footer-meta", text: metaLine(data) }));
  return nodes.filter((n) => n !== null);
}

/** The answer's text, with a button for each citation that shows its exact quote. */
function renderText(data, id, quoteBox) {
  const answer = el("div", { class: "answer" });
  for (const piece of data.pieces) {
    answer.append(piece.text);
    for (const n of piece.cites) {
      const quotes = piece.quotes.filter((q) => q.n === n).map((q) => q.text);
      const button = el("button", {
        type: "button", class: "cite", "aria-expanded": "false", "aria-label": `Source ${n}`,
        text: String(n),
      });
      button.addEventListener("click", () => showQuote(button, quotes, n, id, quoteBox, data));
      answer.append(button);
    }
  }
  return answer;
}

function showQuote(button, quotes, n, id, quoteBox, data) {
  const open = button.getAttribute("aria-expanded") === "true";
  for (const other of button.parentElement.querySelectorAll(".cite")) {
    other.setAttribute("aria-expanded", "false");
  }
  for (const item of document.querySelectorAll(`[id^="src-${id}-"]`)) {
    item.classList.remove("highlight");
  }
  quoteBox.replaceChildren();
  if (open) return;
  button.setAttribute("aria-expanded", "true");
  const source = data.sources.find((s) => s.n === n);
  quoteBox.append(el("blockquote", { class: "quote-pop" },
    quotes.join(" … "), el("span", { class: "from", text: `[${n}] ${source ? source.label : ""}` })));
  const item = document.getElementById(`src-${id}-${n}`);
  if (item) item.classList.add("highlight");
}

function renderSource(source, id) {
  const name = source.url && isWebLink(source.url)
    ? el("a", { href: source.url, target: "_blank", rel: "noopener noreferrer", class: "name",
      text: source.label })
    : el("span", { class: "name", text: source.label });
  const meta = source.similarity === null
    ? (source.kind === "web" ? "web" : "API")
    : `similarity ${source.similarity.toFixed(2)}`;
  return el("li", { class: "source", id: `src-${id}-${source.n}` },
    el("details", {},
      el("summary", {},
        el("span", { class: "num", text: `[${source.n}]` }), name,
        el("span", { class: "meta", text: `${source.title} · ${meta}` })),
      ...source.quotes.map((q) => el("blockquote", { text: q }))));
}

function sourceLine(source) {
  const meta = source.similarity === null ? source.kind : `similarity ${source.similarity.toFixed(2)}`;
  return `${source.label} (${source.title}, ${meta})`;
}

function renderStep(step) {
  return el("li", {},
    el("span", { class: "step-tool", text: step.tool }), ` “${step.input}” `,
    el("span", { class: "step-out", text: `→ ${step.outcome}` }));
}

function checkBadge(check, complete) {
  if (!check) return null;
  if (check.verdict === "skipped") {
    return complete ? el("p", { class: "badge neutral", text: `Not self-checked: ${check.feedback}` }) : null;
  }
  const [tone, text] = VERDICTS.get(check.verdict) || ["neutral", `Self-check: ${check.verdict}`];
  return el("p", { class: `badge ${tone}`, text });
}

function metaLine(data) {
  const parts = [whoAnswered(data.model)];
  if (data.tokens.input || data.tokens.output) {
    parts.push(`${data.tokens.input.toLocaleString()} tokens in, ${data.tokens.output.toLocaleString()} out`);
  }
  if (data.pieces.length) parts.push(`${Math.round(data.coverage * 100)}% of the answer cited`);
  return parts.join(" · ");
}

/** Who wrote the answer. Only "nothing matched" has no model: then no model was asked. */
function whoAnswered(model) {
  if (!model) return "No model was asked: nothing in your documents matched";
  return model === "extractive" ? "Answered offline (extractive)" : `Answered by ${model}`;
}

function showError(reply, message) {
  reply.replaceChildren(el("p", { class: "error", role: "alert", text: message }));
}

// ---- asking -------------------------------------------------------------------------

async function ask(text, useAgent) {
  const welcome = $("welcome");
  if (welcome) welcome.remove();
  chat.append(el("div", { class: "question" }, el("p", { text })));
  const live = el("ol", { class: "live-steps" });
  const reply = el("article", { class: "reply" },
    el("div", { class: "working" },
      el("span", { class: "label", text: useAgent ? "The agent is working" : "Searching your documents" }),
      el("span", { class: "dots", "aria-hidden": "true" }), // moving dots, not read aloud
      live));
  chat.append(reply);
  scrollDown();
  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, agent: useAgent }),
    });
    if (!response.ok) {
      showError(reply, await errorText(response));
      return;
    }
    await readAnswer(response, reply, live);
  } catch {
    showError(reply, "Couldn't reach the server. Is rag serve still running?");
  } finally {
    setBusy(false);
    scrollDown();
    question.focus();
  }
}

async function readAnswer(response, reply, live) {
  for await (const event of readEvents(response)) {
    if (event.name === "step") {
      live.append(el("li", { text: describeStep(event.data) }));
      scrollDown();
    } else if (event.name === "answer") {
      replies += 1;
      reply.replaceChildren(...renderAnswer(event.data, replies));
      return;
    } else if (event.name === "error") {
      showError(reply, event.data.message);
      return;
    }
  }
  showError(reply, "The connection closed before the answer arrived. Try again.");
}

async function loadInfo() {
  try {
    const response = await fetch("/api/info");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const info = await response.json();
    const who = info.model === "extractive" ? "answering offline (extractive)" : `answers by ${info.model}`;
    statusLine.textContent = `${info.chunks.toLocaleString()} chunks in “${info.collection}” · ${who}`;
    if (info.chunks === 0) statusLine.textContent += " · nothing ingested yet: run rag ingest <folder>";
    question.maxLength = info.max_question_chars;
    if (!info.agent) {
      agentBox.checked = false; // ticked before this answer came, it would ask for the agent every time
      agentBox.disabled = true;
      agentLabel.classList.add("disabled");
      agentLabel.title = "The agent needs Claude: set RAG_LLM=claude and ANTHROPIC_API_KEY.";
    }
  } catch {
    statusLine.textContent = "Couldn't reach the server.";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || send.disabled) return;
  question.value = "";
  ask(text, agentBox.checked && !agentBox.disabled);
});

// Enter sends, unless it's the Enter that confirms a word typed with an input method
// (Japanese, Chinese, Korean...). Safari ends the composition before that keydown, so
// isComposing is already false there; its keyCode is still 229.
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    form.requestSubmit();
  }
});

for (const example of document.querySelectorAll(".example")) {
  example.addEventListener("click", () => {
    question.value = example.textContent;
    form.requestSubmit();
  });
}

loadInfo();
