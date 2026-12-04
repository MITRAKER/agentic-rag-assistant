"use strict";

const elements = {
  form: document.getElementById("ask-form"),
  question: document.getElementById("question"),
  ask: document.getElementById("ask-button"),
  cancel: document.getElementById("cancel-request"),
  clear: document.getElementById("clear-chat"),
  retry: document.getElementById("retry-status"),
  connection: document.getElementById("connection"),
  collection: document.getElementById("collection-detail"),
  demo: document.getElementById("demo-label"),
  suggestions: document.getElementById("suggestions"),
  welcome: document.getElementById("welcome"),
  messages: document.getElementById("messages"),
  thread: document.getElementById("thread"),
  agent: document.getElementById("agent-mode"),
  pipeline: document.getElementById("pipeline-label"),
  modeHelp: document.getElementById("mode-help"),
  error: document.getElementById("service-error"),
  evidence: document.getElementById("evidence-content"),
  description: document.getElementById("evidence-description"),
  panel: document.getElementById("source-panel"),
  desktop: document.getElementById("evidence-desktop"),
  dialog: document.getElementById("evidence-dialog"),
  closeSources: document.getElementById("close-sources"),
  announcement: document.getElementById("announcement"),
};

let service = null;
let request = null;
let sequence = 0;
let sourceTrigger = null;
const narrowScreen = window.matchMedia("(max-width: 850px)");

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function announce(text) {
  elements.announcement.textContent = text;
}

function showServiceError(text) {
  elements.error.textContent = text;
  elements.error.hidden = !text;
}

function updateControls() {
  const busy = request !== null;
  elements.question.disabled = !service || busy;
  elements.ask.disabled = !service || busy || !elements.question.value.trim();
  elements.cancel.hidden = !busy;
  elements.clear.disabled = busy || !elements.messages.childElementCount;
  elements.agent.disabled = !service || !service.agent_available || busy;
  document.querySelector('input[value="pipeline"]').disabled = busy;
  elements.form.setAttribute("aria-busy", String(busy));
}

function updateModeHelp() {
  if (!service) return;
  const mode = new FormData(elements.form).get("mode");
  if (mode === "agent") {
    elements.modeHelp.textContent = "Agent chooses tools within configured limits.";
  } else if (!service.agent_available) {
    elements.modeHelp.textContent = "Agent mode requires a configured Claude provider.";
  } else {
    elements.modeHelp.textContent = "Pipeline retrieves once before answering.";
  }
}

async function loadStatus() {
  elements.retry.disabled = true;
  elements.connection.textContent = "Connecting";
  elements.connection.className = "connection";
  showServiceError("");
  try {
    const response = await fetch("/api/status", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("The local assistant is not responding.");
    const status = await response.json();
    if (typeof status.model !== "string" || typeof status.agent_available !== "boolean") {
      throw new Error("The local assistant returned an unexpected status.");
    }
    service = status;
    elements.connection.textContent = status.model === "extractive" ? "Offline · ready" : "Assistant ready";
    elements.connection.className = "connection is-ready";
    const counts = [];
    if (Number.isInteger(status.documents)) {
      counts.push(`${status.documents.toLocaleString()} document${status.documents === 1 ? "" : "s"}`);
    }
    if (Number.isInteger(status.chunks)) {
      counts.push(`${status.chunks.toLocaleString()} indexed passage${status.chunks === 1 ? "" : "s"}`);
    }
    elements.collection.textContent = counts.length ? counts.join(" · ") : "Local index";
    elements.demo.hidden = !status.demo;
    elements.suggestions.hidden = !status.demo;
    elements.pipeline.textContent = status.model === "extractive" ? "Offline pipeline" : "Pipeline";
    elements.retry.hidden = true;
    updateModeHelp();
  } catch (error) {
    service = null;
    elements.connection.textContent = "Connection unavailable";
    elements.connection.className = "connection is-error";
    elements.collection.textContent = "Index unavailable";
    elements.retry.hidden = false;
    elements.modeHelp.textContent = "Reconnect to check available modes.";
    showServiceError(`${error.message} Check that the server is running, then reconnect.`);
  } finally {
    elements.retry.disabled = false;
    updateControls();
  }
}

function scrollToLatest() {
  elements.thread.scrollTop = elements.thread.scrollHeight;
}

function addUserMessage(question) {
  const article = node("article", "message message-user");
  article.append(node("h3", "message-label", "You"), node("p", "message-body", question));
  elements.messages.append(article);
  elements.welcome.hidden = true;
}

function addPendingMessage() {
  const article = node("article", "message message-assistant");
  article.setAttribute("aria-label", "Assistant is retrieving evidence");
  article.append(node("h3", "message-label loading-label", "Looking through the evidence"));
  const skeleton = node("div", "loading-lines");
  skeleton.setAttribute("aria-hidden", "true");
  skeleton.append(node("span"), node("span"), node("span"));
  article.append(skeleton, node("p", "loading-explanation", "Retrieving passages and preparing an answer. This can take a moment."));
  elements.messages.append(article);
  return article;
}

function openEvidence(trigger, targetId) {
  sourceTrigger = trigger;
  if (narrowScreen.matches && !elements.dialog.open) {
    elements.dialog.append(elements.panel);
    elements.dialog.showModal();
  }
  const target = targetId ? document.getElementById(targetId) : document.getElementById("evidence-title");
  if (target) {
    target.setAttribute("tabindex", "-1");
    target.focus({ preventScroll: true });
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function restoreEvidencePanel() {
  elements.desktop.append(elements.panel);
  if (sourceTrigger && document.contains(sourceTrigger)) sourceTrigger.focus({ preventScroll: true });
}

function renderEvidence(result, answerId) {
  elements.evidence.replaceChildren();
  elements.description.textContent = `${result.sources.length} cited source${result.sources.length === 1 ? "" : "s"} for the selected answer.`;
  if (!result.sources.length) {
    elements.evidence.append(node("p", "no-sources", "This response has no cited passages. Check the answer’s limitations before relying on it."));
  }
  for (const source of result.sources) {
    const section = node("section", "source-item");
    const title = node("h3");
    title.id = `${answerId}-source-${source.number}`;
    title.append(node("span", "source-number", `[${source.number}]`), document.createTextNode(source.title));
    section.append(title);
    if (source.location) section.append(node("p", "source-location", source.location));
    for (const quote of source.quotes) section.append(node("blockquote", "source-quote", quote));
    if (!source.quotes.length) section.append(node("p", "source-location", "No quoted passage was returned for this source."));
    elements.evidence.append(section);
  }
  if (result.check) {
    const section = node("section", "evidence-section");
    section.append(node("h3", "", `Evidence check · ${result.check.verdict}`), node("p", "", result.check.reason));
    elements.evidence.append(section);
  }
  if (result.steps.length) {
    const details = node("details", "evidence-section");
    details.append(node("summary", "", `Retrieval & tool steps (${result.steps.length})`));
    const list = node("ol", "tool-list");
    for (const step of result.steps) {
      const item = node("li");
      item.append(node("strong", "", step.tool), node("p", "", step.summary));
      list.append(item);
    }
    details.append(list);
    elements.evidence.append(details);
  }
}

function renderCitedText(container, text, result, answerId) {
  const sourceNumbers = new Set(result.sources.map((source) => source.number));
  const paragraphs = text.split(/\n\s*\n/);
  for (const paragraphText of paragraphs) {
    const paragraph = node("p");
    const marker = /\[(\d+)\]/g;
    let start = 0;
    for (const match of paragraphText.matchAll(marker)) {
      paragraph.append(document.createTextNode(paragraphText.slice(start, match.index)));
      const number = Number(match[1]);
      if (sourceNumbers.has(number)) {
        const button = node("button", "citation", `[${number}]`);
        button.type = "button";
        button.setAttribute("aria-label", `Read source ${number} for this answer`);
        button.addEventListener("click", () => {
          renderEvidence(result, answerId);
          openEvidence(button, `${answerId}-source-${number}`);
        });
        paragraph.append(button);
      } else {
        paragraph.append(document.createTextNode(match[0]));
      }
      start = match.index + match[0].length;
    }
    paragraph.append(document.createTextNode(paragraphText.slice(start)));
    container.append(paragraph);
  }
}

function renderAnswer(article, result) {
  const answerId = `answer-${++sequence}`;
  article.id = answerId;
  article.removeAttribute("aria-label");
  article.replaceChildren();
  const label = node("h3", "message-label", "Assistant");
  const noAnswer = result.refused || result.evidenceMissing;
  const state = noAnswer ? "No supported answer" : result.complete ? "Answer" : "Incomplete response";
  label.append(node("span", `answer-state${noAnswer || !result.complete ? " is-caution" : ""}`, state));
  const body = node("div", "message-body");
  renderCitedText(body, result.text || "No answer text was returned.", result, answerId);
  const footer = node("div", "answer-footer");
  const inspect = node("button", "evidence-button", result.sources.length ? `Inspect ${result.sources.length} source${result.sources.length === 1 ? "" : "s"}` : "Inspect response");
  inspect.type = "button";
  inspect.addEventListener("click", () => { renderEvidence(result, answerId); openEvidence(inspect); });
  footer.append(inspect, node("span", "", result.model || "Local pipeline"));
  article.append(label, body, footer);
  renderEvidence(result, answerId);
  const count = result.sources.length;
  announce(noAnswer ? "The assistant could not provide a supported answer." : `Response ready with ${count} cited source${count === 1 ? "" : "s"}.`);
}

function validateResult(result) {
  if (!result || typeof result.text !== "string" || !Array.isArray(result.sources) || !Array.isArray(result.steps)) {
    throw new Error("The assistant returned an unexpected response. Please try again.");
  }
  return {
    text: result.text,
    model: typeof result.model === "string" ? result.model : null,
    refused: result.refused === true,
    evidenceMissing: result.evidence_missing === true,
    complete: result.complete === true,
    sources: result.sources.filter((source) => source && Number.isInteger(source.number) && typeof source.title === "string").map((source) => ({
      number: source.number,
      title: source.title,
      location: typeof source.location === "string" ? source.location : null,
      quotes: Array.isArray(source.quotes) ? source.quotes.filter((quote) => typeof quote === "string") : [],
    })),
    check: result.check && typeof result.check.verdict === "string" ? {
      verdict: result.check.verdict,
      reason: typeof result.check.reason === "string" ? result.check.reason : "No details returned.",
    } : null,
    steps: result.steps.filter((step) => step && typeof step.tool === "string" && typeof step.summary === "string"),
  };
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = elements.question.value.trim();
  if (!question || request || !service) return;
  const mode = new FormData(elements.form).get("mode") || "pipeline";
  request = new AbortController();
  const activeRequest = request;
  showServiceError("");
  addUserMessage(question);
  const pending = addPendingMessage();
  elements.question.value = "";
  updateControls();
  scrollToLatest();
  announce("Retrieving evidence for your question.");
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ question, mode }),
      signal: activeRequest.signal,
    });
    let payload;
    try { payload = await response.json(); }
    catch { throw new Error("The assistant returned an unreadable response. Please try again."); }
    if (!response.ok) throw new Error(payload && typeof payload.error === "string" ? payload.error : "The question could not be completed. Please try again.");
    renderAnswer(pending, validateResult(payload));
  } catch (error) {
    const cancelled = error.name === "AbortError";
    const text = cancelled ? "Request cancelled in this page. The server may still finish processing it." : error.message || "The request failed. Please try again.";
    pending.replaceChildren(node("h3", "message-label", cancelled ? "Request cancelled" : "Could not answer"), node("p", "request-error", text));
    const retry = node("button", "quiet-button", "Use this question again");
    retry.type = "button";
    retry.addEventListener("click", () => { elements.question.value = question; updateControls(); elements.question.focus(); });
    pending.append(retry);
    announce(text);
  } finally {
    if (request === activeRequest) request = null;
    updateControls();
    scrollToLatest();
    elements.question.focus({ preventScroll: true });
  }
}

elements.form.addEventListener("submit", submitQuestion);
elements.question.addEventListener("input", updateControls);
elements.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});
elements.form.addEventListener("change", updateModeHelp);
elements.cancel.addEventListener("click", () => request?.abort());
elements.retry.addEventListener("click", loadStatus);
elements.closeSources.addEventListener("click", () => elements.dialog.close());
elements.dialog.addEventListener("close", restoreEvidencePanel);
elements.dialog.addEventListener("click", (event) => {
  if (event.target !== elements.dialog) return;
  const bounds = elements.dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) elements.dialog.close();
});
narrowScreen.addEventListener("change", () => { if (!narrowScreen.matches && elements.dialog.open) elements.dialog.close(); });
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => { elements.question.value = button.dataset.question; updateControls(); elements.question.focus(); });
});
elements.clear.addEventListener("click", () => {
  if (request) return;
  elements.messages.replaceChildren();
  elements.welcome.hidden = false;
  elements.evidence.replaceChildren(node("p", "no-sources", "Ask a question, then open a citation to inspect its supporting passages."));
  elements.description.textContent = "Inspect an answer’s supporting passages.";
  updateControls();
  announce("Chat cleared. Indexed documents are unchanged.");
  elements.question.focus();
});
loadStatus();
