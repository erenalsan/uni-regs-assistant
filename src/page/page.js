"use strict";

const $ = (id) => document.getElementById(id);
let passages = new Map(); // number in the citation -> passage
let binders = new Map(); // document id -> its binder on the shelf
let levels = {}; // programme -> "bachelor" or "master"
let suggestions = []; // {question, programme}
let isRecorded = false; // the preview without a language model
let asked = ""; // the last question
let active = -1; // place of the highlighted suggestion
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Create an element; everything from the server goes in as text, never as HTML. */
function make(tag, text = "", props = {}) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(text);
  return element;
}

/** "P1, S2; P3" -> [{number: 1, sentences: [2]}, {number: 3, sentences: []}] */
function citations(inside) {
  return [...inside.matchAll(/\bP(\d+)((?:(?!\bP\d).)*)/g)].map(([, number, rest]) => ({
    number: Number(number),
    sentences: [...rest.matchAll(/\b(?:S|Satz|Sentence) ?(\d+)(?:-(\d+))?/g)].flatMap(([, from, to]) =>
      Array.from({ length: Math.max(1, Math.min(50, (to || from) - from + 1)) }, (_, i) => Number(from) + i)),
  }));
}

function citationButton({ number, sentences }) {
  const button = make("button", passages.get(number).label, { type: "button", className: "link cite" });
  button.dataset.number = number;
  button.addEventListener("click", () => openPassage(number, sentences, true));
  return button;
}

/** One line of the answer with **bold** words and citations. */
function inline(line) {
  const nodes = [];
  // split() puts the text between two matches at even places and the matches at odd ones
  line.split(/(\[[^\]]*\bP\d[^\]]*\]|\*\*[^*]+\*\*)/).forEach((part, place) => {
    if (place % 2 === 0) nodes.push(part);
    else if (part.startsWith("**")) nodes.push(make("strong", part.slice(2, -2)));
    else {
      const known = citations(part).filter(({ number }) => passages.has(number));
      if (!known.length) nodes.push(part);
      known.forEach((citation, i) => nodes.push(i ? ", " : "", citationButton(citation)));
    }
  });
  return nodes;
}

/** Paragraphs and lists, the only structure the model uses. */
function showAnswer(text) {
  const target = $("answer-text");
  target.replaceChildren();
  for (const line of text.split("\n").filter((l) => l.trim())) {
    const item = line.match(/^\s*([*-]|\d+\.) +(.*)/);
    if (!item) {
      const paragraph = make("p");
      paragraph.append(...inline(line));
      target.append(paragraph);
      continue;
    }
    const tag = /\d/.test(item[1]) ? "OL" : "UL";
    if (target.lastElementChild?.tagName !== tag) target.append(make(tag));
    const entry = make("li");
    entry.append(...inline(item[2]));
    target.lastElementChild.append(entry);
  }
}

function tableFrom(rows) {
  const cells = rows.map((row) => row.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim()));
  const table = make("table");
  cells.forEach((row, i) => {
    if (row.every((cell) => /^-+$/.test(cell))) return;
    const isHead = i === 0 && cells[1]?.every((cell) => /^-+$/.test(cell));
    const tr = make("tr");
    tr.append(...row.map((cell) => make(isHead ? "th" : "td", cell)));
    table.append(tr);
  });
  const box = make("div", "", { className: "scroll" });
  box.append(table);
  return box;
}

/** The regulation text. "[2] " starts sentence 2; sentences the answer cites are marked. */
function ruleText(lines, sentences) {
  const rule = make("div", "", { className: "rule" });
  let sentence = 0;
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].startsWith("|")) {
      const start = i;
      while (lines[i + 1]?.startsWith("|")) i++;
      rule.append(tableFrom(lines.slice(start, i + 1)));
      continue;
    }
    const paragraph = make("p");
    for (const part of lines[i].split(/(\[\d+\] )/)) {
      const number = part.match(/^\[(\d+)\] $/);
      if (number) {
        sentence = Number(number[1]);
        paragraph.append(make("sup", number[1]));
      } else if (part) paragraph.append(sentences.includes(sentence) ? make("span", part, { className: "marked" }) : part);
    }
    rule.append(paragraph);
  }
  return rule;
}

function quotesBox(quotes) {
  const box = make("details", "", { className: "quotes" });
  box.append(make("summary", "Rules this text refers to", { lang: "en" }), ...quotes.map((quote) => make("p", quote)));
  return box;
}

/** Show a passage. Without a cited sentence the whole passage gets a stroke in the margin. */
function openPassage(number, sentences = [], move = false) {
  const passage = passages.get(number);
  const isNew = document.querySelector('[data-number][aria-current="true"]')?.dataset.number !== String(number);
  const rule = ruleText(passage.lines, sentences);
  rule.querySelectorAll(".marked").forEach((mark, i) => mark.style.setProperty("--place", Math.min(i, 6)));
  if (passage.cited && !rule.querySelector(".marked")) rule.classList.add("cited");

  const origin = make("p", `${passage.document}${passage.part ? `, part ${passage.part.replace("/", " of ")}` : ""}. `,
    { className: "origin" });
  origin.append(make("a", "Open the original document", { href: passage.url, target: "_blank", rel: "noopener", lang: "en" }));
  $("passage").replaceChildren(make("h3", `${passage.ref} ${passage.title}`), origin, rule);
  if (passage.quotes.length) $("passage").append(quotesBox(passage.quotes));

  for (const button of document.querySelectorAll("[data-number]")) {
    button.setAttribute("aria-current", String(Number(button.dataset.number) === number));
  }
  $("source").hidden = false;
  if (isNew && !calm.matches) { // the sheet unrolls
    $("passage").animate({ clipPath: ["inset(0 0 100% 0)", "inset(0)"] },
      { duration: 450, easing: "cubic-bezier(.2, .7, .2, 1)" });
  }
  if (move && matchMedia("(max-width: 56rem)").matches) {
    $("passage").focus({ preventScroll: true });
    $("source").scrollIntoView({ behavior: calm.matches ? "auto" : "smooth" });
  }
}

function passageButton(passage, className) {
  const button = make("button", passage.label, { type: "button", className });
  button.dataset.group = binders.get(passage.doc)?.dataset.group;
  button.dataset.number = passage.number;
  button.addEventListener("click", () => openPassage(passage.number, passage.sentences, true));
  return button;
}

/** One binder per document. It opens the original; amendments are the thin ones next to their regulation. */
function binder(doc, place) {
  const link = make("a", "", { href: doc.url, target: "_blank", rel: "noopener", title: doc.name, className: "binder" });
  link.setAttribute("aria-label", doc.name);
  link.classList.toggle("thin", doc.amendment);
  Object.assign(link.dataset, { group: doc.group, programme: doc.programme, level: doc.level });
  link.style.setProperty("--place", place);
  link.append(make("span", doc.spine, { className: "spine" }));
  return link;
}

/** Fade the binders of other programmes (the rule of scripts/programme.py) and those an answer did not search. */
function fadeBinders(searched = [...binders.keys()]) {
  const programme = $("programme").value;
  const general = `FIM (all ${levels[programme]} programmes)`;
  for (const [id, { classList, dataset }] of binders) {
    const applies = !programme || [programme, general].includes(dataset.programme);
    classList.remove("read", "cited"); // the raised binders belong to the answer before
    classList.toggle("out", !applies || !searched.includes(id));
  }
}

function showScope() {
  fadeBinders();
  setMood("idle");
  const programme = $("programme").value;
  const count = $("shelf").querySelectorAll(".binder:not(.out)").length;
  $("caption").textContent = programme ? `${count} of ${binders.size} documents apply to ${programme}.`
    : `${binders.size} documents. Choose your programme to keep only the ones that apply to you.`;
}

/** Pull the binders the answer comes from out of the shelf; the ones only read come out a little. */
function pullBinders(cited, uncited, searched) {
  fadeBinders(searched);
  for (const { doc } of uncited) binders.get(doc)?.classList.add("read");
  for (const { doc } of cited) binders.get(doc)?.classList.add("cited");
  const count = new Set(cited.map(({ doc }) => doc)).size;
  if (cited.length) $("caption").textContent = `The answer comes from ${count === 1 ? "one document" : `${count} documents`}.`;
  else if (uncited.length) $("caption").textContent = "The raised documents were read, but the answer cites none of them.";
  if (searched.length < binders.size) {
    $("caption").append(` ${searched.length} of ${binders.size} were searched for this question.`);
  }
  const first = $("shelf").querySelector(".cited");
  if (first) $("shelf").scrollLeft = first.offsetLeft - 24; // on a phone the shelf is wider than the screen
}

function show(question, reply) {
  passages = new Map(reply.passages.map((passage) => [passage.number, { ...passage, sentences: [] }]));
  for (const [inside] of reply.answer.matchAll(/\[[^\]]*\bP\d[^\]]*\]/g)) {
    for (const { number, sentences } of citations(inside)) {
      const passage = passages.get(number);
      if (passage) Object.assign(passage, { cited: true, sentences: [...passage.sentences, ...sentences] });
    }
  }
  const all = [...passages.values()];
  const cited = all.filter((passage) => passage.cited);
  const uncited = all.filter((passage) => !passage.cited);

  pullBinders(cited, uncited, reply.searched);
  $("answer").querySelector("h2").textContent = reply.covered ? question : "No answer found in the regulations";
  showAnswer(reply.answer);
  $("advice").hidden = reply.covered;
  $("tabs").replaceChildren(...cited.map((passage) => passageButton(passage, "")));
  $("uncited").replaceChildren();
  if (uncited.length) {
    $("uncited").append(make("div", cited.length ? "Also read, but not cited:" : "Passages that were read:"),
      ...uncited.map((passage) => passageButton(passage, "link")));
  }
  $("source").hidden = true;
  $("result").hidden = false;
  if (cited.length) openPassage(cited[0].number, cited[0].sentences);
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/** The old question stays readable but selected, so typing replaces it. A phone would open its keyboard over the answer. */
function readyForNext() {
  if (matchMedia("(pointer: coarse)").matches) return $("question").blur();
  $("question").focus({ preventScroll: true });
  if ($("question").value.trim() === asked) $("question").select(); // else the next question is already being typed
}

/** The words of the field; the question that was just answered does not count as a search. */
function typedWords() {
  const text = $("question").value.trim();
  return text === asked ? [] : text.toLowerCase().split(/\s+/).filter(Boolean);
}

/** Up to five suggestions with all typed words, first one of each programme. */
function matching(words) {
  const programme = $("programme").value;
  const fitting = suggestions.filter((entry) => (!programme || !entry.programme || entry.programme === programme)
    && words.every((word) => entry.question.toLowerCase().includes(word)));
  const isFirst = (entry) => fitting.find((other) => other.programme === entry.programme) === entry;
  return [...fitting.filter(isFirst), ...fitting.filter((entry) => !isFirst(entry))].slice(0, 5);
}

/** The question with the typed words in bold; yellow is only for what an answer cites. */
function withBold(question, words) {
  if (!words.length) return [question];
  const pattern = words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  const parts = question.split(new RegExp(`(${pattern})`, "i"));
  return parts.map((part, place) => (place % 2 ? make("strong", part) : part));
}

/** Highlight a suggestion and raise the binders of its programme a little. */
function activate(place) {
  active = place;
  const options = [...$("suggestions").children];
  options.forEach((option, i) => option.setAttribute("aria-selected", String(i === place)));
  if (options[place]) $("question").setAttribute("aria-activedescendant", options[place].id);
  else $("question").removeAttribute("aria-activedescendant");
  const programme = options[place]?.dataset.programme;
  for (const { classList, dataset } of binders.values()) {
    classList.toggle("hint", Boolean(programme) && dataset.programme === programme);
  }
}

function suggestionItem({ question, programme }, place, words) {
  const item = make("li", "", { id: `suggestion-${place}`, role: "option" });
  const regulation = [...binders.values()].find(({ dataset }) => dataset.programme === programme);
  item.dataset.group = regulation?.dataset.group ?? "0";
  const text = make("span");
  text.append(...withBold(question, words));
  item.append(text);
  if (programme) {
    item.dataset.programme = programme;
    item.append(make("small", programme));
  }
  item.addEventListener("pointermove", () => active !== place && activate(place));
  item.addEventListener("click", () => askThis(question));
  return item;
}

function openBubble() {
  if ($("ask").disabled) return;
  const words = typedWords();
  const found = matching(words);
  $("suggestions").replaceChildren(...found.map((entry, place) => suggestionItem(entry, place, words)));
  $("no-match").hidden = found.length > 0;
  $("bubble").hidden = !found.length && !isRecorded; // with a language model every question works
  $("question").setAttribute("aria-expanded", String(!$("bubble").hidden));
  activate(defaultPlace());
}

/** Only the preview needs one of its own questions, so only there Enter takes the first suggestion. */
const defaultPlace = () => (isRecorded && typedWords().length ? 0 : -1);

function closeBubble() {
  $("bubble").hidden = true;
  $("question").setAttribute("aria-expanded", "false");
  activate(-1);
}

function bubbleKeys(event) {
  if (event.isComposing) return;
  const options = $("suggestions").children;
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (step) {
    event.preventDefault();
    if ($("bubble").hidden) return openBubble();
    // one place more than there are suggestions: -1 is the typed text itself
    activate((active + 1 + step + options.length + 1) % (options.length + 1) - 1);
  } else if ($("bubble").hidden) return;
  else if (event.key === "Escape") closeBubble();
  else if (event.key === "Enter" && options[active]) {
    event.preventDefault();
    options[active].click();
  }
}

function askThis(question) {
  $("question").value = question;
  $("form").requestSubmit();
}

/** The face of the clerk next to the shelf: idle, thinking, found or sorry. */
function setMood(mood) {
  $("clerk").dataset.mood = mood;
}

/** The first question moves the page from the wall to the desk. */
function clearDesk() {
  const change = () => document.body.classList.add("asked");
  if (document.body.classList.contains("asked")) return;
  if (!document.startViewTransition || calm.matches) return change();
  document.startViewTransition(change).ready.catch(() => {}); // skipped in a hidden tab, the change happens anyway
}

async function ask(event) {
  event.preventDefault();
  if ($("ask").disabled || !$("question").value.trim()) return; // Enter and the examples also work while a question is running
  const question = asked = $("question").value.trim();
  closeBubble();
  $("ask").disabled = $("programme").disabled = $("effort").disabled = true;
  $("result").hidden = true;
  scrollTo({ top: 0 }); // the question bar is also used from further down
  document.body.classList.remove("arriving");
  document.body.classList.add("searching");
  clearDesk();
  showScope();
  setMood("thinking");
  const think = $("effort").value === "thorough"; // the model thinks before it answers
  setStatus(think ? "Let me think about that. It can take a minute."
    : isRecorded ? "Let me look that up." : "Let me look that up. The first question takes longer.");
  // a recorded answer is there at once; this keeps the thinking clerk visible
  const pause = new Promise((resolve) => setTimeout(resolve, isRecorded && !calm.matches ? 1400 : 0));
  try {
    const body = JSON.stringify({ question, programme: $("programme").value, think });
    const response = await fetch("ask", { method: "POST", body });
    const reply = await response.json();
    if (!response.ok) throw new Error(reply.error || "The server could not answer. Ask again.");
    await pause;
    setStatus("");
    show(question, reply);
    setMood(reply.covered ? "found" : "sorry");
  } catch (error) {
    setMood("sorry");
    // fetch() throws a TypeError without a connection, json() a SyntaxError when a proxy answers instead of the server
    const isOwn = !(error instanceof TypeError || error instanceof SyntaxError);
    setStatus(isOwn ? error.message : "The server does not answer. Check that it is running, then ask again.", true);
  } finally {
    $("ask").disabled = $("programme").disabled = $("effort").disabled = false;
    document.body.classList.remove("searching");
    readyForNext();
  }
}

function exampleItem(question) {
  const button = make("button", question, { type: "button" });
  button.addEventListener("click", () => askThis(question));
  const item = make("li");
  item.append(button);
  return item;
}

function listen() {
  const input = $("question");
  $("form").addEventListener("submit", ask);
  $("programme").addEventListener("change", showScope);
  input.addEventListener("keydown", bubbleKeys);
  input.addEventListener("input", openBubble);
  input.addEventListener("click", () => {
    if (!$("bubble").hidden) return; // a second click places the cursor
    // after the browser has placed the cursor, unless typing was faster
    setTimeout(() => asked && input.value.trim() === asked && input.select());
    openBubble();
  });
  input.addEventListener("blur", closeBubble);
  $("bubble").addEventListener("mousedown", (event) => event.preventDefault()); // the field keeps the focus
  $("bubble").addEventListener("pointerleave", () => activate(defaultPlace()));
}

async function start() {
  listen();
  const info = await (await fetch("info")).json();
  levels = info.programmes;
  suggestions = info.suggestions;
  isRecorded = info.recorded;
  $("programme").append(...Object.keys(levels).map((name) => make("option", name)));
  binders = new Map(info.documents.map((doc, place) => [doc.id, binder(doc, place)]));
  $("shelf").append(...binders.values());
  $("any-answer").hidden = !isRecorded; // only quick answers were recorded
  $("choose-answer").hidden = isRecorded;
  if (isRecorded) $("question").placeholder = "Type a word, choose a question";
  const known = info.examples.filter((question) => suggestions.some((entry) => entry.question === question));
  $("examples").querySelector("ul").append(...known.map(exampleItem));
  showScope();
  $("ask").disabled = false; // disabled in the HTML until the page knows its documents
}

start().catch(() => setStatus("The server does not answer. Check that it is running, then reload the page.", true));
