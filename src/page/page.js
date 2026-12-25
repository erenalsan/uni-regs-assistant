"use strict";

const $ = (id) => document.getElementById(id);
let passages = new Map(); // number in the citation -> passage
let binders = new Map(); // document id -> its binder on the shelf
let levels = {}; // programme -> "bachelor" or "master"
let suggestions = []; // {question, programme}
let isRecorded = false; // the preview without a language model
let asked = ""; // the last question
let patrol = 0; // number of the current search of the cat; a new number ends the one before
let stroll = 0; // number of the current walk; a new number ends the one before
let seat = null; // the binder he sits above, null for his own place at the right end
let active = -1; // place of the highlighted suggestion
// walk.webp: one stride of a real cat. Its length is in heights of the cat, `last` is the picture he stops in.
const STRIDE = { pictures: 36, length: 1.02, perSecond: 1.7, last: 26 };
// tap.webp: from the last picture of the stride he lifts a paw (0-6), hits what is below him (7-10), lifts it again (11-14).
const LIFT = [0, 1, 2, 3, 4, 5, 6];
const HIT = [7, 8, 9, 10, 11, 12, 13, 14];
const TAP = { order: [...LIFT, ...HIT, ...HIT, ...LIFT.toReversed()], hit: 9, pause: 50 };
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Create an element; everything from the server goes in as text, never as HTML. */
function make(tag, text = "", props = {}) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(text);
  return element;
}

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

// ---------- The answer and its passages ----------

/** "P1, S2; P3" -> [{number: 1, sentences: [2]}, {number: 3, sentences: []}] */
function citations(inside) {
  return [...inside.matchAll(/\bP(\d+)((?:(?!\bP\d).)*)/g)].map(([, number, rest]) => ({
    number: Number(number),
    sentences: [...rest.matchAll(/\b(?:S|Satz|Sentence) ?(\d+)(?:-(\d+))?/g)].flatMap(([, from, to]) =>
      Array.from({ length: Math.max(1, Math.min(50, (to || from) - from + 1)) }, (_, i) => Number(from) + i)),
  }));
}

/** The citations of a whole answer. */
const citationsIn = (text) => [...text.matchAll(/\[[^\]]*\bP\d[^\]]*\]/g)].flatMap(([inside]) => citations(inside));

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

/** Highlight the tab and the citations of the open passage. */
function markCurrent(number) {
  for (const button of document.querySelectorAll("[data-number]")) {
    button.setAttribute("aria-current", String(Number(button.dataset.number) === number));
  }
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

  markCurrent(number);
  $("source").dataset.group = binders.get(passage.doc)?.dataset.group;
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

// ---------- The shelf ----------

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

/** Back to the shelf without an answer: which documents apply to the chosen programme. */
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
  const source = cited[0] ?? uncited[0];
  if (source) playWith(binders.get(source.doc));
}

// ---------- Showing a reply ----------

/** The complete reply: the answer, a tab for every cited passage and the first of them opened. */
function show(question, reply) {
  passages = new Map(reply.passages.map((passage) => [passage.number, { ...passage, sentences: [] }]));
  for (const { number, sentences } of citationsIn(reply.answer)) {
    const passage = passages.get(number);
    if (passage) Object.assign(passage, { cited: true, sentences: [...passage.sentences, ...sentences] });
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

/** While it is being worked on, a screen reader waits and nothing on the desk can be opened. */
function setBusy(isBusy) {
  $("answer").ariaBusy = String(isBusy);
  $("answer-text").inert = $("source").inert = isBusy;
}

function setActivity(text) {
  $("activity").querySelector("span").textContent = text;
}

/** The desk until the passages are found: the question and an empty sheet. */
function showSearch(question) {
  passages = new Map();
  $("answer").querySelector("h2").textContent = question;
  for (const id of ["answer-text", "tabs", "uncited", "passage"]) $(id).replaceChildren();
  $("source").dataset.group = "0";
  $("advice").hidden = true;
  $("source").hidden = $("result").hidden = false;
  setActivity("Searching the documents");
  setBusy(true);
}

/** Leaf through the passages the model is reading, until it cites one. */
async function leafThrough(mine) {
  const numbers = [...passages.keys()];
  for (let i = 0; mine === patrol && !$("answer-text").querySelector(".cite"); i++) {
    openPassage(numbers[i % numbers.length]);
    if (calm.matches) return;
    await wait(1800);
  }
}

function showReading(found, mine) {
  passages = new Map(found.map((passage) => [passage.number, passage]));
  $("tabs").replaceChildren(...found.map((passage) => passageButton(passage, "")));
  setActivity(`Reading ${found.length === 1 ? "one passage" : `${found.length} passages`}`);
  leafThrough(mine);
}

/** An unfinished answer without the half of a citation or of the ** for bold words. Opens what it cites last. */
function showDraft(answer) {
  let text = answer.replace(/\[[^\]]*$/, "");
  if (text.split("**").length % 2 === 0) text = text.replace(/\*\*(?!.*\*\*)/s, "");
  if (!text.trim()) return;
  const countCites = () => $("answer-text").querySelectorAll(".cite").length;
  const before = countCites();
  showAnswer(text);
  setActivity("Writing the answer");
  const last = citationsIn(text).filter(({ number }) => passages.has(number)).at(-1);
  if (!last) return;
  passages.get(last.number).cited = true;
  if (countCites() > before) openPassage(last.number, last.sentences);
  else markCurrent(last.number); // the buttons in the text are new
}

/** Show the work on the answer. Asks again and again, because not every proxy passes on a stream. */
async function followDraft(id, mine) {
  while (mine === patrol) {
    await wait(400);
    const draft = await fetch(`draft?${id}`).then((response) => response.json()).catch(() => ({}));
    if (mine !== patrol || !draft.passages?.length) continue;
    if (!passages.size) showReading(draft.passages, mine);
    showDraft(draft.answer);
  }
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

// ---------- The question field and its suggestions ----------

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

/** The suggestions with all typed words as [programme, questions], in the order of the shelf. */
function matching(words) {
  const programme = $("programme").value;
  const fitting = suggestions.filter((entry) => (!programme || !entry.programme || entry.programme === programme)
    && words.every((word) => entry.question.toLowerCase().includes(word)));
  return [...new Set([...binders.values()].map(({ dataset }) => dataset.programme)), null]
    .map((name) => [name, fitting.filter((entry) => entry.programme === name).map(({ question }) => question)])
    .filter(([, questions]) => questions.length);
}

/** The question with the typed words in bold; yellow is only for what an answer cites. */
function withBold(question, words) {
  if (!words.length) return [question];
  const pattern = words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  const parts = question.split(new RegExp(`(${pattern})`, "i"));
  return parts.map((part, place) => (place % 2 ? make("strong", part) : part));
}

const options = () => [...$("suggestions").querySelectorAll('[role="option"]')];

/** The regulation of a programme; its amendments stand behind it. */
const programmeBinder = (programme) => [...binders.values()].find(({ dataset }) => dataset.programme === programme);

/** Highlight a suggestion and raise the binders of its programme a little. */
function activate(place) {
  active = place;
  options().forEach((option, i) => option.setAttribute("aria-selected", String(i === place)));
  const option = options()[place];
  if (option) $("question").setAttribute("aria-activedescendant", option.id);
  else $("question").removeAttribute("aria-activedescendant");
  const programme = option?.dataset.programme;
  for (const { classList, dataset } of binders.values()) {
    classList.toggle("hint", Boolean(programme) && dataset.programme === programme);
  }
}

function suggestionItem(question, programme, words) {
  const item = make("li", "", { role: "option" });
  item.dataset.group = programmeBinder(programme)?.dataset.group ?? "0";
  if (programme) item.dataset.programme = programme;
  item.append(...withBold(question, words));
  item.addEventListener("pointermove", () => item.ariaSelected !== "true" && activate(options().indexOf(item)));
  item.addEventListener("click", () => askThis(question));
  return item;
}

/** The name of a programme and its questions. */
function suggestionSection([programme, questions], words) {
  const items = questions.map((question) => suggestionItem(question, programme, words));
  if (!programme) return items;
  const head = make("li", programme, { role: "presentation", className: "section" });
  head.dataset.group = programmeBinder(programme).dataset.group;
  head.append(make("small", String(questions.length)));
  return [head, ...items];
}

/** Show the suggestions that fit the typed words. */
function openBubble() {
  if ($("ask").disabled) return;
  const words = typedWords();
  const found = matching(words);
  $("suggestions").replaceChildren(...found.flatMap((section) => suggestionSection(section, words)));
  options().forEach((option, place) => { option.id = `suggestion-${place}`; });
  $("no-match").hidden = found.length > 0;
  $("bubble").hidden = !found.length && !isRecorded; // with a language model every question works
  $("question").setAttribute("aria-expanded", String(!$("bubble").hidden));
  $("suggestions").scrollTop = 0;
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
  const count = options().length;
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (step) {
    event.preventDefault();
    if ($("bubble").hidden) return openBubble();
    // one place more than there are suggestions: -1 is the typed text itself
    activate((active + 1 + step + count + 1) % (count + 1) - 1);
    options()[active]?.scrollIntoView({ block: "nearest" });
  } else if ($("bubble").hidden) return;
  else if (event.key === "Escape") closeBubble();
  else if (event.key === "Enter" && options()[active]) {
    event.preventDefault();
    options()[active].click();
  }
}

function askThis(question) {
  $("question").value = question;
  $("form").requestSubmit();
}

// ---------- The cat ----------

/** Where the cat stands above a binder, or at the right end of the shelf. */
function spotAbove(binder) {
  const all = [...binders.values()];
  const [start, last] = [all[0].offsetLeft, all.at(-1)];
  const end = last.offsetLeft + last.offsetWidth - $("clerk").offsetWidth;
  const wanted = binder ? binder.offsetLeft + (binder.offsetWidth - $("clerk").offsetWidth) / 2 : end;
  return Math.max(start, Math.min(end, wanted));
}

/** Put the cat above a binder without a walk. On a phone the shelf is wider than the screen and follows him. */
function sit(binder, behavior = "auto") {
  const to = spotAbove(binder);
  stroll++;
  seat = binder;
  $("clerk").classList.remove("walking", "tapping");
  $("clerk").style.transform = `translateX(${to}px)`;
  $("shelf").scrollTo({ left: to - ($("shelf").clientWidth - $("clerk").offsetWidth) / 2, behavior });
  return to;
}

/** Show him at a place of the shelf in one picture of his stride. */
function showStep(x, picture) {
  $("clerk").style.transform = `translateX(${x}px)`;
  const [column, row] = [picture % 6, Math.floor(picture / 6)];
  $("clerk").querySelector(".walk").style.backgroundPosition = `${column * 20}% ${row * 20}%`;
}

/** The part of the way done after a part of the time: he sets off and stops softly within `ramp`. */
function gently(time, ramp) {
  if (time > .5) return 1 - gently(1 - time, ramp);
  return time < ramp ? time * time / (2 * ramp * (1 - ramp)) : (time - ramp / 2) / (1 - ramp);
}

/** Walk to a binder and sit down above it. False if he was sent somewhere else on the way. */
async function walkTo(binder) {
  const clerk = $("clerk");
  const from = new DOMMatrix(getComputedStyle(clerk).transform).m41;
  const to = sit(binder, calm.matches ? "auto" : "smooth");
  const mine = stroll;
  // one picture for each piece of the way, so his paws stay where they touch the shelf
  const step = STRIDE.length * clerk.offsetHeight / STRIDE.pictures * Math.sign(to - from);
  const steps = Math.round((to - from) / step) || 0;
  if (calm.matches || steps < 3) return true;
  const seconds = Math.min(steps / STRIDE.pictures / STRIDE.perSecond + .3, 3.6);
  const ramp = Math.min(.3 / seconds, .5);
  const show = (left) =>
    showStep(to - left * step, (STRIDE.last + STRIDE.pictures - left % STRIDE.pictures) % STRIDE.pictures);
  clerk.classList.add("walking");
  clerk.classList.toggle("to-left", to < from);
  show(steps);
  const start = performance.now();
  for (let time = 0; time < 1;) {
    time = Math.min((await new Promise(requestAnimationFrame) - start) / 1000 / seconds, 1);
    if (mine !== stroll) return false;
    show(steps - Math.round(steps * gently(time, ramp)));
  }
  clerk.classList.remove("walking");
  return true;
}

/** Walk to a binder and hit it twice with a paw, like a toy. */
async function playWith(binder) {
  if (!await walkTo(binder) || calm.matches) return;
  const mine = stroll;
  const paw = $("clerk").querySelector(".tap");
  for (const picture of TAP.order) {
    paw.style.backgroundPosition = `${picture % 5 * 25}% ${Math.floor(picture / 5) * 50}%`;
    $("clerk").classList.add("tapping"); // in the same frame in which the walk ends
    if (picture === TAP.hit) wobble(binder);
    await wait(TAP.pause);
    if (mine !== stroll) return;
  }
  $("clerk").classList.remove("tapping");
}

/** A binder that was hit sinks a little and swings back. */
function wobble(binder) {
  const swing = ["0", "1.6deg", "-1.1deg", ".5deg", "0"];
  binder.animate({ rotate: swing, translate: ["0", "0 5px", "0", "0", "0"] }, { duration: 380, easing: "ease-out" });
}

/** While the answer is being written the cat looks at one binder after the other, always one close to him. */
async function searchShelf(mine) {
  while (mine === patrol && !calm.matches) {
    const others = [...$("shelf").querySelectorAll(".binder:not(.out)")].filter((binder) => binder !== seat);
    const way = (binder) => Math.abs(spotAbove(binder) - spotAbove(seat));
    const near = others.sort((a, b) => way(a) - way(b)).slice(0, 5);
    const next = near[Math.floor(Math.random() * near.length)];
    if (!next) return;
    await playWith(next);
    if (mine !== patrol) return;
    next.classList.add("hint");
    await wait(700);
    if (mine === patrol) next.classList.remove("hint");
  }
}

function endSearch() {
  patrol++;
  setBusy(false);
  activate(-1); // lowers the binder he was looking at
}

/** The mood of the cat: idle, thinking, found or sorry. */
function setMood(mood) {
  $("clerk").dataset.mood = mood;
}

// ---------- Asking ----------

/** The first question moves the page from the wall to the desk. */
async function clearDesk() {
  const change = () => {
    document.body.classList.add("asked");
    sit(seat); // everything on the shelf has a new size
  };
  if (document.body.classList.contains("asked")) return;
  if (!document.startViewTransition || calm.matches) return change();
  const transition = document.startViewTransition(change);
  transition.ready.catch(() => {}); // skipped in a hidden tab, the change happens anyway
  return transition.updateCallbackDone;
}

/** Send the question, let the cat search meanwhile, then show the reply or the error. */
async function ask(event) {
  event.preventDefault();
  if ($("ask").disabled || !$("question").value.trim()) return; // Enter and the examples also work while a question is running
  const question = asked = $("question").value.trim();
  closeBubble();
  $("ask").disabled = $("programme").disabled = true;
  $("result").hidden = true;
  scrollTo({ top: 0 }); // the question bar is also used from further down
  document.body.classList.remove("arriving");
  document.body.classList.add("searching");
  showScope();
  setMood("thinking");
  const mine = ++patrol;
  const id = String(Math.random());
  clearDesk().then(() => {
    if (mine !== patrol) return; // the answer was faster than the change of the page
    showSearch(question);
    searchShelf(mine);
    if (!isRecorded) followDraft(id, mine);
  });
  setStatus(isRecorded ? "Let me look that up." : "Let me look that up. The first question takes longer.");
  // a recorded answer is there at once; the cat needs a moment to search
  const pause = wait(isRecorded && !calm.matches ? 1400 : 0);
  try {
    const body = JSON.stringify({ question, programme: $("programme").value, id });
    const response = await fetch("ask", { method: "POST", body });
    const reply = await response.json();
    if (!response.ok) throw new Error(reply.error || "The server could not answer. Ask again.");
    await pause;
    endSearch();
    setStatus("");
    show(question, reply);
    setMood(reply.covered ? "found" : "sorry");
  } catch (error) {
    endSearch();
    $("result").hidden = true; // an unfinished answer may miss a condition
    setMood("sorry");
    // fetch() throws a TypeError without a connection, json() a SyntaxError when a proxy answers instead of the server
    const isOwn = !(error instanceof TypeError || error instanceof SyntaxError);
    setStatus(isOwn ? error.message : "The server does not answer. Check that it is running, then ask again.", true);
  } finally {
    $("ask").disabled = $("programme").disabled = false;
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
  $("programme").addEventListener("change", () => {
    showScope();
    walkTo(programmeBinder($("programme").value));
  });
  addEventListener("resize", () => binders.size && sit(seat));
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
  sit([...binders.values()][Math.floor(binders.size / 2)]);
  if (isRecorded) $("question").placeholder = `Type a word or choose one of ${suggestions.length} questions`;
  const known = info.examples.filter((question) => suggestions.some((entry) => entry.question === question));
  $("examples").querySelector("ul").append(...known.map(exampleItem));
  showScope();
  walkTo(null);
  $("ask").disabled = false; // disabled in the HTML until the page knows its documents
}

start().catch(() => setStatus("The server does not answer. Check that it is running, then reload the page.", true));
