// @vitest-environment node
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { afterEach, expect, test, vi } from "vitest";

const template = readFileSync(new URL("../public/kg-v2-annotate.html", import.meta.url), "utf8");
const abstractText = "🔎 We use Delta and Delta on Sample, with F1.";
const source = {
  paper_id: "sample",
  title: "Synthetic abstract",
  abstract: abstractText,
  sentences: [{ start_char: 0, end_char: Array.from(abstractText).length }],
};
const gold = {
  schema_version: "kg-v2-gold-1",
  annotation_guide_version: "kg-v2-guide-draft-1",
  papers: [{ paper_id: "sample", abstract_sha256: "fixture", entities: [], reviewed: false }],
};
let dom;

function openPage(stored, packet = { sources: [source], gold }, configureWindow) {
  return new JSDOM(template.replace("/*PACKET*/null", () => JSON.stringify(packet)), {
    url: "https://annotation.test/",
    runScripts: "dangerously",
    beforeParse(window) {
      window.structuredClone = structuredClone;
      window.Range.prototype.getBoundingClientRect = () => ({ top: 100, left: 30, bottom: 120 });
      window.HTMLElement.prototype.scrollIntoView = () => {};
      window.matchMedia = () => ({ matches: false });
      if (stored) window.localStorage.setItem(stored.key, stored.value);
      configureWindow?.(window);
    },
  });
}

function element(id) {
  return dom.window.document.getElementById(id);
}

function selectText(start, end) {
  const { document } = dom.window;
  const reader = element("abstract");
  const range = document.createRange();
  const walker = document.createTreeWalker(reader, dom.window.NodeFilter.SHOW_TEXT);
  let offset = 0;
  let startFound = false;
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const limit = offset + node.length;
    if (!startFound && start < limit) {
      range.setStart(node, start - offset);
      startFound = true;
    }
    if (startFound && end <= limit) {
      range.setEnd(node, end - offset);
      break;
    }
    offset = limit;
  }
  dom.window.getSelection().removeAllRanges();
  dom.window.getSelection().addRange(range);
  document.dispatchEvent(new dom.window.Event("selectionchange"));
}

function choose(key) {
  dom.window.document.body.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key, bubbles: true }));
}

function storedDraft() {
  const storage = dom.window.localStorage;
  const key = storage.key(0);
  return { key, value: storage.getItem(key) };
}

async function importDraft(draft) {
  const input = element("load");
  Object.defineProperty(input, "files", { configurable: true, value: [{ text: async () => JSON.stringify(draft) }] });
  input.dispatchEvent(new dom.window.Event("change"));
  await vi.waitFor(() => expect(element("status").textContent).toBe("已导入标注。"));
}

afterEach(() => {
  dom?.window.close();
  vi.useRealTimers();
});

function inputNotes(value, isComposing = false) {
  const notes = element("notes");
  notes.value = value;
  notes.dispatchEvent(new dom.window.InputEvent("input", { isComposing, bubbles: true }));
}

test("note input cancels pending saves during composition and saves the final text when idle", () => {
  vi.useFakeTimers();
  const idle = vi.fn(callback => setTimeout(callback, 25));
  dom = openPage(undefined, undefined, window => {
    window.setTimeout = setTimeout;
    window.clearTimeout = clearTimeout;
    window.requestIdleCallback = idle;
    window.cancelIdleCallback = clearTimeout;
  });
  const notes = element("notes");
  notes.focus();
  inputNotes("边界");
  vi.advanceTimersByTime(750);
  expect(idle).toHaveBeenCalledTimes(1);
  notes.dispatchEvent(new dom.window.CompositionEvent("compositionstart"));
  inputNotes("边界 shuo", true);
  vi.advanceTimersByTime(3000);
  expect(dom.window.localStorage.length).toBe(0);
  notes.dispatchEvent(new dom.window.CompositionEvent("compositionend"));
  inputNotes("边界说明");
  vi.advanceTimersByTime(775);
  expect(idle).toHaveBeenCalledTimes(2);
  expect(JSON.parse(storedDraft().value).gold.papers[0].boundary_notes).toBe("边界说明");
});

test("blurring or leaving the page saves typed notes immediately without an idle callback", () => {
  dom = openPage();
  const notes = element("notes");
  notes.focus();
  inputNotes("先离开备注框");
  notes.blur();
  expect(JSON.parse(storedDraft().value).gold.papers[0].boundary_notes).toBe("先离开备注框");

  notes.focus();
  inputNotes("然后关闭网页");
  dom.window.dispatchEvent(new dom.window.Event("pagehide"));
  const stored = storedDraft();
  dom.window.close();
  dom = openPage(stored);
  expect(element("notes").value).toBe("然后关闭网页");
});

test("adds permanent marks with Unicode source offsets and selects across existing marks", () => {
  dom = openPage();
  const start = abstractText.indexOf("Delta");
  selectText(start - 1, start + 6);
  element("selection-popup").querySelector('[data-type="Method"]').click();
  expect(element("abstract").querySelector("mark").textContent).toBe("Delta");
  const sampleEnd = abstractText.indexOf("Sample") + "Sample".length;
  selectText(start, sampleEnd);
  choose("2");
  const record = JSON.parse(storedDraft().value).gold.papers[0];
  expect(record.entities[0].occurrences[0]).toMatchObject({ start_char: start - 1, end_char: start + 4 });
  expect(record.entities[1].occurrences[0]).toMatchObject({ source_mention: "Delta and Delta on Sample" });
  expect(element("abstract").textContent).toBe(abstractText);
  expect(element("abstract").querySelector("mark[title*='Dataset']")).not.toBeNull();
});

test.each(["browser storage", "JSON import"])("updates spans from %s after punctuation and formula repairs", async mode => {
  const previousText = "🔎 CC2Vec-a method compares W-BDA $$\\mathbf {^{+}}$$ with S" + "$" + "{}_{YM}$PLC using F1.";
  const replacements = [
    { before: "-", after: " — ", start: 8, end: 9 },
    ...[" $$\\mathbf {^{+}}$$", "$" + "{}_{YM}$"].map((before, i) => {
      const start = Array.from(previousText.slice(0, previousText.indexOf(before))).length;
      return { before, after: i ? "YM" : "⁺", start, end: start + before.length };
    }),
  ];
  const revisedText = "🔎 CC2Vec — a method compares W-BDA⁺ with SYMPLC using F1.";
  const subscript = Array.from(revisedText.slice(0, revisedText.indexOf("YM"))).length;
  const revisedSource = {
    ...source,
    abstract: revisedText,
    sentences: [{ start_char: 0, end_char: Array.from(revisedText).length }],
    subscripts: [[subscript, subscript + 2]],
    abstract_repair: { previous_abstract_sha256: "fixture", edits: replacements },
  };
  const revisedGold = structuredClone(gold);
  revisedGold.papers[0].abstract_sha256 = "revised-fixture";
  const oldDraft = structuredClone(gold);
  oldDraft.papers[0].reviewed = true;
  oldDraft.papers[0].boundary_notes = "original notes";
  oldDraft.papers[0].entities = ["CC2Vec", "W-BDA $$\\mathbf {^{+}}$$", "S" + "$" + "{}_{YM}$PLC", "F1"].map(mention => {
    const start = Array.from(previousText.slice(0, previousText.indexOf(mention))).length;
    return {
      entity_type: mention === "F1" ? "Metric" : "Method", mention,
      occurrences: [{ start_char: start, end_char: start + mention.length, sentence_start: 0, sentence_end: Array.from(previousText).length }],
    };
  });
  const key = 'academic-kg.annotation:[["sample","fixture"]]';
  const value = JSON.stringify({ gold: oldDraft, index: 0 });
  dom = openPage(mode === "browser storage" ? { key, value } : undefined, {
    sources: [revisedSource], gold: revisedGold,
  });
  if (mode === "JSON import") await importDraft(oldDraft);
  else expect(dom.window.localStorage.getItem(key)).toBe(value);

  const migratedKey = 'academic-kg.annotation:[["sample","revised-fixture"]]';
  const saved = JSON.parse(dom.window.localStorage.getItem(migratedKey)).gold.papers[0];
  expect(saved.reviewed).toBe(true);
  expect(saved.boundary_notes).toBe("original notes");
  expect(saved.entities.map(entity => entity.mention)).toEqual(["CC2Vec", "W-BDA⁺", "SYMPLC", "F1"]);
  for (const entity of saved.entities) {
    const span = entity.occurrences[0];
    expect(Array.from(revisedText).slice(span.start_char, span.end_char).join("")).toBe(entity.mention);
  }
  expect(element("abstract").querySelector("mark sub").textContent).toBe("YM");
  expect(element("abstract").textContent).toBe(revisedText);
  const start = revisedText.indexOf("SYMPLC");
  selectText(start, start + "SYMPLC".length);
  expect(element("selected-text").textContent).toBe("SYMPLC");
});

test("imports an older draft, changes and deletes a single occurrence, then undoes and restores it", async () => {
  dom = openPage();
  const draft = structuredClone(gold);
  const spans = [...abstractText.matchAll(/Delta/g)].map(({ index }) => ({
    start_char: index - 1, end_char: index + 4,
    sentence_start: 0, sentence_end: source.sentences[0].end_char,
  }));
  draft.papers[0].entities = [{ entity_type: "Method", mention: "Delta", occurrences: spans, boundary_notes: "legacy note" }];
  draft.papers[0].reviewed = true;
  await importDraft(draft);
  expect(element("abstract").querySelectorAll('mark[data-type="Method"]')).toHaveLength(2);
  element("entities").querySelectorAll(".occurrence-button")[1].click();
  element("edit-type").querySelector('[data-edit-type="Metric"]').click();
  expect(element("abstract").querySelectorAll('mark[data-type="Method"]')).toHaveLength(1);
  expect(element("abstract").querySelector('mark[data-type="Metric"]').textContent).toBe("Delta");
  expect(element("reviewed").checked).toBe(false);
  element("remove").click();
  expect(element("abstract").querySelector('mark[data-type="Metric"]')).toBeNull();
  element("undo").click();
  const stored = storedDraft();
  dom.window.close();
  dom = openPage(stored);
  expect(element("abstract").querySelector('mark[data-type="Metric"]').textContent).toBe("Delta");
  const saved = JSON.parse(stored.value).gold;
  expect(saved.papers[0].entities[0]).toMatchObject({ boundary_notes: "legacy note", occurrences: [spans[0]] });
});
