// @vitest-environment node
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { afterEach, expect, test, vi } from "vitest";

const template = readFileSync(new URL("../public/kg-v2-lexicon-review.html", import.meta.url), "utf8");
const cases = [
  { id: "R01", paper_id: "p1", abstract: "We evaluate a C++\n benchmark. /*PACKET*/", entity_type: "Dataset", normalized_mention: "c++ benchmark" },
  { id: "R02", paper_id: "p2", abstract: "The F1 score improves.", entity_type: "Metric", normalized_mention: "f1 score" },
];
const completed = { reviewer: "Reviewer A", items: [{ id: "R01", verdict: "accept", notes: "具名资源" },
                                            { id: "R02", verdict: "unsure", notes: "" }] };
let dom;

function openPage(packet, stored, configure) {
  const html = packet ? template.replace("/*PACKET*/null", () => JSON.stringify(packet).replaceAll("<", "\\u003c")) : template;
  dom = new JSDOM(html, { url: "https://lexicon.test/", runScripts: "dangerously", beforeParse(window) {
    if (stored) window.localStorage.setItem(stored.key, stored.value);
    configure?.(window);
  } });
}

function element(id) {
  return dom.window.document.getElementById(id);
}

function type(id, value) {
  const input = element(id);
  input.value = value;
  input.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
}

function importFile(id, data) {
  const input = element(id);
  Object.defineProperty(input, "files", { configurable: true, value: [{ text: async () => JSON.stringify(data) }] });
  input.dispatchEvent(new dom.window.Event("change"));
}

afterEach(() => dom?.window.close());

test("shows the exact abstract, highlights literal punctuation, and loads archived judgments", () => {
  openPage({ cases, review: completed });
  expect(element("progress").textContent).toBe("已复核 2 / 2");
  expect(element("reviewer").value).toBe("Reviewer A");
  expect(element("notes").value).toBe("具名资源");
  expect(element("abstract").textContent).toBe(cases[0].abstract);
  expect(element("abstract").querySelector("mark").textContent).toBe("C++\n benchmark");
  expect(dom.window.document.querySelector('[data-verdict="accept"]').getAttribute("aria-pressed")).toBe("true");
});

test("saves progress, restores the same batch, and keeps it out of another batch", async () => {
  openPage();
  importFile("case-file", cases);
  await vi.waitFor(() => expect(element("mention").textContent).toBe("c++ benchmark"));
  type("reviewer", "Reviewer A");
  type("notes", "选区完整");
  dom.window.document.querySelector('[data-verdict="reject"]').click();
  const storage = dom.window.localStorage;
  const key = storage.key(0);
  const saved = { key, value: storage.getItem(key) };
  dom.window.close();
  openPage({ cases }, saved);
  expect(element("progress").textContent).toBe("已复核 1 / 2");
  expect(element("mention").textContent).toBe("f1 score");
  element("previous").click();
  expect(element("notes").value).toBe("选区完整");
  dom.window.close();
  openPage({ cases: cases.map((row) => ({ ...row, abstract: `${row.abstract} A second packet.` })) }, saved);
  expect(element("progress").textContent).toBe("已复核 0 / 2");
});

test("rejects a mismatched review and exports the scoring contract", async () => {
  let blob;
  let name;
  openPage({ cases, review: completed }, undefined, (window) => {
    window.Blob = class { constructor(parts) { blob = parts[0]; } };
    window.URL.createObjectURL = () => "blob:fixture";
    window.URL.revokeObjectURL = () => {};
    window.HTMLAnchorElement.prototype.click = function () { name = this.download; };
  });
  importFile("review-file", { ...completed, candidate_scope: "a different packet" });
  await vi.waitFor(() => expect(element("status").textContent).toMatch(/不匹配/));
  expect(element("progress").textContent).toBe("已复核 2 / 2");
  element("download").click();
  expect(name).toBe("lexicon-review.json");
  expect(JSON.parse(blob)).toMatchObject(completed);
});

test("summarizes decisive verdicts, filters the queue, and shows original boundary notes", () => {
  const list = [
    ...cases,
    { ...cases[0], id: "R03", paper_id: "p3" },
    { ...cases[1], id: "R04", paper_id: "p4" },
  ];
  const review = { reviewer: completed.reviewer, items: [
    { ...completed.items[0], verdict_as_submitted: "接受（边界）" },
    completed.items[1],
    { id: "R03", verdict: "reject", notes: "" },
    { id: "R04", verdict: null, notes: "" },
  ] };
  openPage({ cases: list, review });
  const page = dom.window.document;
  expect(element("precision").textContent).toBe("50.0%（1 / 2 条明确判断）");
  expect(Array.from(element("type-counts").rows[1].cells, (node) => node.textContent)).toEqual(["Dataset", "1", "1", "0", "0"]);
  page.querySelector('[data-filter="accept"]').click();
  expect(element("queue").querySelectorAll("button")).toHaveLength(1);
  expect(element("candidate-meta").textContent).toBe("R01 · Dataset");
  expect(element("submitted").textContent).toBe("原复核判断 · 接受（边界）");
  page.querySelector('[data-verdict="unsure"]').click();
  expect(element("submitted").hidden).toBe(true);
  expect(element("precision").textContent).toBe("0.0%（0 / 1 条明确判断）");
  expect(element("queue").textContent).toBe("当前筛选没有候选。");
  element("pending").click();
  expect(element("candidate-meta").textContent).toBe("R04 · Metric");
  expect(page.querySelector('[data-filter="pending"]').getAttribute("aria-pressed")).toBe("true");
});

test("keeps evidence review drafts resumable and exports unchanged candidate fields with boolean judgments", async () => {
  const evidenceCases = cases.map((row, index) => ({
    ...row, review_id: `review-${index}`, evidence_sentence: row.abstract.split(" /*PACKET*/")[0],
  }));
  const packet = { cases: evidenceCases, evidence_sampling: "blind union" };
  let exportData;
  let name;
  openPage(packet, undefined, (window) => {
    window.Blob = class { constructor(parts) { exportData = JSON.parse(parts[0]); } };
    window.URL.createObjectURL = () => "blob:fixture";
    window.URL.revokeObjectURL = () => {};
    window.HTMLAnchorElement.prototype.click = function () { name = this.download; };
  });
  const page = dom.window.document;
  expect(element("evidence").textContent).toBe(evidenceCases[0].evidence_sentence);
  expect(element("precision-summary").hidden).toBe(true);
  type("reviewer", "Reviewer A");
  type("notes", "具名资源");
  page.querySelector('[data-verdict="accept"]').click();
  element("download").click();
  expect(name).toBe("evidence-review.draft.json");
  expect(exportData).toMatchObject({ reviewer: "Reviewer A", review_date: "", items: [
    { review_id: "review-0", supported: true, notes: "具名资源" },
    { review_id: "review-1", supported: null },
  ] });
  const draft = exportData;
  const changedQuote = { ...draft, items: [{ ...draft.items[0], evidence_sentence: "Modified" }, draft.items[1]] };
  importFile("review-file", changedQuote);
  await vi.waitFor(() => expect(element("status").textContent).toMatch(/不匹配/));
  type("reviewer", "");
  importFile("review-file", draft);
  await vi.waitFor(() => expect(element("reviewer").value).toBe("Reviewer A"));
  expect(element("progress").textContent).toBe("已复核 1 / 2");
  element("pending").click();
  page.querySelector('[data-verdict="reject"]').click();
  element("download").click();
  expect(name).toBe("evidence-review.json");
  expect(exportData.review_date).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  expect(exportData.items).toEqual(evidenceCases.map((row, index) => ({
    review_id: row.review_id, paper_id: row.paper_id, abstract: row.abstract, entity_type: row.entity_type,
    mention: row.normalized_mention, evidence_sentence: row.evidence_sentence,
    supported: index === 0, notes: index === 0 ? "具名资源" : "",
  })));
});

test("highlights cited evidence inside exact abstract text, groups by paper, and shows rubric guide", () => {
  const evidenceCases = [
    { id: "S001", review_id: "r1", paper_id: "p1", entity_type: "Method", normalized_mention: "W-BDA",
      abstract: "First sentence introduces W-BDA method. Second sentence evaluates W-BDA on CPDP.",
      evidence_sentence: "Second sentence evaluates W-BDA on CPDP." },
    { id: "S002", review_id: "r2", paper_id: "p1", entity_type: "Metric", normalized_mention: "statement coverage",
      abstract: "First sentence introduces W-BDA method. Second sentence evaluates W-BDA on CPDP.",
      evidence_sentence: "First sentence introduces W-BDA method." },
    { id: "S003", review_id: "r3", paper_id: "p2", entity_type: "Metric", normalized_mention: "F1",
      abstract: "We evaluate using F1.", evidence_sentence: "We evaluate using F1." },
  ];
  openPage({ cases: evidenceCases, evidence_sampling: "blind union" });
  const page = dom.window.document;
  expect(element("evidence-guide").hidden).toBe(false);
  expect(element("evidence-guide").textContent).toContain("全称 + 括号缩写合并 → 不支持");
  expect(element("evidence-guide").textContent).toContain("语义成立，并列省略导致选区不连续");
  expect(element("paper-meta").textContent).toBe("第 1 / 2 篇 · 本篇第 1 / 2 条（S001–S002）· 本篇已判 0 / 2");
  expect(element("queue").querySelectorAll(".paper-divider")).toHaveLength(2);
  expect(element("abstract").textContent).toBe(evidenceCases[0].abstract);
  const quoteSpan = element("abstract").querySelector(".evidence-quote");
  expect(quoteSpan.textContent).toBe(evidenceCases[0].evidence_sentence);
  expect(quoteSpan.querySelector("mark").textContent).toBe("W-BDA");
  expect(element("evidence-match-note").hidden).toBe(true);
  element("next").click();
  expect(element("evidence-match-note").hidden).toBe(false);
  expect(element("evidence-match-note").textContent).toContain("无连续字面匹配");
});

test("supports tentative marking, quick notes, keyboard shortcuts, auto-next, and reviewer reminder", () => {
  const evidenceCases = cases.map((row, index) => ({
    ...row, id: `S00${index + 1}`, review_id: `r-${index}`, evidence_sentence: row.abstract.split(" /*PACKET*/")[0],
  }));
  openPage({ cases: evidenceCases, evidence_sampling: "blind union" });
  const page = dom.window.document;
  page.querySelector('[data-note="全称与括号缩写合并，选区边界不成立"]').click();
  expect(element("notes").value).toBe("全称与括号缩写合并，选区边界不成立");
  element("auto-next").checked = true;
  dom.window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "2" }));
  expect(element("candidate-meta").textContent).toBe("S002 · Metric");
  dom.window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "0" }));
  expect(element("notes").value).toBe("待定：");
  expect(element("progress").textContent).toBe("已复核 1 / 2");
  // While focused inside textarea, numeric shortcuts must not fire verdict changes
  dom.window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "1" }));
  expect(element("progress").textContent).toBe("已复核 1 / 2");
  element("notes").blur();
  dom.window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "1" }));
  expect(element("progress").textContent).toBe("已复核 2 / 2");
  expect(element("reviewer-hint").hidden).toBe(false);
  type("reviewer", "Reviewer A");
  expect(element("reviewer-hint").hidden).toBe(true);
});

test("rejects mismatched sampling on import and loads embedded archived evidence review", async () => {
  const evidenceCases = cases.map((row, index) => ({
    ...row, id: `S00${index + 1}`, review_id: `r-${index}`, evidence_sentence: row.abstract.split(" /*PACKET*/")[0],
  }));
  const archived = {
    sampling: "blind union",
    reviewer: "Reviewer A",
    review_date: "2026-11-22",
    items: evidenceCases.map((row, index) => ({
      review_id: row.review_id, paper_id: row.paper_id, abstract: row.abstract,
      entity_type: row.entity_type, mention: row.normalized_mention,
      evidence_sentence: row.evidence_sentence, supported: index === 0, notes: index === 0 ? "句中有依据" : "全称与括号缩写合并",
    })),
  };
  openPage({ cases: evidenceCases, evidence_sampling: "blind union", review: archived });
  expect(element("progress").textContent).toBe("已复核 2 / 2");
  expect(element("reviewer").value).toBe("Reviewer A");
  expect(element("notes").value).toBe("句中有依据");
  importFile("review-file", { ...archived, sampling: "different sampling" });
  await vi.waitFor(() => expect(element("status").textContent).toMatch(/不匹配/));
});
