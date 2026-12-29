"use strict";
// The motif-ai UI page.  Everything shown is put in as text nodes, never as markup: what a run recorded is data.
const main = document.getElementById("main");
const nav = document.getElementById("nav");
let token = sessionStorage.getItem("motif-token") || "";
{
  const m = /(?:^#|&)token=([^&]+)/.exec(location.hash);
  if (m) { token = decodeURIComponent(m[1]); sessionStorage.setItem("motif-token", token); }
  if (m || !location.hash) history.replaceState(null, "", "#/runs");
}

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v;
    else if (k === "href") e.setAttribute("href", v);
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(e.style, v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) e.append(kid.nodeType ? kid : String(kid));
  return e;
}
const svg = (tag, attrs, ...kids) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  for (const kid of kids.flat()) if (kid) e.append(kid.nodeType ? kid : String(kid));
  return e;
};
const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleString() : "-");
const fmtNum = (n) => (n === null || n === undefined ? "-" : Number(n).toLocaleString());
const fmtCost = (c) => (c === null || c === undefined ? "n/a" : "$" + Number(c).toFixed(4));
const enc = encodeURIComponent;

async function get(path, params) {
  const q = new URLSearchParams(params || {}).toString();
  const r = await fetch(path + (q ? "?" + q : ""), { headers: { "X-Motif-Token": token } });
  const body = await r.json().catch(() => ({ error: "not JSON" }));
  if (!r.ok) throw new Error(r.status === 401 ? "no access: open the address `motif-ai ui` printed" : body.error || r.statusText);
  return body;
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "X-Motif-Token": token, "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({ error: "not JSON" }));
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
function show(...nodes) { main.replaceChildren(...nodes); }
function fail(e) { show(el("p", { class: "err" }, String(e.message || e))); }

function tree(value, name, depth) {                // any JSON as nested <details>; long text in <pre>
  const label = name === undefined ? [] : [name + ": "];
  if (value === null || typeof value !== "object") {
    const text = typeof value === "string" ? value : JSON.stringify(value);
    if (typeof text === "string" && (text.length > 100 || text.includes("\n"))) return el("details", { open: depth < 1 }, el("summary", {}, label, `${text.length} chars`), el("pre", {}, text));
    return el("div", { style: { marginLeft: "12px" } }, label, el("code", {}, text));
  }
  const entries = Array.isArray(value) ? value.map((v, i) => [i, v]) : Object.entries(value);
  return el("details", { open: depth < 1 }, el("summary", {}, label, Array.isArray(value) ? `[${entries.length}]` : `{${entries.length}}`),
    entries.map(([k, v]) => tree(v, k, depth + 1)));
}
function table(cols, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, cols.map((c) => el("th", { class: c.n ? "n" : "" }, c.h)))),
    el("tbody", {}, rows.map((r) => el("tr", {}, cols.map((c) => el("td", { class: c.n ? "n" : "" }, c.f(r)))))));
}
const costText = (c) => (c ? fmtCost(c.cost_usd) + (c.unpriced ? " +" : "") + (c.estimated ? " ~" : "") : "-");
function costBar(value, max) {                       // a bar as long as `value` is of `max` (nothing when unpriced)
  const pct = value && max ? Math.max(value / max * 100, 1) : 0;
  return el("div", { class: "bar" }, pct ? el("span", { class: "model", style: { left: "0%", width: pct.toFixed(2) + "%" } }) : "");
}
const status = (s) => el("span", { class: s }, s);
const link = (href, text) => el("a", { href }, text);

// What a run waits for: a tool approval (approve / reject / edit the arguments) or any other question (JSON).
function askView(runId, ask, allowed, done) {
  const box = el("div", { class: "ask" });
  const msg = el("p", { class: "tag" }, ask.answer_left ? "an answer is waiting to be taken by the run" : "");
  const send = async (answer) => {
    try { await post("/api/answer", { run: runId, key: ask.key, answer }); msg.textContent = "answer left in the run's mailbox"; done && done(); }
    catch (e) { msg.textContent = "not sent: " + e.message; msg.className = "err"; }
  };
  box.append(el("h2", {}, ask.key), tree(ask.payload, undefined, 0));
  if (!allowed) { box.append(el("p", { class: "tag" }, "read only: start `motif-ai ui --allow-answers` to answer here, or use `motif-ai answer`")); box.append(msg); return box; }
  if (ask.payload && ask.payload.approval) {
    const reason = el("input", { placeholder: "reason (for reject)" });
    const args = el("textarea", { rows: 4, cols: 60 }); args.value = JSON.stringify(ask.payload.arguments || {}, null, 2);
    box.append(el("div", { class: "row" }, el("button", { onclick: () => send({ action: "approve" }) }, "approve"), reason,
      el("button", { onclick: () => send({ action: "reject", reason: reason.value }) }, "reject")),
      el("div", { class: "row" }, args, el("button", { onclick: () => { try { send({ action: "edit", value: JSON.parse(args.value) }); } catch (e) { msg.textContent = "the arguments are not JSON"; msg.className = "err"; } } }, "approve with these arguments")));
  } else if (ask.payload && ask.payload.go_live) {
    box.append(el("div", { class: "row" }, el("button", { onclick: () => send("continue") }, "continue from the record"), el("button", { onclick: () => send("live") }, "go live from here")));
  } else {
    const text = el("textarea", { rows: 4, cols: 60, placeholder: 'the answer as JSON, e.g. "yes" or {"ok": true}' });
    box.append(el("div", { class: "row" }, text, el("button", { onclick: () => { try { send(JSON.parse(text.value)); } catch (e) { msg.textContent = "the answer is not JSON (text needs quotes)"; msg.className = "err"; } } }, "send")));
  }
  box.append(msg);
  return box;
}

async function pendingView() {
  const d = await get("/api/pending");
  show(el("h1", {}, "Needs you"), d.pending.length ? d.pending.map((r) => el("div", {}, el("div", { class: "row" }, link(`#/run/${r.run_id}`, r.run_id.slice(0, 13)), status(r.status), el("span", {}, r.application_id)),
    r.interrupts.map((a) => askView(r.run_id, a, d.answers_allowed, () => setTimeout(route, 800))))) : el("p", {}, "No run is waiting for an answer."));
}

// ---- views -------------------------------------------------------------------------------------
async function runsView(params) {
  const f = { q: params.get("q") || "", kind: params.get("kind") || "", tag: params.get("tag") || "", session: params.get("session") || "", commit: params.get("commit") || "" };
  const data = await get("/api/runs", { ...f, limit: 100 });
  const apply = () => { const p = new URLSearchParams(); for (const k of Object.keys(f)) if (inputs[k].value) p.set(k, inputs[k].value); location.hash = "#/runs?" + p; };
  const inputs = {
    q: el("input", { placeholder: "search id, app, status, tag, error", value: f.q }),
    kind: el("select", {}, ["", "run", "eval"].map((v) => el("option", { value: v, selected: v === f.kind }, v || "any kind"))),
    tag: el("input", { placeholder: "tag K=V,K=V", value: f.tag }),
    session: el("input", { placeholder: "session id", value: f.session }),
    commit: el("input", { placeholder: "commit, branch or tag", value: f.commit }),
  };
  const top = Math.max(0, ...data.runs.map((r) => (r.cost && r.cost.cost_usd) || 0));
  show(el("h1", {}, "Runs"), el("div", { class: "row" }, Object.values(inputs), el("button", { onclick: apply }, "filter")),
    table([
      { h: "run", f: (r) => link(`#/run/${r.run_id}`, r.run_id.slice(0, 13)) }, { h: "kind", f: (r) => r.kind || "run" },
      { h: "status", f: (r) => status(r.status) }, { h: "exit", f: (r) => r.exit_code ?? "-" },
      { h: "started", f: (r) => fmtTime(r.started) }, { h: "cost", n: 1, f: (r) => costText(r.cost) }, { h: "", f: (r) => costBar(r.cost && r.cost.cost_usd, top) },
      { h: "code", f: (r) => codeShort(r.code) }, { h: "application", f: (r) => r.application_id },
      { h: "of", f: (r) => (r.parent_run_id ? link(`#/run/${r.parent_run_id}`, "replay of " + r.parent_run_id.slice(0, 8)) : "") },
    ], data.runs), el("p", { class: "tag" }, `${data.runs.length} of ${data.total}`));
}

function codeShort(c) {
  return c && c.source === "git" ? el("code", {}, (c.commit || "no-commit").slice(0, 7) + (c.dirty ? "*" : "")) : "-";
}

async function versionsView() {
  const d = await get("/api/versions");
  show(el("h1", {}, "Versions"), el("p", { class: "tag" }, "Runs grouped by the code they ran: git commit, plus uncommitted changes (*). Git keeps the code; the run records a reference."),
    table([{ h: "version", f: (g) => (g.commit ? link(`#/runs?commit=${enc(g.commit.slice(0, 12))}`, g.version) : g.version) },
      { h: "runs", n: 1, f: (g) => g.runs }, { h: "replays", n: 1, f: (g) => g.replays }, { h: "failed", n: 1, f: (g) => g.failed },
      { h: "evals", n: 1, f: (g) => (g.evals ? `${g.evals_passed}/${g.evals}` : "-") }, { h: "last", f: (g) => fmtTime(g.last) }], d.versions));
}

async function runView(id, params) {
  const [d, tl] = await Promise.all([get(`/api/run/${enc(id)}`), get(`/api/run/${enc(id)}/timeline`)]);
  const run = d.run, t = d.totals;
  const tabs = [...(d.pending && d.pending.length ? ["waiting"] : []), "ops", "cost", "timeline", "graph", "events", ...(d.eval_cases ? ["cases"] : []), "code", "feedback"];
  const tab = params.get("tab") || (d.pending && d.pending.length ? "waiting" : d.eval_cases ? "cases" : "ops");
  const body = el("div", {});
  show(el("h1", {}, "Run ", run.run_id), el("div", { class: "row" }, status(run.status), el("span", { class: "tag" }, run.kind || "run"),
    el("span", {}, fmtTime(run.started)), el("span", {}, `${t.turns} turns · ${fmtNum(t.tokens)} tokens · cost ${fmtCost(t.cost_usd)}${t.unpriced.length ? " (no price: " + t.unpriced.join(", ") + ")" : ""}`),
    run.parent_run_id ? link(`#/run/${run.parent_run_id}`, "replay of " + run.parent_run_id.slice(0, 8)) : ""),
    el("div", { class: "tabs" }, tabs.map((n) => el("button", { class: n === tab ? "on" : "", onclick: () => { location.hash = `#/run/${id}?tab=${n}`; } }, n))), body);
  if (tab === "waiting") body.append(...d.pending.map((a) => askView(run.run_id, a, d.answers_allowed, () => setTimeout(route, 800))));
  if (tab === "ops") body.append(await opsFilterView(id, d.ops));
  if (tab === "cost") body.append(costView(d.cost_split));
  if (tab === "timeline") body.append(timelineView(id, tl));
  if (tab === "graph") body.append(await graphView(id, params));
  if (tab === "events") body.append(await eventsView(id, run));
  if (tab === "cases") body.append(table([{ h: "case", f: (c) => c.name }, { h: "status", f: (c) => status(c.status) }, { h: "mode", f: (c) => c.mode },
    { h: "seconds", n: 1, f: (c) => Number(c.duration_s || 0).toFixed(2) }, { h: "run", f: (c) => (c.case_run_id ? link(`#/run/${c.case_run_id}`, c.case_run_id.slice(0, 13)) : "") },
    { h: "failed checks", f: (c) => (c.details.checks || []).filter((k) => !k.ok).map((k) => el("div", {}, `${k.name}: ${k.message}`)) }], d.eval_cases));
  if (tab === "code") {
    const c = run.code;
    body.append(el("p", {}, c && c.source === "git" ? `Recorded at ${c.commit ? c.commit : "no commit"} on ${c.branch || "a detached HEAD"}${c.tags.length ? ", tag " + c.tags.join(", ") : ""}${c.dirty ? ", with uncommitted changes" : ""}.` : "Not under git: only the hash of the script is recorded."),
      d.history.length > 1 ? table([{ h: "run", f: (h) => link(`#/run/${h.run_id}`, h.run_id.slice(0, 13)) }, { h: "kind", f: (h) => h.kind }, { h: "status", f: (h) => status(h.status) },
        { h: "started", f: (h) => fmtTime(h.started) }, { h: "code", f: (h) => h.code + (h.changed ? "  (changed)" : "") }], d.history) : "",
      d.code_diff ? el("pre", {}, d.code_diff) : "");
  }
  if (tab === "feedback") body.append(d.feedback.length ? table([{ h: "op", f: (f) => link(`#/run/${id}/op/${f.op_id}`, f.op_id.slice(0, 13)) }, { h: "key", f: (f) => f.key },
    { h: "score", n: 1, f: (f) => f.score ?? "" }, { h: "comment", f: (f) => f.comment || "" }, { h: "from", f: (f) => f.source }], d.feedback) : el("p", {}, "No feedback."));
}

function costView(split) {
  const box = el("div", {});
  for (const [by, rows] of [["agent", split.agent], ["model", split.model]]) {
    const top = Math.max(0, ...rows.map((g) => g.cost_usd || 0));
    box.append(el("h2", {}, "Cost by " + by), table([{ h: by, f: (g) => g.key }, { h: "turns", n: 1, f: (g) => g.turns },
      { h: "cost", n: 1, f: (g) => costText(g) }, { h: "", f: (g) => costBar(g.cost_usd, top) }], rows));
  }
  box.append(el("p", { class: "tag" }, "+ some requests have no price (left out) · ~ priced now from [prices]"));
  return box;
}

async function opsFilterView(id, summary) {        // the per-node summary, and a searchable list of the ops
  const q = el("input", { placeholder: "search op id, kind, agent, service, state" });
  const st = el("select", {}, ["", "completed", "failed", "outcome_unknown", "running"].map((v) => el("option", { value: v }, v || "any state")));
  const list = el("div", {});
  const run = async () => {
    const d = await get(`/api/run/${enc(id)}/ops`, { q: q.value, state: st.value, limit: 200 });
    list.replaceChildren(table([{ h: "op", f: (o) => link(`#/run/${id}/op/${o.op_id}`, o.op_id.slice(0, 13)) }, { h: "kind", f: (o) => o.kind },
      { h: "agent/node", f: (o) => o.who }, { h: "workflow", f: (o) => o.workflow || "-" }, { h: "state", f: (o) => status(o.state) },
      { h: "seconds", n: 1, f: (o) => (o.started && o.ended ? (o.ended - o.started).toFixed(3) : "-") }], d.ops),
      el("p", { class: "tag" }, `${d.ops.length} of ${d.total}`));
  };
  q.addEventListener("keydown", (e) => { if (e.key === "Enter") run().catch(fail); });
  st.addEventListener("change", () => run().catch(fail));
  await run();
  return el("div", {}, table([{ h: "workflow", f: (r) => r.workflow_id }, { h: "agent/node", f: (r) => r.agent_id || r.node_id }, { h: "ops", n: 1, f: (r) => r.ops },
    { h: "errors", n: 1, f: (r) => r.errors }, { h: "seconds", n: 1, f: (r) => Number(r.latency_s || 0).toFixed(3) }], summary),
    el("h2", {}, "Ops"), el("div", { class: "row" }, q, st, el("button", { onclick: () => run().catch(fail) }, "search")), list);
}

function timelineView(id, tl) {
  const t0 = tl.started, end = Math.max(tl.ended || 0, ...tl.spans.map((s) => s.end), t0 + 0.001), span = end - t0;
  const box = el("div", {}, tl.omitted_ops ? el("p", { class: "tag" }, `${tl.omitted_ops} more ops are not drawn`) : "");
  box.append(table([{ h: "span", f: (s) => (s.cat === "op" ? link(`#/run/${id}/op/${s.op_id}`, s.name) : "  ↳ " + s.name) },
    { h: "seconds", n: 1, f: (s) => (s.end - s.start).toFixed(3) },
    { h: "", f: (s) => el("div", { class: "bar" }, el("span", { class: s.cat, style: { left: ((s.start - t0) / span * 100).toFixed(2) + "%", width: Math.max((s.end - s.start) / span * 100, 0.2).toFixed(2) + "%" } })) }], tl.spans));
  return box;
}

// Columns by dependency: an op sits one column right of its latest parent and of the op before it in its lane,
// so branches that ran side by side line up and a long run is as wide as its longest chain, not as its op count.
function graphColumns(nodes, edges) {
  const lane = (n) => `${n.workflow || "-"}:${n.who}`, parents = new Map(), kids = new Map(), left = new Map();
  for (const n of nodes) { parents.set(n.id, []); kids.set(n.id, []); }
  for (const e of edges) if (parents.has(e.to) && kids.has(e.from)) { parents.get(e.to).push(e.from); kids.get(e.from).push(e.to); }
  for (const n of nodes) left.set(n.id, parents.get(n.id).length);
  const col = new Map(), last = new Map(), queue = nodes.filter((n) => left.get(n.id) === 0), byId = new Map(nodes.map((n) => [n.id, n]));
  let head = 0, width = 0;
  const place = (n) => {
    const c = Math.max(0, last.has(lane(n)) ? last.get(lane(n)) + 1 : 0, ...parents.get(n.id).map((p) => (col.has(p) ? col.get(p) + 1 : 0)));
    col.set(n.id, c); last.set(lane(n), c); width = Math.max(width, c + 1);
  };
  while (head < queue.length) {
    const n = queue[head++]; place(n);
    for (const k of kids.get(n.id)) { left.set(k, left.get(k) - 1); if (left.get(k) === 0) queue.push(byId.get(k)); }
  }
  for (const n of nodes) if (!col.has(n.id)) place(n);          // a cycle (not expected): after everything else
  return { col, width };
}

async function graphView(id, params) {
  const limit = Math.min(5000, Math.max(1, Number((params && params.get("limit")) || 500) || 500));
  const g = await get(`/api/run/${enc(id)}/graph`, { max_ops: limit });
  const lanes = [...new Set(g.nodes.map((n) => `${n.workflow || "-"}:${n.who}`))];
  const { col, width } = graphColumns(g.nodes, g.edges);
  const pos = new Map(g.nodes.map((n) => [n.id, { x: 20 + col.get(n.id) * 26, y: 20 + lanes.indexOf(`${n.workflow || "-"}:${n.who}`) * 34 }]));
  const root = svg("svg", { width: 40 + width * 26, height: 40 + lanes.length * 34 });
  for (const e of g.edges) { const a = pos.get(e.from), b = pos.get(e.to); root.append(svg("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y })); }
  g.nodes.forEach((n) => {
    const p = pos.get(n.id);
    const box = svg("rect", { x: p.x - 8, y: p.y - 8, width: 16, height: 16, rx: 3, fill: n.state === "failed" ? "#c62828" : n.kind === "service" ? "#bf8700" : "#2457c5", style: "cursor:pointer" });
    box.addEventListener("click", () => { location.hash = `#/run/${id}/op/${n.id}`; });
    box.append(svg("title", {}, `${n.kind} ${n.workflow || "-"}:${n.who} (${n.state})`));
    root.append(box);
  });
  const more = el("input", { value: String(limit), size: 6, title: "ops to draw (at most 5000)" });
  const draw = () => { location.hash = `#/run/${id}?tab=graph&limit=${enc(more.value)}`; };
  return el("div", { style: { overflow: "auto" } }, el("div", { class: "row" }, "ops drawn", more, el("button", { onclick: draw }, "draw"),
    g.omitted ? el("span", { class: "tag" }, `${g.omitted} more ops not drawn`) : ""), el("p", {}, lanes.map((l) => el("span", { class: "tag" }, l))), root);
}

async function eventsView(id, run) {
  const box = el("pre", {}, ""), live = ["starting", "inprogress", "running", "draining"].includes(run.status);
  const stop = el("p", { class: "tag" }, live ? "following…" : "recorded events");
  const out = el("div", {}, stop, box);
  const ctl = new AbortController();
  window.addEventListener("hashchange", () => ctl.abort(), { once: true });
  (async () => {
    try {
      const r = await fetch(`/api/run/${enc(id)}/events?follow=${live ? 1 : 0}`, { headers: { "X-Motif-Token": token }, signal: ctl.signal });
      if (!r.ok) throw new Error((await r.json()).error);
      const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "", lines = 0;
      for (;;) {
        const { done, value } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i; while ((i = buf.indexOf("\n\n")) >= 0) {
          const frame = buf.slice(0, i); buf = buf.slice(i + 2);
          if (frame.startsWith("data: ")) { const e = JSON.parse(frame.slice(6)); box.append(`${fmtTime(e.ts)}  ${e.kind}  ${e.agent_id || e.node_id || ""}  ${JSON.stringify(e.data).slice(0, 200)}\n`); if (++lines > 2000) box.firstChild.remove?.(); }
        }
      }
      stop.textContent = "end of events";
    } catch (e) { if (e.name !== "AbortError") stop.textContent = "stream stopped: " + e.message; }
  })();
  return out;
}

async function opView(id, op) {
  const v = await get(`/api/run/${enc(id)}/op/${enc(op)}`);
  show(el("h1", {}, link(`#/run/${id}`, "Run " + id.slice(0, 13)), " › op ", op.slice(0, 13)),
    el("div", { class: "row" }, status(v.state), el("span", { class: "tag" }, v.kind), el("span", {}, `${v.workflow_id || "-"}:${v.agent_id || v.node_id || "-"}`)), tree(v, undefined, 0));
}

async function diffView(params) {
  const a = el("input", { placeholder: "run A", value: params.get("a") || "" }), b = el("input", { placeholder: "run B", value: params.get("b") || "" });
  const go = () => { location.hash = `#/diff?a=${enc(a.value)}&b=${enc(b.value)}`; };
  const out = el("div", {});
  show(el("h1", {}, "Diff"), el("div", { class: "row" }, a, b, el("button", { onclick: go }, "compare")), out);
  if (params.get("a") && params.get("b")) { const d = await get("/api/diff", { a: params.get("a"), b: params.get("b") }); out.append(el("p", { class: d.identical ? "ok" : "warn" }, d.identical ? "identical" : "different"), tree(d, undefined, 0)); }
}

async function statsView(params) {
  const by = params.get("by") || "agent", since = params.get("since") || "";
  const d = await get("/api/stats", { by, since });
  const sel = el("select", {}, ["agent", "model", "prompt", "day", "run"].map((v) => el("option", { value: v, selected: v === by }, v)));
  const sin = el("input", { placeholder: "since 7d, 12h, 2026-12-01", value: since });
  const top = Math.max(0, ...d.groups.map((g) => g.cost_usd || 0));
  show(el("h1", {}, "Stats"), el("div", { class: "row" }, sel, sin, el("button", { onclick: () => { location.hash = `#/stats?by=${sel.value}&since=${enc(sin.value)}`; } }, "show")),
    table([{ h: by, f: (g) => g.key }, { h: "turns", n: 1, f: (g) => g.turns }, { h: "requests", n: 1, f: (g) => g.requests }, { h: "in tokens", n: 1, f: (g) => fmtNum(g.prompt_tokens) },
      { h: "out tokens", n: 1, f: (g) => fmtNum(g.completion_tokens) }, { h: "cost", n: 1, f: (g) => costText(g) }, { h: "", f: (g) => costBar(g.cost_usd, top) },
      { h: "failed", n: 1, f: (g) => g.failed }, { h: "feedback", n: 1, f: (g) => g.feedback_avg ?? "-" }], d.groups),
    el("p", { class: "tag" }, "+ some requests have no price (left out) · ~ priced now from [prices]"));
}

async function sessionsView() {
  const d = await get("/api/sessions");
  show(el("h1", {}, "Sessions"), table([{ h: "session", f: (s) => link(`#/runs?session=${enc(s.session)}`, s.session) }, { h: "runs", n: 1, f: (s) => s.runs.length },
    { h: "turns", n: 1, f: (s) => s.turns }, { h: "last", f: (s) => fmtTime(s.last) }], d.sessions));
}

async function promptsView() {
  const d = await get("/api/prompts");
  show(el("h1", {}, "Prompts"), table([{ h: "agent", f: (p) => `${p.workflow || "-"}:${p.agent || "-"}` }, { h: "hash", f: (p) => el("code", {}, p.hash.slice(0, 12)) },
    { h: "turns", n: 1, f: (p) => p.turns }, { h: "runs", n: 1, f: (p) => p.runs }, { h: "cost", n: 1, f: (p) => fmtCost(p.cost_usd) }, { h: "feedback", n: 1, f: (p) => p.feedback_avg ?? "-" },
    { h: "last used", f: (p) => fmtTime(p.last) }], d.prompts));
}

// ---- router ------------------------------------------------------------------------------------
const NAV = [["runs", "Runs"], ["pending", "Needs you"], ["stats", "Stats"], ["sessions", "Sessions"], ["versions", "Versions"], ["prompts", "Prompts"], ["diff", "Diff"]];
async function route() {
  const [path, query] = (location.hash.slice(1) || "/runs").split("?");
  const params = new URLSearchParams(query || ""), seg = path.split("/").filter(Boolean).map(decodeURIComponent);
  nav.replaceChildren(...NAV.map(([k, t]) => el("a", { href: "#/" + k, class: seg[0] === k ? "on" : "" }, t)));
  if (!token) return fail(new Error("no access: open the address `motif-ai ui` printed"));
  try {
    if (seg[0] === "run" && seg[2] === "op") await opView(seg[1], seg[3]);
    else if (seg[0] === "run" && seg[1]) await runView(seg[1], params);
    else if (seg[0] === "pending") await pendingView();
    else if (seg[0] === "stats") await statsView(params);
    else if (seg[0] === "sessions") await sessionsView();
    else if (seg[0] === "versions") await versionsView();
    else if (seg[0] === "prompts") await promptsView();
    else if (seg[0] === "diff") await diffView(params);
    else await runsView(params);
  } catch (e) { fail(e); }
}
window.addEventListener("hashchange", route);
route();
