// Checks the graph layout of the UI page (graphColumns in static/app.js) without a DOM. Used by tests/test_ui.py; needs Node.
const fs = require("fs");
const text = fs.readFileSync(process.argv[2], "utf8");
const a = text.indexOf("function graphColumns"), b = text.indexOf("async function graphView");
const graphColumns = eval("(" + text.slice(a, b).trim().replace(/;?\s*$/, "") + ")");
const node = (id, who) => ({ id, who, workflow: "w" });
const eq = (x, y, m) => { if (JSON.stringify(x) !== JSON.stringify(y)) { console.log("FAIL", m, JSON.stringify(x), JSON.stringify(y)); process.exit(1); } };
// a chain A -> B -> C in three lanes: one column each
let r = graphColumns([node("a", "A"), node("b", "B"), node("c", "C")], [{ from: "a", to: "b" }, { from: "b", to: "c" }]);
eq([...r.col.values()], [0, 1, 2], "chain"); eq(r.width, 3, "chain width");
// two independent branches side by side share columns (not one column per op)
r = graphColumns([node("a1", "A"), node("a2", "A"), node("b1", "B"), node("b2", "B")], [{ from: "a1", to: "a2" }, { from: "b1", to: "b2" }]);
eq(r.width, 2, "parallel width"); eq(r.col.get("b2"), 1, "parallel column");
// two ops of one lane without an edge never share a column
r = graphColumns([node("x1", "X"), node("x2", "X")], []);
eq([r.col.get("x1"), r.col.get("x2")], [0, 1], "same lane");
// a child is right of every parent
r = graphColumns([node("a", "A"), node("b", "B"), node("c", "C")], [{ from: "a", to: "c" }, { from: "b", to: "c" }]);
eq(r.col.get("c"), 1, "join");
// an edge to an op that was not drawn is ignored; a cycle is placed rather than lost
r = graphColumns([node("p", "P"), node("q", "Q")], [{ from: "zz", to: "p" }, { from: "p", to: "q" }, { from: "q", to: "p" }]);
eq(r.col.size, 2, "cycle");
// 5000 ops in a chain per lane finish at once
const nodes = [], edges = [];
for (let i = 0; i < 5000; i++) { nodes.push(node("n" + i, "L" + (i % 3))); if (i) edges.push({ from: "n" + (i - 1), to: "n" + i }); }
const t = Date.now(); r = graphColumns(nodes, edges);
eq(r.width, 5000, "long chain"); if (Date.now() - t > 2000) { console.log("FAIL slow"); process.exit(1); }
console.log("ok");
