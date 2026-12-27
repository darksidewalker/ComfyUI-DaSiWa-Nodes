// Issue #114: queueing must not force a canvas redraw unless a switch really
// changed a target's mode. The redraw delayed the /prompt reply past a fast
// node's "executed" event, and the frontend then dropped that node's output.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = fs.readFileSync(new URL("../../js/node_status_switch.js", import.meta.url), "utf8")
    .replace(/^import .*$/gm, "");

function setup(nodes, links = {}) {
    let redraws = 0;
    const sent = [];
    const graph = { _nodes: nodes, links, setDirtyCanvas: () => { redraws += 1; } };
    for (const node of nodes) node.graph = graph;
    const app = {
        graph,
        registerExtension() {},
        graphToPrompt: async () => ({ output: Object.fromEntries(nodes.map((n) => [String(n.id), { class_type: n.type, inputs: {} }])), workflow: {} }),
    };
    const api = { queuePrompt: async (_index, prompt) => { sent.push(prompt); return { prompt_id: "p" }; } };
    vm.runInNewContext(source, { app, api, console, requestAnimationFrame() {}, window: {} });
    const queue = async () => api.queuePrompt(0, await app.graphToPrompt());
    return { queue, sent, redraws: () => redraws };
}

const switched = (enabled) => {
    const target = { id: 1, type: "Target", mode: 0 };
    const node = {
        id: 2, type: "DaSiWa_NodeStatusSwitch", mode: 0,
        widgets: [{ name: "enabled", value: enabled }, { name: "trigger_on", value: "true → active" }, { name: "action", value: "bypass" }],
        inputs: [{ name: "target_01", link: 7 }],
    };
    return { target, node, links: { 7: { origin_id: 1, origin_slot: 0 } } };
};

test("a workflow without a switch is queued without a redraw", async () => {
    const run = setup([{ id: 1, type: "PrimitiveStringMultiline", mode: 0 }, { id: 2, type: "PreviewAny", mode: 0 }]);
    await run.queue();
    assert.equal(run.redraws(), 0);
    assert.deepEqual(Object.keys(run.sent[0].output), ["1", "2"]);
});

test("a switch whose target already has the right mode does not redraw", async () => {
    const { target, node, links } = switched(true);
    const run = setup([target, node], links);
    await run.queue();
    assert.equal(target.mode, 0);
    assert.equal(run.redraws(), 0);
    assert.deepEqual(Object.keys(run.sent[0].output), ["1"]);
});

test("a changed target is redrawn once and left out of the prompt", async () => {
    const { target, node, links } = switched(false);
    const run = setup([target, node], links);
    await run.queue();
    assert.equal(target.mode, 4);
    assert.equal(run.redraws(), 1);
    assert.deepEqual(Object.keys(run.sent[0].output), []);
    await run.queue();
    assert.equal(run.redraws(), 1);
});
