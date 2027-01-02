// Issue #115: old saved Directors get the new id; the other pack's node does not.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { DIRECTOR_ID, OLD_DIRECTOR_ID, installApiGraphMigration, migrateApiGraph, migrateWorkflow } from "../../js/minimax_h3_director_migration.js";

const fixture = () => JSON.parse(fs.readFileSync(new URL("./fixtures/h3_director_id_migration.json", import.meta.url), "utf8"));

test("a workflow migrates by schema, subgraphs included, once", () => {
  const { workflow } = fixture(), before = structuredClone(workflow);
  assert.equal(migrateWorkflow(workflow), 2);
  assert.deepEqual(workflow.nodes.map(n => n.type), [DIRECTOR_ID, OLD_DIRECTOR_ID, "MiniMaxH3DirectorGuide"]);
  assert.equal(workflow.definitions.subgraphs[0].nodes[0].type, DIRECTOR_ID);
  assert.equal(workflow.nodes[0].properties["Node name for S&R"], DIRECTOR_ID);
  assert.deepEqual(workflow.nodes[0].widgets_values, before.nodes[0].widgets_values);
  assert.deepEqual(workflow.nodes[1], before.nodes[1]);
  assert.equal(migrateWorkflow(workflow), 0);
});

test("an API graph migrates by its input names", () => {
  const { api } = fixture(), before = structuredClone(api);
  assert.equal(migrateApiGraph(api), 1);
  assert.equal(api[1].class_type, DIRECTOR_ID);
  assert.deepEqual(api[1].inputs, before[1].inputs);
  assert.deepEqual(api[2], before[2]);
});

test("malformed graphs are left to ComfyUI's own error handling", () => {
  for (const graph of [null, undefined, [], "x", {}, { nodes: null }, { nodes: [null, {}] }, { nodes: [], definitions: { subgraphs: [null] } }]) assert.equal(migrateWorkflow(graph), 0);
  for (const graph of [null, [], { 1: null }, { 1: { class_type: OLD_DIRECTOR_ID } }]) assert.equal(migrateApiGraph(graph), 0);
});

test("an API file dropped on the canvas is migrated before ComfyUI builds the nodes", async () => {
  const app = { calls: 0, async loadApiJson(prompt, name) { this.calls++; return [prompt[1].class_type, name]; } };
  installApiGraphMigration(app); installApiGraphMigration(app);
  assert.deepEqual(await app.loadApiJson(fixture().api, "file"), [DIRECTOR_ID, "file"]);
  assert.equal(app.calls, 1);
  installApiGraphMigration({});
});

test("no frontend file still looks for the contested id", () => {
  const dir = new URL("../../js/", import.meta.url);
  for (const name of fs.readdirSync(dir).filter(n => n.endsWith(".js") && n !== "minimax_h3_director_migration.js")) {
    assert.doesNotMatch(fs.readFileSync(new URL(name, dir), "utf8"), /["'`]MiniMaxH3Director["'`]/, name);
  }
});
