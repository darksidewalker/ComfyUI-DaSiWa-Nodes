// Issue #115: AIMixer/ComfyUI_MiniMaxH3_Director registers the node id
// "MiniMaxH3Director" too, so ours became "DaSiWaMiniMaxH3Director" in 0.6.0.
// Saved graphs are rewritten while they load, and only when the saved node has
// OUR schema: the other pack's node keeps its id.
// tools/migrate_h3_director_id.py applies the same rules to files on disk.
export const DIRECTOR_ID = "DaSiWaMiniMaxH3Director";
export const OLD_DIRECTOR_ID = "MiniMaxH3Director";

const GUIDE_TYPE = "MINIMAX_H3_DIRECTOR_GUIDE";
const REQUIRED_INPUTS = ["mode", "prompt", "duration", "timeline_data"];
const FOREIGN_INPUTS = ["task_type", "global_prompt", "total_frames"];

const isObject = value => !!value && typeof value === "object" && !Array.isArray(value);

// A workflow node always saves its sockets, and no other pack has our guide output.
function isOurWorkflowNode(node) {
  return isObject(node) && node.type === OLD_DIRECTOR_ID
    && Array.isArray(node.outputs) && node.outputs.some(output => output?.type === GUIDE_TYPE)
    && !(Array.isArray(node.inputs) && node.inputs.some(input => FOREIGN_INPUTS.includes(input?.name)));
}

// API format has no outputs; the input names identify the node.
function isOurApiNode(node) {
  return isObject(node) && node.class_type === OLD_DIRECTOR_ID && isObject(node.inputs)
    && REQUIRED_INPUTS.every(name => Object.hasOwn(node.inputs, name))
    && !FOREIGN_INPUTS.some(name => Object.hasOwn(node.inputs, name));
}

/** Rewrite our old Director nodes in a workflow, subgraphs included. Returns how many changed. */
export function migrateWorkflow(workflow) {
  let changed = 0;
  const visit = graph => {
    if (!isObject(graph)) return;
    for (const node of Array.isArray(graph.nodes) ? graph.nodes : []) {
      if (!isOurWorkflowNode(node)) continue;
      node.type = DIRECTOR_ID;
      if (node.properties?.["Node name for S&R"] === OLD_DIRECTOR_ID) node.properties["Node name for S&R"] = DIRECTOR_ID;
      changed++;
    }
    const subgraphs = graph.definitions?.subgraphs;
    for (const subgraph of Array.isArray(subgraphs) ? subgraphs : []) visit(subgraph);
  };
  visit(workflow);
  return changed;
}

/** Same for an API-format graph ({id: {class_type, inputs}}). */
export function migrateApiGraph(prompt) {
  let changed = 0;
  for (const node of isObject(prompt) ? Object.values(prompt) : []) {
    if (!isOurApiNode(node)) continue;
    node.class_type = DIRECTOR_ID;
    changed++;
  }
  return changed;
}

/** ComfyUI has no hook that hands an extension an API-format file dropped on the canvas. */
export function installApiGraphMigration(app) {
  if (app.__dasiwaH3ApiMigration || typeof app.loadApiJson !== "function") return;
  app.__dasiwaH3ApiMigration = true;
  const loadApiJson = app.loadApiJson;
  app.loadApiJson = function (prompt, ...args) {
    migrateApiGraph(prompt);
    return loadApiJson.call(this, prompt, ...args);
  };
}
