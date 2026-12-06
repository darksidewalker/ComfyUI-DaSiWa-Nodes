// Saved-workflow repair for MiniMaxH3 • Hi-Res Regenerate (browser half).
// The rules and the reason live in js/h3_regenerate_widget_compat_state.js.

import { app } from "../../scripts/app.js";
import { NODE_TYPE, deriveSchema, planRepair } from "./h3_regenerate_widget_compat_state.js";

let schema = null;
let warned = false;

function repair(node, info) {
    if (!schema || !Array.isArray(info?.widgets_values)) return;
    const widgets = (node.widgets ?? []).filter((w) => w && w.serialize !== false);
    const plan = planRepair(schema, widgets.map((w) => w.name), info.widgets_values);
    if (!plan) return;
    for (const change of plan.changes) widgets[change.index].value = change.value;
    for (const reset of plan.resets) widgets[reset.index].value = reset.value;
    node.setDirtyCanvas?.(true, true);
    console.log(`[DaSiWa] ${NODE_TYPE}: this workflow was saved on node pack ${plan.release}; its ` +
                `widget values were shifted by a later input insertion, restored ` +
                `${plan.changes.length} by name` +
                (plan.resets.length ? ` and defaulted ${plan.resets.map((r) => r.name).join(", ")}` : "") + ".");
}

app.registerExtension({
    name: "DaSiWa.H3RegenerateWidgetCompat",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        schema = deriveSchema(nodeData);
        // Patch the type, not the instance: the node also gets configured when it lives inside
        // a subgraph or arrives through paste/replace, where nodeCreated is not the entry point.
        const original = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info, ...rest) {
            // LiteGraph restores the indexed slots first, then calls onConfigure: fix the
            // values by name afterwards, before anything validates or queues the graph.
            const result = original?.apply(this, [info, ...rest]);
            try {
                repair(this, info);
            } catch (error) {
                if (!warned) {
                    warned = true;
                    console.warn(`[DaSiWa] ${NODE_TYPE} saved-layout repair skipped:`, error);
                }
            }
            return result;
        };
    },
});
