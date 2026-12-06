// Pure (DOM-free) saved-layout repair for MiniMaxH3 • Hi-Res Regenerate.
// Tested in .github/scripts/test_h3_regenerate_widget_compat.mjs; the browser half is
// js/h3_regenerate_widget_compat.js.
//
// ComfyUI restores saved widget values by POSITION, not by name: LiteGraph's configure()
// walks the node's current widgets and takes widgets_values[0], [1], … in order
// (comfyui_frontend_package: `for (let n of this.widgets) if (n.serialize !== false)
// { n.value = e.widgets_values[t++] }`). The widget order is therefore ABI: new inputs must
// be appended. Node pack 0.5.65 inserted `temporal_chunking` after `spatial_tiling` instead,
// so every workflow saved on 0.5.64 or older landed its later values one slot too far right:
// Upscale Sharpness received "crossfade", Temporal Join "full", Tile References true and
// Weight Residency 0 — ComfyUI then refuses the node with "invalid value" /
// "crossfade can't be converted to INT". Reported by Discord (scorpion [WUWA], C-MMH3 v3.5
// workflow on 0.5.67/0.5.68). 0.5.69 repairs those saved layouts on load.

export const NODE_TYPE = "DaSiWaH3HiResRegenerate";
export const SEED_CONTROL = "control_after_generate";
// The release the node type first existed in; its layout is today's layout minus every input
// recorded below as added later.
export const FIRST_RELEASE = "0.5.49";

// Release that introduced each input. tests/test_h3_regenerate_widget_abi.py pins these rows
// against the node's real INPUT_TYPES history — change one, update the other.
export const ADDED_IN = {
    denoise: "0.5.55",
    upscale_sharpness: "0.5.55",
    temporal_join: "0.5.62",
    tile_references: "0.5.62",
    tile_memory_estimate: "0.5.62",
    weight_residency: "0.5.62",
    max_resident_gb: "0.5.62",
    temporal_chunking: "0.5.65", // inserted after spatial_tiling, not appended: the break
    refine_start: "0.5.68",
};

export function versionAtMost(version, release) {
    const a = String(version).split(".").map(Number);
    const b = String(release).split(".").map(Number);
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
        const d = (a[i] || 0) - (b[i] || 0);
        if (d) return d < 0;
    }
    return true;
}

// "bool" | "int" | "float" | "combo" for a schema entry, null for a socket input.
export function kindOf(spec) {
    const type = Array.isArray(spec) ? spec[0] : spec;
    if (Array.isArray(type)) return "combo";
    if (type === "BOOLEAN") return "bool";
    if (type === "INT") return "int";
    if (type === "FLOAT" || type === "NUMBER") return "float";
    if (type === "STRING" || type === "COMBO") return "combo";
    return null;
}

// Today's serializable widget order: schema order (required, then optional), sockets skipped,
// plus the combo the frontend puts right after a widget with control_after_generate (the seed).
export function deriveSchema(nodeData) {
    const layout = [];
    const kinds = {};
    const defaults = {};
    for (const group of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(nodeData?.input?.[group] ?? {})) {
            const kind = kindOf(spec);
            if (!kind) continue;
            kinds[name] = kind;
            defaults[name] = Array.isArray(spec) && spec[1] && "default" in spec[1] ? spec[1].default : undefined;
            layout.push(name);
            if (Array.isArray(spec) && spec[1]?.control_after_generate) layout.push(SEED_CONTROL);
        }
    }
    kinds[SEED_CONTROL] = "combo";
    return { layout, kinds, defaults };
}

// The widget order a saved array was written with: today's layout without the inputs that did
// not exist in that release. Keeping the real slots is what makes a shifted array line up again.
export function layoutForRelease(layout, release) {
    return layout.filter((name) => {
        if (name === SEED_CONTROL) return true;
        const added = ADDED_IN[name];
        return !added || versionAtMost(added, release);
    });
}

export function savedLayouts(layout) {
    const releases = [FIRST_RELEASE, ...new Set(Object.values(ADDED_IN))];
    const seen = new Set();
    const out = [];
    for (const release of releases.sort((a, b) => (versionAtMost(a, b) ? -1 : 1))) {
        const candidate = layoutForRelease(layout, release);
        const key = candidate.join("\u0000");
        if (!seen.has(key)) { seen.add(key); out.push({ release, layout: candidate }); }
    }
    return out;
}

export function compatible(kind, value) {
    if (value === undefined || value === null) return true; // trailing widgets were not saved
    if (kind === "bool") return typeof value === "boolean" || value === "true" || value === "false";
    if (kind === "int" || kind === "float")
        return (typeof value === "number" && Number.isFinite(value)) ||
               (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value)));
    if (kind === "combo" || kind === "text") return typeof value === "string";
    return true;
}

// Decide what a saved array means for this node. Returns
//   { release, savedLayout, changes: [{ index, name, value }], resets: [{ index, name, value }] }
// to apply, or null when the array is healthy, newer than the schema, or cannot be identified
// without guessing. `names` are the node's serializable widgets in LiteGraph order.
export function planRepair(schema, names, saved) {
    const { layout, kinds } = schema;
    if (!Array.isArray(saved) || !Array.isArray(names)) return null;
    if (names.length !== layout.length || names.some((name, i) => name !== layout[i])) return null;
    if (saved.length >= layout.length) return null; // written by this or a newer pack

    const fits = savedLayouts(layout).filter((entry) => entry.layout.length === saved.length &&
        entry.layout.every((name, i) => compatible(kinds[name], saved[i])));
    if (fits.length !== 1) return null; // ambiguous: leave ComfyUI's restore alone

    const changes = [];
    fits[0].layout.forEach((name, index) => {
        const value = saved[index];
        if (value === undefined || value === null || !compatible(kinds[name], value)) return;
        const target = layout.indexOf(name);
        if (target >= 0 && names[target] === name && saved[target] !== value) {
            changes.push({ index: target, name, value });
        }
    });
    // Inputs this save predates never got a value from it, but the positional restore still
    // pushed a later value into their slot (temporal_chunking received the 0.5.64 denoise).
    // ComfyUI would keep that foreign value, so restore the input's own default.
    const savedNames = new Set(fits[0].layout);
    const resets = [];
    layout.forEach((name, index) => {
        if (savedNames.has(name) || names[index] !== name) return;
        const value = schema.defaults[name];
        if (value === undefined || saved[index] === value) return;
        resets.push({ index, name, value });
    });
    if (!changes.length && !resets.length) return null;
    return { release: fits[0].release, savedLayout: fits[0].layout, changes, resets };
}
