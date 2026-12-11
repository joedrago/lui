// tin harness: writes the `model` block of ~/.tin/config.json.
//
// tin's whole model config is four values lui already has — the name the
// endpoint expects, the endpoint, the context size and the output cap — so
// that is all this writes. Each key is set on its own rather than replacing
// the `model` object, so an `extraBody` or `apiKey` added by hand survives,
// and everything else in the file (tin's write roots, network host lists and
// so on) is tin's policy and is never touched.
//
// No apiKey is written: llama-server needs none and tin's is optional.
//
// tin has no skills directory, so lui's web-search skill is not dropped
// anywhere. The equivalent for tin is wrappers/lui-web-search, which the
// person links into ~/tinbin themselves; lui never writes into what tin's
// model is allowed to execute.

/** @import { Harness } from "../types.js" */

import { modify, applyEdits, parseTree, findNodeAtLocation } from "jsonc-parser"

const FORMAT = { tabSize: 2, insertSpaces: true, eol: "\n" }

/** @type {Harness} */
export const harness = {
    name: "tin",
    // tin finds its directory with os.homedir() on every platform.
    configDir: "~/.tin",
    configCandidates: ["config.json"],
    schema: [{ path: "enabled", default: false }],

    apply(existing, ctx) {
        let text = existing.trim() ? existing : "{}\n"
        text = set(text, ["model", "name"], ctx.modelName)
        text = set(text, ["model", "endpoint"], ctx.baseURL)
        text = set(text, ["model", "contextLength"], ctx.ctxSize)
        text = set(text, ["model", "maxTokens"], ctx.maxOutputTokens)
        return text
    },

    // A config.json written by hand with no model block yet is the person's
    // policy file; stash it before lui's first write, as with pi.
    needsBackup(existing) {
        if (!existing.trim()) return false
        const tree = parseTree(existing, [], { allowTrailingComma: true })
        if (!tree) return true
        return !findNodeAtLocation(tree, ["model"])
    },

    async sshPreflight(remote) {
        try {
            if (await remote.which("tin")) return { ok: true }
            return { ok: false, error: `tin not found on ${remote.spec}. Install it there first.` }
        } catch (e) {
            return {
                ok: false,
                error: `tin preflight on ${remote.spec} failed: ${/** @type {Error} */ (e).message}`
            }
        }
    }
}

/** @param {string} text @param {string[]} path @param {string | number} value @returns {string} */
function set(text, path, value) {
    const edits = modify(text, path, value, { formattingOptions: FORMAT })
    return applyEdits(text, edits)
}
