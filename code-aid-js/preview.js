export const MESSAGE_SOURCE = "code-aid-preview";

// Runs inside the preview. It is serialized onto one line, so it must use semicolons and block comments only.
function bridge(source) {
    const send = (level, text) => parent.postMessage({ source, level, text: String(text).slice(0, 2000) }, "*");
    const format = (value) => {
        if (value instanceof Error) return String(value);
        if (typeof value !== "object" || value === null) return String(value);
        try { return JSON.stringify(value); } catch { return String(value); }
    };
    for (const level of ["log", "info", "warn", "error", "debug"]) {
        const original = console[level].bind(console);
        console[level] = (...values) => { original(...values); send(level, values.map(format).join(" ")); };
    }
    window.addEventListener("error", (event) => {
        if (event instanceof ErrorEvent) send("error", event.message + (event.lineno ? ` (line ${event.lineno})` : ""));
        else send("error", `Unable to load ${event.target.src || event.target.href}`);
    }, true);
    window.addEventListener("unhandledrejection", (event) => send("error", `Unhandled rejection: ${format(event.reason)}`));
    /* A srcdoc page resolves URLs against the app, so default navigation would load Code AId inside the preview. */
    window.addEventListener("click", (event) => {
        const link = event.target.closest && event.target.closest('a[href^="#"]');
        if (!link || event.defaultPrevented) return;
        event.preventDefault();
        const target = document.getElementById(link.getAttribute("href").slice(1));
        if (target) target.scrollIntoView();
    });
    window.addEventListener("submit", (event) => {
        const method = event.submitter?.getAttribute("formmethod") || event.target.getAttribute("method");
        if (method?.toLowerCase() !== "dialog") event.preventDefault();
    });
}

export function buildPreviewDocument(code) {
    const script = `<script>(${String(bridge).replace(/\r?\n\s*/g, " ")})(${JSON.stringify(MESSAGE_SOURCE)});</script>`;
    const anchor = code.match(/<head(?=[\s>])[^>]*>/i)
        || code.match(/<html(?=[\s>])[^>]*>/i)
        || code.match(/^\s*<!doctype[^>]*>/i);
    const position = anchor ? anchor.index + anchor[0].length : 0;
    // No newlines are added, so error line numbers still match the editor.
    return code.slice(0, position) + script + code.slice(position);
}

// Only complete HTML fenced blocks are safe to offer as editor replacements.
export function isApplicableBlock({ lang, text, raw }) {
    if (lang ? !/^(html|htm)\b/i.test(lang) : !text.trimStart().startsWith("<")) return false;
    const lines = raw.trimEnd().split("\n");
    const opener = lines[0].match(/^ {0,3}(`{3,}|~{3,})/);
    if (!opener || lines.length < 2) return false;
    const closing = new RegExp(`^ {0,3}${opener[1][0]}{${opener[1].length},}\\s*$`);
    return closing.test(lines[lines.length - 1]);
}
