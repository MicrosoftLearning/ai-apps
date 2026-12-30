# Code AId JS

Code AId JS is a variant of [Code AId](../code-aid/spec.md) for building simple web page apps. It uses the same local Phi 4-mini model in wllama to explain and generate HTML and JavaScript, which runs in a preview pane.

## Implementation

A static single-page app with no build step.

- `index.html`: Page layout.
- `app.js`: Main application code, including the system prompt for web development.
- `preview.js`: Builds the preview document and decides which code blocks can be applied.
- `styles.css`: Preview pane styles.
- `coi-serviceworker.js`: Cross-origin isolation for multithreaded inference.

The app shares these files with other folders, so they must be deployed together:

- `../code-aid/llm.js`: Model loading, moderation, context budgeting, streaming and GPU recovery.
- `../code-aid/styles.css`: Common layout and themes.
- `../ask-anton/moderation/mod.txt`: Prompt moderation list.

## Interface

Three resizable panes: an HTML and JavaScript editor (top left), a preview (bottom left), and a collapsible AI chat pane (right). The toolbar creates, opens and saves `.html` files, runs the editor code in the preview, clears the preview, and switches between dark and light themes.

The editor holds one HTML document, with CSS and JavaScript inline.

## Functionality

- **Run** (or Ctrl+Enter) loads the editor code into a new preview. Nothing runs automatically.
- Console messages and JavaScript errors from the page appear below the preview, with editor line numbers for uncaught errors. Copy an error into the chat to ask about it.
- Chat prompts include the editor code and recent conversation history.
- **Apply** replaces the editor code with a complete `html` code block from a response. It is not offered for stopped, failed or token-limited responses, or for JavaScript-only snippets.

The model uses a 4,096-token context with up to 2,048 tokens for the response, so it suits small pages. Older conversation turns are dropped to make room, and oversized code is rejected rather than truncated.

## Preview limitations

The preview is an iframe sandboxed without `allow-same-origin`, so page code cannot access the app. As a result:

- `localStorage`, `sessionStorage` and cookies are unavailable.
- Links to other pages and server form submissions are not supported. In-page `#` links scroll, and form `submit` handlers work.
- External resources may be blocked by cross-origin isolation.
- An endless loop can freeze the tab in some browsers, so save your work before running unfamiliar code.

## Running

Serve the repository root over HTTPS or localhost (for example `python -m http.server 8000`) and browse to `http://localhost:8000/code-aid-js/`.

Run the tests from the repository root with `node --test code-aid/llm.test.mjs code-aid-js/preview.test.mjs`.
