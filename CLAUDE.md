# CLAUDE.md

Notes for coding agents working in this repository.

## Overview

Ollama Chat is a conversational AI chat client for local LLMs via [Ollama](https://ollama.com). It is
a Python WSGI back-end serving a client-rendered JavaScript front-end (ES modules, no bundler). The
browser loads `index.html`, whose import map points `bare-script/`, `element-model/`, `markdown-up/`,
and `picovox` at the [MarkdownUp](https://github.com/craigahobbs/markdown-up) statics that `chisel`
serves at `/markdown-up/`, and `picohear` at the vendored PicoHear (voice-commands' worker, which has no
import map, imports it by the URL the page's map gives); the front-end talks to the back-end through the
JSON API. The front-end
has voice control and a conversation mode - speech recognition ([voice-commands](https://github.com/craigahobbs/voice-commands)
with PicoHear) and speech synthesis (PicoVox), in the page.

## python-build

This is a [python-build](https://github.com/craigahobbs/python-build#readme) package. Read the python-build skill before running tests, lint, or coverage, changing the Makefile, adding or upgrading a dependency, optimizing or simplifying code, or preparing a release: [`../python-build/SKILL.md`](../python-build/SKILL.md) if that file exists, otherwise [https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md](https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md).

Local Makefile overrides:

- `GHPAGES_SRC` — `build/doc/`
- `GHPAGES_RSYNC_ARGS` — `--exclude='models/models.json'`
- `PYLINT_ARGS` — also `static/models`; missing docstring checks disabled
- `COVERAGE_ARGS` — also measures `static/models/` (the models scraper)
- no `SPHINX_DOC` — `doc` is a custom recipe (README, `static/*`, `ollamaChat.smd`, and the front-end's
  `lib/`, `ollamaChat.css`, and `responses.json`, used by `static/models.html`)
- `commit` also depends on `test-app`; `clean` also cleans the front-end
- `lint` also runs pylint on `static/models/models.py`

Package-specific targets:

- `make test-app` — the front-end's gate (`make -C src/ollama_chat/static commit`)
- `make run ARGS='...'` — start the app from the default venv

The back-end never contacts a real Ollama server in tests — `urllib3` is mocked.

## Responsible Maintenance

This project follows [Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/):
100% unit test coverage, minimal total dependencies, pedantic static analysis, and no unused code.
The python-build skill says how each is carried out here. After a meaningful code change, run its
profile-guided optimization loop and then its simplification loop.

## Back-end architecture (`src/ollama_chat/`)

- **`app.py`** — the `OllamaChat` WSGI app (subclass of `chisel.Application`). Each API endpoint is a
  `@chisel.action` function registered in `OllamaChat.__init__`. Also registers the front-end's
  statics. `ConfigManager` owns the single `ollama-chat.json` config dict behind a `threading.Lock` —
  **always access config via the `with ctx.app.config(save=...)` context manager** so writes are
  serialized and persisted (skip persistence when `noSave` is set). `DownloadManager` runs model pulls
  on a background thread.
- **`chat.py`** — `ChatManager` runs each conversation's generation on a daemon thread, streaming
  Ollama chunks into the config and re-acquiring the config lock per chunk. In-flight chats live in
  `app.chats[conversation_id]`; presence there means "generating" (used for busy checks and the
  `generating` flag). This file also implements **prompt commands** (`/file`, `/dir`, `/image`, `/url`,
  `/do`, `/?`) via a module-level `argparse` parser — `_process_commands` rewrites the user prompt and
  sets `flags` (e.g. base64 images, template expansion via `/do`).
- **`ollama.py`** — thin wrappers over the Ollama HTTP API (`/api/chat`, `/api/tags`, `/api/show`,
  `/api/pull`, `/api/delete`). Host comes from `OLLAMA_HOST` (default `http://127.0.0.1:11434`).
  `ollama_chat` detects thinking-capable models and enables `think`.
- **`main.py`** — CLI entry point (`ollama-chat`). Starts the `waitress` server and opens a browser.
  `-m`/`-t` start a conversation/template by POSTing to the API (either the in-process app or, with
  `-b`, an already-running server) and deep-link the browser to it.

## Front-end architecture (`src/ollama_chat/static/`)

The front-end is a [javascript-build](https://github.com/craigahobbs/javascript-build#readme) package of
its own (`Makefile`, `package.json`, `lib/`, `test/`) - read javascript-build's skill
([`../javascript-build/SKILL.md`](../javascript-build/SKILL.md)) before running its tests, lint, or
coverage. `make commit` there is its gate (jsdom tests at 100% coverage, simple-esm-lint, jsdoc); the root
`make commit` runs it. Its devDependencies are only for the tests - the browser gets everything from the
back-end's statics.

- `lib/app.js` — `OllamaChat`: the router (the location hash's arguments, `#view=chat&id=...`, parsed
  and validated with a bare-script schema in `util.js`), the API client (`get`/`post`), and rendering
  (element-model's `renderElements`). Each view is a page class (`util.js`'s `Page`): `index.js`
  (home), `conversation.js` (chat), `models.js` (models and download), `template.js` (template editor
  and variables). A page renders itself, polls with `later` (stopped by `close`, when the page is
  left), and checks `closed` after each await. Anchors are element IDs (`chat-bottom`, `chat-message-N`).
- Markdown is bare-script's (`markdownParse`/`markdownElements`); `markdown.css` is MarkdownUp's.
- `lib/readAloud.js` — "Read Aloud" with MarkdownUp's `MarkdownUpVoice` (PicoVox), its playback bar above
  the prompt, and the saved voice and rate. The conversation page keeps the playback's text in step with
  a generating response. The sentence being read is highlighted, as MarkdownUp's is (the CSS Custom
  Highlight API, with MarkdownUp's `voiceTextRange` in the page's `readAloudElement`), and the page
  follows it.
- `lib/voice.js` — `VoiceControl`: voice commands (voice-commands, imported dynamically from `voice/`
  when voice control is turned on), spoken replies (`responses.json`, PicoVox), dictation, and
  conversation mode (listen → send → read the response → listen). A message has instructions for the
  model when its view of conversation mode (the conversation's last instructions) is wrong -
  `conversationInstructions` when it's on, `conversationEndInstructions` when it's off
  (`messageInstructions`). The back-end keeps them on the exchange (`instructions`) and prepends them to
  its prompt. A page's `voiceContext` is its command ID in `commands.json` (its child commands are active
  there, and those of the commands above it) and its `voiceActions()` are its commands' actions;
  `VoiceControl.actions()` has the application's. Each page's commands are under a page node with no
  phrases, a page that isn't said (`homePage`, `chatPage`, `modelsPage`, `downloadPage`, `templatePage`),
  so a page's commands, those of its links and buttons, are active only there. Starting a new
  conversation (`chat`) is under `startPages`, above `homePage` and the variables page's context, the two
  pages with a Start Conversation link or button. "Stop" said over a spoken reply stops it and does
  nothing else - the stop, cancel, and stop reading commands (`replyStopCommands`, voice-commands'
  `stopCommands`: over the page's speech they act on any page, even when the reply says their words, as
  help says "stop"); their choice doesn't act (`hushed`). Reading aloud tells
  the voice commands the sentence being read and the one before it (`readingText`), not the whole
  response, so a command isn't taken for its echo because the response has its words.
- `commands.json` is the voice commands' choice and match model, compiled by voice-commands' compiler to
  `voice/commands.js`; `test/voice-dev.json` is its development cases. Change them with voice-commands'
  voice-match-model skill (`../voice-commands/.claude/skills/voice-match-model/SKILL.md`) and validate
  with `node ../voice-commands/tools/validate.js test/voice-dev.json --commands=commands.json`. A phrase
  has one owner among the commands active together (a page's, those of the pages above it, and the
  top-level ones), so a page whose button says the words of a command active there maps that command to
  its action - the variables page's "Start Conversation" is `chat`. `test/voice-heldout.json` is held-out
  cases, written from the choice model alone (each command's description, help, and examples): don't read it
  when writing patterns; measure with it (28 voices: `--voices=all --commands=<old commands.json>
  --commands=commands.json`), and say so if a change was tuned on it.
- `voice/` is vendored (in git - the Python package serves it): voice-commands' library and PicoHear (library,
  its model in code - `lib/models/` - the model card, and licenses), copied from their npm packages (the
  front-end's devDependencies, in `node_modules/`) by `make voice` (in the front-end), which also compiles the
  commands (`voice-commands-compile`). Run it after changing `commands.json` or moving to a new release of either
  package, and commit `voice/`. Only the match model's validation needs the voice-commands checkout.
- `ollamaChat.smd` is the [schema-markdown](https://github.com/craigahobbs/schema-markdown) type model.
  It defines both the API request/response types (validated server-side in `app.py`) and the
  `OllamaChatConfig` file format. Adding or changing an endpoint means editing the `.smd` and `app.py`
  together.
- `app.py` serves `index.html`, `ollamaChat.css`, `responses.json`, and every module under `lib/` and
  `voice/` (the speech model's too - not the vendored licenses or the model card); `pyproject.toml`'s
  package data lists them. Statics are
  read when the app starts - restart a running server to see front-end changes.

## Model metadata (`static/models/`)

`models.py` scrapes the Ollama library web page (HTML, fragile by design — no official API) to produce
`models.json`, the list of downloadable models shown in the app. Its unit tests are
`src/tests/test_models.py` (loaded by file path; `_fetch` is mocked — no network). The
`.github/workflows/nightly-models.yml` workflow regenerates it nightly and commits to the `gh-pages`
branch. `static/` (root) is published to GitHub Pages (`gh-pages`) via `make gh-pages`.
`static/models.html` publishes the model download page as a static web page by running the front-end
in static mode (`main(window, {'staticMode': true})`, its import map pointing at the published MarkdownUp
site) — in static mode there is no back-end, so no system info (no compatibility filtering), no Back
link, no downloads, and no voice control.

## Conventions

- Python classes use `__slots__`.
- The config dict is the single source of truth for conversations/templates/current model — there is no
  database. Mutations must go through `ConfigManager`.
