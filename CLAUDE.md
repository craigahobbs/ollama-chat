# CLAUDE.md

Notes for coding agents working in this repository.

## Overview

Ollama Chat is a conversational AI chat client for local LLMs via [Ollama](https://ollama.com). It is
a Python WSGI back-end serving a [BareScript](https://github.com/craigahobbs/bare-script)/[MarkdownUp](https://github.com/craigahobbs/markdown-up)
client-rendered front-end. The browser loads `index.html`, which boots MarkdownUp and runs the
`.bare` application code; the front-end talks to the back-end through the JSON API.

## python-build

This is a [python-build](https://github.com/craigahobbs/python-build#readme) package. Read the python-build skill before running tests, lint, or coverage, changing the Makefile, adding or upgrading a dependency, optimizing or simplifying code, or preparing a release: [`../python-build/SKILL.md`](../python-build/SKILL.md) if that file exists, otherwise [https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md](https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md).

Local Makefile overrides:

- `GHPAGES_SRC` — `build/doc/`
- `GHPAGES_RSYNC_ARGS` — `--exclude='models/models.json'`
- `TESTS_REQUIRE` — `bare-script`
- `PYLINT_ARGS` — also `static/models`; missing docstring checks disabled
- `COVERAGE_ARGS` — also measures `static/models/` (the models scraper)
- no `SPHINX_DOC` — `doc` is a custom recipe (README, `static/*`, `ollamaChat.smd`, and the
  `ollamaChatModels.bare`/`ollamaChatUtil.bare` scripts used by `static/models.html`)
- `commit` also depends on `test-app`
- `lint` also runs pylint on `static/models/models.py`

Package-specific targets:

- `make test-app` — BareScript unit tests for `src/ollama_chat/static/` (`TEST=` is an exact BareScript test name)
- `make run ARGS='...'` — start the app from the default venv

Tests require `bare-script`; the back-end never contacts a real Ollama server in tests — `urllib3` is mocked.

## Responsible Maintenance

This project follows [Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/):
100% unit test coverage, minimal total dependencies, pedantic static analysis, and no unused code.
The python-build skill says how each is carried out here. After a meaningful code change, run its
profile-guided optimization loop and then its simplification loop.

## Back-end architecture (`src/ollama_chat/`)

- **`app.py`** — the `OllamaChat` WSGI app (subclass of `chisel.Application`). Each API endpoint is a
  `@chisel.action` function registered in `OllamaChat.__init__`. Also registers the `.bare`/`index.html`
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

- BareScript application split by view: `ollamaChat.bare` (entry/router + index page),
  `ollamaChatConversation.bare`, `ollamaChatModels.bare`, `ollamaChatTemplate.bare`, plus shared
  `ollamaChatUtil.bare`. Routing is hash-based on the `vView` arg.
- The front-end calls the back-end with `systemFetch('actionName')` and `jsonParse`. Use the
  **bare-script skill** when editing `.bare` files or front-end tests (`static/test/`).
- **Voice playback** ("Read Aloud") is MarkdownUp's: a response's Read Aloud link calls `voiceSpeak(markdownText,
  final, key)` (the key is the conversation ID and exchange index), and each conversation page render syncs the
  playback with `ollamaChatConversationVoiceSync` - `voiceSetText` for a response that's still generating, `voiceClose`
  when the playback's exchange isn't on the page. MarkdownUp owns the playback bar (and the voice and speaking rate
  preferences) and renders it in the page's `markdownUpVoice` element (`ollamaChatConversationVoiceBarElements`, above
  the prompt controls). MarkdownUp loads PicoVox speech synthesis from its own statics (`/markdown-up/picovox/`,
  served by `chisel`'s MarkdownUp tarball). Tests seed the playback with `unittestMockAll({'voiceState': ...})`.
- `ollamaChat.smd` is the [schema-markdown](https://github.com/craigahobbs/schema-markdown) type model.
  It defines both the API request/response types (validated server-side in `app.py`) and the
  `OllamaChatConfig` file format. Adding or changing an endpoint means editing the `.smd` and `app.py`
  together.

## Model metadata (`static/models/`)

`models.py` scrapes the Ollama library web page (HTML, fragile by design — no official API) to produce
`models.json`, the list of downloadable models shown in the app. Its unit tests are
`src/tests/test_models.py` (loaded by file path; `_fetch` is mocked — no network). The
`.github/workflows/nightly-models.yml` workflow regenerates it nightly and commits to the `gh-pages`
branch. `static/` (root) is published to GitHub Pages (`gh-pages`) via `make gh-pages`.
`static/models.html` publishes the model download page as a static web page by calling
`ollamaChatModelsDownloadPage(args, true)` — in static mode there is no back-end, so no system info
(no compatibility filtering), no Back link, and no downloads.

## Conventions

- Python classes use `__slots__`.
- The config dict is the single source of truth for conversations/templates/current model — there is no
  database. Mutations must go through `ConfigManager`.
