# The Ollama Chat front-end

The Ollama Chat web application - JavaScript modules the browser loads as they are (`index.html` and `lib/`), served
by the Ollama Chat back-end with the MarkdownUp statics (`/markdown-up/` - bare-script, element-model, MarkdownUp's
voice playback, and PicoVox) and the voice files (`voice/` - voice-commands' library, PicoHear, and the compiled
commands).

It's a [javascript-build](https://github.com/craigahobbs/javascript-build#readme) package within the Python package's
statics: `make commit` runs its tests (`test/`, in jsdom), lint, documentation, and 100% coverage.

The voice commands are `commands.json` (voice-commands' choice and match model, with its development cases in
`test/voice-dev.json` and held-out cases in `test/voice-heldout.json`) and the spoken replies are `responses.json`.
`make voice` copies voice-commands' library and PicoHear from their npm packages (`package.json` has their versions)
into `voice/` and compiles the commands to `voice/commands.js` - run it after changing `commands.json` or moving to a
new release of voice-commands or PicoHear, and commit `voice/`.
