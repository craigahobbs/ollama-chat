# Changelog

## 1.8.5 (2027-01-02)

- [51e4447](https://github.com/craigahobbs/ollama-chat/commit/51e4447) - chisel 2.7

## 1.8.4 (2027-01-02)

- [dca728c](https://github.com/craigahobbs/ollama-chat/commit/dca728c) - Voice: PicoHear 1.2 and voice-commands 1.2 - the voice commands' dev cases 91.4% -> 93.3% correct \(8 voices\)

## 1.8.3 (2026-12-21)

- [b325028](https://github.com/craigahobbs/ollama-chat/commit/b325028) - Voice: PicoHear 1.1 and voice-commands 1.1 - the phrase model's triples: the voice commands' dev cases 89.4% -> 91.4% correct \(8 voices\), the held-out 73.9% -> 76.7% \(28 voices\)

## 1.8.2 (2026-12-21)

- [e3ea4fb](https://github.com/craigahobbs/ollama-chat/commit/e3ea4fb) - Voice: the commands take more of users' phrasings - a second batch's, written without the patterns: the held-out cases 65% -> 74% correct \(28 voices; 8 voices 69% -> 79%\), none acted the same

## 1.8.1 (2026-12-21)

- [8fb95bf](https://github.com/craigahobbs/ollama-chat/commit/8fb95bf) - Voice: PicoHear 1.0.1 - more commands heard right \(the voice commands' dev cases, 91.0% -> 92.9% correct, none acted 0%\), and its decoder faster

- [af31c75](https://github.com/craigahobbs/ollama-chat/commit/af31c75) - The package's description and keywords say what the app does - prompt commands, conversation templates, and voice control, offline

## 1.8.0 (2026-12-21)

- [44428dc](https://github.com/craigahobbs/ollama-chat/commit/44428dc) - Voice: the conversation mode button no longer fails when voice control doesn't load

- [d22e2a0](https://github.com/craigahobbs/ollama-chat/commit/d22e2a0) - A prompt command's argument error \("/file" with no file\) is shown on Python 3.11 - the response never ended

- [19e5ae6](https://github.com/craigahobbs/ollama-chat/commit/19e5ae6) - A stopped response changes nothing more - stop, then reply: the reply no longer loses its "generating" state when the stopped response ends, and a stopped response whose conversation is deleted no longer fails

- [5ce6e52](https://github.com/craigahobbs/ollama-chat/commit/5ce6e52) - Voice: voice-commands 1.0 and PicoHear 1.0, from npm - they were copied from their checkouts until they were published

- [5bbe5ed](https://github.com/craigahobbs/ollama-chat/commit/5bbe5ed) - Voice: PicoHear's network trained with Kokoro's voices too \(re-vendored\)

- [3680a92](https://github.com/craigahobbs/ollama-chat/commit/3680a92) - Voice: PicoHear's network trained only on speech whose license allows it \(re-vendored\)

- [bad6b82](https://github.com/craigahobbs/ollama-chat/commit/bad6b82) - Voice: voice-commands' and PicoHear's simplifications \(re-vendored\)

- [26f8427](https://github.com/craigahobbs/ollama-chat/commit/26f8427) - Voice: voice-commands' and PicoHear's 1.0 APIs - the commands and the model are code the page imports, nothing is fetched

- [a97ef38](https://github.com/craigahobbs/ollama-chat/commit/a97ef38) - Voice: voice-commands' and PicoHear's fixes before 1.0 - a second click while voice starts doesn't open a second microphone, a model that doesn't load can be tried again without reloading the page, read aloud that's playing as voice turns on is heard as the page's, and barge-in in a quiet room

- [bdf6c18](https://github.com/craigahobbs/ollama-chat/commit/bdf6c18) - Voice commands as people say them - a link's or button's label \("start conversation", "regenerate response"\), without "the", "a", or "new" - and each page's commands only there \("start a new conversation" only where its link or button is\)

- [e41c22f](https://github.com/craigahobbs/ollama-chat/commit/e41c22f) - "Stop" said over a spoken reply stops it, and does nothing else - even help, which says "stop" \(what's heard over a reply was taken for its echo\)

- [324610b](https://github.com/craigahobbs/ollama-chat/commit/324610b) - Voice help on a conversation with a message in the prompt starts with how to send it, and the help is shorter; reading aloud tells the voice commands only what it's reading

- [feb73bb](https://github.com/craigahobbs/ollama-chat/commit/feb73bb) - Voice commands by page: the home page's commands \(its numbered lists, "choose a model"\) only there, and help says the scrolling commands

- [da975fb](https://github.com/craigahobbs/ollama-chat/commit/da975fb) - Quiet by default, as with -q: no serving message or access logging unless -a - while a response generates, the page polls, and each poll was a line

- [345d555](https://github.com/craigahobbs/ollama-chat/commit/345d555) - The front-end is JavaScript \(ES modules\), with voice control and conversation mode - speech recognition \(voice-commands, PicoHear\) and speech synthesis \(PicoVox\), in the page

## 1.7.0 (2026-11-25)

- [17ea3c8](https://github.com/craigahobbs/ollama-chat/commit/17ea3c8) - Read Aloud: use MarkdownUp's voice playback \(chisel 2.6\) - remove the vendored PicoVox and the voice functions

## 1.6.7 (2026-11-21)

- [20e222b](https://github.com/craigahobbs/ollama-chat/commit/20e222b) - Models: capabilities, capability filter, size fallbacks, and scraper tests

## 1.6.6 (2026-11-12)

- [cc02d50](https://github.com/craigahobbs/ollama-chat/commit/cc02d50) - picovox 2.0.5

## 1.6.5 (2026-11-06)

- [42625b0](https://github.com/craigahobbs/ollama-chat/commit/42625b0) - picovox 2.0.2

## 1.6.4 (2026-11-05)

- [fdd77e9](https://github.com/craigahobbs/ollama-chat/commit/fdd77e9) - picovox 2.0.1

## 1.6.3 (2026-11-03)

- [957ee6e](https://github.com/craigahobbs/ollama-chat/commit/957ee6e) - picovox 2.0.0

## 1.6.2 (2026-10-27)

- [d7521ba](https://github.com/craigahobbs/ollama-chat/commit/d7521ba) - Read Aloud: read tables (header row once, then each row)

## 1.6.1 (2026-10-27)

- [9b5a02b](https://github.com/craigahobbs/ollama-chat/commit/9b5a02b) - picovox 1.6.8

## 1.6.0 (2026-10-26)

- [6bb5d4b](https://github.com/craigahobbs/ollama-chat/commit/6bb5d4b) - add picovox "Read Aloud" voice playback

## 1.5.0 (2026-10-09)

- [2e0d2ea](https://github.com/craigahobbs/ollama-chat/commit/2e0d2ea) - chisel 2.5

## 1.4.1 (2026-08-25)

- [0b17fba](https://github.com/craigahobbs/ollama-chat/commit/0b17fba) - show model download errors instead of failing silently

## 1.4.0 (2026-08-18)

- [a7680b5](https://github.com/craigahobbs/ollama-chat/commit/a7680b5) - chisel 2.4

## 1.3.1 (2026-08-06)

- [a7d2af4](https://github.com/craigahobbs/ollama-chat/commit/a7d2af4) - migrate package metadata from setup.cfg to pyproject.toml

## 1.3.0 (2026-08-04)

- [d3fc6da](https://github.com/craigahobbs/ollama-chat/commit/d3fc6da) - chisel 2.3

- [dfdd965](https://github.com/craigahobbs/ollama-chat/commit/dfdd965) - cleanup barescript includes

## 1.2.0 (2026-07-29)

- [c0faee7](https://github.com/craigahobbs/ollama-chat/commit/c0faee7) - chisel 2.2

## 1.1.0 (2026-07-14)

- [9c0de50](https://github.com/craigahobbs/ollama-chat/commit/9c0de50) - add cloud and mlx models to the downloads page

## 1.0.5 (2026-07-13)

- [ad6e309](https://github.com/craigahobbs/ollama-chat/commit/ad6e309) - chisel 2.1

## 1.0.4 (2026-06-28)

- [9e01d19](https://github.com/craigahobbs/ollama-chat/commit/9e01d19) - fix prompt submission svg button click issue

## 1.0.3 (2026-06-28)

- [b592447](https://github.com/craigahobbs/ollama-chat/commit/b592447) - fix parameter size parsing warnings

## 1.0.2 (2026-06-18)

- [f4254fd](https://github.com/craigahobbs/ollama-chat/commit/f4254fd) - improve conversation previous and next links

- [8d0b744](https://github.com/craigahobbs/ollama-chat/commit/8d0b744) - fix conversation thinking close rendering with incomplete thinking code blocks

## 1.0.1 (2026-06-17)

- [80d0776](https://github.com/craigahobbs/ollama-chat/commit/80d0776) - remove parameter_size empty string warning

- [2d9f09e](https://github.com/craigahobbs/ollama-chat/commit/2d9f09e) - reduce models page renders with downloading models

- [9bdd066](https://github.com/craigahobbs/ollama-chat/commit/9bdd066) - reduce index page renders with generating conversions

- [f54c2e9](https://github.com/craigahobbs/ollama-chat/commit/f54c2e9) - better handle getSystemInfo failures on models page

## 1.0.0 (2026-06-17)

- [9c36ebc](https://github.com/craigahobbs/ollama-chat/commit/9c36ebc) - fix error with ollama cloud models

- [e148d11](https://github.com/craigahobbs/ollama-chat/commit/e148d11) - add conversation exchange prev/next links

- [fba7f41](https://github.com/craigahobbs/ollama-chat/commit/fba7f41) - 100% frontend unit test coverage

- [bd2f431](https://github.com/craigahobbs/ollama-chat/commit/bd2f431) - changes based on code review

## 0.9.85 (2026-06-03)

- [738ae47](https://github.com/craigahobbs/ollama-chat/commit/738ae47) - fix for mlx models

## 0.9.84 (2026-05-26)

- [2db13e8](https://github.com/craigahobbs/ollama-chat/commit/2db13e8) - improve dark mode

## 0.9.83 (2026-05-23)

- [443b292](https://github.com/craigahobbs/ollama-chat/commit/443b292) - fix invisible chat text issue caused by markdown.css changes

## 0.9.82 (2026-05-03)

- [963e9bc](https://github.com/craigahobbs/ollama-chat/commit/963e9bc) - fix stop conversation SVG button on-click issue introduced by markdown-up 4.0's elementModelRender SVG onclick behavior

## 0.9.81 (2026-04-23)

- [5c674ec](https://github.com/craigahobbs/ollama-chat/commit/5c674ec) - update markdown-up html stubs

## 0.9.80 (2026-04-23)

- [9c3261d](https://github.com/craigahobbs/ollama-chat/commit/9c3261d) - fix tests

- [88b1e69](https://github.com/craigahobbs/ollama-chat/commit/88b1e69) - chisel 2.0

## 0.9.79 (2026-04-23)

- [b05c1d9](https://github.com/craigahobbs/ollama-chat/commit/b05c1d9) - restrict chisel version

## 0.9.78 (2025-12-01)

- [59772da](https://github.com/craigahobbs/ollama-chat/commit/59772da) - ArgumentParser color=False

## 0.9.77 (2025-11-21)

- [b443c9a](https://github.com/craigahobbs/ollama-chat/commit/b443c9a) - cleanup markdown-up stubs

## 0.9.76 (2025-10-29)

- [6fb8cda](https://github.com/craigahobbs/ollama-chat/commit/6fb8cda) - chisel 1.9

- [caf6eb3](https://github.com/craigahobbs/ollama-chat/commit/caf6eb3) - use string escapes

## 0.9.75 (2025-10-20)

- [eb9ba6c](https://github.com/craigahobbs/ollama-chat/commit/eb9ba6c) - use barescript object syntax

## 0.9.74 (2025-10-18)

- [30eb243](https://github.com/craigahobbs/ollama-chat/commit/30eb243) - chisel 1.8

- [3bf9709](https://github.com/craigahobbs/ollama-chat/commit/3bf9709) - add front-end app coverage

## 0.9.73 (2025-10-16)

- [4b70ce4](https://github.com/craigahobbs/ollama-chat/commit/4b70ce4) - fix chat argparser creation for python 3.13

- [7fe137f](https://github.com/craigahobbs/ollama-chat/commit/7fe137f) - add color=False to chat ArgumentParser

## 0.9.72 (2025-10-15)

- [cff6d84](https://github.com/craigahobbs/ollama-chat/commit/cff6d84) - remove ansi escapes from help text

- [5476ac9](https://github.com/craigahobbs/ollama-chat/commit/5476ac9) - chisel 1.7

- [7c5700e](https://github.com/craigahobbs/ollama-chat/commit/7c5700e) - remove python 3.9

## 0.9.71 (2025-08-21)

- [52630fe](https://github.com/craigahobbs/ollama-chat/commit/52630fe) - improve urllib3 request handling

- [3fc0d07](https://github.com/craigahobbs/ollama-chat/commit/3fc0d07) - do ollama chat error check within ollama_chat function

## 0.9.70 (2025-08-05)

- [a3be685](https://github.com/craigahobbs/ollama-chat/commit/a3be685) - handle chat chunk errors

## 0.9.69 (2025-08-04)

- [bc5ca07](https://github.com/craigahobbs/ollama-chat/commit/bc5ca07) - improve web service calling

- [6f510d8](https://github.com/craigahobbs/ollama-chat/commit/6f510d8) - close start template error response

## 0.9.68 (2025-07-30)

- [e3c477d](https://github.com/craigahobbs/ollama-chat/commit/e3c477d) - fail getModels when ollama service isn't installed/running

- [287567a](https://github.com/craigahobbs/ollama-chat/commit/287567a) - improve error messages

## 0.9.67 (2025-07-29)

- [9b54e0a](https://github.com/craigahobbs/ollama-chat/commit/9b54e0a) - simplify ollama service calling

## 0.9.66 (2025-07-29)

- [dbd3e1e](https://github.com/craigahobbs/ollama-chat/commit/dbd3e1e) - call ollama service directly, add Python 3.14 support

## 0.9.65 (2025-06-05)

- [7275a85](https://github.com/craigahobbs/ollama-chat/commit/7275a85) - use ollama 0.5 thinking support - pre-existing thinking conversations will lose show/hide thinking

## 0.9.64 (2025-05-30)

- [7fc8c22](https://github.com/craigahobbs/ollama-chat/commit/7fc8c22) - ollama-chat 0.5.x

## 0.9.63 (2025-04-30)

- [9244ddb](https://github.com/craigahobbs/ollama-chat/commit/9244ddb) - remove prior thinking of reasoning models in ollama.chat calls to reduce context bloat

## 0.9.62 (2025-03-31)

- [2d42290](https://github.com/craigahobbs/ollama-chat/commit/2d42290) - eliminate use of .mds

- [7a99e43](https://github.com/craigahobbs/ollama-chat/commit/7a99e43) - remove setup.cfg license classifier

## 0.9.61 (2025-03-23)

- [d5a6f22](https://github.com/craigahobbs/ollama-chat/commit/d5a6f22) - fix show/hide thinking

## 0.9.60 (2025-03-23)

- [67a450b](https://github.com/craigahobbs/ollama-chat/commit/67a450b) - fix thinking for exaone-deep

## 0.9.59 (2025-03-21)

- [a0a6fd9](https://github.com/craigahobbs/ollama-chat/commit/a0a6fd9) - chisel 1.4

## 0.9.58 (2025-03-21)

- [48b93da](https://github.com/craigahobbs/ollama-chat/commit/48b93da) - fix chisel dependency specification

## 0.9.57 (2025-03-20)

- [55aa0d1](https://github.com/craigahobbs/ollama-chat/commit/55aa0d1) - update markdown-up tarball

- [09f35c2](https://github.com/craigahobbs/ollama-chat/commit/09f35c2) - use 6-month filter by default on model page \(up from 3\)

- [a143b3a](https://github.com/craigahobbs/ollama-chat/commit/a143b3a) - set minimum width on index page title columns

## 0.9.56 (2025-03-18)

- [1635506](https://github.com/craigahobbs/ollama-chat/commit/1635506) - improved conversation menu behavior, models page fixes

## 0.9.55 (2025-03-13)

- [059690c](https://github.com/craigahobbs/ollama-chat/commit/059690c) - fix alignment of conversation page hamburger

- [d748c32](https://github.com/craigahobbs/ollama-chat/commit/d748c32) - improve prompt command show response

## 0.9.54 (2025-03-13)

- [d6b9240](https://github.com/craigahobbs/ollama-chat/commit/d6b9240) - fix tests on windows

- [3274ceb](https://github.com/craigahobbs/ollama-chat/commit/3274ceb) - minor fixes, 100% backend unit test coverage

- [d6091e3](https://github.com/craigahobbs/ollama-chat/commit/d6091e3) - minor fixes, app tests, and chat tests

- [c5305b8](https://github.com/craigahobbs/ollama-chat/commit/c5305b8) - cleanup file inclusion, test improvements

- [a98afc9](https://github.com/craigahobbs/ollama-chat/commit/a98afc9) - minor fixes and additional main unit tests

## 0.9.53 (2025-03-07)

- [617618c](https://github.com/craigahobbs/ollama-chat/commit/617618c) - show/hide thinking of reasoning models

- [ccd9c7c](https://github.com/craigahobbs/ollama-chat/commit/ccd9c7c) - scroll to bottom at first prompt of conversation

## 0.9.52 (2025-02-26)

- [8fbd42a](https://github.com/craigahobbs/ollama-chat/commit/8fbd42a) - allow multiple do prompt commands in the same prompt

## 0.9.51 (2025-02-25)

- [2598f20](https://github.com/craigahobbs/ollama-chat/commit/2598f20) - update markdown-up.tar.gz

## 0.9.50 (2025-02-25)

- [b8fecce](https://github.com/craigahobbs/ollama-chat/commit/b8fecce) - streamline index menu

## 0.9.49 (2025-02-25)

- [fa11e44](https://github.com/craigahobbs/ollama-chat/commit/fa11e44) - improve file inclusion text

## 0.9.48 (2025-02-25)

- [4929094](https://github.com/craigahobbs/ollama-chat/commit/4929094) - start conversations at the conversation bottom

## 0.9.47 (2025-02-19)

- [38619d9](https://github.com/craigahobbs/ollama-chat/commit/38619d9) - fix api docs offline

## 0.9.46 (2025-02-19)

- [203d949](https://github.com/craigahobbs/ollama-chat/commit/203d949) - run entirely offline

- [1031bd2](https://github.com/craigahobbs/ollama-chat/commit/1031bd2) - shorten chat bottom ID

- [bb1815f](https://github.com/craigahobbs/ollama-chat/commit/bb1815f) - fix index links to generating conversations

## 0.9.45 (2025-02-14)

- [947cf60](https://github.com/craigahobbs/ollama-chat/commit/947cf60) - code and ux review

## 0.9.44 (2025-01-12)

- [023bfe4](https://github.com/craigahobbs/ollama-chat/commit/023bfe4) - add -x command-line argument to allow cross-origin back-end requests

## 0.9.43 (2025-01-06)

- [b7b300d](https://github.com/craigahobbs/ollama-chat/commit/b7b300d) - show conversation generating state on index page

- [de8ac7b](https://github.com/craigahobbs/ollama-chat/commit/de8ac7b) - add -l command line argument to specify model with -m and -t

## 0.9.42 (2024-12-31)

- [d0e84de](https://github.com/craigahobbs/ollama-chat/commit/d0e84de) - add image prompt command

## 0.9.41 (2024-12-10)

- [8665360](https://github.com/craigahobbs/ollama-chat/commit/8665360) - fix -m and -t arguments when used with -b argument

## 0.9.40 (2024-12-10)

- [7b404ef](https://github.com/craigahobbs/ollama-chat/commit/7b404ef) - improve -m \(start conversation\) and -t \(start template\) command-line arguments

## 0.9.39 (2024-12-10)

- [4671243](https://github.com/craigahobbs/ollama-chat/commit/4671243) - fix no-backend web browser launch

## 0.9.38 (2024-12-09)

- [0ac0d7c](https://github.com/craigahobbs/ollama-chat/commit/0ac0d7c) - add -t argument to start a named template

## 0.9.37 (2024-12-08)

- [08e5c95](https://github.com/craigahobbs/ollama-chat/commit/08e5c95) - fix get_system_info on windows

## 0.9.36 (2024-12-06)

- [7993e87](https://github.com/craigahobbs/ollama-chat/commit/7993e87) - add model management and download pages

## 0.9.35 (2024-11-25)

- [050b869](https://github.com/craigahobbs/ollama-chat/commit/050b869) - fix for ollama 0.4

## 0.9.34 (2024-11-08)

- [3a370ae](https://github.com/craigahobbs/ollama-chat/commit/3a370ae) - template improvements

## 0.9.33 (2024-11-03)

- [426c4e7](https://github.com/craigahobbs/ollama-chat/commit/426c4e7) - add template editor

## 0.9.32 (2024-10-02)

- [1b129b8](https://github.com/craigahobbs/ollama-chat/commit/1b129b8) - add Python 3.13 \(really this time\)

## 0.9.31 (2024-10-02)

- [7617bb5](https://github.com/craigahobbs/ollama-chat/commit/7617bb5) - add Python 3.13, remove Python 3.8 \(end-of-life\)

## 0.9.30 (2024-09-26)

- [32bb773](https://github.com/craigahobbs/ollama-chat/commit/32bb773) - update markdown-up stub

- [0af82fb](https://github.com/craigahobbs/ollama-chat/commit/0af82fb) - cleanup setup.cfg

## 0.9.29 (2024-09-10)

- [308ecdd](https://github.com/craigahobbs/ollama-chat/commit/308ecdd) - fix createTemplateFromConversation when no templates

## 0.9.28 (2024-09-10)

- [bcd0b88](https://github.com/craigahobbs/ollama-chat/commit/bcd0b88) - fix pre-python-3.12 f-string issue

## 0.9.27 (2024-09-09)

- [d71738e](https://github.com/craigahobbs/ollama-chat/commit/d71738e) - fix template stop, fix fenced code block escaping

## 0.9.26 (2024-09-09)

- [d62eb0f](https://github.com/craigahobbs/ollama-chat/commit/d62eb0f) - fix deadlock issue

## 0.9.25 (2024-09-09)

- [51ae823](https://github.com/craigahobbs/ollama-chat/commit/51ae823) - add ability to order conversations and templates

- [18dc015](https://github.com/craigahobbs/ollama-chat/commit/18dc015) - fix download file name issue

- [190c972](https://github.com/craigahobbs/ollama-chat/commit/190c972) - allow last conversation exchange to be deleted

- [79cf90a](https://github.com/craigahobbs/ollama-chat/commit/79cf90a) - save prompt across title update cancel

## 0.9.24 (2024-09-05)

- [21fd0b9](https://github.com/craigahobbs/ollama-chat/commit/21fd0b9) - fix missing static file

## 0.9.23 (2024-09-05)

- [aba1376](https://github.com/craigahobbs/ollama-chat/commit/aba1376) - add ability to edit conversation title

- [e125368](https://github.com/craigahobbs/ollama-chat/commit/e125368) - conversation page link to create template

## 0.9.22 (2024-09-05)

- [2639530](https://github.com/craigahobbs/ollama-chat/commit/2639530) - add prompt commands

## 0.9.21 (2024-08-23)

- [cb8b829](https://github.com/craigahobbs/ollama-chat/commit/cb8b829) - add conversation templates

## 0.9.20 (2024-07-11)

- [fd767b6](https://github.com/craigahobbs/ollama-chat/commit/fd767b6) - fix importlib.resources.open_binary deprecation warning

## 0.9.19 (2024-06-21)

- [eaa7817](https://github.com/craigahobbs/ollama-chat/commit/eaa7817) - improve conversation modelling

- [9278791](https://github.com/craigahobbs/ollama-chat/commit/9278791) - code review

- [b14231a](https://github.com/craigahobbs/ollama-chat/commit/b14231a) - remove unused variable

## 0.9.18 (2024-06-11)

- [db02676](https://github.com/craigahobbs/ollama-chat/commit/db02676) - scroll to bottom on non-initial prompts

- [eb20151](https://github.com/craigahobbs/ollama-chat/commit/eb20151)
  - add extra bottom space when generating the response
  - scroll to bottom on prompt submit

## 0.9.17 (2024-06-11)

- [8543688](https://github.com/craigahobbs/ollama-chat/commit/8543688)
  - Hide conversation expansion menu for new conversations
  - Save current prompt text across all conversation commands

## 0.9.16 (2024-06-10)

- [53bcbdd](https://github.com/craigahobbs/ollama-chat/commit/53bcbdd) - save prompt across conversastion commands

## 0.9.15 (2024-06-10)

- [09c3cc8](https://github.com/craigahobbs/ollama-chat/commit/09c3cc8) - render user prompt using pre-wrap

## 0.9.14 (2024-06-06)

- [76ee0ab](https://github.com/craigahobbs/ollama-chat/commit/76ee0ab) - markdown-escape user prompts

## 0.9.13 (2024-06-04)

- [1e28ed6](https://github.com/craigahobbs/ollama-chat/commit/1e28ed6) - avoid invalid response markdown contamination

## 0.9.12 (2024-06-04)

- [14cc468](https://github.com/craigahobbs/ollama-chat/commit/14cc468)
  - download conversation as a Markdown file
  - view conversation prompts/responses as Markdown text

- [6c4b9ee](https://github.com/craigahobbs/ollama-chat/commit/6c4b9ee) - disable autocomplete for conversation text input

## 0.9.11 (2024-06-03)

- [5208001](https://github.com/craigahobbs/ollama-chat/commit/5208001) - improve conversation title generation and rendering

## 0.9.10 (2024-05-31)

- [e560dc5](https://github.com/craigahobbs/ollama-chat/commit/e560dc5) - handle no-model case on index page

## 0.9.9 (2024-05-31)

- [003ee5c](https://github.com/craigahobbs/ollama-chat/commit/003ee5c) - add multiline conversation text prompt mode

## 0.9.8 (2024-05-29)

- [dafc1ab](https://github.com/craigahobbs/ollama-chat/commit/dafc1ab) - fix conversation timeout issue

- [d79a030](https://github.com/craigahobbs/ollama-chat/commit/d79a030) - fix conversation page bugs

## 0.9.7 (2024-05-28)

- [c386dc1](https://github.com/craigahobbs/ollama-chat/commit/c386dc1) - improve conversation page floating control styling

- [f8701c0](https://github.com/craigahobbs/ollama-chat/commit/f8701c0) - add file format and api documentation

## 0.9.6 (2024-05-26)

- [ccd972f](https://github.com/craigahobbs/ollama-chat/commit/ccd972f) - fix ollama_chat.static subpackage for Python 3.9

## 0.9.5 (2024-05-26)

- [93dc286](https://github.com/craigahobbs/ollama-chat/commit/93dc286) - fix package_data under Python 3.9 and before

- [47339fc](https://github.com/craigahobbs/ollama-chat/commit/47339fc) - improve config file detection

## 0.9.4 (2024-05-24)

- [601035b](https://github.com/craigahobbs/ollama-chat/commit/601035b) - add -m argument to start conversation
