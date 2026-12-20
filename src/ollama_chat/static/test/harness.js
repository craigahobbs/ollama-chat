// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

// The test harness - a jsdom window with a fake back-end, fake timers, and recorded scrolling, and fakes of the voice
// playback (MarkdownUp's), the voice commands (voice-commands'), and speech synthesis (PicoVox's)

import {JSDOM} from 'jsdom';
import {OllamaChat} from '../lib/app.js';
import {setImmediate} from 'node:timers';
import {urlDecodeQueryString} from 'bare-script/lib/include.js';


/**
 * Create a test window - a jsdom window with a fake back-end (fetch), fake timers, and recorded scrolling
 *
 * The back-end's responses are by API name (or URL): a value, or a function of the request (the POST body, or the GET
 * query string arguments) that returns one. A null response fails (500), and an API with no response throws (a network
 * error).
 *
 * @param {Object} [api = {}] - The back-end's responses, by API name
 * @param {string} [hash = ''] - The location hash
 * @returns {Object} The test window - {window, api, calls, scrolls, timers, runTimers}
 */
export function testWindow(api = {}, hash = '') {
    const {window} = new JSDOM('<!DOCTYPE html><html><head></head><body></body></html>', {'url': `http://127.0.0.1:8080/${hash}`});
    const test = {window, api, 'calls': [], 'scrolls': [], 'timers': new Map()};

    // The fake back-end - each call is recorded as [name, body or query, method]
    window.fetch = (url, options = {}) => {
        const [name, query = null] = url.split('?');
        const method = options.method ?? 'GET';
        const request = method === 'POST' ? JSON.parse(options.body) : (query !== null ? urlDecodeQueryString(query) : null);
        test.calls.push([name, request, method]);
        const response = test.api[name];
        if (response === undefined) {
            return Promise.reject(new Error(`No response for "${name}"`));
        }
        const value = typeof response === 'function' ? response(request) : response;
        return Promise.resolve({'ok': value !== null, 'json': () => Promise.resolve(value)});
    };

    // Fake timers - run them with runTimers
    let timerId = 0;
    window.setTimeout = (fn, ms) => {
        timerId += 1;
        test.timers.set(timerId, {fn, ms});
        return timerId;
    };
    window.clearTimeout = (id) => {
        test.timers.delete(id);
    };

    // Recorded scrolling - [x, y] for scrollTo and scrollBy's arguments (as "by"), and the element ID for scrollIntoView
    window.scrollTo = (left, top) => {
        test.scrolls.push([left, top]);
    };
    window.scrollBy = (...args) => {
        test.scrolls.push(['by', ...args]);
    };
    window.HTMLElement.prototype.scrollIntoView = function scrollIntoView() {
        test.scrolls.push(this.id);
    };

    // No media query matches, and a range's rectangle is empty, at the window's top (jsdom has neither)
    window.matchMedia = () => ({'matches': false});
    window.Range.prototype.getBoundingClientRect = () => ({'top': 0, 'bottom': 0});

    // jsdom follows a link without an href (a link button) to the page's URL without its hash - a browser doesn't
    window.document.addEventListener('click', (event) => {
        if (event.target.closest('a:not([href])') !== null) {
            event.preventDefault();
        }
    }, true);
    return test;
}


/**
 * The POST calls to the back-end
 *
 * @param {Object} test - The test window
 * @returns {Array} The calls - [name, body]
 */
export function posts(test) {
    return test.calls.filter(([,, method]) => method === 'POST').map(([name, body]) => [name, body]);
}


/**
 * A promise and its resolve function - a back-end response that's waited for
 *
 * @returns {Object} The deferred - {promise, resolve}
 */
export function deferred() {
    let resolve;
    const promise = new Promise((resolveFn) => {
        resolve = resolveFn;
    });
    return {promise, resolve};
}


/**
 * Run the pending timers (not those they start), and wait for what they start to settle
 *
 * @param {Object} test - The test window
 * @returns {Promise<number[]>} The timers' times, in milliseconds
 */
export async function runTimers(test) {
    const timers = [...test.timers.values()];
    test.timers.clear();
    for (const {fn} of timers) {
        fn();
    }
    await settle();
    return timers.map(({ms}) => ms);
}


/**
 * Wait for promises (and the fake back-end's responses) to settle
 *
 * @returns {Promise} A promise that resolves when the pending promises have settled
 */
export function settle() {
    return new Promise((resolve) => {
        setImmediate(resolve);
    });
}


/**
 * Create and run the application in a test window
 *
 * @param {Object} test - The test window
 * @param {Object} [options = {}] - The application options - the fake voice playback, voice commands, and speech
 *     synthesis by default
 * @returns {Promise<Object>} The application
 */
export async function testApp(test, options = {}) {
    const app = new OllamaChat(test.window, {
        'MarkdownUpVoice': FakePlayback,
        'voice': {'importModules': fakeModules(), 'speak': fakeSpeak(test)},
        ...options
    });
    await app.run();
    await settle();
    return app;
}


/**
 * Wait for the next location hash change, and the page it renders
 *
 * @param {Object} test - The test window
 */
export async function hashChange(test) {
    await new Promise((resolve) => {
        test.window.addEventListener('hashchange', resolve, {'once': true});
    });
    await settle();
}


/**
 * Go to a location hash and wait for its page to render
 *
 * @param {Object} test - The test window
 * @param {string} hash - The location hash
 */
export async function navigate(test, hash) {
    const changed = hashChange(test);
    test.window.location.hash = hash;
    await changed;
}


/**
 * The page's text - its main element's text, with its whitespace collapsed
 *
 * @param {Object} test - The test window
 * @returns {string} The text
 */
export function pageText(test) {
    return test.window.document.querySelector('main').textContent.replace(/\s+/g, ' ').trim();
}


/**
 * Click a link button (or a link) by its text, and wait for what it starts to settle
 *
 * @param {Object} test - The test window
 * @param {string} text - The link button's text
 * @param {number} [index = 0] - The index of the link button among those with the text
 */
export async function clickText(test, text, index = 0) {
    const elements = [...test.window.document.querySelectorAll('.link-button, a')].filter((element) => element.textContent === text);
    if (index >= elements.length) {
        throw new Error(`No "${text}" link (${index})`);
    }
    elements[index].click();
    await settle();
}


/**
 * The fake voice playback (MarkdownUp's MarkdownUpVoice)
 *
 * @property {Array} calls - The method calls - [name, ...args]
 */
export class FakePlayback {
    constructor(window, onChange) {
        this.window = window;
        this.onChange = onChange;
        this.calls = [];
        this.playback = null;
        this.voice = null;
        this.rate = 1;
        FakePlayback.last = this;
    }

    // Each paragraph is a sentence
    speak(paragraphs, final, key) {
        this.calls.push(['speak', paragraphs, final, key]);
        this.playback = {key, final, 'playing': true, 'sentences': paragraphs, 'index': 0};
        this.onChange();
    }

    setText(paragraphs, final) {
        this.calls.push(['setText', paragraphs, final]);
        if (this.playback !== null) {
            this.playback.final = final;
            this.playback.sentences = paragraphs;
        }
    }

    // (only asked for while there's a playback)
    sentences() {
        return {'sentences': this.playback.sentences, 'index': this.playback.index};
    }

    // The playback played on into its next sentence
    next() {
        this.playback.index += 1;
        this.onChange(true);
    }

    close() {
        this.calls.push(['close']);
        if (this.playback !== null) {
            this.playback = null;
            this.onChange();
        }
    }

    play() {
        this.calls.push(['play']);
        if (this.playback !== null && !this.playback.playing) {
            this.playback.playing = true;
            this.onChange();
        }
    }

    pause() {
        this.calls.push(['pause']);
        if (this.playback !== null && this.playback.playing) {
            this.playback.playing = false;
            this.onChange();
        }
    }

    // The playback reached the end of its text
    end() {
        this.playback.playing = false;
        this.onChange();
    }

    state() {
        return this.playback !== null ? {'key': this.playback.key, 'playing': this.playback.playing} : null;
    }

    voiceKey() {
        return this.voice ?? 'michael';
    }

    voiceLabel() {
        const key = this.voiceKey();
        return `${key.slice(0, 1).toUpperCase()}${key.slice(1)}`;
    }

    voiceNext() {
        return FakePlayback.voices === null ? null : FakePlayback.voices[(FakePlayback.voices.indexOf(this.voiceKey()) + 1) % 3];
    }

    rateNext() {
        return this.rate === 1.5 ? 0.8 : 1.5;
    }

    setVoice(voice) {
        this.calls.push(['setVoice', voice]);
        this.voice = voice;
        this.onChange();
    }

    setRate(rate) {
        this.calls.push(['setRate', rate]);
        this.rate = rate;
        this.onChange();
    }
}

// The fake voices (null until loaded) and the last playback created
FakePlayback.voices = ['michael', 'sarah', 'emma'];
FakePlayback.last = null;


/**
 * The fake voice commands (voice-commands' VoiceCommands) - an event target whose methods are recorded, and whose
 * questions and dictations are answered with answer() and dictated(), or closed with closeQuestion() and
 * closeDictation() (a timeout, a command)
 *
 * @property {Array} calls - The method calls - [name, ...args]
 */
export class FakeVoiceCommands extends EventTarget {
    constructor(commands, options) {
        super();
        this.commands = commands;
        this.options = options;
        this.calls = [];
        this.listening = false;
        this.question = null;
        this.dictating = false;
        this.context = null;
        this.resolveQuestion = null;
        this.resolveDictation = null;
        FakeVoiceCommands.last = this;
    }

    // Emit an event
    emit(type, detail) {
        this.dispatchEvent(Object.assign(new Event(type), {detail}));
    }

    start() {
        this.calls.push(['start']);
        if (FakeVoiceCommands.startError !== null) {
            return Promise.reject(new Error(FakeVoiceCommands.startError));
        }
        this.listening = true;
        this.emit('state', {'state': 'listening', 'message': null});
        return Promise.resolve();
    }

    stop() {
        this.calls.push(['stop']);
        this.listening = false;
        this.cancel();
        this.emit('state', {'state': 'off', 'message': null});
    }

    setContext(context) {
        this.calls.push(['setContext', context]);
        this.context = context;
    }

    speaking(text, finished) {
        this.calls.push(['speaking', text]);
        return finished;
    }

    ask(question, {after = null} = {}) {
        this.calls.push(['ask', question, after !== null]);
        return new Promise((resolve) => {
            this.question = question;
            this.resolveQuestion = resolve;
            this.emit('question', {'open': true});
        });
    }

    // What can be said - the context, and the open question
    help() {
        return `help ${this.context}${this.question !== null ? ` ${this.question}` : ''}`;
    }

    cancel() {
        this.closeQuestion(null);
        this.closeDictation(null);
    }

    // Answer the open question (a click) - false if there's none
    answer(id, values = {}) {
        this.calls.push(['answer', id]);
        if (this.question === null) {
            return false;
        }
        this.closeQuestion({id, values, 'source': 'click'});
        return true;
    }

    closeQuestion(answer) {
        if (this.question !== null) {
            this.question = null;
            this.resolveQuestion(answer);
            this.emit('question', {'open': false});
        }
    }

    dictate({commands = null, after = null} = {}) {
        this.calls.push(['dictate', commands, after !== null]);
        return new Promise((resolve) => {
            this.dictating = true;
            this.resolveDictation = resolve;
        });
    }

    // Dictate text into the open dictation
    dictated(text) {
        this.closeDictation({text, 'source': 'speech'});
    }

    // Give the open dictation typed text - false if there's none
    answerDictation(text) {
        if (!this.dictating) {
            return false;
        }
        this.closeDictation({text, 'source': 'click'});
        return true;
    }

    closeDictation(result) {
        if (this.dictating) {
            this.dictating = false;
            this.resolveDictation(result);
        }
    }
}

// Start's error message (null for none), and the last voice commands created
FakeVoiceCommands.startError = null;
FakeVoiceCommands.last = null;


/**
 * The fake spoken replies (voice-commands' Responses) - a response's key, with its values
 */
export class FakeResponses {
    constructor(model) {
        this.model = model;
        this.keys = [];
    }

    text(key, values = {}) {
        this.keys.push(key);
        const valuesText = Object.entries(values).map(([name, value]) => ` ${name}=${value}`).join('');
        return `${key}${valuesText}`;
    }

    speech() {
        return this.model.speech;
    }
}


/**
 * The fake voice modules' import function (see importVoice) - the fake voice commands, spoken replies, and spoken help,
 * and the real compiled commands
 *
 * @param {?string} [error = null] - If non-null, the import fails with this message
 * @returns {function} The import function
 */
export function fakeModules(error = null) {
    return async () => {
        if (error !== null) {
            throw new Error(error);
        }
        const {'default': commands} = await import('../voice/commands.js');
        return {
            'VoiceCommands': FakeVoiceCommands,
            'Responses': FakeResponses,
            'spokenHelp': (compiled, {context}) => `help ${context}`,
            commands
        };
    };
}


/**
 * The fake speech synthesis (PicoVox's speak) - the test window's "spoken" array records what's said, and its
 * "speeches" array has each speech's {text, finish, stopped} (call finish to end the speech)
 *
 * @param {Object} test - The test window
 * @returns {function} The speak function
 */
export function fakeSpeak(test) {
    test.spoken = [];
    test.speeches = [];
    return (text) => {
        let finish;
        const finished = new Promise((resolve) => {
            finish = resolve;
        });
        const speech = {text, finish, 'stopped': false};
        test.spoken.push(text);
        test.speeches.push(speech);
        return {finished, 'stop': () => {
            speech.stopped = true;
            finish();
        }};
    };
}
