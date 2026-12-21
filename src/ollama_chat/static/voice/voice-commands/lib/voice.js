// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// Voice commands for a web page (VoiceCommands) - the microphone, the worker that hears it (lib/worker.js), and the
// site's commands, questions, and dictation. Everything runs in the page; no audio leaves the computer.
//
// PicoHear runs in the worker, which imports it by the URL the page's import map gives "picohear" (a module worker has
// no import map) - or by name, if the page has none for it (bundled, a bundler resolves it).

import {COMMANDS_FORMAT, spokenHelp} from './chooser.js';


// A module's URL, by the page's import map - or null if it has none for it. The worker imports PicoHear by its URL (a
// module worker has no import map), or, with none, by name (a bundler's).
export function moduleUrl(specifier) {
    try {
        return import.meta.resolve(specifier);
    } catch {
        return null;
    }
}


/**
 * Voice commands for a web page: it listens to the microphone, hears each utterance (PicoHear - speech recognition in
 * a worker, favoring the site's phrases), and matches what was heard to the site's active commands. Everything runs in
 * the page - no audio leaves the computer.
 *
 * ```js
 * import {VoiceCommands} from 'voice-commands';
 * import commands from './commands.js';     // commands.json, compiled (voice-commands-compile)
 *
 * const voice = new VoiceCommands(commands);
 * voice.addEventListener('choice', ({detail}) => run(detail.id, detail.values));
 * button.onclick = () => voice.start();
 * ```
 *
 * It is an `EventTarget`: each event is a `CustomEvent` with its values in its `detail`.
 *
 * **Questions.** [ask]{@link VoiceCommands#ask} a question while saying it: its answers (the question's, in the
 * commands) are active, with the other commands, until an answer is chosen (the promise resolves to it), another
 * command is (null - and its `choice` event follows), the timeout passes after the page last spoke (null), or
 * listening stops (null). The help command (the ID "help" - [help]{@link VoiceCommands#help} says what can be said)
 * leaves the question open. [answer]{@link VoiceCommands#answer} answers from a button.
 *
 * **Dictation.** [dictate]{@link VoiceCommands#dictate}: the next utterance is free text (a message, say), heard as
 * general speech, not the site's phrases. Only its commands act while it's open (an exact match of the whole utterance
 * - "stop", "cancel"), and one that does closes it (null - and its `choice` event follows) - but help, which leaves it
 * open. A filler sound, or speech over the page's (its echo garbles it), leaves it open too. Speech may pause for a
 * second before it ends (a command ends after half a second), and go on for 30 seconds. It and a question are never
 * open together - each closes the other - and [cancel]{@link VoiceCommands#cancel} closes either.
 *
 * **The page's speech.** Tell it what the page says ([speaking]{@link VoiceCommands#speaking}). With `bargeIn`, the
 * user can talk over it - a command or answer acts at once (stop speaking on its event). The microphone hears the page
 * too, even with echo cancellation, so the page's words are taken out of the transcript of an utterance that overlaps
 * its speech, and only an exact match of the rest acts: "shall I send it - yes" is "yes", and the page's own "send it"
 * is nothing (but see the `stopCommands` option). Without `bargeIn`, the microphone is ignored while the page speaks.
 *
 * @extends EventTarget
 * @property {boolean} bargeIn - Whether the user can talk over the page's speech
 * @property {boolean} echoCancellation - Whether the browser takes the page's speech out of the microphone's audio - set
 *     it before [start]{@link VoiceCommands#start}
 * @property {?string} deviceId - The microphone's device ID (null - the default) - set it before
 *     [start]{@link VoiceCommands#start}
 * @fires VoiceCommands#state
 * @fires VoiceCommands#level
 * @fires VoiceCommands#speech
 * @fires VoiceCommands#transcript
 * @fires VoiceCommands#choice
 * @fires VoiceCommands#answer
 * @fires VoiceCommands#question
 * @fires VoiceCommands#dictation
 * @fires VoiceCommands#error
 */
export class VoiceCommands extends EventTarget {
    /**
     * Listening is loading, on, or off
     *
     * @event VoiceCommands#state
     * @type {CustomEvent}
     * @property {string} detail.state - "loading", "listening", or "off"
     * @property {string} detail.message - The state, to show
     * @property {string} [detail.microphone] - Listening: the microphone's name
     * @property {string} [detail.deviceId] - Listening: the microphone's device ID
     */

    /**
     * The microphone's level, about ten times a second
     *
     * @event VoiceCommands#level
     * @type {CustomEvent}
     * @property {number} detail.level - The level (dBFS)
     * @property {number} detail.noise - The noise floor (dBFS)
     * @property {boolean} detail.speaking - Whether it's speech
     */

    /**
     * Speech started
     *
     * @event VoiceCommands#speech
     * @type {CustomEvent}
     */

    /**
     * An utterance ended, and was heard
     *
     * @event VoiceCommands#transcript
     * @type {CustomEvent}
     * @property {string} detail.text - What was heard
     * @property {?Object} detail.match - The command it matches (`{id, exact, values}`), or null
     * @property {boolean} detail.filler - Whether it's only a filler sound ("hmm")
     * @property {?string} detail.echo - The page's own words taken out of it, or null if none
     * @property {boolean} detail.acted - Whether it acts - a `choice` or `answer` event follows
     * @property {?string} detail.dictation - The dictated text, or null if none
     * @property {number} detail.commandWords - How many of its first words go as a command's phrase goes
     * @property {number} detail.words - How many words it has
     * @property {number} detail.seconds - The speech's length
     * @property {number} detail.ms - The time it took to hear
     */

    /**
     * A command to act on - the one the transcript matches
     *
     * @event VoiceCommands#choice
     * @type {CustomEvent}
     * @property {string} detail.id - The command's ID
     * @property {Object} detail.values - Its slot values (`{amount: 50}`, or `{}`)
     * @property {string} detail.source - "voice"
     * @property {boolean} detail.exact - Whether a phrase matched exactly (not one with gaps)
     * @property {string} detail.text - What was heard
     * @property {number} detail.ms - The time it took to hear
     */

    /**
     * The answer to the open question (instead of a `choice` event)
     *
     * @event VoiceCommands#answer
     * @type {CustomEvent}
     * @property {string} detail.id - The answer's ID
     * @property {Object} detail.values - Its slot values
     * @property {string} detail.source - "voice", or "click" (from [answer]{@link VoiceCommands#answer})
     * @property {string} detail.question - The question's ID
     */

    /**
     * A question opened, or closed
     *
     * @event VoiceCommands#question
     * @type {CustomEvent}
     * @property {string} detail.id - The question's ID
     * @property {boolean} detail.open - Whether it opened
     * @property {?string} detail.answer - Closed: its answer's ID, or null
     */

    /**
     * Dictation opened, or closed
     *
     * @event VoiceCommands#dictation
     * @type {CustomEvent}
     * @property {boolean} detail.open - Whether it opened
     * @property {?string} detail.text - Closed: its text, or null
     */

    /**
     * A start that fails (once - the next start tries again, the model too): code "insecure" (the microphone needs a
     * secure page - HTTPS, or localhost), "denied" (no permission for it), "microphone" (none, or it failed), or "load"
     * (the worker or PicoHear didn't load). A microphone that disconnects - "disconnected" (listening stops) - or stops
     * sending audio ("muted"). And an error hearing - "worker".
     *
     * @event VoiceCommands#error
     * @type {CustomEvent}
     * @property {string} detail.code - The error's code
     * @property {string} detail.message - The error, to show
     */

    #commands;
    #stopCommands;
    #parents;
    #context = null;
    #question = null;
    #dictating = null;
    #speech = null;
    #worker = null;
    #loading = null;
    #starting = null;
    #generation = 0;
    #audio = null;
    #listening = false;

    /**
     * @param {Object} commands - The compiled commands - the default export of the module that voice-commands-compile
     *     writes from a site's commands.json (not commands.json, and not another version's whose format differs)
     * @param {Object} [options]
     * @param {boolean} [options.bargeIn = true] - The user can talk over the page's speech
     * @param {boolean} [options.echoCancellation = true] - The browser takes the page's speech out of the microphone's
     *     audio. Headless Chrome's garbles speech that overlaps the page's - turn it off with headphones, or to compare.
     * @param {?string} [options.deviceId = null] - The microphone's device ID
     *     ([microphones]{@link VoiceCommands.microphones} lists them), or null for the default
     * @param {string[]} [options.stopCommands = []] - The IDs of the commands that stop the page's speech ("stop",
     *     "cancel"): said over it, they act on an exact match of all that was heard, on any page, even when the page says
     *     their words ("stop" over help that says "stop"). The page's own echo can act, too - list only commands it does
     *     no harm to act on.
     * @throws {TypeError} The commands aren't the compiled commands
     * @throws {Error} A stop command isn't a command
     */
    constructor(commands, {bargeIn = true, echoCancellation = true, deviceId = null, stopCommands = []} = {}) {
        super();
        if (commands?.format !== COMMANDS_FORMAT) {
            throw new TypeError(
                "VoiceCommands: the commands are the compiled commands - the module's default export, compiled by this " +
                "version's voice-commands-compile"
            );
        }
        this.#commands = commands;
        this.#parents = new Map(commands.commands.map(({id, parent}) => [id, parent]));
        this.#checkCommands(stopCommands, 'stop');
        this.#stopCommands = stopCommands;
        this.bargeIn = bargeIn;
        this.echoCancellation = echoCancellation;
        this.deviceId = deviceId;
    }

    /**
     * Whether it's listening
     *
     * @type {boolean}
     * @readonly
     */
    get listening() {
        return this.#listening;
    }

    /**
     * The context - the current page's command ID, or null
     *
     * @type {?string}
     * @readonly
     */
    get context() {
        return this.#context;
    }

    /**
     * The open question's ID, or null
     *
     * @type {?string}
     * @readonly
     */
    get question() {
        return this.#question?.id ?? null;
    }

    /**
     * Whether dictation is open
     *
     * @type {boolean}
     * @readonly
     */
    get dictating() {
        return this.#dictating !== null;
    }


    #emit(type, detail = {}) {
        this.dispatchEvent(new CustomEvent(type, {detail}));
    }

    // Commands' IDs, and what they're for ("stop", "dictation") - an error if any isn't a command's
    #checkCommands(ids, kind) {
        const unknown = ids.filter((id) => !this.#parents.has(id));
        if (unknown.length > 0) {
            throw new Error(`VoiceCommands: the ${kind} commands ${unknown.map((id) => `"${id}"`).join(', ')} aren't commands`);
        }
    }


    /**
     * The microphones - their labels are empty until the page has microphone permission
     *
     * @returns {Promise<Array<{deviceId: string, label: string}>>} The microphones (none on a page that isn't secure)
     */
    static async microphones() {
        if (navigator.mediaDevices === undefined) {
            return [];
        }
        const devices = await navigator.mediaDevices.enumerateDevices();
        return devices.filter((device) => device.kind === 'audioinput').map(({deviceId, label}) => ({deviceId, label}));
    }


    /**
     * Load the speech model, ahead of listening ([start]{@link VoiceCommands#start} loads it, too). If it fails, the
     * next call tries again.
     *
     * @returns {Promise<{ms: number}>} Resolves when the model is ready (ms - how long it took); rejects if the worker
     *     or PicoHear doesn't load
     */
    load() {
        if (this.#loading === null) {
            // (the URL is made in the call - a bundler finds a worker to bundle by it)
            const worker = new Worker(new URL('./worker.js', import.meta.url), {'type': 'module'});
            let loaded = false;
            const loading = new Promise((resolve, reject) => {
                worker.onmessage = ({data}) => {
                    if (this.#worker !== worker) {
                        return;
                    }
                    if (data.type === 'loaded') {
                        loaded = true;
                        resolve(data);
                    } else if (data.type === 'error' && !loaded) {
                        reject(new Error(data.message));
                        return;
                    }
                    this.#onWorkerMessage(data);
                };

                // The worker's module or one it imports doesn't load (not found, or not JavaScript) - or, loaded, an error
                // it didn't catch (hearing the microphone's audio)
                worker.onerror = (event) => {
                    event.preventDefault();
                    if (this.#worker !== worker) {
                        return;
                    }
                    if (loaded) {
                        this.#emit('error', {'code': 'worker', 'message': event.message});
                    } else {
                        reject(new Error(`Could not start the voice commands' worker (worker.js, from ${import.meta.url})`));
                    }
                };
            });
            loading.catch(() => {
                if (this.#worker === worker) {
                    worker.terminate();
                    this.#worker = null;
                    this.#loading = null;
                }
            });
            this.#worker = worker;
            this.#loading = loading;
            this.#emit('state', {'state': 'loading', 'message': 'Loading the speech model'});
            worker.postMessage({
                'type': 'load', 'commands': this.#commands, 'picohear': moduleUrl('picohear'), 'stopCommands': this.#stopCommands
            });
            this.#postContext();
            this.#postDictation();
            if (this.#speech !== null) {
                this.#postSpeech(this.#speech, true);
            }
        }
        return this.#loading;
    }


    /**
     * Start listening - call it from a user gesture (a click), for the microphone and audio permissions. While it's
     * starting, another call returns the same promise; [stop]{@link VoiceCommands#stop} ends it. A start that fails is
     * an `error` event, not a rejection - `listening` says which.
     *
     * @returns {Promise<void>} Resolves when it's listening, or the start failed or was stopped
     */
    start() {
        if (this.#starting === null && !this.#listening) {
            const starting = this.#open(this.#generation).finally(() => {
                if (this.#starting === starting) {
                    this.#starting = null;
                }
            });
            this.#starting = starting;
        }
        return this.#starting ?? Promise.resolve();
    }

    // Open the microphone, load the model, and listen - unless stop() is called first (the generation changes). A failure's
    // code is the step's.
    async #open(generation) {
        let code = 'insecure';
        try {
            // The browser has the microphone only for secure pages
            if (navigator.mediaDevices === undefined) {
                throw new Error(`The microphone needs a secure page - HTTPS, or localhost on this computer (not ${location.host})`);
            }

            // No automatic gain or noise suppression - the hearer normalizes levels itself, automatic gain confuses the
            // voice detector, and noise suppression can clip short words
            code = 'microphone';
            const audio = {
                'channelCount': 1, 'echoCancellation': this.echoCancellation, 'noiseSuppression': false, 'autoGainControl': false
            };
            let stream;
            try {
                stream = await navigator.mediaDevices.getUserMedia({
                    'audio': this.deviceId === null ? audio : {...audio, 'deviceId': {'exact': this.deviceId}}
                });
            } catch (error) {
                // The chosen microphone is gone - use the default
                if (this.deviceId === null || (error.name !== 'OverconstrainedError' && error.name !== 'NotFoundError')) {
                    throw error;
                }
                this.deviceId = null;
                stream = await navigator.mediaDevices.getUserMedia({audio});
            }
            if (generation !== this.#generation) {
                for (const track of stream.getTracks()) {
                    track.stop();
                }
                return;
            }
            const context = new AudioContext();
            this.#audio = {stream, context};

            // A microphone can go away - a phone or headset disconnects, or the system takes it - so say so
            const [track] = stream.getAudioTracks();
            const microphone = track.label || 'the microphone';
            const current = () => this.#audio?.stream === stream;
            track.addEventListener('ended', () => {
                if (current()) {
                    this.stop();
                    this.#emit('error', {
                        'code': 'disconnected', 'message': `${microphone} disconnected - choose a microphone and turn voice on again`
                    });
                }
            });
            track.addEventListener('mute', () => {
                if (current()) {
                    this.#emit('error', {'code': 'muted', 'message': `${microphone} stopped sending audio`});
                }
            });
            track.addEventListener('unmute', () => {
                if (current() && this.#listening) {
                    this.#emit('state', {
                        'state': 'listening', 'message': `Listening to ${microphone}`, microphone, 'deviceId': track.getSettings().deviceId
                    });
                }
            });
            context.addEventListener('statechange', () => {
                if (current() && context.state !== 'running' && context.state !== 'closed') {
                    context.resume();
                }
            });
            code = 'load';
            const loaded = await this.load();
            await context.audioWorklet.addModule(new URL('./capture.js', import.meta.url));
            if (this.#audio?.context !== context) {
                return;
            }
            const source = context.createMediaStreamSource(stream);
            const node = new AudioWorkletNode(context, 'voice-capture');
            const channel = new MessageChannel();
            this.#worker.postMessage({'type': 'start', 'port': channel.port2, 'sampleRate': context.sampleRate}, [channel.port2]);
            node.port.postMessage(channel.port1, [channel.port1]);
            const mute = context.createGain();
            mute.gain.value = 0;
            source.connect(node).connect(mute).connect(context.destination);

            // Keep the nodes referenced - browsers can garbage-collect an unreferenced microphone source, which stops the audio
            Object.assign(this.#audio, {source, node, mute, channel});
            this.#listening = true;
            this.#emit('state', {
                'state': 'listening',
                'message': `Listening to ${microphone} (the model ready in ${(loaded.ms / 1000).toFixed(1)} s)`,
                microphone,
                'deviceId': track.getSettings().deviceId
            });
        } catch (error) {
            if (generation === this.#generation) {
                this.stop();
                const denied = code === 'microphone' && (error.name === 'NotAllowedError' || error.name === 'SecurityError');
                this.#emit('error', {'code': denied ? 'denied' : code, 'message': error.message});
            }
        }
    }


    /**
     * Stop listening (or starting) - the microphone is let go, and an open question or dictation closes (null). The
     * model stays loaded, so the next start is quick.
     */
    stop() {
        this.#generation += 1;
        this.#starting = null;
        this.cancel();
        if (this.#audio !== null) {
            for (const track of this.#audio.stream.getTracks()) {
                track.stop();
            }
            this.#audio.context.close();
            this.#audio = null;
        }
        this.#worker?.postMessage({'type': 'stop'});
        this.#listening = false;
        this.#emit('state', {'state': 'off', 'message': 'Off'});
    }


    /**
     * The page is saying text, until the finished promise settles (and a moment after, for the room's echo) - see the
     * page's speech, above
     *
     * @param {string} text - What the page is saying
     * @param {Promise} finished - Settles when the page has said it (or stopped)
     * @returns {Promise<void>} Resolves when the speech is over for the listening
     */
    async speaking(text, finished) {
        const speech = {text, 'hold': !this.bargeIn};
        this.#endSpeech();
        this.#speech = speech;
        clearTimeout(this.#question?.timer);
        clearTimeout(this.#dictating?.timer);
        this.#postSpeech(speech, true);
        try {
            await finished;
        } catch {
            // Ignore the promise's error - the speaker handles it
        } finally {
            await new Promise((resolve) => {
                setTimeout(resolve, 250);
            });
            if (this.#speech === speech) {
                this.#endSpeech();
                this.#waitForAnswer();
            }
        }
    }

    #endSpeech() {
        if (this.#speech !== null) {
            this.#postSpeech(this.#speech, false);
            this.#speech = null;
        }
    }

    // Tell the worker the page's speech began (or ended) - the microphone held, or her words
    #postSpeech({text, hold}, on) {
        this.#worker?.postMessage(hold ? {'type': 'hold', on} : {'type': 'saying', 'text': on ? text : null});
    }


    /**
     * Set the context - the current page's command ID: its child commands become active, with those of the commands
     * above it and the top-level ones
     *
     * @param {?string} id - The page's command ID, or null. A page that isn't a command (any other ID) has the
     *     top-level commands alone.
     */
    setContext(id) {
        this.#context = id;
        this.#postContext();
    }

    #postContext() {
        this.#worker?.postMessage({'type': 'context', 'id': this.#context, 'question': this.question});
    }


    /**
     * What can be said now - spoken help for the context and the open question ([spokenHelp]{@link spokenHelp})
     *
     * @param {Object} [options]
     * @param {string[]} [options.unavailable = []] - The IDs of commands not to mention (sign in, when signed in)
     * @returns {?string} The help, to say - or null if there's nothing to say
     */
    help({unavailable = []} = {}) {
        return spokenHelp(this.#commands, {'context': this.#context, 'question': this.question, unavailable});
    }


    /**
     * Ask a question, while or after saying it - see questions, above
     *
     * @param {string} question - The question's ID - one of the commands' questions
     * @param {Object} [options]
     * @param {number} [options.timeout = 8000] - How long to wait for an answer (ms), once the question is said and the
     *     page isn't speaking
     * @param {?Promise} [options.after = null] - Settles when the question is said - the timeout starts then
     * @returns {Promise<?Object>} Resolves to the answer's choice (`{id, values, source}` - source "voice", or "click"
     *     from [answer]{@link VoiceCommands#answer}), or null if it closes without one
     * @throws {Error} It isn't one of the commands' questions
     */
    ask(question, {timeout = 8000, after = null} = {}) {
        if (question === null || this.#parents.has(question) || ![...this.#parents.values()].includes(question)) {
            throw new Error(`VoiceCommands: "${question}" isn't a question`);
        }
        this.cancel();
        return new Promise((resolve) => {
            const asked = {'id': question, resolve, timeout, 'timer': null, 'said': false};
            this.#question = asked;
            this.#afterSaid(asked, after);
            this.#postContext();
            this.#emit('question', {'id': question, 'open': true, 'answer': null});
        });
    }

    /**
     * Dictate, while or after saying something: the next utterance is free text - see dictation, above
     *
     * @param {Object} [options]
     * @param {string[]} [options.commands = []] - The IDs of the commands that may act while it's open
     * @param {?number} [options.timeout = null] - How long to wait for speech (ms), or null for no limit
     * @param {?Promise} [options.after = null] - Settles when the page has said what it's saying - the timeout starts
     *     then
     * @returns {Promise<?Object>} Resolves to the dictated text (`{text, source: 'voice', seconds, ms}`, or `{text,
     *     source: 'click'}` from [answerDictation]{@link VoiceCommands#answerDictation}), or null if it closes without
     *     any
     * @throws {Error} One of its commands isn't a command
     */
    dictate({commands = [], timeout = null, after = null} = {}) {
        this.#checkCommands(commands, 'dictation');
        this.cancel();
        return new Promise((resolve) => {
            const dictating = {commands, resolve, timeout, 'timer': null, 'said': false};
            this.#dictating = dictating;
            this.#afterSaid(dictating, after);
            this.#postDictation();
            this.#emit('dictation', {'open': true, 'text': null});
        });
    }

    /**
     * Close the open question or dictation - its promise resolves to null
     */
    cancel() {
        this.#closeQuestion(null);
        this.#closeDictation(null);
    }

    // The open question or dictation is said when the after promise settles - its timeout starts
    #afterSaid(open, after) {
        Promise.resolve(after).catch(() => null).then(() => {
            open.said = true;
            if (open === this.#question || open === this.#dictating) {
                this.#waitForAnswer();
            }
        });
    }

    // (Re)start the open question's or dictation's timeout, once it's said and the page isn't speaking - no answer by then
    // closes it (they're never open together)
    #waitForAnswer() {
        const open = this.#question ?? this.#dictating;
        if (open?.said && open.timeout !== null && this.#speech === null) {
            clearTimeout(open.timer);
            open.timer = setTimeout(() => this.cancel(), open.timeout);
        }
    }

    /**
     * Answer the open question without speech (from a button)
     *
     * @param {string} id - The answer's ID - one of the question's answers
     * @param {Object} [values = {}] - The answer's slot values
     * @returns {boolean} False if no question is open
     * @throws {Error} It isn't one of the question's answers
     */
    answer(id, values = {}) {
        if (this.#question === null) {
            return false;
        }
        if (this.#parents.get(id) !== this.#question.id) {
            throw new Error(`VoiceCommands: "${id}" isn't an answer to the question "${this.#question.id}"`);
        }
        this.#closeQuestion({id, values, 'source': 'click'});
        return true;
    }

    #closeQuestion(answer) {
        if (this.#question === null) {
            return;
        }
        const {id, resolve, timer} = this.#question;
        clearTimeout(timer);
        this.#question = null;
        this.#postContext();
        if (answer !== null) {
            this.#emit('answer', {...answer, 'question': id});
        }
        this.#emit('question', {id, 'open': false, 'answer': answer?.id ?? null});
        resolve(answer);
    }

    /**
     * Give the open dictation its text without speech (typed)
     *
     * @param {string} text - The text
     * @returns {boolean} False if no dictation is open
     */
    answerDictation(text) {
        if (this.#dictating === null) {
            return false;
        }
        this.#closeDictation({text, 'source': 'click'});
        return true;
    }

    #closeDictation(result) {
        if (this.#dictating === null) {
            return;
        }
        const {resolve, timer} = this.#dictating;
        clearTimeout(timer);
        this.#dictating = null;
        this.#postDictation();
        this.#emit('dictation', {'open': false, 'text': result?.text ?? null});
        resolve(result);
    }

    #postDictation() {
        this.#worker?.postMessage({'type': 'dictation', 'commands': this.#dictating?.commands ?? null});
    }

    // Act on a choice - an answer to the open question, or a command (which closes any question or dictation - but help,
    // about it). An answer to a question that has closed (heard as it closed) does nothing - a question isn't a command,
    // so an answer's parent isn't one.
    #act(choice) {
        const parent = this.#parents.get(choice.id) ?? null;
        if (parent !== null && !this.#parents.has(parent)) {
            if (parent === this.question) {
                this.#closeQuestion(choice);
            }
        } else {
            if (choice.id !== 'help') {
                this.cancel();
            }
            this.#emit('choice', choice);
        }
    }


    #onWorkerMessage({type, ...detail}) {
        if (type === 'transcript') {
            // Heard before listening stopped - too late to act
            if (!this.#listening) {
                return;
            }
            this.#emit('transcript', detail);
            if (detail.acted) {
                const {match} = detail;
                this.#act({
                    'id': match.id, 'values': match.values, 'source': 'voice', 'exact': match.exact, 'text': detail.text, 'ms': detail.ms
                });
            } else if (detail.dictation !== null) {
                this.#closeDictation({'text': detail.dictation, 'source': 'voice', 'seconds': detail.seconds, 'ms': detail.ms});
            }
        } else if (type === 'error') {
            this.#emit('error', {'code': 'worker', 'message': detail.message});
        } else if (type !== 'loaded') {
            this.#emit(type, detail);
        }
    }
}
