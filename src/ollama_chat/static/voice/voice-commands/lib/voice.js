// Voice commands for a web page - everything runs in the page (a worker); no audio leaves the computer.
//
//   import {VoiceCommands} from 'voice-commands';
//   import commands from './commands.js';     // commands.json, compiled (voice-commands-compile)
//
//   const voice = new VoiceCommands(commands);
//   voice.addEventListener('choice', ({detail}) => run(detail.id));
//   button.onclick = () => voice.start();
//
// Each utterance is heard (PicoHear - speech recognition that favors the site's phrases), and what was heard is matched
// to the active commands (lib/chooser.js).
//
// PicoHear runs in the worker, which imports it by the URL the page's import map gives "picohear" (a module worker has
// no import map) - or by name, if the page has none for it (bundled, a bundler resolves it).
//
// Options:
//   bargeIn - the user can talk over the page's speech (true - see speaking)
//   echoCancellation - the browser takes the page's speech out of the microphone's audio (true). Headless Chrome garbles
//     speech that overlaps the page's (its echo suppressor) - turn it off with headphones, or to compare.
//   deviceId - the microphone (VoiceCommands.microphones() lists them - null, the default)
//   stopCommands - the commands that stop the page's speech ("stop", "cancel" - their IDs): said over it, they act on an
//     exact match of all that was heard, on any page, even when the page says their words ("stop" over help that says
//     "stop"). Its own echo can act, too - only commands it does no harm to act on.
// bargeIn, echoCancellation, and deviceId are properties, too - set echoCancellation and deviceId before start().
//
// Properties (read-only): listening, context (the page's command ID, or null), question (the open question's ID, or
// null), and dictating (whether dictation is open).
//
// Events (detail):
//   state - {state: 'loading' | 'listening' | 'off', message, microphone, deviceId} (the microphone's name and ID when
//     listening)
//   level - {level, noise, speaking} (dBFS - the level and the noise floor, about ten a second)
//   speech - {} (speech started)
//   transcript - {text, match, filler, echo, acted, dictation, commandWords, words, seconds, ms} - what was heard, the
//     command it matches ({id, exact, values} or null), whether it's only a filler sound ("hmm"), the page's own words
//     taken out of it (null if none - see speaking), whether it acts (a choice or answer event follows), the dictated text
//     (null if none - see dictate), how many of its words begin like a command's phrase (of how many), the speech's
//     length, and the time it took to hear
//   choice - {id, values, source: 'voice', exact, text, ms} - the command to act on: the one the transcript matches (see
//     lib/listener.js). values are its slot values ({amount: 50}, or {}).
//   error - {code, message} - a start that fails (once - the next start tries again, the model too): code 'insecure' (the
//     microphone needs a secure page), 'denied' (no permission for it), 'microphone' (none, or it failed), or 'load' (the
//     worker or PicoHear didn't load); a microphone that disconnects - 'disconnected' (listening stops) - or stops
//     sending audio ('muted'); and an error hearing - 'worker'
//   question - {id, open, answer} - a question opened, or closed (with its answer's ID, or null)
//   answer - {id, values, source, question} - the answer to the open question (instead of a choice event)
//   dictation - {open, text} - dictation opened, or closed (with its text, or null)
//
// Questions: ask(question, {after}) while saying it - its answers (the question's commands in the match model) are
// active, with the other commands, until an answer is chosen (the promise resolves to it), another command is (null -
// and its choice event follows), the timeout passes after the after promise settles and the page last spoke (null), or
// listening stops (null). The help command (ID "help" - help() says what can be said) leaves the question open.
// answer(id) answers from a button.
//
// Dictation: dictate({commands, timeout, after}) - the next utterance is free text (a message, say), heard as general
// speech, not the site's phrases - the promise resolves to {text, source: 'voice', seconds, ms}. Only the listed
// commands act while it's open (an exact match of the whole utterance - "stop", "cancel"), and one that does closes it
// (null - and its choice event follows) - but help, which leaves it open. A filler sound, or speech over the page's (its
// echo garbles it), leaves it open too. Speech may pause for a second before it ends (commands end after half a second),
// and go on for 30 seconds. It closes after the timeout, if any (null), as a question does, and when listening stops
// (null). It and a question are never open together - each closes the other. answerDictation(text) gives it text
// without speech (typed). cancel() closes either (null).
//
// speaking(text, finished) - the page is saying text until the finished promise settles. With bargeIn, the user can
// talk over it - a command or answer acts at once (stop speaking on its event). The microphone hears the page too, even
// with echo cancellation, so the page's words are taken out of the transcript of an utterance that overlaps its speech,
// and only an exact match of the rest acts: "shall I send it - yes" is "yes", and the page's own "send it" is nothing
// (but see stopCommands). Without bargeIn, the microphone is ignored while the page speaks.

import {spokenHelp} from './chooser.js';


// A module's URL, by the page's import map - or null if it has none for it. The worker imports PicoHear by its URL (a
// module worker has no import map), or, with none, by name (a bundler's).
export function moduleUrl(specifier) {
    try {
        return import.meta.resolve(specifier);
    } catch {
        return null;
    }
}


export class VoiceCommands extends EventTarget {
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

    // commands - the compiled commands (the module voice-commands-compile writes - its default export)
    constructor(commands, {bargeIn = true, echoCancellation = true, deviceId = null, stopCommands = []} = {}) {
        super();
        if (!Array.isArray(commands?.commands)) {
            throw new TypeError("VoiceCommands: the commands are the compiled commands - the module's default export");
        }
        this.#commands = commands;
        this.#parents = new Map(commands.commands.map(({id, parent}) => [id, parent]));
        const unknown = stopCommands.filter((id) => !this.#parents.has(id));
        if (unknown.length > 0) {
            throw new Error(`VoiceCommands: the stop commands ${unknown.map((id) => `"${id}"`).join(', ')} aren't commands`);
        }
        this.#stopCommands = stopCommands;
        this.bargeIn = bargeIn;
        this.echoCancellation = echoCancellation;
        this.deviceId = deviceId;
    }

    get listening() {
        return this.#listening;
    }

    get context() {
        return this.#context;
    }

    get question() {
        return this.#question?.id ?? null;
    }

    get dictating() {
        return this.#dictating !== null;
    }


    #emit(type, detail = {}) {
        this.dispatchEvent(new CustomEvent(type, {detail}));
    }


    // The microphones - [{deviceId, label}] (the labels are empty until the page has microphone permission)
    static async microphones() {
        if (navigator.mediaDevices === undefined) {
            return [];
        }
        const devices = await navigator.mediaDevices.enumerateDevices();
        return devices.filter((device) => device.kind === 'audioinput').map(({deviceId, label}) => ({deviceId, label}));
    }


    // Load the model (start() loads it, too) - if it fails, the next call tries again
    load() {
        if (this.#loading === null) {
            const url = new URL('worker.js', import.meta.url);
            const worker = new Worker(url, {'type': 'module'});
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

                // The worker's module or one it imports doesn't load (not found, or not JavaScript)
                worker.onerror = (event) => {
                    event.preventDefault();
                    if (this.#worker === worker && !loaded) {
                        reject(new Error(`Could not start the voice commands' worker (${url})`));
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


    // Start listening - call from a user gesture (a click), for the microphone and audio permissions. While it's starting,
    // another call returns the same promise; stop() ends it.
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
            await context.audioWorklet.addModule(new URL('capture.js', import.meta.url));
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


    // Stop listening (or starting)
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


    // The page is saying text until the finished promise settles (and a moment after, for the room's echo) - see above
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


    // Set the context - the current page's command ID (its child commands become active), or null
    setContext(id) {
        this.#context = id;
        this.#postContext();
    }

    #postContext() {
        this.#worker?.postMessage({'type': 'context', 'id': this.#context, 'question': this.question});
    }


    // What can be said now - spoken help for the context and the open question (lib/chooser.js's spokenHelp), or null.
    // unavailable - the IDs of commands not to mention (sign in, when signed in).
    help({unavailable = []} = {}) {
        return spokenHelp(this.#commands, {'context': this.#context, 'question': this.question, unavailable});
    }


    // Ask a question (while or after saying it) - resolves to the answer's choice ({id, values, source}), or null. The
    // timeout starts when the after promise settles (the question is said).
    ask(question, {timeout = 8000, after = null} = {}) {
        this.cancel();
        return new Promise((resolve) => {
            const asked = {'id': question, resolve, timeout, 'timer': null, 'said': false};
            this.#question = asked;
            this.#afterSaid(asked, after);
            this.#postContext();
            this.#emit('question', {'id': question, 'open': true, 'answer': null});
        });
    }

    // Dictate (while or after saying something) - resolves to the dictated text ({text, source, seconds, ms}), or null.
    // The timeout (null for none) starts when the after promise settles.
    dictate({commands = [], timeout = null, after = null} = {}) {
        this.cancel();
        return new Promise((resolve) => {
            const dictating = {commands, resolve, timeout, 'timer': null, 'said': false};
            this.#dictating = dictating;
            this.#afterSaid(dictating, after);
            this.#postDictation();
            this.#emit('dictation', {'open': true, 'text': null});
        });
    }

    // Close the open question or dictation - its promise resolves to null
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
            open.timer = setTimeout(() => (open === this.#question ? this.#closeQuestion(null) : this.#closeDictation(null)), open.timeout);
        }
    }

    // Answer the open question without speech (a button) - false if no question is open
    answer(id, values = {}) {
        if (this.#question === null) {
            return false;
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

    // Give the open dictation its text without speech (typed) - false if no dictation is open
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
