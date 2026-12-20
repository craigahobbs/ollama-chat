// Voice commands for a web page - everything runs in the page (a worker); no audio leaves the computer.
//
//   const voice = new VoiceCommands({'commandsUrl': 'lib/commands.js'});
//   voice.addEventListener('choice', ({detail}) => run(detail.id));
//   button.onclick = () => voice.start();
//
// Each utterance is heard (PicoHear - speech recognition that favors the site's phrases), and what was heard is matched
// to the active commands (lib/chooser.js).
//
// Events (detail):
//   state - {state: 'loading' | 'listening' | 'off', message, microphone, deviceId} (the microphone's name and ID when
//     listening)
//   progress - {loaded, total} (model download bytes)
//   level - {level, noise, speaking} (dBFS - the level and the noise floor, about ten a second)
//   speech - {} (speech started)
//   transcript - {text, match, filler, echo, acted, dictation, commandWords, words, seconds, ms} - what was heard, the
//     command it matches ({id, exact, values} or null), whether it's only a filler sound ("hmm"), the page's own words
//     taken out of it (null if none - see speaking), whether it acts (a choice or answer event follows), the dictated text
//     (null if none - see dictate), how many of its words begin like a command's phrase (of how many), the speech's
//     length, and the time it took to hear
//   choice - {id, values, source: 'voice', exact, text, ms} - the command to act on: the one the transcript matches (see
//     lib/listener.js). values are its slot values ({amount: 50}, or {}).
//   error - {message} - a start that fails (once - the next start tries again, the model too), and a microphone that
//     disconnects (listening stops) or stops sending audio
//   question - {id, open, answer} - a question opened, or closed (with its answer's ID, or null)
//   answer - {id, values, source, question} - the answer to the open question (instead of a choice event)
//   dictation - {open, text} - dictation opened, or closed (with its text, or null)
//
// Questions: ask(question, {after}) while saying it - its answers (the question's commands in the match model) are
// active, with the other commands, until an answer is chosen (the promise resolves to it), another command is (null -
// and its choice event follows), the timeout passes after the after promise settles and the page last spoke (null), or
// listening stops (null). The help command (ID "help" - lib/chooser.js's spokenHelp says what can be said) leaves the
// question open. answer(id) answers from a button.
//
// Dictation: dictate({commands, timeout, after}) - the next utterance is free text (a message, say), heard with the general
// language model, not the site's phrases - the promise resolves to {text, source: 'voice', seconds, ms}. Only the listed
// commands act while it's open (an exact match of the whole utterance - "stop", "cancel"), and one that does closes it
// (null - and its choice event follows) - but help, which leaves it open. A filler sound, or speech over the page's (its
// echo garbles it), leaves it open too. Speech may pause for a second before it ends (commands end after half a second),
// and go on for 30 seconds. It closes after the timeout, if any (null), as a question does, and when listening stops
// (null). It and a question are never open together - each closes the other. dictation(text) gives the text without
// speech (typed).
//
// speaking(text, finished) - the page is saying text until the finished promise settles. With bargeIn (the default),
// the user can talk over it - a command or answer acts at once (stop speaking on its event). The microphone hears the
// page too, even with echo cancellation, so the page's words are taken out of the transcript of an utterance that
// overlaps its speech, and only an exact match of the rest acts: "shall I send it - yes" is "yes", and the page's own
// "send it" is nothing. Without bargeIn, the microphone is ignored while the page speaks.
//
// echoCancellation (the default) asks the browser to take the page's speech out of the microphone's audio. Headless
// Chrome garbles speech that overlaps the page's (its echo suppressor) - turn it off with headphones, or to compare.
//
// The deviceId property chooses the microphone (VoiceCommands.microphones() lists them) - set it, then start().
//
// PicoHear - its module (picohearUrl), network (modelUrl), and word file (wordsUrl) - is beside the library by default
// (../node_modules/picohear/); a site that serves it elsewhere gives their URLs.


export class VoiceCommands extends EventTarget {
    constructor({
        commandsUrl,
        bargeIn = true,
        echoCancellation = true,
        deviceId = null,
        picohearUrl = new URL('../node_modules/picohear/lib/index.js', import.meta.url).href,
        modelUrl = new URL('../node_modules/picohear/model/picohear.safetensors', import.meta.url).href,
        wordsUrl = new URL('../node_modules/picohear/model/words.bin', import.meta.url).href
    }) {
        super();
        this.options = {'commandsUrl': new URL(commandsUrl, document.baseURI).href, picohearUrl, modelUrl, wordsUrl};
        this.bargeIn = bargeIn;
        this.echoCancellation = echoCancellation;
        this.deviceId = deviceId;
        this.question = null;
        this.dictating = null;
        this.parents = new Map();
        this.speech = null;
        this.worker = null;
        this.loading = null;
        this.starting = null;
        this.generation = 0;
        this.audio = null;
        this.context = null;
        this.listening = false;
    }


    emit(type, detail = {}) {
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
        if (this.loading === null) {
            const worker = new Worker(new URL('worker.js', import.meta.url), {'type': 'module'});
            let loaded = false;
            const loading = new Promise((resolve, reject) => {
                worker.onmessage = ({data}) => {
                    if (this.worker !== worker) {
                        return;
                    }
                    if (data.type === 'loaded') {
                        loaded = true;
                        this.parents = new Map(data.commands.map(({id, parent}) => [id, parent]));
                        resolve(data);
                    } else if (data.type === 'error' && !loaded) {
                        reject(new Error(data.message));
                        return;
                    }
                    this.onWorkerMessage(data);
                };

                // The worker's module or one it imports doesn't load (not found, or not JavaScript)
                worker.onerror = (event) => {
                    event.preventDefault();
                    if (this.worker === worker && !loaded) {
                        reject(new Error(`Could not start the voice commands' worker (${new URL('worker.js', import.meta.url)})`));
                    }
                };
            });
            loading.catch(() => {
                if (this.worker === worker) {
                    worker.terminate();
                    this.worker = null;
                    this.loading = null;
                }
            });
            this.worker = worker;
            this.loading = loading;
            this.emit('state', {'state': 'loading', 'message': 'Loading the speech model'});
            worker.postMessage({'type': 'load', ...this.options});
            this.postContext();
            this.postDictation();
            if (this.speech !== null) {
                this.postSpeech(this.speech, true);
            }
        }
        return this.loading;
    }


    // Start listening - call from a user gesture (a click), for the microphone and audio permissions. While it's starting,
    // another call returns the same promise; stop() ends it.
    start() {
        if (this.starting === null && !this.listening) {
            const starting = this.open(this.generation).finally(() => {
                if (this.starting === starting) {
                    this.starting = null;
                }
            });
            this.starting = starting;
        }
        return this.starting ?? Promise.resolve();
    }

    // Open the microphone, load the model, and listen - unless stop() is called first (the generation changes)
    async open(generation) {
        try {
            // The browser has the microphone only for secure pages
            if (navigator.mediaDevices === undefined) {
                throw new Error(`The microphone needs a secure page - HTTPS, or localhost on this computer (not ${location.host})`);
            }

            // No automatic gain or noise suppression - the hearer normalizes levels itself, automatic gain confuses the
            // voice detector, and noise suppression can clip short words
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
            if (generation !== this.generation) {
                for (const track of stream.getTracks()) {
                    track.stop();
                }
                return;
            }
            const context = new AudioContext();
            this.audio = {stream, context};

            // A microphone can go away - a phone or headset disconnects, or the system takes it - so say so
            const [track] = stream.getAudioTracks();
            const microphone = track.label || 'the microphone';
            const current = () => this.audio?.stream === stream;
            track.addEventListener('ended', () => {
                if (current()) {
                    this.stop();
                    this.emit('error', {'message': `${microphone} disconnected - choose a microphone and turn voice on again`});
                }
            });
            track.addEventListener('mute', () => {
                if (current()) {
                    this.emit('error', {'message': `${microphone} stopped sending audio`});
                }
            });
            track.addEventListener('unmute', () => {
                if (current() && this.listening) {
                    this.emit('state', {
                        'state': 'listening', 'message': `Listening to ${microphone}`, microphone, 'deviceId': track.getSettings().deviceId
                    });
                }
            });
            context.addEventListener('statechange', () => {
                if (current() && context.state !== 'running' && context.state !== 'closed') {
                    context.resume();
                }
            });
            const loaded = await this.load();
            await context.audioWorklet.addModule(new URL('capture.js', import.meta.url));
            if (this.audio?.context !== context) {
                return;
            }
            const source = context.createMediaStreamSource(stream);
            const node = new AudioWorkletNode(context, 'voice-capture');
            const channel = new MessageChannel();
            this.worker.postMessage({'type': 'start', 'port': channel.port2, 'sampleRate': context.sampleRate}, [channel.port2]);
            node.port.postMessage(channel.port1, [channel.port1]);
            const mute = context.createGain();
            mute.gain.value = 0;
            source.connect(node).connect(mute).connect(context.destination);

            // Keep the nodes referenced - browsers can garbage-collect an unreferenced microphone source, which stops the audio
            Object.assign(this.audio, {source, node, mute, channel});
            this.listening = true;
            this.emit('state', {
                'state': 'listening',
                'message': `Listening to ${microphone} ` +
                    `(model ${(loaded.bytes / 1e6).toFixed(1)} MB, ready in ${(loaded.ms / 1000).toFixed(1)} s)`,
                microphone,
                'deviceId': track.getSettings().deviceId
            });
        } catch (error) {
            if (generation === this.generation) {
                this.stop();
                this.emit('error', {'message': error.message});
            }
        }
    }


    // Stop listening (or starting)
    stop() {
        this.generation += 1;
        this.starting = null;
        this.closeQuestion(null);
        this.closeDictation(null);
        if (this.audio !== null) {
            for (const track of this.audio.stream.getTracks()) {
                track.stop();
            }
            this.audio.context.close();
            this.audio = null;
        }
        this.worker?.postMessage({'type': 'stop'});
        this.listening = false;
        this.emit('state', {'state': 'off', 'message': 'Off'});
    }


    // The page is saying text until the finished promise settles (and a moment after, for the room's echo) - see above
    async speaking(text, finished) {
        const speech = {text, 'hold': !this.bargeIn};
        this.endSpeech();
        this.speech = speech;
        clearTimeout(this.question?.timer);
        clearTimeout(this.dictating?.timer);
        this.postSpeech(speech, true);
        try {
            await finished;
        } catch {
            // Ignore the promise's error - the speaker handles it
        } finally {
            await new Promise((resolve) => {
                setTimeout(resolve, 250);
            });
            if (this.speech === speech) {
                this.endSpeech();
                this.waitForAnswer();
            }
        }
    }

    endSpeech() {
        if (this.speech !== null) {
            this.postSpeech(this.speech, false);
            this.speech = null;
        }
    }

    // Tell the worker the page's speech began (or ended) - the microphone held, or her words
    postSpeech({text, hold}, on) {
        this.worker?.postMessage(hold ? {'type': 'hold', on} : {'type': 'saying', 'text': on ? text : null});
    }


    // Set the context - the current page's command ID (its child commands become active)
    setContext(id) {
        this.context = id;
        this.postContext();
    }

    postContext() {
        this.worker?.postMessage({'type': 'context', 'id': this.context, 'question': this.question?.id ?? null});
    }


    // Ask a question (while or after saying it) - resolves to the answer's choice ({id, values, source}), or null. The
    // timeout starts when the after promise settles (the question is said).
    ask(question, {timeout = 8000, after = null} = {}) {
        this.closeQuestion(null);
        this.closeDictation(null);
        return new Promise((resolve) => {
            const asked = {'id': question, resolve, timeout, 'timer': null, 'said': false};
            this.question = asked;
            this.afterSaid(asked, after);
            this.postContext();
            this.emit('question', {'id': question, 'open': true, 'answer': null});
        });
    }

    // Dictate (while or after saying something) - resolves to the dictated text ({text, source, seconds, ms}), or null.
    // The timeout (null for none) starts when the after promise settles.
    dictate({commands = [], timeout = null, after = null} = {}) {
        this.closeQuestion(null);
        this.closeDictation(null);
        return new Promise((resolve) => {
            const dictating = {commands, resolve, timeout, 'timer': null, 'said': false};
            this.dictating = dictating;
            this.afterSaid(dictating, after);
            this.postDictation();
            this.emit('dictation', {'open': true, 'text': null});
        });
    }

    // The open question or dictation is said when the after promise settles - its timeout starts
    afterSaid(open, after) {
        Promise.resolve(after).catch(() => null).then(() => {
            open.said = true;
            if (open === this.question || open === this.dictating) {
                this.waitForAnswer();
            }
        });
    }

    // (Re)start the open question's or dictation's timeout, once it's said and the page isn't speaking - no answer by then
    // closes it (they're never open together)
    waitForAnswer() {
        const open = this.question ?? this.dictating;
        if (open?.said && open.timeout !== null && this.speech === null) {
            clearTimeout(open.timer);
            open.timer = setTimeout(() => (open === this.question ? this.closeQuestion(null) : this.closeDictation(null)), open.timeout);
        }
    }

    // Answer the open question without speech (a button) - false if no question is open
    answer(id, values = {}) {
        if (this.question === null) {
            return false;
        }
        this.closeQuestion({id, values, 'source': 'click'});
        return true;
    }

    closeQuestion(answer) {
        if (this.question === null) {
            return;
        }
        const {id, resolve, timer} = this.question;
        clearTimeout(timer);
        this.question = null;
        this.postContext();
        if (answer !== null) {
            this.emit('answer', {...answer, 'question': id});
        }
        this.emit('question', {id, 'open': false, 'answer': answer?.id ?? null});
        resolve(answer);
    }

    // Give the open dictation its text without speech (typed) - false if no dictation is open
    dictation(text) {
        if (this.dictating === null) {
            return false;
        }
        this.closeDictation({text, 'source': 'click'});
        return true;
    }

    closeDictation(result) {
        if (this.dictating === null) {
            return;
        }
        const {resolve, timer} = this.dictating;
        clearTimeout(timer);
        this.dictating = null;
        this.postDictation();
        this.emit('dictation', {'open': false, 'text': result?.text ?? null});
        resolve(result);
    }

    postDictation() {
        this.worker?.postMessage({'type': 'dictation', 'commands': this.dictating?.commands ?? null});
    }

    // Act on a choice - an answer to the open question, or a command (which closes any question or dictation - but help,
    // about it). An answer to a question that has closed (heard as it closed) does nothing - a question isn't a command,
    // so an answer's parent isn't one.
    act(choice) {
        const parent = this.parents.get(choice.id) ?? null;
        if (parent !== null && !this.parents.has(parent)) {
            if (parent === this.question?.id) {
                this.closeQuestion(choice);
            }
        } else {
            if (choice.id !== 'help') {
                this.closeQuestion(null);
                this.closeDictation(null);
            }
            this.emit('choice', choice);
        }
    }


    onWorkerMessage(data) {
        if (data.type === 'transcript') {
            // Heard before listening stopped - too late to act
            if (!this.listening) {
                return;
            }
            this.emit('transcript', data);
            if (data.acted) {
                const {match} = data;
                this.act({
                    'id': match.id, 'values': match.values, 'source': 'voice', 'exact': match.exact, 'text': data.text, 'ms': data.ms
                });
            } else if (data.dictation !== null) {
                this.closeDictation({'text': data.dictation, 'source': 'voice', 'seconds': data.seconds, 'ms': data.ms});
            }
        } else if (data.type !== 'loaded') {
            this.emit(data.type, data);
        }
    }
}
