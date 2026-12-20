// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/voice */

import {argsURL, buttonElements, linkSeparator} from './util.js';
import {speak as picovoxSpeak} from 'picovox';
import {renderElements} from 'element-model/lib/elementModel.js';
import responsesModel from '../responses.json' with {'type': 'json'};
import {runTemplate} from './index.js';


/**
 * Import the voice modules - voice-commands' page API and spoken responses, its spoken help, and the compiled commands
 * (the voice files, in "voice/")
 *
 * @returns {Promise<Object>} The modules - {VoiceCommands, Responses, spokenHelp, commands}
 */
export async function importVoice() {
    const [{VoiceCommands}, {Responses}, {spokenHelp}, {'default': commands}] = await Promise.all([
        import('../voice/voice-commands/lib/voice.js'),
        import('../voice/voice-commands/lib/responses.js'),
        import('../voice/voice-commands/lib/chooser.js'),
        import('../voice/commands.js')
    ]);
    return {VoiceCommands, Responses, spokenHelp, commands};
}


// A voice file's URL
const voiceURL = (path) => new URL(`../voice/${path}`, import.meta.url).href;


// The commands that act in conversation mode's dictation, and in dictation into an input (an exact match of the whole
// utterance) - what else is said is the dictated text
const conversationCommands = ['stop', 'cancel', 'endConversation', 'stopListening', 'help'];
const dictationCommands = ['cancel', 'stopListening', 'help'];

// The commands that don't pause the read aloud playback when they act (it's paused when another command does)
const playbackCommands = new Set([
    'readAloud', 'pauseReading', 'resumeReading', 'stopReading', 'stop', 'readFaster', 'readSlower', 'changeVoice'
]);

/**
 * Conversation mode's instructions - what the model reads before conversation mode's first message: what's happening,
 * how to make sense of speech-to-text's mistakes (sound them out), and how to respond (to be heard, not read)
 */
export const conversationInstructions = [
    'We\'re talking by voice, in conversation mode: I speak, speech-to-text writes down what I say as my messages to you, ' +
        'and text-to-speech reads your responses aloud to me. We\'ll go on this way until I say otherwise.',
    'Speech-to-text makes mistakes, so read each of my messages as a rough transcript of what I said. A word can come out ' +
        'as another that sounds like it, and words can run together or split apart - "wreck a nice beach" for "recognize ' +
        'speech" - and the punctuation is a guess. When a word seems odd or out of place, even a real word, sound it out: ' +
        'break the words into their sounds, then find the words I most likely said that make those sounds, given what ' +
        'we\'re talking about. If you still can\'t tell what I meant, ask me.',
    'Respond as you would in a spoken conversation - answer right away, briefly and naturally, a few sentences at a time. ' +
        'If I ask for something long, give me the first part now, then ask if I want more. Everything you write is read ' +
        'aloud, so write plain sentences only: no Markdown, headings, lists, tables, code, links, or emoji. Don\'t point out ' +
        'the speech-to-text mistakes you correct.',
    'Here\'s what I said:'
].join('\n\n');

/**
 * Conversation mode's end - what the model reads before the first message after conversation mode: that messages are
 * typed again, and to respond as it normally would
 */
export const conversationEndInstructions = [
    'Conversation mode is over: I\'m typing my messages again, so they\'re what I wrote, not speech-to-text transcripts, ' +
        'and I read your responses on screen. Respond as you normally would.',
    'Here\'s my message:'
].join('\n\n');

// The voice button's labels, by state
const stateLabels = {
    'off': 'Turn on voice control', 'loading': 'Starting voice control', 'listening': 'Listening - turn off voice control',
    'hearing': 'Hearing you', 'speaking': 'Speaking'
};

// How long a caption is shown, in milliseconds
const captionMs = 7000;

// The microphone icon's SVG path
const microphonePath = 'M12,3 a3,3 0 0 1 3,3 v6 a3,3 0 0 1 -6,0 v-6 a3,3 0 0 1 3,-3 Z M6,11 a6,6 0 0 0 12,0 M12,17 v4 M9,21 h6';


/**
 * The voice control - voice commands for the whole application (voice-commands, with PicoHear speech recognition, in
 * the page), spoken replies (PicoVox), dictation into the page's inputs, and the conversation page's conversation mode:
 * say a message, it's sent, the response is read aloud, and it listens again
 *
 * @property {?Object} voice - The voice commands (voice-commands' VoiceCommands), once voice control is turned on
 * @property {?Object} conversation - The conversation mode, while it's on - {id, state, turn, exchange, generating}
 *     (the state is "listening", "sending", or "responding")
 */
export class VoiceControl {
    /**
     * @param {Object} app - The application
     * @param {Object} [options = {}] - The options
     * @param {function} [options.importModules] - The voice modules' import function (see importVoice)
     * @param {function} [options.speak] - The speech function (PicoVox's speak)
     */
    constructor(app, {importModules = importVoice, speak = picovoxSpeak} = {}) {
        this.app = app;
        this.importModules = importModules;
        this.speak = speak;
        this.modules = null;
        this.loading = null;
        this.voice = null;
        this.responses = null;
        this.speechContext = null;
        this.speech = null;
        this.conversation = null;
        this.elements = null;
        this.captionTimer = null;
        this.lastInput = null;
        this.reading = null;
        this.choice = null;
        this.ducked = null;
    }


    /**
     * Render the voice controls - the voice button, the captions, and the voice panel - in their own element
     */
    renderControls() {
        const {document} = this.app.window;
        const container = document.createElement('div');
        container.className = 'voice-controls';
        document.body.append(container);
        const elements = {};
        const ref = (name) => (element) => {
            elements[name] = element;
        };
        renderElements(container, [
            {'html': 'div', 'attr': {'class': 'voice-buttons'}, 'elem': [
                {
                    'html': 'button',
                    'attr': {'class': 'voice-button', 'type': 'button', 'data-state': 'off', 'aria-pressed': 'false'},
                    'elem': {
                        'svg': 'svg',
                        'attr': {'viewBox': '0 0 24 24', 'aria-hidden': 'true'},
                        'elem': {'svg': 'path', 'attr': {'d': microphonePath}}
                    },
                    'callback': (element) => {
                        elements.button = element;
                        element.addEventListener('click', () => this.toggle());
                    }
                },
                {
                    'html': 'button',
                    'attr': {'class': 'voice-panel-button', 'type': 'button', 'title': 'What you can say', 'aria-expanded': 'false'},
                    'elem': {'text': '?'},
                    'callback': (element) => {
                        elements.panelButton = element;
                        element.addEventListener('click', () => this.togglePanel());
                    }
                }
            ]},
            {'html': 'div', 'attr': {'class': 'voice-caption', 'hidden': '', 'aria-live': 'polite'}, 'callback': ref('caption'), 'elem': [
                {'html': 'div', 'attr': {'class': 'voice-heard'}, 'callback': ref('heard')},
                {'html': 'div', 'attr': {'class': 'voice-said'}, 'callback': ref('said')},
                {'html': 'div', 'attr': {'class': 'voice-answers', 'hidden': ''}, 'callback': ref('answers'), 'elem': [
                    buttonElements('Yes', () => this.voice.answer('yes')),
                    linkSeparator,
                    buttonElements('No', () => this.voice.answer('no'))
                ]}
            ]},
            {'html': 'div', 'attr': {'class': 'voice-panel', 'hidden': ''}, 'callback': ref('panel')}
        ]);
        this.elements = elements;
        this.showState('off');

        // Dictation goes into the input that last had the focus
        document.addEventListener('focusin', ({target}) => {
            if (target.matches('input[type="text"], textarea')) {
                this.lastInput = target;
            }
        });
    }


    // Load the voice modules, and create the voice commands - once
    load() {
        this.loading ??= this.importModules().then((modules) => {
            const {VoiceCommands, Responses} = modules;
            this.modules = modules;
            this.responses = new Responses(responsesModel);
            const voice = new VoiceCommands({
                'commandsUrl': voiceURL('commands.js'),
                'picohearUrl': voiceURL('picohear/lib/index.js'),
                'modelUrl': voiceURL('picohear/model/picohear.safetensors'),
                'wordsUrl': voiceURL('picohear/model/words.bin')
            });
            voice.setContext(this.app.page.voiceContext);
            for (const [type, handler] of Object.entries(this.handlers())) {
                voice.addEventListener(type, ({detail}) => handler(detail));
            }
            this.voice = voice;
        });
        return this.loading;
    }


    /**
     * Turn voice control on or off (from a click - the microphone and audio need a user gesture)
     */
    async toggle() {
        this.prepareSpeech();
        if (this.voice?.listening) {
            this.voice.stop();
        } else {
            await this.start();
        }
    }


    /**
     * Turn voice control on
     */
    async start() {
        this.prepareSpeech();
        this.showState('loading');
        try {
            await this.load();
        } catch ({message}) {
            this.loading = null;
            this.showState('off');
            this.showCaption({'heard': '', 'said': `Voice control failed to load: ${message}`, 'quiet': true});
            return;
        }
        await this.voice.start();
        if (this.voice.listening) {
            this.showCaption({'heard': '', 'said': 'Listening - say "help" to hear what you can say.', 'quiet': true});
        }
    }


    // The speech audio context - made in a click, so the browser lets it play later
    prepareSpeech() {
        this.speechContext ??= new this.app.window.AudioContext({'sampleRate': 24000});
        this.speechContext.resume();
    }


    /**
     * A spoken response's text (responses.json)
     *
     * @param {string} key - The response key
     * @param {Object} [values = {}] - The response's values
     * @returns {string} The response text
     */
    reply(key, values = {}) {
        return this.responses.text(key, values);
    }


    /**
     * Say text aloud - the voice commands are told, so the user can talk over it
     *
     * @param {?string} text - The text (null says nothing)
     * @returns {Promise} A promise that settles when the text is said
     */
    say(text) {
        if (text === null) {
            return Promise.resolve();
        }
        this.stopSpeech();
        const playback = this.speak(text, {...this.responses.speech(), 'context': this.speechContext});
        const speech = {text, playback};
        this.speech = speech;
        this.showCaption({'said': text});
        this.voice.speaking(text, playback.finished);
        this.showState('speaking');
        return playback.finished.catch(() => null).finally(() => {
            if (this.speech === speech) {
                this.speech = null;
                this.showState(this.voice.listening ? 'listening' : 'off');
                this.showCaption({});
            }
        });
    }


    // Stop saying text - the user talked over it, and a command acted
    stopSpeech() {
        if (this.speech !== null) {
            this.speech.playback.stop();
            this.speech = null;
        }
    }


    /**
     * Ask a yes-or-no question - while saying it, listen for the answer
     *
     * @param {string} text - The question
     * @returns {Promise<?string>} The answer - "yes", "no", or null (no answer in time, or another command)
     */
    async askYesNo(text) {
        const answer = await this.voice.ask('yesNo', {'after': this.say(text)});
        return answer?.id ?? null;
    }


    /**
     * Take dictation - after saying the prompt, the next utterance's text
     *
     * @param {string} prompt - What to say first
     * @returns {Promise<?string>} The dictated text, or null (a command acted instead, or voice was turned off)
     */
    async dictateText(prompt) {
        const dictated = await this.voice.dictate({'commands': dictationCommands, 'after': this.say(prompt)});
        return dictated?.text ?? null;
    }


    // The input that dictation goes into - the one that last had the focus, or the page's
    dictationInput() {
        const {lastInput} = this;
        return lastInput?.isConnected ? lastInput : (this.app.page.dictationInput?.() ?? null);
    }


    // The voice commands' event handlers
    handlers() {
        return {
            'state': ({state, message}) => {
                this.showState(state);
                this.app.window.document.documentElement.classList.toggle('voice-on', state === 'listening');
                this.renderPanel(message);
                if (state === 'off') {
                    this.endConversation();
                }
            },
            'progress': ({loaded, total}) => {
                const ofTotal = total ? ` of ${(total / 1e6).toFixed(1)}` : '';
                this.renderPanel(`Loading the speech model: ${(loaded / 1e6).toFixed(1)}${ofTotal} MB`);
            },
            'level': ({level, noise}) => {
                this.elements.button.style.setProperty('--level', Math.max(0, Math.min(1, (level - noise) / 30)).toFixed(2));
            },
            'speech': () => {
                if (this.speech === null) {
                    this.showState('hearing');
                }
            },
            'transcript': (transcript) => this.onTranscript(transcript),
            'choice': ({id, values}) => this.onChoice(id, values),
            'question': ({open}) => {
                this.elements.answers.hidden = !open;
                this.showCaption({});
            },
            'answer': () => this.stopSpeech(),
            'error': ({message}) => {
                this.renderPanel(`Error: ${message}`);
                this.showCaption({'heard': '', 'said': message, 'quiet': true});
            }
        };
    }


    onTranscript({text, match, filler, echo, acted, dictation}) {
        if (this.speech === null) {
            this.showState(this.voice.listening ? 'listening' : 'off');
        }
        if (dictation !== null) {
            this.showCaption({'heard': `"${dictation}"`, 'said': ''});
        } else if (acted || (match !== null && !filler)) {
            this.showCaption({'heard': `"${text}"`, 'said': ''});
        } else if (echo === null && text !== '') {
            this.showCaption({'heard': `"${text}"`, 'said': 'Not a command - say "help" to hear what you can say.', 'quiet': true});
        }
    }


    // A command acted - stop saying anything, act, and say what the action returns. Reading aloud pauses for a command
    // (but for the playback's commands) and resumes when it's done - unless the reading is gone, or a dictation or a
    // question is open.
    onChoice(id, values) {
        const {readAloud} = this.app;
        this.stopSpeech();
        if (playbackCommands.has(id)) {
            this.ducked = null;
        } else if (readAloud.state()?.playing) {
            readAloud.pause();
            this.ducked = readAloud.state().key;
        }
        const choice = {};
        this.choice = choice;
        return Promise.resolve(this.act(id, values)).then((said) => this.say(said)).then(() => {
            const {ducked, voice} = this;
            const state = readAloud.state();
            if (this.choice === choice && ducked !== null) {
                this.ducked = null;
                if (state?.key === ducked && !state.playing && voice.dictating === null && voice.question === null) {
                    readAloud.play();
                }
            }
        });
    }


    // Act on a command - the page's action, or the application's. In conversation mode, "stop" and "cancel" stop the
    // response - or, as it listens, end conversation mode.
    act(id, values) {
        const {conversation} = this;
        if (conversation !== null && (id === 'stop' || id === 'cancel')) {
            return conversation.state === 'listening' ? this.endConversation() : this.app.page.voiceActions().stop();
        }
        const action = this.app.page.voiceActions?.()[id] ?? this.actions()[id];
        return action !== undefined ? action(values) : this.reply('notHere');
    }


    // The application's voice actions - by command ID, as the pages' are
    actions() {
        const {app} = this;
        const {window} = app;
        const go = (values, page) => {
            app.go(argsURL({}, values, {'explicit': true}));
            return this.reply('going', {page});
        };
        const scroll = (fn) => () => {
            fn();
            return null;
        };
        return {
            'home': () => go({}, 'the home page'),
            'models': () => go({'view': 'models'}, 'the models'),
            'downloadModels': () => go({'view': 'download'}, 'the model downloads'),
            'chat': () => go({'view': 'chat'}, 'a new conversation'),
            'goBack': () => {
                window.history.back();
                return null;
            },
            'help': () => this.modules.spokenHelp(
                this.modules.commands, {'context': app.page.voiceContext, 'question': this.voice.question?.id ?? null}
            ),
            'scrollUp': scroll(() => window.scrollBy(0, -0.8 * window.innerHeight)),
            'scrollDown': scroll(() => window.scrollBy(0, 0.8 * window.innerHeight)),
            'scrollTop': scroll(() => window.scrollTo(0, 0)),
            'scrollBottom': scroll(() => window.scrollTo(0, window.document.documentElement.scrollHeight)),
            'dictate': () => this.dictate(),
            'stop': () => this.reply('nothingToStop'),
            'cancel': () => this.reply('nothingToCancel'),
            'submit': () => this.reply('nothingToSend'),
            'stopListening': () => {
                this.say(this.reply('stopListening')).finally(() => this.voice.stop());
                return null;
            },
            'greeting': () => this.reply('greeting'),
            'thanks': () => this.reply('thanks'),
            'frustration': () => this.reply('frustration'),
            ...this.homeActions()
        };
    }


    // The home page's voice actions - on its numbered conversations and templates, from any page
    homeActions() {
        const {app} = this;
        const homeItem = (listName, item, fn) => async ({number}) => {
            const found = (await app.get('getConversations'))?.[listName][number - 1];
            return found !== undefined ? fn(found) : this.reply('noItem', {item, number});
        };
        const conversation = (fn) => homeItem('conversations', 'conversation', fn);
        const template = (fn) => homeItem('templates', 'template', fn);

        // After a change, the home page is rendered again - or, if the page's conversation is gone, go home
        const changed = async (api, body, said) => {
            await app.post(api, body);
            if (app.page.voiceContext === 'home') {
                await app.render(true);
            } else if (app.page.id === body.id) {
                await app.go('#');
            }
            return this.reply(said);
        };
        const deleted = (api, question) => async ({id}) => (
            await this.askYesNo(this.reply(question)) === 'yes' ? changed(api, {id}, 'deleted') : this.reply('notDeleted')
        );
        return {
            'openConversation': conversation(({id, generating}) => {
                app.go(argsURL({}, {'view': 'chat', id}, {'explicit': true, 'anchor': generating ? 'chat-bottom' : null}));
                return null;
            }),
            'deleteConversation': conversation(deleted('deleteConversation', 'deleteConversation')),
            'moveConversationUp': conversation(({id}) => changed('moveConversation', {id, 'down': false}, 'okay')),
            'moveConversationDown': conversation(({id}) => changed('moveConversation', {id, 'down': true}, 'okay')),
            'runTemplate': template(async ({id}) => (await runTemplate(app, id) ? null : this.reply('notStarted'))),
            'editTemplate': template(({id}) => {
                app.go(argsURL({}, {'view': 'template', id}, {'explicit': true}));
                return null;
            }),
            'deleteTemplate': template(deleted('deleteTemplate', 'deleteTemplate')),
            'addTemplate': async () => {
                const response = await app.post('createTemplate', {'title': 'New template', 'prompts': ['New prompt']});
                if (response === null) {
                    return this.reply('notAdded');
                }
                app.go(argsURL({}, {'view': 'template', 'id': response.id}, {'explicit': true}));
                return this.reply('templateAdded');
            }
        };
    }


    // Dictate into the input that last had the focus (or the page's) - the text is added to the input's
    async dictate() {
        const input = this.dictationInput();
        if (input === null) {
            return this.reply('noInput');
        }
        const text = await this.dictateText(this.reply('dictate'));
        if (text !== null && input.isConnected) {
            input.value = input.value.trim() === '' ? text : `${input.value.trimEnd()} ${text}`;
            input.focus();
        }
        return null;
    }


    /**
     * The page changed - its commands are active, and a question or dictation is closed. Conversation mode ends if
     * the page isn't its conversation's (a new conversation's page becomes its conversation's).
     *
     * @param {Object} page - The page
     */
    pageChanged(page) {
        const {conversation, voice} = this;
        voice?.setContext(page.voiceContext);
        voice?.closeQuestion(null);
        if (conversation === null) {
            voice?.closeDictation(null);
        }
        if (conversation !== null && conversation.id === null && conversation.state === 'sending' && page.voiceContext === 'chat') {
            conversation.id = page.id;
        }
        if (conversation !== null && (page.voiceContext !== 'chat' || page.id !== conversation.id)) {
            this.endConversation();
        }
        this.renderPanel();
    }


    /**
     * The conversation mode's state - "listening", "sending", "responding", or null if it's off
     *
     * @returns {?string} The state
     */
    conversationState() {
        return this.conversation?.state ?? null;
    }


    /**
     * Turn conversation mode on or off (from a click - voice control is turned on, if it's off)
     */
    async toggleConversation() {
        if (this.conversation !== null) {
            this.endConversation();
        } else {
            await this.startConversation();
        }
    }


    /**
     * Start conversation mode on the conversation page - listen for a message, or read the response being generated
     *
     * @returns {Promise<null>} Nothing to say
     */
    async startConversation() {
        this.prepareSpeech();
        if (!this.voice?.listening) {
            await this.start();
        }
        const {page} = this.app;
        if (!this.voice.listening || this.conversation !== null || page.voiceContext !== 'chat') {
            return null;
        }
        this.conversation = {
            'id': page.id, 'state': null, 'turn': null, 'exchange': null, 'generating': page.generating
        };
        if (page.generating) {
            this.respond(page.conversation.exchanges.length - 1);
        } else {
            this.listen(this.say(this.reply('conversationOn')));
        }
        return null;
    }


    /**
     * End conversation mode
     *
     * @returns {?string} What to say - null if conversation mode is off
     */
    endConversation() {
        const {conversation} = this;
        if (conversation === null) {
            return null;
        }
        this.conversation = null;
        if (conversation.state === 'listening') {
            this.voice.closeDictation(null);
        }
        this.app.page.conversationModeChanged?.();
        return this.reply('conversationOff');
    }


    // Listen for a message (after the after promise settles), and send it
    listen(after = null) {
        const {conversation} = this;
        const turn = {};
        Object.assign(conversation, {'state': 'listening', turn});
        this.app.page.conversationModeChanged?.();
        this.voice.dictate({'commands': conversationCommands, after}).then((dictated) => this.send(conversation, turn, dictated));
    }


    // Send a dictated message, if conversation mode is still listening for it - the response is read as it arrives
    // (conversationUpdate)
    async send(conversation, turn, dictated) {
        if (this.conversation !== conversation || conversation.turn !== turn || dictated === null) {
            return;
        }
        const {page} = this.app;
        Object.assign(conversation, {'state': 'sending', 'exchange': page.conversation?.exchanges.length ?? 0});
        page.conversationModeChanged?.();
        if (!await page.send(dictated.text) && this.conversation === conversation) {
            this.listen(this.say(this.reply('notSent')));
        }
    }


    /**
     * The instructions for the model with a conversation's next message - when its view of conversation mode is wrong.
     * Its view is the conversation's last instructions: conversation mode's, or none or conversation mode's end. So a
     * message has conversation mode's instructions if conversation mode is on and the model doesn't know it, and
     * conversation mode's end if it's off and the model doesn't know that.
     *
     * @param {Object[]} exchanges - The conversation's exchanges
     * @returns {?string} The instructions, or null if none
     */
    messageInstructions(exchanges) {
        const last = exchanges.findLast((exchange) => exchange.instructions !== undefined)?.instructions;
        const talking = last !== undefined && last !== conversationEndInstructions;
        if (this.conversation !== null) {
            return talking ? null : conversationInstructions;
        }
        return talking ? conversationEndInstructions : null;
    }


    /**
     * In conversation mode, the prompt's text is what was said - if it's listening
     *
     * @param {string} text - The prompt's text
     * @returns {boolean} True if the text was taken
     */
    conversationPrompt(text) {
        return this.conversation?.state === 'listening' && this.voice.dictation(text);
    }


    /**
     * The conversation page has the conversation (rendered, or refreshed) - in conversation mode, read the response
     * that was sent for, or one that started generating as it listened (regenerated)
     *
     * @param {Object} page - The conversation page
     */
    conversationUpdate(page) {
        const {conversation} = this;
        if (conversation === null || page !== this.app.page) {
            return;
        }
        const exchanges = page.conversation?.exchanges ?? [];
        if (conversation.state === 'sending' && exchanges.length > conversation.exchange) {
            this.respond(conversation.exchange);
        } else if (conversation.state === 'listening' && page.generating && !conversation.generating) {
            conversation.turn = null;
            this.voice.closeDictation(null);
            this.respond(exchanges.length - 1);
        }
        conversation.generating = page.generating;
    }


    // Read a response aloud, in conversation mode
    respond(ixExchange) {
        Object.assign(this.conversation, {'state': 'responding', 'exchange': ixExchange});
        this.app.page.readAloud(ixExchange);
        this.app.page.conversationModeChanged?.();
    }


    /**
     * The read aloud playback changed - the voice commands are told what it's saying (so its echo is taken out of what's
     * heard). In conversation mode, it listens again once the response is read to its end (or the reading is
     * stopped); if the reading catches up with the response as it's generated, it reads on as it grows.
     */
    readAloudChanged() {
        const {readAloud} = this.app;
        const state = readAloud.state();
        this.readAloudSpeaking(state?.playing === true);
        const {conversation} = this;
        if (conversation?.state !== 'responding') {
            return;
        }
        if (state === null || (!state.playing && !readAloud.paused && readAloud.final)) {
            this.listen();
        } else if (!state.playing && !readAloud.paused) {
            readAloud.play(false);
        }
    }


    // Tell the voice commands what the playback is saying while it plays (its text, as it grows) - until it stops
    readAloudSpeaking(playing) {
        const {reading, voice} = this;
        const {text} = this.app.readAloud;
        if (playing && voice !== null && reading?.text !== text) {
            let {done, finished} = reading ?? {};
            finished ??= new Promise((resolve) => {
                done = resolve;
            });
            this.reading = {text, done, finished};
            voice.speaking(text, finished);
        } else if (!playing && reading !== null) {
            this.reading = null;
            reading.done();
        }
    }


    // Show the voice button's state
    showState(state) {
        const {button} = this.elements;
        button.dataset.state = state;
        button.setAttribute('aria-pressed', String(state !== 'off'));
        button.title = stateLabels[state];
        button.setAttribute('aria-label', stateLabels[state]);
        if (state !== 'hearing') {
            button.style.setProperty('--level', '0');
        }
    }


    // Show the captions - what was heard, and what was said - for a few seconds (while a reply is said, or a question or
    // dictation is open, until it ends)
    showCaption({heard, said, quiet = false}) {
        const {window} = this.app;
        const {caption} = this.elements;
        if (heard !== undefined) {
            this.elements.heard.textContent = heard;
        }
        if (said !== undefined) {
            this.elements.said.textContent = said;
            this.elements.said.classList.toggle('voice-quiet', quiet);
        }
        caption.hidden = false;
        window.clearTimeout(this.captionTimer);
        if (this.speech === null && (this.voice?.question ?? null) === null && (this.voice?.dictating ?? null) === null) {
            this.captionTimer = window.setTimeout(() => {
                caption.hidden = true;
            }, captionMs);
        }
    }


    // Show or hide the voice panel
    togglePanel() {
        const {panel, panelButton} = this.elements;
        panel.hidden = !panel.hidden;
        panelButton.setAttribute('aria-expanded', String(!panel.hidden));
        this.renderPanel();
    }


    // Render the voice panel - the voice control's status, and what can be said on the page
    renderPanel(status = null) {
        const {panel} = this.elements;
        if (status !== null) {
            panel.dataset.status = status;
        }
        if (panel.hidden) {
            return;
        }
        const help = this.modules?.spokenHelp(this.modules.commands, {'context': this.app.page.voiceContext}) ?? null;
        renderElements(panel, [
            {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Voice control:'}}, {'text': ` ${panel.dataset.status ?? 'Off'}`}]},
            {'html': 'p', 'elem': {
                'text': help ?? 'Turn on voice control (the microphone button), then say "help" to hear what you can say.'
            }},
            {'html': 'p', 'attr': {'class': 'voice-quiet'}, 'elem': {
                'text': 'Speech is recognized in this page - no audio leaves your computer.'
            }}
        ]);
    }
}
