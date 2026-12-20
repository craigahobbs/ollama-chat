// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/conversation */

import {
    Page, appTitle, argsURL, buttonElements, linkElements, linkSeparator, linkSpace, markdownTextElements, textElements
} from './util.js';
import {markdownEscape} from 'bare-script/lib/include.js';
import {renderElements} from 'element-model/lib/elementModel.js';


// The conversation page's refresh period while generating, in milliseconds
const refreshMs = 500;

// The prompt and title input element IDs
const promptId = 'ollama-chat-prompt';
const titleId = 'ollama-chat-title';

// The anchors - the conversation's bottom, and each message (for the previous and next links)
const bottomId = 'chat-bottom';
const messageId = (ixExchange) => `chat-message-${ixExchange}`;
const responseId = (ixExchange) => `chat-response-${ixExchange}`;


// An SVG button's element model - a symbol (an SVG path, filled or stroked), on a circle if backgroundFill
function svgButtonElements(className, title, symbolPath, symbolFill, backgroundFill, onClick) {
    return {
        'html': 'button',
        'attr': {'class': `svg-button ${className}`, 'type': 'button', title, 'aria-label': title},
        'elem': {
            'svg': 'svg',
            'attr': {'viewBox': '0 0 24 24', 'aria-hidden': 'true'},
            'elem': [
                backgroundFill ? {'svg': 'circle', 'attr': {'class': 'svg-button-background', 'cx': '12', 'cy': '12', 'r': '12'}} : null,
                {'svg': 'path', 'attr': {'class': symbolFill ? 'svg-button-fill' : 'svg-button-stroke', 'd': symbolPath}}
            ]
        },
        'callback': (element) => element.addEventListener('click', onClick)
    };
}


// A conversation's Markdown text - its title, model, and exchanges
function conversationMarkdown(conversation) {
    return [
        `# ${markdownEscape(conversation.title)}`,
        '',
        `**Model:** ${markdownEscape(conversation.model)}`,
        ...conversation.exchanges.flatMap((exchange) => ['', '## User:', '', exchange.user, '', '## Model:', '', exchange.model])
    ].join('\n');
}


// A conversation's Markdown file name - its title, lowercase, with hyphens
function conversationFilename(title) {
    return `${title.toLowerCase().replace(/['"]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')}.md`;
}


/**
 * The conversation page - a conversation's exchanges, and the prompt (with no conversation ID, a new conversation).
 * While the response is generating, the page is refreshed - its last response only.
 *
 * @extends module:lib/util~Page
 */
export class ConversationPage extends Page {
    constructor(app, args, previous = null) {
        super(app, args);
        this.voiceContext = 'chatPage';
        this.id = args.id ?? null;
        this.conversation = null;
        this.generating = false;

        // The prompt's text is kept from the same conversation's page
        this.prompt = previous instanceof ConversationPage && previous.id === this.id ? previous.promptElement()?.value ?? null : null;

        // The elements that are rendered again - the last response (and the page's bottom), the playback bar, and the
        // conversation mode controls
        this.bottomElement = null;
        this.conversationElement = null;
    }


    promptElement() {
        return this.app.window.document.getElementById(promptId);
    }


    // Voice help's first words - with a message in the prompt, how to send it
    voiceHelp() {
        const message = this.promptElement()?.value.trim() ?? '';
        return message !== '' ? this.app.voice.reply('sendHelp') : null;
    }


    async render() {
        const {app, args, id} = this;

        // Get the conversation, if any
        let conversation = null;
        if (id !== null) {
            const response = await app.get('getConversation', {id});
            if (this.closed) {
                return;
            }
            if (response === null) {
                app.errorPage('Unknown conversation ID');
                return;
            }
            ({conversation} = response);
        }
        this.conversation = conversation;
        this.generating = conversation?.generating ?? false;
        this.syncReadAloud();

        // Render the page
        app.setTitle(conversation !== null ? conversation.title : appTitle);
        app.show([
            this.controlsElements(),
            this.titleElements(),
            this.exchangesElements(),
            {'html': 'div', 'callback': (element) => {
                this.bottomElement = element;
            }}
        ]);
        this.renderBottom();
        this.renderConversationMode();
        app.readAloud.renderBar();
        app.focus(conversation !== null && args.action === 'title' ? titleId : promptId);

        // Refresh the page while the response is generating
        if (this.generating) {
            this.later(() => this.refresh(), refreshMs);
        }
        app.voice?.conversationUpdate(this);
    }


    // Refresh the page - render it again if the response is done, or there's a new exchange (or thinking); otherwise,
    // render the last response
    async refresh() {
        const response = await this.app.get('getConversation', {'id': this.id});
        if (this.closed) {
            return;
        }
        if (response === null) {
            this.app.errorPage('Unknown conversation ID');
            return;
        }
        const {conversation} = response;
        const thinking = ({exchanges}) => exchanges.length > 0 && 'thinking' in exchanges.at(-1);
        if (!conversation.generating || conversation.exchanges.length !== this.conversation.exchanges.length ||
            thinking(conversation) !== thinking(this.conversation)) {
            await this.app.render(true);
            return;
        }
        this.conversation = conversation;
        this.syncReadAloud();
        this.renderBottom();
        this.later(() => this.refresh(), refreshMs);
        this.app.voice?.conversationUpdate(this);
    }


    // Sync the read aloud playback, if any, with the conversation - its text, as the response grows, or close it if its
    // exchange isn't on the page
    syncReadAloud() {
        const {readAloud} = this.app;
        const state = readAloud.state();
        if (state === null) {
            return;
        }
        const exchanges = this.conversation?.exchanges ?? [];
        const {id, exchange} = state.key;
        if (id !== this.id || exchange >= exchanges.length) {
            readAloud.close();
        } else {
            readAloud.setText(exchanges[exchange].model, this.isFinal(exchange));
        }
    }


    // Is an exchange's response complete?
    isFinal(ixExchange) {
        return !this.generating || ixExchange !== this.conversation.exchanges.length - 1;
    }


    // The floating controls - the menu, at the top, and the prompt, at the bottom (with the playback bar above it)
    controlsElements() {
        const {app, args, conversation, generating} = this;
        const {menu, multiline, text} = args;
        const menuShown = conversation !== null && !generating;
        return [
            {'html': 'div', 'attr': {'class': 'chat-top-space'}},
            {'html': 'div', 'attr': {'class': 'chat-menu'}, 'elem': [
                linkElements('Back', '#'),
                linkSeparator,
                linkElements('Top', argsURL(args, null, {'anchor': '_top'})),
                linkSeparator,
                linkElements('Bottom', argsURL(args, null, {'anchor': bottomId})),
                !menuShown ? null : [
                    linkSeparator,
                    linkElements(menu ? '<<' : '>>', argsURL(args, {'menu': !menu})),
                    !menu ? null : [
                        linkSeparator,
                        linkElements('Title', argsURL(args, args.action !== 'title' ? {'action': 'title'} : null)),
                        linkSeparator,
                        linkElements(text ? 'Markdown' : 'Text', argsURL(args, {'text': !text})),
                        linkSeparator,
                        {
                            'html': 'a',
                            'attr': {'href': '#', 'download': conversationFilename(conversation.title)},
                            'elem': {'text': 'Download'},
                            'callback': (element) => element.addEventListener('click', () => {
                                const blob = new app.window.Blob([conversationMarkdown(this.conversation)], {'type': 'text/markdown'});
                                element.href = app.window.URL.createObjectURL(blob);
                            })
                        },
                        linkSeparator,
                        buttonElements('Template', () => this.createTemplate()),
                        linkSeparator,
                        buttonElements('Delete', () => this.deleteConversation())
                    ]
                ]
            ]},
            {'html': 'div', 'attr': {'class': `chat-prompt${multiline ? ' chat-prompt-multiline' : ''}`}, 'elem': [
                {'html': 'div', 'attr': {'class': 'chat-prompt-above'}, 'elem': [
                    {'html': 'div', 'attr': {'class': 'chat-conversation-mode', 'hidden': ''}, 'callback': (element) => {
                        this.conversationElement = element;
                    }},
                    {'html': 'div', 'attr': {'class': 'chat-read-aloud', 'hidden': ''}, 'callback': (element) => {
                        app.readAloud.barElement = element;
                    }}
                ]},
                svgButtonElements(
                    'chat-multiline', multiline ? 'Single-line prompt' : 'Multiline prompt', 'M4,6 H20 M4,12 H20 M4,18 H20', false, false,
                    () => app.go(argsURL(args, {'multiline': !multiline}))
                ),
                {
                    'html': multiline ? 'textarea' : 'input',
                    'attr': {
                        'autocomplete': 'off',
                        'id': promptId,
                        'placeholder': 'Type your message...',
                        'rows': multiline ? '8' : null,
                        'type': multiline ? null : 'text',
                        'value': multiline ? null : this.prompt
                    },
                    'elem': multiline && this.prompt !== null ? {'text': this.prompt} : null,
                    'callback': multiline || generating ? null : (element) => element.addEventListener('keyup', (event) => {
                        if (event.key === 'Enter') {
                            this.onPrompt();
                        }
                    })
                },
                generating
                    ? svgButtonElements('chat-stop', 'Stop', 'M8,8 H16 V16 H8 Z', true, true, () => this.stop())
                    : svgButtonElements('chat-send', 'Send', 'M12,18 V7 M7,12 L12,7 L17,12', false, true, () => this.onPrompt()),
                app.voice === null ? null : svgButtonElements(
                    'chat-conversation', 'Conversation mode - talk with the model',
                    'M5,10 V14 M9,7 V17 M13,4 V20 M17,8 V16 M21,11 V13', false, false, () => app.voice.toggleConversation()
                )
            ]}
        ];
    }


    // Render the conversation mode controls - its state, while it's on
    renderConversationMode() {
        const element = this.conversationElement;
        const mode = this.app.voice?.conversationState() ?? null;
        element.hidden = mode === null;
        renderElements(element, mode === null ? null : [
            {'html': 'span', 'attr': {'class': `chat-conversation-state chat-conversation-${mode}`}, 'elem': {'text': {
                'listening': 'Listening - say your message',
                'sending': 'Sending...',
                'responding': 'Responding - say "stop" to interrupt'
            }[mode]}},
            linkSeparator,
            buttonElements('End', () => this.app.voice.endConversation())
        ]);
    }


    conversationModeChanged() {
        if (this.conversationElement?.isConnected) {
            this.renderConversationMode();
        }
    }


    // The title (or the title editor), and the model
    titleElements() {
        const {args, conversation} = this;
        if (conversation === null) {
            return null;
        }
        if (args.action === 'title') {
            return [
                {'html': 'p', 'elem': {'html': 'strong', 'elem': {'text': 'Title:'}}},
                {'html': 'p', 'elem': textElements(titleId, conversation.title, () => this.updateTitle())},
                {'html': 'p', 'elem': [
                    buttonElements('Update', () => this.updateTitle()),
                    linkSpace,
                    linkElements('Cancel', argsURL(args))
                ]}
            ];
        }
        return [
            {'html': 'h1', 'elem': {'text': conversation.title}},
            {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Model:'}}, {'text': ` ${conversation.model}`}]}
        ];
    }


    // The exchanges - each user message (and its instructions to the model, collapsed), and the top of its response (the
    // last response is rendered with the bottom)
    exchangesElements() {
        const exchanges = this.conversation?.exchanges ?? [];
        const ixLast = exchanges.length - 1;
        return exchanges.map((exchange, ixExchange) => [
            {'html': 'div', 'attr': {'id': messageId(ixExchange)}},
            {'html': 'h2', 'elem': {'text': 'User:'}},
            this.messageNavElements(ixExchange, ixLast),
            {'html': 'p', 'attr': {'style': 'white-space: pre-wrap;'}, 'elem': {'text': exchange.user}},
            exchange.instructions === undefined ? null : {'html': 'details', 'attr': {'class': 'chat-instructions'}, 'elem': [
                {'html': 'summary', 'elem': {'text': 'Instructions to the model'}},
                {'html': 'p', 'attr': {'style': 'white-space: pre-wrap;'}, 'elem': {'text': exchange.instructions}}
            ]},
            {'html': 'h2', 'elem': {'text': 'Model:'}},
            this.responseTopElements(exchange, ixExchange),
            ixExchange !== ixLast ? this.responseElements(exchange, ixExchange) : null
        ]);
    }


    // A message's previous and next links - the last message's next link is to the bottom (there's none while
    // generating, when the bottom's previous link is hidden)
    messageNavElements(ixExchange, ixLast) {
        const links = [];
        if (ixExchange !== 0) {
            links.push(linkElements('Previous', argsURL(this.args, null, {'anchor': messageId(ixExchange - 1)})));
        }
        if (ixExchange !== ixLast || !this.generating) {
            const nextAnchor = ixExchange !== ixLast ? messageId(ixExchange + 1) : bottomId;
            links.push(links.length > 0 ? linkSeparator : null, linkElements('Next', argsURL(this.args, null, {'anchor': nextAnchor})));
        }
        return links.length > 0 ? {'html': 'p', 'elem': links} : null;
    }


    // A response's Read Aloud link, and its show or hide thinking link (not in the text view)
    responseTopElements(exchange, ixExchange) {
        const {args} = this;
        return {'html': 'p', 'elem': [
            buttonElements('Read Aloud', () => this.readAloud(ixExchange)),
            args.text || !('thinking' in exchange) ? null : [
                linkSeparator,
                ixExchange === args.think
                    ? linkElements('Hide Thinking', argsURL(args, {'think': null}))
                    : linkElements('Show Thinking', argsURL(args, {'think': ixExchange}))
            ]
        ]};
    }


    // A response - its thinking, if shown, then the response (Markdown, or its text in the text view). The Markdown's
    // element is the read aloud playback's (its sentence is highlighted).
    responseElements(exchange, ixExchange) {
        const {args} = this;
        if (args.text) {
            return {'html': 'pre', 'elem': {'text': exchange.model}};
        }
        return [
            !exchange.thinking || ixExchange !== args.think ? null : [
                {'html': 'p', 'elem': {'html': 'strong', 'elem': {'text': '<think>'}}},
                markdownTextElements(exchange.thinking),
                {'html': 'p', 'elem': {'html': 'strong', 'elem': {'text': '</think>'}}},
                {'html': 'hr'}
            ],
            // (markdown.css strips the top margin of a container's first block - so the response isn't the first)
            {'html': 'div', 'attr': {'id': responseId(ixExchange)}, 'elem': [{'html': 'div'}, markdownTextElements(exchange.model)]}
        ];
    }


    // Render the page's bottom - the last response, the bottom menu (previous, delete, and regenerate), and the bottom
    // space (more while generating, so the response has room to grow, and with the playback bar)
    renderBottom() {
        const {args, generating} = this;
        const exchanges = this.conversation?.exchanges ?? [];
        const ixLast = exchanges.length - 1;
        const space = generating ? '67vh' : (args.multiline ? '12em' : '4em');
        renderElements(this.bottomElement, [
            // markdown.css strips the top margin of a container's first block - so the response isn't the first
            {'html': 'div'},
            ixLast < 0 ? null : [
                this.responseElements(exchanges[ixLast], ixLast),
                generating ? null : {'html': 'p', 'elem': [
                    linkElements('Previous', argsURL(args, null, {'anchor': messageId(ixLast)})),
                    linkSeparator,
                    buttonElements('Delete', () => this.deleteExchange()),
                    linkSeparator,
                    buttonElements('Regenerate', () => this.regenerate())
                ]}
            ],
            {'html': 'div', 'attr': {'class': 'chat-bottom-space', 'style': `height: ${space};`}},
            {'html': 'div', 'attr': {'id': bottomId}}
        ]);
        this.readAloudChanged();
        this.app.readAloud.highlight();
    }


    // The response element of a read aloud playback (by its key), if it's on the page - its sentence is highlighted
    readAloudElement({id, exchange}) {
        return id === this.id ? this.app.window.document.getElementById(responseId(exchange)) : null;
    }


    // The playback started or closed - the bottom space has room for its bar
    readAloudChanged() {
        const space = this.bottomElement?.querySelector('.chat-bottom-space');
        space?.classList.toggle('chat-bottom-space-bar', this.app.readAloud.state() !== null);
    }


    /**
     * Read an exchange's response aloud
     *
     * @param {number} ixExchange - The exchange index
     */
    readAloud(ixExchange) {
        const exchange = this.conversation.exchanges[ixExchange];
        this.app.readAloud.speak(exchange.model, this.isFinal(ixExchange), {'id': this.id, 'exchange': ixExchange});
    }


    // The prompt's send button, or enter - send the prompt (or, in conversation mode, give it as what was said)
    async onPrompt() {
        const text = this.app.inputValue(promptId);
        if (text === '') {
            return;
        }
        if (this.app.voice?.conversationPrompt(text)) {
            this.promptElement().value = '';
            return;
        }
        await this.send(text);
    }


    /**
     * Send a message - start the conversation, or reply to it - with the model's instructions about conversation mode,
     * if it needs them (the voice control's messageInstructions)
     *
     * @param {string} text - The message
     * @returns {Promise<boolean>} True if the message was sent
     */
    async send(text) {
        const {app, args, id} = this;
        const instructions = app.voice?.messageInstructions(this.conversation?.exchanges ?? []) ?? null;
        const message = instructions === null ? {'user': text} : {'user': text, instructions};
        if (id === null) {
            const response = await app.post('startConversation', message);
            if (response === null) {
                return false;
            }
            this.clearPrompt();
            await app.go(argsURL(args, {'id': response.id}, {'anchor': bottomId}));
            return true;
        }
        if (await app.post('replyConversation', {id, ...message}) === null) {
            return false;
        }
        this.clearPrompt();
        await app.render(true);
        app.scrollToAnchor(bottomId);
        return true;
    }


    clearPrompt() {
        const element = this.promptElement();
        if (element !== null) {
            element.value = '';
        }
    }


    /**
     * Stop generating the response
     */
    async stop() {
        await this.app.post('stopConversation', {'id': this.id});
        await this.app.render(true);
    }


    async updateTitle() {
        const title = this.app.inputValue(titleId);
        if (title !== '') {
            await this.app.post('setConversationTitle', {'id': this.id, title});
        }
        await this.app.go(argsURL(this.args));
    }


    async createTemplate() {
        const {title, exchanges} = this.conversation;
        const response = await this.app.post('createTemplate', {title, 'prompts': exchanges.map((exchange) => exchange.user)});
        if (response !== null) {
            await this.app.go(argsURL(this.args, {'view': 'template', 'id': response.id}, {'explicit': true}));
        }
    }


    async deleteConversation() {
        await this.app.post('deleteConversation', {'id': this.id});
        await this.app.go('#');
    }


    async deleteExchange() {
        await this.app.post('deleteConversationExchange', {'id': this.id});
        await this.app.render(true);
    }


    async regenerate() {
        await this.app.post('regenerateConversationExchange', {'id': this.id});
        await this.app.render(true);
    }


    /**
     * The input that dictation goes into - the title, if it's edited, or the prompt
     *
     * @returns {?Element} The input element
     */
    dictationInput() {
        const {document} = this.app.window;
        return document.getElementById(titleId) ?? document.getElementById(promptId);
    }


    voiceActions() {
        const {app, args, conversation, id} = this;
        const {readAloud, voice} = app;
        const exchanges = conversation?.exchanges ?? [];
        const ixLast = exchanges.length - 1;
        const hasConversation = (fn) => (values) => (conversation !== null ? fn(values) : voice.reply('noConversation'));
        const hasResponse = (fn) => (values) => (ixLast >= 0 ? fn(values) : voice.reply('noResponse'));
        const isReading = (fn) => (values) => (readAloud.state() !== null ? fn(values) : voice.reply('notReading'));
        const notGenerating = (fn) => (values) => (!this.generating ? fn(values) : voice.reply('generating'));
        return {
            'submit': () => this.onPrompt().then(() => null),
            'cancel': () => {
                if (args.action !== 'title') {
                    return voice.reply('nothingToCancel');
                }
                app.go(argsURL(args));
                return voice.reply('okay');
            },
            'readAloud': hasResponse(() => {
                this.readAloud(ixLast);
                return null;
            }),
            'pauseReading': isReading(() => {
                readAloud.pause();
                return null;
            }),
            'resumeReading': isReading(() => {
                readAloud.play();
                return null;
            }),
            'stopReading': isReading(() => {
                readAloud.close();
                return null;
            }),
            'readFaster': () => voice.reply(readAloud.changeRate(1) ? 'faster' : 'fastest'),
            'readSlower': () => voice.reply(readAloud.changeRate(-1) ? 'slower' : 'slowest'),
            'changeVoice': () => voice.reply('voiceChanged', {'voice': readAloud.nextVoice()}),
            'stop': () => {
                // Stop reading aloud, and generating
                const reading = readAloud.state() !== null;
                readAloud.close();
                if (this.generating) {
                    return this.stop().then(() => null);
                }
                return reading ? null : voice.reply('nothingToStop');
            },
            'regenerate': hasResponse(notGenerating(() => this.regenerate().then(() => null))),
            'deleteExchange': hasResponse(notGenerating(async () => {
                if (await voice.askYesNo(voice.reply('deleteExchange')) !== 'yes') {
                    return voice.reply('notDeleted');
                }
                await this.deleteExchange();
                return voice.reply('deleted');
            })),
            'showThinking': hasResponse(() => {
                if (!('thinking' in exchanges[ixLast])) {
                    return voice.reply('noThinking');
                }
                app.go(argsURL(args, {'think': ixLast}));
                return null;
            }),
            'hideThinking': () => {
                app.go(argsURL(args, {'think': null}));
                return null;
            },
            'textView': hasConversation(() => {
                app.go(argsURL(args, {'text': true}));
                return null;
            }),
            'markdownView': hasConversation(() => {
                app.go(argsURL(args, {'text': false}));
                return null;
            }),
            'renameConversation': hasConversation(notGenerating(async () => {
                const dictated = await voice.dictateText(voice.reply('newTitle'));
                if (dictated === null || this.closed) {
                    return null;
                }
                await app.post('setConversationTitle', {id, 'title': dictated});
                await app.render(true);
                return voice.reply('renamed', {'title': dictated});
            })),
            'makeTemplate': hasConversation(notGenerating(() => this.createTemplate().then(() => null))),
            'deleteThisConversation': hasConversation(notGenerating(async () => {
                if (await voice.askYesNo(voice.reply('deleteConversation')) !== 'yes') {
                    return voice.reply('notDeleted');
                }
                await this.deleteConversation();
                return voice.reply('deleted');
            })),
            'conversationMode': () => voice.startConversation(),
            'endConversation': () => voice.endConversation()
        };
    }
}
