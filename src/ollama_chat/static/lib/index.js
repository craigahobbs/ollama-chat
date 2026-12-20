// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/index */

import {
    Page, appTitle, argsURL, buttonElements, groupSeparator, linkElements, linkSpace, numberElements
} from './util.js';


// The index page's refresh period while a conversation is generating, in milliseconds
const refreshMs = 2000;


/**
 * The index page - the current model, the conversations, and the templates
 *
 * @extends module:lib/util~Page
 */
export class IndexPage extends Page {
    constructor(app, args) {
        super(app, args);
        this.voiceContext = 'homePage';
        this.state = null;
    }


    async render(response = null) {
        const {app, args} = this;
        const {action, actionID} = args;

        // Get the conversations (unless they're given)
        const conversationsResponse = response ?? await app.get('getConversations');
        if (this.closed) {
            return;
        }
        if (conversationsResponse === null) {
            app.errorPage('Failed to get conversations');
            return;
        }

        // No current model?
        app.setTitle(appTitle);
        const titleElements = {'html': 'h1', 'elem': {'text': appTitle}};
        const {model, conversations, templates} = conversationsResponse;
        if (!model) {
            app.show([
                titleElements,
                {'html': 'p', 'elem': {'text': 'Welcome to Ollama Chat! Please select a model to begin.'}},
                {'html': 'p', 'elem': linkElements('Select Model', argsURL(args, {'view': 'models'}))}
            ]);
            return;
        }

        // The conversations
        const indent = `${linkSpace.text}${linkSpace.text}`;
        const conversationRows = conversations.map((conversation, ixConversation) => {
            const {id, title, generating} = conversation;
            const selected = action === 'conversation' && actionID === id;
            const conversationURL = argsURL(args, {'view': 'chat', id}, {'anchor': generating ? 'chat-bottom' : null});
            const selectURL = argsURL(args, selected ? null : {'action': 'conversation', 'actionID': id});
            return {'html': 'tr', 'elem': [
                {'html': 'td', 'elem': numberElements(ixConversation)},
                {'html': 'td', 'attr': {'style': 'min-width: 10em;'}, 'elem': linkElements(title, conversationURL)},
                {'html': 'td', 'elem': {'text': conversation.model}},
                {'html': 'td', 'elem': generating ? {'text': 'Generating...'} : [
                    linkElements(selected ? 'Cancel' : 'Select', selectURL),
                    !selected ? null : [
                        groupSeparator,
                        buttonElements('Up', () => this.moveConversation(id, false)),
                        linkSpace,
                        buttonElements('Down', () => this.moveConversation(id, true)),
                        linkSpace,
                        buttonElements('Delete', () => this.deleteConversation(id))
                    ]
                ]}
            ]};
        });

        // The templates
        const templateRows = templates.map((template, ixTemplate) => {
            const {id, title} = template;
            const selected = action === 'template' && actionID === id;
            const selectURL = argsURL(args, selected ? null : {'action': 'template', 'actionID': id});
            return {'html': 'tr', 'elem': [
                {'html': 'td', 'elem': numberElements(ixTemplate)},
                {'html': 'td', 'attr': {'style': 'min-width: 10em;'}, 'elem': buttonElements(title, () => this.runTemplate(id))},
                {'html': 'td', 'elem': [
                    linkElements(selected ? 'Cancel' : 'Select', selectURL),
                    !selected ? null : [
                        groupSeparator,
                        buttonElements('Up', () => this.moveTemplate(id, false)),
                        linkSpace,
                        buttonElements('Down', () => this.moveTemplate(id, true)),
                        linkSpace,
                        linkElements('Edit', argsURL(args, {'view': 'template', id})),
                        linkSpace,
                        buttonElements('Delete', () => this.deleteTemplate(id))
                    ]
                ]}
            ]};
        });

        // Render the page
        app.show([
            titleElements,
            {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Current Model:'}}, {'text': ` ${model}`}]},
            {'html': 'p', 'elem': [
                linkElements('Select Model', argsURL(args, {'view': 'models'})),
                groupSeparator,
                linkElements('Start Conversation', argsURL(args, {'view': 'chat'})),
                groupSeparator,
                buttonElements('Add Template', () => this.addTemplate())
            ]},
            {'html': 'h2', 'elem': {'text': 'Conversations'}},
            conversations.length === 0
                ? {'html': 'p', 'elem': [{'text': indent}, {'html': 'em', 'elem': {'text': 'No conversations'}}]}
                : {'html': 'table', 'elem': {'html': 'tbody', 'elem': conversationRows}},
            {'html': 'h2', 'elem': {'text': 'Templates'}},
            templates.length === 0
                ? {'html': 'p', 'elem': [{'text': indent}, {'html': 'em', 'elem': {'text': 'No templates'}}]}
                : {'html': 'table', 'elem': {'html': 'tbody', 'elem': templateRows}}
        ]);

        // Refresh the page while a conversation is generating - rendered again only if it changed
        if (conversations.some(({generating}) => generating)) {
            this.state = JSON.stringify(conversationsResponse);
            this.later(() => this.refresh(), refreshMs);
        }
    }


    async refresh() {
        const response = await this.app.get('getConversations');
        if (this.closed) {
            return;
        }
        if (response !== null && JSON.stringify(response) === this.state) {
            this.later(() => this.refresh(), refreshMs);
        } else {
            await this.render(response);
        }
    }


    async addTemplate() {
        const response = await this.app.post('createTemplate', {'title': 'New template', 'prompts': ['New prompt']});
        if (response !== null) {
            await this.app.go(argsURL(this.args, {'view': 'template', 'id': response.id}));
        }
    }


    async moveConversation(id, down) {
        await this.app.post('moveConversation', {id, down});
        await this.app.render(true);
    }


    async deleteConversation(id) {
        await this.app.post('deleteConversation', {id});
        await this.app.go(argsURL(this.args));
    }


    async moveTemplate(id, down) {
        await this.app.post('moveTemplate', {id, down});
        await this.app.render(true);
    }


    async deleteTemplate(id) {
        await this.app.post('deleteTemplate', {id});
        await this.app.go(argsURL(this.args));
    }


    runTemplate(id) {
        return runTemplate(this.app, id);
    }


    // The voice actions - on the numbered conversations and templates (the numbers shown), and adding a template
    voiceActions() {
        const {app} = this;
        const {voice} = app;
        const item = (listName, name, fn) => async ({number}) => {
            const found = (await app.get('getConversations'))?.[listName][number - 1];
            return found !== undefined ? fn(found) : voice.reply('noItem', {'item': name, number});
        };
        const conversation = (fn) => item('conversations', 'conversation', fn);
        const template = (fn) => item('templates', 'template', fn);

        // After a change, the page is rendered again
        const changed = async (api, body, said) => {
            await app.post(api, body);
            await app.render(true);
            return voice.reply(said);
        };
        const deleted = (api, question) => async ({id}) => (
            await voice.askYesNo(voice.reply(question)) === 'yes' ? changed(api, {id}, 'deleted') : voice.reply('notDeleted')
        );
        return {
            'openConversation': conversation(({id, generating}) => {
                app.go(argsURL({}, {'view': 'chat', id}, {'explicit': true, 'anchor': generating ? 'chat-bottom' : null}));
                return null;
            }),
            'deleteConversation': conversation(deleted('deleteConversation', 'deleteConversation')),
            'moveConversationUp': conversation(({id}) => changed('moveConversation', {id, 'down': false}, 'okay')),
            'moveConversationDown': conversation(({id}) => changed('moveConversation', {id, 'down': true}, 'okay')),
            'runTemplate': template(async ({id}) => (await runTemplate(app, id) ? null : voice.reply('notStarted'))),
            'editTemplate': template(({id}) => {
                app.go(argsURL({}, {'view': 'template', id}, {'explicit': true}));
                return null;
            }),
            'deleteTemplate': template(deleted('deleteTemplate', 'deleteTemplate')),
            'addTemplate': async () => {
                const response = await app.post('createTemplate', {'title': 'New template', 'prompts': ['New prompt']});
                if (response === null) {
                    return voice.reply('notAdded');
                }
                app.go(argsURL({}, {'view': 'template', 'id': response.id}, {'explicit': true}));
                return voice.reply('templateAdded');
            }
        };
    }
}


/**
 * Run a template - its variables page, if it has variables; otherwise, start its conversation and go to it
 *
 * @param {Object} app - The application
 * @param {string} id - The template ID
 * @returns {Promise<boolean>} False if the template isn't found or its conversation couldn't start
 */
export async function runTemplate(app, id) {
    const template = await app.get('getTemplate', {id});
    if (template === null) {
        return false;
    }
    if (template.variables) {
        await app.go(argsURL(app.page.args, {'view': 'variables', id}));
        return true;
    }
    const response = await app.post('startTemplate', {id});
    if (response === null) {
        return false;
    }
    await app.go(argsURL(app.page.args, {'view': 'chat', 'id': response.id}, {'anchor': 'chat-bottom'}));
    return true;
}
