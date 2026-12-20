// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/template */

import {Page, argsURL, buttonElements, groupSeparator, linkElements, linkSpace, textElements} from './util.js';


// The template editor's input element IDs
const inputId = 'ollama-chat-template-input';
const input2Id = 'ollama-chat-template-input2';

// A template variable's input element ID
const variableId = (name) => `variable-${name}`;


/**
 * The template variables page - the template's variable values, to start a conversation from it
 *
 * @extends module:lib/util~Page
 */
export class VariablesPage extends Page {
    constructor(app, args) {
        super(app, args);
        this.voiceContext = 'startPages';
        this.template = null;
    }


    async render() {
        const {app, args} = this;
        const template = await app.get('getTemplate', {'id': args.id});
        if (this.closed) {
            return;
        }
        if (template === null) {
            app.errorPage('Unknown template ID');
            return;
        }
        this.template = template;

        // Render the page
        const title = `Variables - ${template.title}`;
        const variables = template.variables ?? [];
        app.setTitle(title);
        app.show([
            {'html': 'p', 'elem': linkElements('Back', '#')},
            {'html': 'h1', 'elem': {'text': title}},
            variables.map(({name, label}, ixVariable) => [
                {'html': 'p', 'elem': {'html': 'b', 'elem': {'text': label}}},
                {'html': 'p', 'elem': textElements(variableId(name), '', ixVariable === variables.length - 1 ? () => this.start() : null)}
            ]),
            {'html': 'p', 'elem': buttonElements('Start Conversation', () => this.start())}
        ]);
        if (variables.length > 0) {
            app.focus(variableId(variables[0].name));
        }
    }


    /**
     * Start the conversation, with the variable values
     */
    async start() {
        const {app, args, template} = this;
        const variables = Object.fromEntries((template.variables ?? []).map(({name}) => [name, app.inputValue(variableId(name))]));
        const response = await app.post('startTemplate', {'id': args.id, variables});
        if (response !== null) {
            await app.go(argsURL(args, {'view': 'chat', 'id': response.id}));
        }
    }


    dictationInput() {
        const variables = this.template?.variables ?? [];
        const {document} = this.app.window;
        const inputs = variables.map(({name}) => document.getElementById(variableId(name)));
        return inputs.find((element) => element.value.trim() === '') ?? inputs.at(-1) ?? null;
    }


    // "Send it", and "start conversation" - the button's label - start the template's conversation
    voiceActions() {
        const start = () => this.start().then(() => null);
        return {'submit': start, 'chat': start};
    }
}


/**
 * The template editor page - its title, name, variables, and prompts
 *
 * @extends module:lib/util~Page
 */
export class TemplatePage extends Page {
    constructor(app, args) {
        super(app, args);
        this.voiceContext = 'templatePage';
        this.template = null;
    }


    async render() {
        const {app, args} = this;
        const {action, actionID} = args;
        const template = await app.get('getTemplate', {'id': args.id});
        if (this.closed) {
            return;
        }
        if (template === null) {
            app.errorPage('Unknown template ID');
            return;
        }
        this.template = template;

        // An item editor's buttons - Cancel, Update, and the others
        const cancelURL = argsURL(args);
        const editButtons = (updateFn, more = []) => ({'html': 'p', 'elem': [
            linkElements('Cancel', cancelURL),
            groupSeparator,
            buttonElements('Update', updateFn),
            more.map(([text, fn]) => [linkSpace, buttonElements(text, fn)])
        ]});
        const editLink = (values) => ({'html': 'p', 'elem': linkElements('Edit', argsURL(args, values))});

        // The title
        const {title, name} = template;
        const titleElements = action === 'title'
            ? [
                {'html': 'p', 'elem': textElements(inputId, title, () => this.update(() => this.setInput('title')))},
                editButtons(() => this.update(() => this.setInput('title')))
            ]
            : editLink({'action': 'title'});

        // The name
        const nameElements = action === 'name'
            ? [
                {'html': 'p', 'elem': textElements(inputId, name ?? '', () => this.update(() => this.setInput('name')))},
                editButtons(() => this.update(() => this.setInput('name')), [['Remove', () => this.update(() => {
                    delete this.template.name;
                    return true;
                })]])
            ]
            : [
                {'html': 'p', 'elem': name !== undefined
                    ? [{'html': 'strong', 'elem': {'text': 'Name:'}}, {'text': ` ${name}`}]
                    : {'text': 'The template is unnamed'}},
                editLink({'action': 'name'})
            ];

        // The variables
        const variables = template.variables ?? [];
        const variablesElements = variables.length === 0
            ? {'html': 'p', 'elem': {'text': 'The template has no variables.'}}
            : variables.map((variable, ixVariable) => [
                {'html': 'h3', 'elem': {'text': `Variable #${ixVariable + 1}`}},
                action === 'variable' && actionID === String(ixVariable)
                    ? [
                        {'html': 'p', 'elem': {'html': 'b', 'elem': {'text': 'Name:'}}},
                        {'html': 'p', 'elem': textElements(inputId, variable.name, () => this.updateVariable(ixVariable))},
                        {'html': 'p', 'elem': {'html': 'b', 'elem': {'text': 'Label:'}}},
                        {'html': 'p', 'elem': textElements(input2Id, variable.label, () => this.updateVariable(ixVariable))},
                        editButtons(() => this.updateVariable(ixVariable), [
                            ['Remove', () => this.removeItem('variable', ixVariable)],
                            ['Up', () => this.moveItem('variable', ixVariable, false)],
                            ['Down', () => this.moveItem('variable', ixVariable, true)]
                        ])
                    ]
                    : [
                        {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Name:'}}, {'text': ` ${variable.name}`}]},
                        {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Label:'}}, {'text': ` ${variable.label}`}]},
                        editLink({'action': 'variable', 'actionID': String(ixVariable)})
                    ]
            ]);

        // The prompts
        const {prompts} = template;
        const promptsElements = prompts.length === 0
            ? {'html': 'p', 'elem': {'text': 'The template has no prompts.'}}
            : prompts.map((prompt, ixPrompt) => [
                {'html': 'h3', 'elem': {'text': `Prompt #${ixPrompt + 1}`}},
                action === 'prompt' && actionID === String(ixPrompt)
                    ? [
                        {'html': 'p', 'elem': {
                            'html': 'textarea', 'attr': {'autocomplete': 'off', 'id': inputId, 'rows': '8', 'class': 'template-prompt'},
                            'elem': {'text': prompt}
                        }},
                        editButtons(() => this.updatePrompt(ixPrompt), [
                            ['Remove', () => this.removeItem('prompt', ixPrompt)],
                            ['Up', () => this.moveItem('prompt', ixPrompt, false)],
                            ['Down', () => this.moveItem('prompt', ixPrompt, true)]
                        ])
                    ]
                    : [
                        {'html': 'p', 'attr': {'style': 'white-space: pre-wrap;'}, 'elem': {'text': prompt}},
                        editLink({'action': 'prompt', 'actionID': String(ixPrompt)})
                    ]
            ]);

        // Render the page
        app.setTitle(title);
        app.show([
            {'html': 'p', 'elem': linkElements('Back', '#')},
            {'html': 'h1', 'elem': {'text': title}},
            titleElements,
            {'html': 'h2', 'elem': {'text': 'Template Name'}},
            nameElements,
            {'html': 'h2', 'elem': {'text': 'Variables'}},
            {'html': 'p', 'elem': [
                {'text': 'Variables are used within the template title and prompts like so: '},
                {'html': 'code', 'elem': {'text': '{{variableName}}'}}
            ]},
            variablesElements,
            {'html': 'p', 'elem': buttonElements('Add', () => this.addItem('variable'))},
            {'html': 'h2', 'elem': {'text': 'Prompts'}},
            promptsElements,
            {'html': 'p', 'elem': buttonElements('Add', () => this.addItem('prompt'))}
        ]);
        if (action !== null && action !== undefined) {
            app.focus(inputId);
        }
    }


    // Update the template, if the change function returns true, then go to the editor (with an item's editor open)
    async update(changeFn, values = null) {
        if (changeFn()) {
            await this.app.post('updateTemplate', this.template);
        }
        await this.app.go(argsURL(this.args, values));
    }


    // Set a template member from the input, if it isn't empty
    setInput(member) {
        const value = this.app.inputValue(inputId);
        if (value !== '') {
            this.template[member] = value;
        }
        return value !== '';
    }


    updateVariable(ixVariable) {
        return this.update(() => {
            const variable = this.template.variables[ixVariable];
            const varName = this.app.inputValue(inputId);
            const varLabel = this.app.inputValue(input2Id);
            if (varName !== '') {
                variable.name = varName;
            }
            if (varLabel !== '') {
                variable.label = varLabel;
            }
            return varName !== '' || varLabel !== '';
        });
    }


    updatePrompt(ixPrompt) {
        return this.update(() => {
            const prompt = this.app.inputValue(inputId);
            if (prompt !== '') {
                this.template.prompts[ixPrompt] = prompt;
            }
            return prompt !== '';
        });
    }


    // A template's items - its variables or prompts
    items(item) {
        const {template} = this;
        if (item === 'variable') {
            template.variables ??= [];
            return template.variables;
        }
        return template.prompts;
    }


    // Add a variable or prompt, and edit it
    addItem(item) {
        const items = this.items(item);
        items.push(item === 'variable' ? {'name': 'NewVariable', 'label': 'New Variable'} : 'New prompt');
        return this.update(() => true, {'action': item, 'actionID': String(items.length - 1)});
    }


    // Remove a variable or prompt
    removeItem(item, index) {
        return this.update(() => {
            const items = this.items(item);
            items.splice(index, 1);
            if (item === 'variable' && items.length === 0) {
                delete this.template.variables;
            }
            return true;
        });
    }


    // Move a variable or prompt up or down, and edit it
    async moveItem(item, index, down) {
        const items = this.items(item);
        const indexNew = index + (down ? 1 : -1);
        if (indexNew < 0 || indexNew >= items.length) {
            return;
        }
        [items[index], items[indexNew]] = [items[indexNew], items[index]];
        await this.update(() => true, {'action': item, 'actionID': String(indexNew)});
    }


    dictationInput() {
        return this.app.window.document.getElementById(inputId);
    }


    voiceActions() {
        const {app, args} = this;
        const {voice} = app;
        const {action, actionID} = args;
        const edit = (values) => {
            app.go(argsURL(args, values));
            return null;
        };
        const numbered = (item, fn) => ({number}) => (
            number <= this.items(item).length ? fn(number - 1) : voice.reply('noItem', {item, number})
        );
        return {
            'submit': () => {
                // Update the item being edited
                const updates = {
                    'title': () => this.update(() => this.setInput('title')),
                    'name': () => this.update(() => this.setInput('name')),
                    'variable': () => this.updateVariable(Number(actionID)),
                    'prompt': () => this.updatePrompt(Number(actionID))
                };
                return action in updates ? updates[action]().then(() => voice.reply('saved')) : voice.reply('nothingToSave');
            },
            'cancel': () => (action !== null && action !== undefined ? edit({}) : voice.reply('nothingToCancel')),
            'editTitle': () => edit({'action': 'title'}),
            'editName': () => edit({'action': 'name'}),
            'addVariable': () => this.addItem('variable').then(() => null),
            'addPrompt': () => this.addItem('prompt').then(() => null),
            'editVariable': numbered('variable', (index) => edit({'action': 'variable', 'actionID': String(index)})),
            'editPrompt': numbered('prompt', (index) => edit({'action': 'prompt', 'actionID': String(index)})),
            'removeVariable': numbered('variable', (index) => this.removeItem('variable', index).then(() => voice.reply('removed'))),
            'removePrompt': numbered('prompt', (index) => this.removeItem('prompt', index).then(() => voice.reply('removed')))
        };
    }
}
