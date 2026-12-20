// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {clickText, deferred, hashChange, navigate, posts, settle, testApp, testWindow} from './harness.js';
import assert from 'node:assert/strict';
import test from 'node:test';


// The template editor's input element IDs
const inputId = 'ollama-chat-template-input';
const input2Id = 'ollama-chat-template-input2';

// The index page's response, with no model
const conversationsEmpty = {'conversations': [], 'templates': []};


// The block elements - their text is apart from the text around them
const blockTags = new Set(['H1', 'H2', 'H3', 'P']);


// A node's text - its block elements' text apart
function nodeText(node) {
    if (node.nodeType === node.TEXT_NODE) {
        return node.data;
    }
    const text = [...node.childNodes].map(nodeText).join('');
    return blockTags.has(node.tagName) ? ` ${text} ` : text;
}


// The page's text, its whitespace collapsed
function mainText(win) {
    return nodeText(win.window.document.querySelector('main')).replace(/\s+/g, ' ').trim();
}


// The URLs of the links with a text
function linkHrefs(win, text) {
    const links = [...win.window.document.querySelectorAll('a[href]')].filter((link) => link.textContent === text);
    return links.map((link) => link.getAttribute('href'));
}


// Set an input's value
function setValue(win, id, value) {
    win.window.document.getElementById(id).value = value;
}


// Press a key in an input (on its key up), and wait for what it starts to settle
async function pressKey(win, id, key) {
    win.window.document.getElementById(id).dispatchEvent(new win.window.KeyboardEvent('keyup', {key}));
    await settle();
}


// The focused element's ID
function focusedId(win) {
    return win.window.document.activeElement.id;
}


// A template - a new copy each time (the editor changes its copy)
function haiku() {
    return {
        'id': 't1',
        'title': 'Haiku',
        'name': 'haiku',
        'prompts': ['Write a haiku about {{topic}}', 'Make it {{style}}'],
        'variables': [{'name': 'topic', 'label': 'Topic'}, {'name': 'style', 'label': 'Style'}]
    };
}


test('variables page', async () => {
    const win = testWindow({'getTemplate': haiku, 'startTemplate': {'id': 'c1'}, 'getConversation': null}, '#id=t1&view=variables');
    const app = await testApp(win);
    assert.deepEqual(win.calls, [['getTemplate', {'id': 't1'}, 'GET']]);
    assert.equal(win.window.document.title, 'Variables - Haiku');
    assert.equal(mainText(win), 'Back Variables - Haiku Topic Style Start Conversation');
    assert.equal(focusedId(win), 'variable-topic');
    assert.equal(app.page.voiceContext, 'startPages');

    // Dictation goes into the first empty variable - or the last
    assert.equal(app.page.dictationInput().id, 'variable-topic');
    setValue(win, 'variable-topic', ' cats ');
    assert.equal(app.page.dictationInput().id, 'variable-style');
    setValue(win, 'variable-style', 'funny');
    assert.equal(app.page.dictationInput().id, 'variable-style');

    // Enter in the first variable does nothing
    await pressKey(win, 'variable-topic', 'Enter');
    assert.deepEqual(posts(win), []);

    // Start the conversation - its page is shown
    const changed = hashChange(win);
    await clickText(win, 'Start Conversation');
    await changed;
    assert.deepEqual(posts(win), [['startTemplate', {'id': 't1', 'variables': {'topic': 'cats', 'style': 'funny'}}]]);
    assert.equal(win.window.location.hash, '#id=c1&view=chat');
});


test('variables page, enter starts the conversation', async () => {
    const win = testWindow({'getTemplate': haiku, 'startTemplate': null}, '#id=t1&view=variables');
    const app = await testApp(win);
    setValue(win, 'variable-style', 'sad');

    // Enter in the last variable starts the conversation - it fails, and the page stays
    await pressKey(win, 'variable-style', 'Enter');
    assert.deepEqual(posts(win), [['startTemplate', {'id': 't1', 'variables': {'topic': '', 'style': 'sad'}}]]);
    assert.equal(win.window.location.hash, '#id=t1&view=variables');

    // Submit by voice - "send it", or "start conversation"
    assert.equal(await app.page.voiceActions().submit(), null);
    assert.equal(posts(win).length, 2);
    assert.equal(await app.page.voiceActions().chat(), null);
    assert.equal(posts(win).length, 3);
    assert.equal(win.window.location.hash, '#id=t1&view=variables');
});


test('variables page, no variables', async () => {
    const win = testWindow(
        {'getTemplate': {'id': 't2', 'title': 'Plain', 'prompts': ['Hello']}, 'startTemplate': {'id': 'c2'}, 'getConversation': null},
        '#id=t2&view=variables'
    );
    const app = await testApp(win);
    assert.equal(mainText(win), 'Back Variables - Plain Start Conversation');
    assert.equal(focusedId(win), '');
    assert.equal(app.page.dictationInput(), null);

    const changed = hashChange(win);
    await clickText(win, 'Start Conversation');
    await changed;
    assert.deepEqual(posts(win), [['startTemplate', {'id': 't2', 'variables': {}}]]);
    assert.equal(win.window.location.hash, '#id=c2&view=chat');
});


test('variables page, unknown template', async () => {
    const win = testWindow({'getTemplate': null}, '#id=t9&view=variables');
    const app = await testApp(win);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Unknown template ID');
    assert.equal(app.page.dictationInput(), null);
});


test('template pages, left before the template arrives', async () => {
    const template = deferred();
    const win = testWindow({'getTemplate': () => template.promise, 'getConversations': conversationsEmpty});
    await testApp(win);
    await navigate(win, '#id=t1&view=variables');
    await navigate(win, '#');
    await navigate(win, '#id=t1&view=template');
    await navigate(win, '#');
    template.resolve(haiku());
    await settle();
    assert.match(mainText(win), /^Ollama Chat Welcome/);
});


test('template editor', async () => {
    const win = testWindow({'getTemplate': haiku}, '#id=t1&view=template');
    const app = await testApp(win);
    assert.equal(win.window.document.title, 'Haiku');
    assert.equal(app.page.voiceContext, 'templatePage');
    assert.equal(mainText(win), [
        'Back Haiku Edit',
        'Template Name Name: haiku Edit',
        'Variables Variables are used within the template title and prompts like so: {{variableName}}',
        'Variable #1 Name: topic Label: Topic Edit',
        'Variable #2 Name: style Label: Style Edit Add',
        'Prompts Prompt #1 Write a haiku about {{topic}} Edit Prompt #2 Make it {{style}} Edit Add'
    ].join(' '));
    assert.deepEqual(linkHrefs(win, 'Edit'), [
        '#action=title&id=t1&view=template',
        '#action=name&id=t1&view=template',
        '#action=variable&actionID=0&id=t1&view=template',
        '#action=variable&actionID=1&id=t1&view=template',
        '#action=prompt&actionID=0&id=t1&view=template',
        '#action=prompt&actionID=1&id=t1&view=template'
    ]);
    assert.equal(focusedId(win), '');
    assert.equal(app.page.dictationInput(), null);
});


test('template editor, title', async () => {
    const win = testWindow({'getTemplate': haiku, 'updateTemplate': {}}, '#action=title&id=t1&view=template');
    const app = await testApp(win);
    assert.match(mainText(win), /^Back Haiku Cancel \| Update Template Name/);
    assert.deepEqual(linkHrefs(win, 'Cancel'), ['#id=t1&view=template']);
    const input = win.window.document.getElementById(inputId);
    assert.equal(input.value, 'Haiku');
    assert.equal(focusedId(win), inputId);
    assert.equal(input.selectionStart, 5);
    assert.equal(app.page.dictationInput(), input);

    // Update it
    setValue(win, inputId, ' New Haiku ');
    let changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.deepEqual(posts(win), [['updateTemplate', {...haiku(), 'title': 'New Haiku'}]]);
    assert.equal(win.window.location.hash, '#id=t1&view=template');

    // Update it with nothing - it's not changed
    await navigate(win, '#action=title&id=t1&view=template');
    setValue(win, inputId, ' ');
    changed = hashChange(win);
    await pressKey(win, inputId, 'Enter');
    await changed;
    assert.equal(posts(win).length, 1);
    assert.equal(win.window.location.hash, '#id=t1&view=template');
});


test('template editor, name', async () => {
    let template = haiku();
    const win = testWindow({'getTemplate': () => structuredClone(template), 'updateTemplate': {}}, '#action=name&id=t1&view=template');
    await testApp(win);
    assert.match(mainText(win), / Template Name Cancel \| Update Remove Variables /);
    assert.equal(win.window.document.getElementById(inputId).value, 'haiku');

    // Update it (with enter)
    setValue(win, inputId, 'poem');
    let changed = hashChange(win);
    await pressKey(win, inputId, 'Enter');
    await changed;
    assert.deepEqual(posts(win), [['updateTemplate', {...haiku(), 'name': 'poem'}]]);

    // Update it (with its button)
    await navigate(win, '#action=name&id=t1&view=template');
    setValue(win, inputId, 'verse');
    changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.deepEqual(posts(win).at(-1), ['updateTemplate', {...haiku(), 'name': 'verse'}]);

    // Remove it
    template = haiku();
    await navigate(win, '#action=name&id=t1&view=template');
    changed = hashChange(win);
    await clickText(win, 'Remove');
    await changed;
    const {name, ...unnamed} = haiku();
    assert.equal(name, 'haiku');
    assert.deepEqual(posts(win).at(-1), ['updateTemplate', unnamed]);

    // An unnamed template
    template = unnamed;
    await navigate(win, '#action=title&id=t1&view=template');
    await navigate(win, '#id=t1&view=template');
    assert.match(mainText(win), / Template Name The template is unnamed Edit Variables /);
    await navigate(win, '#action=name&id=t1&view=template');
    assert.equal(win.window.document.getElementById(inputId).value, '');
});


test('template editor, variables', async () => {
    let template = haiku();
    const win = testWindow(
        {'getTemplate': () => structuredClone(template), 'updateTemplate': {}}, '#action=variable&actionID=0&id=t1&view=template'
    );
    await testApp(win);
    assert.match(mainText(win), / Variable #1 Name: Label: Cancel \| Update Remove Up Down Variable #2 Name: style /);
    assert.equal(win.window.document.getElementById(inputId).value, 'topic');
    assert.equal(win.window.document.getElementById(input2Id).value, 'Topic');
    assert.equal(focusedId(win), inputId);

    // Update its name
    setValue(win, inputId, 'subject');
    setValue(win, input2Id, '');
    let changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].variables, [{'name': 'subject', 'label': 'Topic'}, {'name': 'style', 'label': 'Style'}]);

    // Update its label (with enter in the label)
    await navigate(win, '#action=variable&actionID=0&id=t1&view=template');
    setValue(win, inputId, '');
    setValue(win, input2Id, 'Subject');
    changed = hashChange(win);
    await pressKey(win, input2Id, 'Enter');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].variables, [{'name': 'topic', 'label': 'Subject'}, {'name': 'style', 'label': 'Style'}]);

    // Update it with nothing (with enter in the name) - it's not changed
    await navigate(win, '#action=variable&actionID=0&id=t1&view=template');
    setValue(win, inputId, '');
    setValue(win, input2Id, '');
    changed = hashChange(win);
    await pressKey(win, inputId, 'Enter');
    await changed;
    assert.equal(posts(win).length, 2);

    // Move the first up - it can't
    await navigate(win, '#action=variable&actionID=0&id=t1&view=template');
    await clickText(win, 'Up');
    assert.equal(posts(win).length, 2);
    assert.equal(win.window.location.hash, '#action=variable&actionID=0&id=t1&view=template');

    // Move it down - it's edited there
    changed = hashChange(win);
    await clickText(win, 'Down');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].variables, [{'name': 'style', 'label': 'Style'}, {'name': 'topic', 'label': 'Topic'}]);
    assert.equal(win.window.location.hash, '#action=variable&actionID=1&id=t1&view=template');

    // Remove it
    changed = hashChange(win);
    await clickText(win, 'Remove');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].variables, [{'name': 'topic', 'label': 'Topic'}]);
    assert.equal(win.window.location.hash, '#id=t1&view=template');

    // Remove the last variable - the template has none
    template = {...haiku(), 'variables': [{'name': 'topic', 'label': 'Topic'}]};
    await navigate(win, '#action=variable&actionID=0&id=t1&view=template');
    changed = hashChange(win);
    await clickText(win, 'Remove');
    await changed;
    assert.equal('variables' in posts(win).at(-1)[1], false);
});


test('template editor, prompts', async () => {
    const win = testWindow({'getTemplate': haiku, 'updateTemplate': {}}, '#action=prompt&actionID=1&id=t1&view=template');
    await testApp(win);
    assert.match(mainText(win), / Prompt #2 Make it \{\{style\}\} Cancel \| Update Remove Up Down Add$/);
    const textarea = win.window.document.getElementById(inputId);
    assert.equal(textarea.tagName, 'TEXTAREA');
    assert.equal(textarea.value, 'Make it {{style}}');

    // Update it
    setValue(win, inputId, 'Make it rhyme');
    let changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].prompts, ['Write a haiku about {{topic}}', 'Make it rhyme']);

    // Update it with nothing - it's not changed
    await navigate(win, '#action=prompt&actionID=1&id=t1&view=template');
    setValue(win, inputId, '');
    changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.equal(posts(win).length, 1);

    // Move the last down - it can't
    await navigate(win, '#action=prompt&actionID=1&id=t1&view=template');
    await clickText(win, 'Down');
    assert.equal(posts(win).length, 1);

    // Move it up - it's edited there
    changed = hashChange(win);
    await clickText(win, 'Up');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].prompts, ['Make it {{style}}', 'Write a haiku about {{topic}}']);
    assert.equal(win.window.location.hash, '#action=prompt&actionID=0&id=t1&view=template');

    // Remove it
    changed = hashChange(win);
    await clickText(win, 'Remove');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].prompts, ['Make it {{style}}']);
});


test('template editor, add variables and prompts', async () => {
    const win = testWindow(
        {'getTemplate': () => ({'id': 't2', 'title': 'Empty', 'prompts': []}), 'updateTemplate': {}},
        '#id=t2&view=template'
    );
    await testApp(win);
    assert.match(mainText(win), / The template has no variables\. Add Prompts The template has no prompts\. Add$/);

    // Add a variable - it's edited
    let changed = hashChange(win);
    await clickText(win, 'Add', 0);
    await changed;
    assert.deepEqual(posts(win), [
        ['updateTemplate', {
            'id': 't2', 'title': 'Empty', 'prompts': [], 'variables': [{'name': 'NewVariable', 'label': 'New Variable'}]
        }]
    ]);
    assert.equal(win.window.location.hash, '#action=variable&actionID=0&id=t2&view=template');

    // Add a prompt - it's edited
    changed = hashChange(win);
    await clickText(win, 'Add', 1);
    await changed;
    assert.deepEqual(posts(win).at(-1), ['updateTemplate', {'id': 't2', 'title': 'Empty', 'prompts': ['New prompt']}]);
    assert.equal(win.window.location.hash, '#action=prompt&actionID=0&id=t2&view=template');
});


test('template editor, unknown template', async () => {
    const win = testWindow({'getTemplate': null}, '#id=t9&view=template');
    await testApp(win);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Unknown template ID');
});


test('template editor, voice actions', async () => {
    const win = testWindow({'getTemplate': haiku, 'updateTemplate': {}}, '#id=t1&view=template');
    const app = await testApp(win);
    await app.voice.load();

    // An action that changes the page - what it says, and the page's location hash
    const check = async (id, values, hash, said = null) => {
        const changed = hashChange(win);
        assert.equal(await app.page.voiceActions()[id](values), said);
        await changed;
        assert.equal(win.window.location.hash, hash);
    };

    // Nothing to save or cancel, and numbers that aren't on the page
    let actions = app.page.voiceActions();
    assert.equal(actions.submit(), 'nothingToSave');
    assert.equal(actions.cancel(), 'nothingToCancel');
    assert.equal(actions.editVariable({'number': 3}), 'noItem item=variable number=3');
    assert.equal(actions.editPrompt({'number': 3}), 'noItem item=prompt number=3');
    assert.equal(actions.removeVariable({'number': 3}), 'noItem item=variable number=3');
    assert.equal(actions.removePrompt({'number': 3}), 'noItem item=prompt number=3');

    // Edit and save the title
    await check('editTitle', {}, '#action=title&id=t1&view=template');
    setValue(win, inputId, 'Poem');
    await check('submit', {}, '#id=t1&view=template', 'saved');
    assert.deepEqual(posts(win).at(-1), ['updateTemplate', {...haiku(), 'title': 'Poem'}]);

    // Edit and save the name
    await check('editName', {}, '#action=name&id=t1&view=template');
    setValue(win, inputId, 'poem');
    await check('submit', {}, '#id=t1&view=template', 'saved');
    assert.deepEqual(posts(win).at(-1), ['updateTemplate', {...haiku(), 'name': 'poem'}]);

    // Edit and save a variable
    await check('editVariable', {'number': 2}, '#action=variable&actionID=1&id=t1&view=template');
    setValue(win, input2Id, 'Tone');
    await check('submit', {}, '#id=t1&view=template', 'saved');
    assert.deepEqual(posts(win).at(-1)[1].variables[1], {'name': 'style', 'label': 'Tone'});

    // Edit and save a prompt
    await check('editPrompt', {'number': 1}, '#action=prompt&actionID=0&id=t1&view=template');
    setValue(win, inputId, 'Write a limerick');
    await check('submit', {}, '#id=t1&view=template', 'saved');
    assert.deepEqual(posts(win).at(-1)[1].prompts[0], 'Write a limerick');

    // Cancel an edit
    await check('editTitle', {}, '#action=title&id=t1&view=template');
    await check('cancel', {}, '#id=t1&view=template');

    // Add a variable and a prompt
    await check('addVariable', {}, '#action=variable&actionID=2&id=t1&view=template');
    await check('addPrompt', {}, '#action=prompt&actionID=2&id=t1&view=template');

    // Remove a variable and a prompt
    await check('removeVariable', {'number': 1}, '#id=t1&view=template', 'removed');
    assert.deepEqual(posts(win).at(-1)[1].variables, [{'name': 'style', 'label': 'Style'}]);
    await navigate(win, '#action=title&id=t1&view=template');
    actions = app.page.voiceActions();
    const changed = hashChange(win);
    assert.equal(await actions.removePrompt({'number': 2}), 'removed');
    await changed;
    assert.deepEqual(posts(win).at(-1)[1].prompts, ['Write a haiku about {{topic}}']);
});
