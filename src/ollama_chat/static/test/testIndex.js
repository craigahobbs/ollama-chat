// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {IndexPage, runTemplate} from '../lib/index.js';
import {clickText, navigate, pageText, runTimers, settle, testApp, testWindow} from './harness.js';
import assert from 'node:assert/strict';
import test from 'node:test';


// The conversations response
function conversationsResponse(generating = false) {
    return {
        'model': 'llm',
        'conversations': [
            {'id': 'c1', 'model': 'llm', 'title': 'First', 'generating': false},
            {'id': 'c2', 'model': 'other', 'title': 'Second', 'generating': generating}
        ],
        'templates': [
            {'id': 't1', 'title': 'Template One'},
            {'id': 't2', 'title': 'Template Two'}
        ]
    };
}


// The back-end's responses for the index page
function indexAPI(generating = false) {
    return {
        'getConversations': conversationsResponse(generating),
        'createTemplate': {'id': 't9'},
        'moveConversation': {},
        'deleteConversation': {},
        'moveTemplate': {},
        'deleteTemplate': {},
        'getTemplate': ({id}) => (id === 't1'
            ? {id, 'title': 'Template One', 'prompts': ['Hi'], 'variables': [{'name': 'x', 'label': 'X'}]}
            : {id, 'title': 'Template Two', 'prompts': ['Hi']}),
        'startTemplate': {'id': 'c9'},
        'getConversation': null
    };
}


// The page's link hrefs, by text
function links(win) {
    return [...win.window.document.querySelectorAll('main a[href]')].map((link) => [link.textContent, link.getAttribute('href')]);
}


// Click a link button that navigates, and wait for the page to render
async function clickNavigate(win, text) {
    const changed = new Promise((resolve) => {
        win.window.addEventListener('hashchange', resolve, {'once': true});
    });
    await clickText(win, text);
    await changed;
    await settle();
}


// The API calls, but the gets of the conversations
function posts(win) {
    return win.calls.filter(([name]) => name !== 'getConversations');
}


test('index page', async () => {
    const win = testWindow(indexAPI());
    const app = await testApp(win);
    assert.ok(app.page instanceof IndexPage);
    assert.equal(app.page.voiceContext, 'homePage');
    assert.equal(win.window.document.title, 'Ollama Chat');
    assert.equal(
        pageText(win),
        'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add Template' +
            'Conversations1.FirstllmSelect2.SecondotherSelect' +
            'Templates1.Template OneSelect2.Template TwoSelect'
    );
    assert.deepEqual(links(win), [
        ['Select Model', '#view=models'],
        ['Start Conversation', '#view=chat'],
        ['First', '#id=c1&view=chat'],
        ['Select', '#action=conversation&actionID=c1'],
        ['Second', '#id=c2&view=chat'],
        ['Select', '#action=conversation&actionID=c2'],
        ['Select', '#action=template&actionID=t1'],
        ['Select', '#action=template&actionID=t2']
    ]);
    assert.deepEqual([...win.window.document.querySelectorAll('main .voice-number')].map((element) => element.textContent), [
        '1.', '2.', '1.', '2.'
    ]);
    assert.equal(win.timers.size, 0);
});


test('index page, no model', async () => {
    const win = testWindow({'getConversations': {'conversations': [], 'templates': []}});
    await testApp(win);
    assert.equal(pageText(win), 'Ollama ChatWelcome to Ollama Chat! Please select a model to begin.Select Model');
    assert.deepEqual(links(win), [['Select Model', '#view=models']]);
});


test('index page, no conversations or templates', async () => {
    const win = testWindow({'getConversations': {'model': 'llm', 'conversations': [], 'templates': []}});
    await testApp(win);
    assert.equal(
        pageText(win),
        'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add TemplateConversations No conversationsTemplates No templates'
    );
});


test('index page, error', async () => {
    const win = testWindow({'getConversations': null});
    await testApp(win);
    assert.equal(pageText(win), 'BackOllama ChatERROR: Failed to get conversations');
});


test('index page, the page is left as it renders', async () => {
    const win = testWindow(indexAPI());
    const app = await testApp(win);
    const page = new IndexPage(app, app.page.args);
    app.show(null);
    const rendering = page.render();
    page.close();
    await rendering;
    assert.equal(pageText(win), '');
});


test('index page, select a conversation', async () => {
    const win = testWindow(indexAPI(), '#action=conversation&actionID=c1');
    const app = await testApp(win);
    assert.equal(
        pageText(win),
        'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add Template' +
            'Conversations1.FirstllmCancel | Up Down Delete2.SecondotherSelect' +
            'Templates1.Template OneSelect2.Template TwoSelect'
    );
    assert.deepEqual(links(win).slice(2, 4), [['First', '#id=c1&view=chat'], ['Cancel', '#']]);

    // Move it up and down - the page renders again
    await clickText(win, 'Up');
    assert.deepEqual(posts(win), [['moveConversation', {'id': 'c1', 'down': false}, 'POST']]);
    assert.equal(win.calls.length, 3);
    await clickText(win, 'Down');
    assert.deepEqual(posts(win).at(-1), ['moveConversation', {'id': 'c1', 'down': true}, 'POST']);
    assert.equal(win.calls.length, 5);
    assert.equal(win.window.location.hash, '#action=conversation&actionID=c1');

    // Delete it - the selection is gone
    await clickNavigate(win, 'Delete');
    assert.deepEqual(posts(win).at(-1), ['deleteConversation', {'id': 'c1'}, 'POST']);
    assert.equal(win.window.location.hash, '');
    assert.equal(app.page.args.action, undefined);
    assert.match(pageText(win), /1\.FirstllmSelect/);
});


test('index page, select a template', async () => {
    const win = testWindow(indexAPI(), '#action=template&actionID=t2');
    const app = await testApp(win);
    assert.equal(
        pageText(win),
        'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add Template' +
            'Conversations1.FirstllmSelect2.SecondotherSelect' +
            'Templates1.Template OneSelect2.Template TwoCancel | Up Down Edit Delete'
    );
    assert.deepEqual(links(win).slice(-2), [['Cancel', '#'], ['Edit', '#id=t2&view=template']]);

    // Move it up and down
    await clickText(win, 'Up');
    assert.deepEqual(posts(win), [['moveTemplate', {'id': 't2', 'down': false}, 'POST']]);
    await clickText(win, 'Down');
    assert.deepEqual(posts(win).at(-1), ['moveTemplate', {'id': 't2', 'down': true}, 'POST']);
    assert.equal(win.calls.filter(([name]) => name === 'getConversations').length, 3);

    // Delete it
    await clickNavigate(win, 'Delete');
    assert.deepEqual(posts(win).at(-1), ['deleteTemplate', {'id': 't2'}, 'POST']);
    assert.equal(win.window.location.hash, '');
    assert.equal(app.page.args.action, undefined);
});


test('index page, add a template', async () => {
    const win = testWindow({...indexAPI(), 'getTemplate': null});
    const app = await testApp(win);
    await clickNavigate(win, 'Add Template');
    assert.deepEqual(posts(win), [
        ['createTemplate', {'title': 'New template', 'prompts': ['New prompt']}, 'POST'],
        ['getTemplate', {'id': 't9'}, 'GET']
    ]);
    assert.equal(win.window.location.hash, '#id=t9&view=template');
    assert.equal(app.page.voiceContext, 'templatePage');
});


test('index page, add a template fails', async () => {
    const win = testWindow({...indexAPI(), 'createTemplate': null});
    const app = await testApp(win);
    const {page} = app;
    await clickText(win, 'Add Template');
    assert.equal(win.window.location.hash, '');
    assert.equal(app.page, page);
});


test('index page, run a template with variables', async () => {
    const win = testWindow({...indexAPI()});
    const app = await testApp(win);
    await clickNavigate(win, 'Template One');
    assert.deepEqual(posts(win).slice(0, 1), [['getTemplate', {'id': 't1'}, 'GET']]);
    assert.equal(win.window.location.hash, '#id=t1&view=variables');
    assert.equal(app.page.voiceContext, 'startPages');
});


test('index page, run a template without variables', async () => {
    const win = testWindow({...indexAPI()});
    const app = await testApp(win);
    await clickNavigate(win, 'Template Two');
    assert.deepEqual(posts(win).slice(0, 2), [
        ['getTemplate', {'id': 't2'}, 'GET'],
        ['startTemplate', {'id': 't2'}, 'POST']
    ]);
    assert.equal(win.window.location.hash, '#id=c9&view=chat&chat-bottom');
    assert.equal(app.page.voiceContext, 'chatPage');
});


test('runTemplate', async () => {
    const win = testWindow({...indexAPI(), 'getTemplate': ({id}) => (id === 't2' ? {id, 'title': 'Two', 'prompts': ['Hi']} : null)});
    const app = await testApp(win);

    // An unknown template
    assert.equal(await runTemplate(app, 't0'), false);

    // A template whose conversation doesn't start
    win.api.startTemplate = null;
    assert.equal(await runTemplate(app, 't2'), false);
    assert.equal(win.window.location.hash, '');

    // A template that starts
    win.api.startTemplate = {'id': 'c9'};
    const changed = new Promise((resolve) => {
        win.window.addEventListener('hashchange', resolve, {'once': true});
    });
    assert.equal(await app.page.runTemplate('t2'), true);
    await changed;
    assert.equal(win.window.location.hash, '#id=c9&view=chat&chat-bottom');
    assert.deepEqual(posts(win).slice(0, 4), [
        ['getTemplate', {'id': 't0'}, 'GET'],
        ['getTemplate', {'id': 't2'}, 'GET'],
        ['startTemplate', {'id': 't2'}, 'POST'],
        ['getTemplate', {'id': 't2'}, 'GET']
    ]);
});


test('index page, generating', async () => {
    const win = testWindow(indexAPI(true));
    const app = await testApp(win);
    const {page} = app;
    assert.equal(
        pageText(win),
        'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add Template' +
            'Conversations1.FirstllmSelect2.SecondotherGenerating...' +
            'Templates1.Template OneSelect2.Template TwoSelect'
    );
    assert.deepEqual(links(win).slice(2, 5), [
        ['First', '#id=c1&view=chat'],
        ['Select', '#action=conversation&actionID=c1'],
        ['Second', '#id=c2&view=chat&chat-bottom']
    ]);

    // Unchanged, the page isn't rendered again - it refreshes again
    const main = win.window.document.querySelector('main');
    const firstChild = main.firstElementChild;
    assert.deepEqual(await runTimers(win), [2000]);
    assert.equal(main.firstElementChild, firstChild);
    assert.equal(win.calls.length, 2);
    assert.equal(win.timers.size, 1);

    // Changed, the page renders again - done generating, it stops refreshing
    win.api.getConversations = conversationsResponse();
    assert.deepEqual(await runTimers(win), [2000]);
    assert.notEqual(main.firstElementChild, firstChild);
    assert.match(pageText(win), /2\.SecondotherSelect/);
    assert.equal(win.calls.length, 3);
    assert.equal(win.timers.size, 0);
    assert.equal(app.page, page);
});


test('index page, generating, the refresh fails', async () => {
    const win = testWindow(indexAPI(true));
    await testApp(win);
    win.api.getConversations = null;
    await runTimers(win);
    assert.equal(pageText(win), 'BackOllama ChatERROR: Failed to get conversations');
    assert.equal(win.timers.size, 0);
});


test('index page, generating, the page is left as it refreshes', async () => {
    const win = testWindow(indexAPI(true));
    const app = await testApp(win);
    const {page} = app;
    win.api.getConversations = conversationsResponse();
    const refreshing = page.refresh();
    page.close();
    await refreshing;
    assert.match(pageText(win), /Generating\.\.\./);
    assert.equal(win.timers.size, 0);

    // Leaving the page stops its refresh
    await navigate(win, '#view=chat');
    assert.equal(win.calls.filter(([name]) => name === 'getConversations').length, 2);
});
