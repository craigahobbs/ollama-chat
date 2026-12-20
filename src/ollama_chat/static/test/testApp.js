// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {DownloadPage, ModelsPage} from '../lib/models.js';
import {FakePlayback, fakeModules, fakeSpeak, hashChange, navigate, pageText, settle, testApp, testWindow} from './harness.js';
import {OllamaChat, main} from '../lib/app.js';
import {ConversationPage} from '../lib/conversation.js';
import {IndexPage} from '../lib/index.js';
import {Page} from '../lib/util.js';
import {TemplatePage} from '../lib/template.js';
import assert from 'node:assert/strict';
import test from 'node:test';


// The index page's back-end responses
const conversationsAPI = {'getConversations': {'model': 'llm', 'conversations': [], 'templates': []}};
const indexText = 'Ollama ChatCurrent Model: llmSelect Model | Start Conversation | Add Template' +
    'Conversations No conversationsTemplates No templates';


// Add an element with an ID to the test window's body (an anchor to scroll to)
function addAnchor(win, id) {
    const element = win.window.document.createElement('div');
    element.id = id;
    win.window.document.body.append(element);
}


test('main', async () => {
    const win = testWindow(conversationsAPI);
    const voice = {'importModules': fakeModules(), 'speak': fakeSpeak(win)};
    const app = await main(win.window, {'MarkdownUpVoice': FakePlayback, voice});
    await settle();
    assert.ok(app instanceof OllamaChat);
    assert.equal(app.window, win.window);
    assert.equal(app.staticMode, false);
    assert.ok(app.page instanceof IndexPage);
    assert.notEqual(app.voice, null);

    // The page element is first in the body, then the voice controls
    const {body, title} = win.window.document;
    assert.equal(body.firstElementChild, app.pageElement);
    assert.equal(app.pageElement.tagName, 'MAIN');
    assert.equal(body.lastElementChild.className, 'voice-controls');
    assert.equal(title, 'Ollama Chat');
    assert.equal(pageText(win), indexText);
    assert.deepEqual(win.calls, [['getConversations', null, 'GET']]);
    assert.deepEqual(win.scrolls, [[0, 0]]);
});


test('main, default options', () => {
    const win = testWindow(conversationsAPI);
    const app = new OllamaChat(win.window);
    assert.equal(app.staticMode, false);
    assert.equal(app.page, null);
    assert.notEqual(app.readAloud, null);
    assert.notEqual(app.voice, null);
});


test('static mode', async () => {
    const modelsURL = 'https://craigahobbs.github.io/ollama-chat/models/models.json';
    const win = testWindow({[modelsURL]: null}, '#view=chat');
    const app = await testApp(win, {'staticMode': true});
    assert.equal(app.voice, null);
    assert.ok(app.page instanceof DownloadPage);
    assert.equal(win.window.document.querySelector('.voice-controls'), null);
    assert.deepEqual(win.calls, [[modelsURL, null, 'GET']]);
    assert.equal(pageText(win), 'BackOllama ChatERROR: Failed to get available models');
});


test('render, the page classes', async () => {
    const win = testWindow({
        ...conversationsAPI,
        'getModels': null,
        'getTemplate': null
    });
    const app = await testApp(win);
    assert.ok(app.page instanceof IndexPage);

    // An unknown view is the index page
    await navigate(win, '#view=variables&id=t1');
    assert.equal(app.page.constructor.name, 'VariablesPage');
    await navigate(win, '#view=template&id=t1');
    assert.ok(app.page instanceof TemplatePage);
    await navigate(win, '#view=models');
    assert.ok(app.page instanceof ModelsPage);
    await navigate(win, '#view=chat');
    assert.ok(app.page instanceof ConversationPage);
    await navigate(win, '#');
    assert.ok(app.page instanceof IndexPage);
});


test('render, invalid hash arguments', async () => {
    const win = testWindow(conversationsAPI, '#view=bogus');
    const app = await testApp(win);
    assert.equal(app.page.constructor, Page);
    assert.deepEqual(app.page.args, {});
    assert.equal(
        pageText(win),
        'BackOllama ChatERROR: Invalid value "bogus" (type "string") for member "view", expected type "OllamaChatView"'
    );
    assert.equal(win.window.document.querySelector('main a').getAttribute('href'), '#');
    assert.deepEqual(win.calls, []);

    // The page before is closed
    const {page} = app;
    await navigate(win, '#think=-1');
    assert.equal(page.closed, true);
    assert.notEqual(app.page, page);
    assert.match(pageText(win), /ERROR: Invalid value -1 \(type "number"\) for member "think"/);

    // A valid hash renders the page
    await navigate(win, '#');
    assert.equal(pageText(win), indexText);
});


test('render, the same arguments scroll to the anchor', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    const {page} = app;
    addAnchor(win, 'anchor1');
    win.scrolls.length = 0;

    await navigate(win, '#anchor1');
    assert.equal(app.page, page);
    assert.deepEqual(win.scrolls, ['anchor1']);
    await navigate(win, '#_top');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0]]);

    // An unknown anchor scrolls nowhere
    await navigate(win, '#unknown');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0]]);
    assert.equal(app.page, page);
    assert.equal(win.calls.length, 1);

    // Forced, the page renders again
    await app.render(true);
    assert.notEqual(app.page, page);
    assert.equal(page.closed, true);
    assert.equal(win.calls.length, 2);
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0]]);
});


test('render, scrolling', async () => {
    const win = testWindow({...conversationsAPI, 'getModels': null}, '#anchor1');
    addAnchor(win, 'anchor1');
    const app = await testApp(win);

    // The first page scrolls to its anchor
    assert.deepEqual(win.scrolls, ['anchor1']);

    // A page with other arguments, but the same view and ID, doesn't scroll
    await navigate(win, '#action=template&actionID=t1');
    assert.deepEqual(win.scrolls, ['anchor1']);

    // A new view scrolls to the top - or to its anchor
    await navigate(win, '#view=models');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0]]);
    await navigate(win, '#anchor1');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0], 'anchor1']);

    // A new ID scrolls to the top
    await navigate(win, '#id=c1&view=chat');
    assert.ok(app.page instanceof ConversationPage);
    await navigate(win, '#id=c2&view=chat');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0], 'anchor1', [0, 0], [0, 0]]);
});


test('render, the page is left as it renders', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    win.scrolls.length = 0;
    win.window.document.title = 'Before';

    const rendering = app.render(true);
    app.page.close();
    await rendering;
    assert.deepEqual(win.scrolls, []);
    assert.equal(win.window.document.title, 'Before');
});


test('render, leaving the conversation page closes the read aloud playback', async () => {
    const conversation = {'id': 'c1', 'model': 'llm', 'title': 'Hi', 'exchanges': [{'user': 'Hi', 'model': 'Hello'}], 'generating': false};
    const win = testWindow({...conversationsAPI, 'getModels': null, 'getConversation': {conversation}}, '#id=c1&view=chat');
    const app = await testApp(win);
    app.readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    const playback = FakePlayback.last;

    // The conversation page keeps it
    await navigate(win, '#id=c1&multiline=true&view=chat');
    assert.notEqual(app.readAloud.state(), null);
    assert.deepEqual(playback.calls.map(([name]) => name), ['speak', 'setText']);

    // Another view closes it
    await navigate(win, '#view=models');
    assert.equal(app.readAloud.state(), null);
    assert.deepEqual(playback.calls.map(([name]) => name), ['speak', 'setText', 'close']);
});


test('render, the voice control follows the page', async () => {
    const win = testWindow({...conversationsAPI, 'getModels': null});
    const app = await testApp(win);
    const contexts = [];
    app.voice.pageChanged = (page) => contexts.push(page.voiceContext);
    await navigate(win, '#view=models');
    await navigate(win, '#view=bogus');
    assert.deepEqual(contexts, ['modelsPage', null]);
});


test('run, a link to the current location scrolls to its anchor', async () => {
    const win = testWindow(conversationsAPI, '#anchor1');
    const {document} = win.window;
    addAnchor(win, 'anchor1');
    const app = await testApp(win);
    assert.deepEqual(win.scrolls, ['anchor1']);
    const link = document.createElement('a');
    link.href = '#anchor1';
    link.innerHTML = '<span>Link</span>';
    document.body.append(link);

    // A click on the link (or within it) scrolls to its anchor again
    link.firstElementChild.click();
    await settle();
    assert.deepEqual(win.scrolls, ['anchor1', 'anchor1']);

    // A click elsewhere doesn't
    app.pageElement.click();
    await settle();
    assert.deepEqual(win.scrolls, ['anchor1', 'anchor1']);

    // A link to another location navigates
    link.href = '#_top';
    const changed = hashChange(win);
    link.click();
    await changed;
    assert.equal(win.window.location.hash, '#_top');
    assert.deepEqual(win.scrolls, ['anchor1', 'anchor1', [0, 0]]);
    assert.equal(win.calls.length, 1);
});


test('scrollToAnchor', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    addAnchor(win, 'anchor1');
    win.scrolls.length = 0;
    app.scrollToAnchor(null);
    app.scrollToAnchor('unknown');
    app.scrollToAnchor('anchor1');
    app.scrollToAnchor('_top');
    assert.deepEqual(win.scrolls, ['anchor1', [0, 0]]);
});


test('go', async () => {
    const win = testWindow({...conversationsAPI, 'getModels': null});
    const app = await testApp(win);
    const {page} = app;

    // The current location (the empty hash) renders the page again
    await app.go('#');
    assert.notEqual(app.page, page);
    assert.equal(win.calls.length, 2);

    // Another location navigates
    await app.go('#view=models');
    await settle();
    assert.equal(win.window.location.hash, '#view=models');
    assert.ok(app.page instanceof ModelsPage);
    assert.equal(win.calls.length, 3);

    // The current location renders the page again
    const modelsPage = app.page;
    await app.go('#view=models');
    assert.notEqual(app.page, modelsPage);
    assert.ok(app.page instanceof ModelsPage);
    assert.equal(win.calls.length, 4);
    assert.equal(win.window.location.hash, '#view=models');
});


test('show and setTitle', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    app.show([{'html': 'h1', 'elem': {'text': 'Title'}}, {'html': 'p', 'elem': {'text': 'Text'}}]);
    assert.equal(app.pageElement.innerHTML, '<h1>Title</h1><p>Text</p>');
    app.show(null);
    assert.equal(app.pageElement.innerHTML, '');
    app.setTitle('My Title');
    assert.equal(win.window.document.title, 'My Title');
});


test('focus and inputValue', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    app.show([
        {'html': 'input', 'attr': {'id': 'input1', 'type': 'text', 'value': '  Hello  '}},
        {'html': 'input', 'attr': {'id': 'input2', 'type': 'text'}}
    ]);
    const {document} = win.window;
    app.focus('input1');
    const input1 = document.getElementById('input1');
    assert.equal(document.activeElement, input1);
    assert.equal(input1.selectionStart, 9);
    assert.equal(input1.selectionEnd, 9);

    // An unknown input isn't focused
    app.focus('unknown');
    assert.equal(document.activeElement, input1);

    assert.equal(app.inputValue('input1'), 'Hello');
    assert.equal(app.inputValue('input2'), '');
    assert.equal(app.inputValue('unknown'), '');
});


test('errorPage', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    let backs = 0;
    app.setTitle('Other');
    app.errorPage('Bad thing', () => {
        backs += 1;
    }, {'html': 'p', 'elem': {'text': 'More'}});
    assert.equal(win.window.document.title, 'Ollama Chat');
    assert.equal(pageText(win), 'BackOllama ChatERROR: Bad thingMore');
    const back = win.window.document.querySelector('main .link-button');
    assert.equal(back.textContent, 'Back');
    back.click();
    assert.equal(backs, 1);

    // Without a back function, the Back link goes to the index page
    app.errorPage('Other thing');
    assert.equal(pageText(win), 'BackOllama ChatERROR: Other thing');
    assert.equal(win.window.document.querySelector('main a').getAttribute('href'), '#');
});


test('get, post, and fetchJSON', async () => {
    const win = testWindow({
        ...conversationsAPI,
        'getTemplate': ({id}) => ({id, 'title': 'Template'}),
        'setModel': () => ({}),
        'getModels': null
    });
    const app = await testApp(win);
    win.calls.length = 0;
    assert.deepEqual(await app.get('getTemplate', {'id': 't 1'}), {'id': 't 1', 'title': 'Template'});
    assert.deepEqual(await app.get('getConversations'), conversationsAPI.getConversations);
    assert.deepEqual(await app.post('setModel', {'model': 'llm'}), {});
    assert.deepEqual(win.calls, [
        ['getTemplate', {'id': 't 1'}, 'GET'],
        ['getConversations', null, 'GET'],
        ['setModel', {'model': 'llm'}, 'POST']
    ]);

    // A failed response, or a network error, is null
    assert.equal(await app.get('getModels'), null);
    assert.equal(await app.post('unknownAPI', {}), null);
});


test('post, the request', async () => {
    const win = testWindow(conversationsAPI);
    const app = await testApp(win);
    const requests = [];
    win.window.fetch = (url, options) => {
        requests.push([url, options]);
        return Promise.resolve({'ok': true, 'json': () => Promise.resolve({'id': 'c1'})});
    };
    assert.deepEqual(await app.post('startConversation', {'user': 'Hi'}), {'id': 'c1'});
    assert.deepEqual(await app.get('getConversation', {'id': 'c1'}), {'id': 'c1'});
    assert.deepEqual(requests, [
        ['startConversation', {'method': 'POST', 'headers': {'Content-Type': 'application/json'}, 'body': '{"user":"Hi"}'}],
        ['getConversation?id=c1', undefined]
    ]);
});
