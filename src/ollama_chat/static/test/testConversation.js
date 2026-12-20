// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {FakePlayback, clickText, hashChange, navigate, runTimers, settle, testWindow} from './harness.js';
import {ConversationPage} from '../lib/conversation.js';
import {OllamaChat} from '../lib/app.js';
import assert from 'node:assert/strict';
import test from 'node:test';


// A fake voice control for the conversation page - it records its calls, and its replies are their keys (and values)
class FakeChatVoice {
    constructor() {
        this.calls = [];
        this.mode = null;
        this.prompted = false;
        this.yesNo = 'yes';
        this.dictated = 'New title';
        this.instructions = null;
    }

    renderControls() {
        this.calls.push(['renderControls']);
    }

    pageChanged(page) {
        this.calls.push(['pageChanged', page.voiceContext]);
    }

    conversationUpdate(page) {
        this.calls.push(['conversationUpdate', page.generating]);
    }

    conversationState() {
        return this.mode;
    }

    conversationPrompt(text) {
        this.calls.push(['conversationPrompt', text]);
        return this.prompted;
    }

    messageInstructions(exchanges) {
        this.calls.push(['messageInstructions', exchanges.length]);
        return this.instructions;
    }

    toggleConversation() {
        this.calls.push(['toggleConversation']);
    }

    startConversation() {
        this.calls.push(['startConversation']);
        return 'conversationOn';
    }

    endConversation() {
        this.calls.push(['endConversation']);
        return 'conversationOff';
    }

    readAloudChanged() {
        this.calls.push(['readAloudChanged']);
    }

    reply(key, values = null) {
        this.calls.push(['reply', key]);
        return values !== null ? `${key} ${JSON.stringify(values)}` : key;
    }

    askYesNo(text) {
        this.calls.push(['askYesNo', text]);
        return Promise.resolve(this.yesNo);
    }

    dictateText(prompt) {
        this.calls.push(['dictateText', prompt]);
        return Promise.resolve(this.dictated);
    }
}


// Create a conversation
function conversation(id, exchanges, {generating = false, title = 'Hello'} = {}) {
    return {id, title, 'model': 'llm', exchanges, generating};
}


// The fake back-end's conversation APIs - the conversations by ID (the test can change them)
function chatApi(conversations) {
    return {
        'getConversation': ({id}) => (id in conversations ? {'conversation': conversations[id]} : null),
        'getConversations': {'model': 'llm', 'conversations': [], 'templates': []},
        'getTemplate': null,
        'startConversation': {'id': 'c1'},
        'replyConversation': {},
        'stopConversation': {},
        'setConversationTitle': {},
        'createTemplate': {'id': 't1'},
        'deleteConversation': {},
        'deleteConversationExchange': {},
        'regenerateConversationExchange': {}
    };
}


// The exchanges of a two-exchange conversation (the last with thinking)
function twoExchanges() {
    return [
        {'user': 'Hi', 'model': 'Hello there'},
        {'user': 'How are you?', 'model': 'Fine', 'thinking': 'Hmm'}
    ];
}


// Run the application with the fake voice control (or none)
async function chatApp(win, voice = new FakeChatVoice()) {
    const app = new OllamaChat(win.window, {'MarkdownUpVoice': FakePlayback});
    app.voice = voice;
    await app.run();
    await settle();
    return app;
}


// Press a key in an element
async function keyUp(win, element, key) {
    element.dispatchEvent(new win.window.KeyboardEvent('keyup', {key}));
    await settle();
}


// The page's text - its text nodes' text, separated by spaces, with whitespace collapsed (the harness's pageText runs
// the blocks' text together)
function pageText(win) {
    const {document, NodeFilter} = win.window;
    const walker = document.createTreeWalker(document.querySelector('main'), NodeFilter.SHOW_TEXT);
    const texts = [];
    while (walker.nextNode()) {
        texts.push(walker.currentNode.nodeValue);
    }
    return texts.join(' ').replace(/\s+/g, ' ').trim();
}


// Get the first element that matches a selector
function query(win, selector) {
    return win.window.document.querySelector(selector);
}


test('conversation page, new conversation', async () => {
    const win = testWindow(chatApi({}), '#view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);
    assert.equal(pageText(win), 'Back | Top | Bottom');
    assert.equal(win.window.document.title, 'Ollama Chat');
    assert.deepEqual(win.calls, []);
    assert.equal(win.window.document.activeElement.id, 'ollama-chat-prompt');
    assert.equal(query(win, '.chat-bottom-space').style.height, '4em');
    assert.equal(query(win, '.chat-conversation-mode').hidden, true);
    assert.notEqual(query(win, '.chat-conversation'), null);
    assert.notEqual(query(win, '.chat-send'), null);
    assert.equal(query(win, '.chat-stop'), null);
    assert.deepEqual(voice.calls, [['renderControls'], ['pageChanged', 'chatPage'], ['conversationUpdate', false]]);
    assert.equal(app.page.dictationInput().id, 'ollama-chat-prompt');

    // The menu links
    const links = [...win.window.document.querySelectorAll('.chat-menu a')].map((link) => link.getAttribute('href'));
    assert.deepEqual(links, ['#', '#view=chat&_top', '#view=chat&chat-bottom']);

    // An empty prompt isn't sent
    await keyUp(win, query(win, '#ollama-chat-prompt'), 'Enter');
    query(win, '.chat-send').click();
    await settle();
    assert.deepEqual(win.calls, []);

    // Another key does nothing
    query(win, '#ollama-chat-prompt').value = 'Hi';
    await keyUp(win, query(win, '#ollama-chat-prompt'), 'a');
    assert.deepEqual(win.calls, []);

    // The conversation mode button
    query(win, '.chat-conversation').click();
    assert.deepEqual(voice.calls.at(-1), ['toggleConversation']);
});


test('conversation page, multiline prompt keeps its text', async () => {
    const win = testWindow(chatApi({}), '#view=chat');
    await chatApp(win);
    query(win, '#ollama-chat-prompt').value = 'Draft';

    // Multiline - the prompt is a text area, with the text
    let changed = hashChange(win);
    query(win, '.chat-multiline').click();
    await changed;
    assert.equal(win.window.location.hash, '#multiline=true&view=chat');
    const textarea = query(win, '#ollama-chat-prompt');
    assert.equal(textarea.tagName, 'TEXTAREA');
    assert.equal(textarea.value, 'Draft');
    assert.equal(query(win, '.chat-prompt-multiline').getAttribute('title'), null);
    assert.equal(query(win, '.chat-multiline').getAttribute('title'), 'Single-line prompt');
    assert.equal(query(win, '.chat-bottom-space').style.height, '12em');

    // Enter doesn't send a multiline prompt - the send button does
    await keyUp(win, textarea, 'Enter');
    assert.deepEqual(win.calls, []);

    // Single-line again - the text is kept
    textarea.value = 'Draft 2';
    changed = hashChange(win);
    query(win, '.chat-multiline').click();
    await changed;
    assert.equal(query(win, '#ollama-chat-prompt').tagName, 'INPUT');
    assert.equal(query(win, '#ollama-chat-prompt').value, 'Draft 2');
});


test('conversation page, multiline prompt, empty', async () => {
    const win = testWindow(chatApi({}), '#multiline=true&view=chat');
    await chatApp(win);
    assert.equal(query(win, '#ollama-chat-prompt').value, '');
});


test('conversation page, start a conversation', async () => {
    const conversations = {};
    const win = testWindow(chatApi(conversations), '#view=chat');
    await chatApp(win);
    conversations.c1 = conversation('c1', [{'user': 'Hi', 'model': ''}], {'generating': true, 'title': 'Hi'});

    // Send the prompt with enter
    query(win, '#ollama-chat-prompt').value = ' Hi ';
    const changed = hashChange(win);
    await keyUp(win, query(win, '#ollama-chat-prompt'), 'Enter');
    await changed;
    assert.deepEqual(win.calls, [
        ['startConversation', {'user': 'Hi'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
    assert.equal(win.window.location.hash, '#id=c1&view=chat&chat-bottom');
    assert.equal(query(win, '#ollama-chat-prompt').value, '');
    assert.deepEqual(win.scrolls, [[0, 0], 'chat-bottom']);
    assert.equal(pageText(win), 'Back | Top | Bottom Hi Model: llm User: Hi Model: Read Aloud');
});


test('conversation page, start a conversation, failure', async () => {
    const win = testWindow({...chatApi({}), 'startConversation': null}, '#view=chat');
    const app = await chatApp(win);
    query(win, '#ollama-chat-prompt').value = 'Hi';
    query(win, '.chat-send').click();
    await settle();
    assert.deepEqual(win.calls, [['startConversation', {'user': 'Hi'}, 'POST']]);
    assert.equal(query(win, '#ollama-chat-prompt').value, 'Hi');
    assert.equal(await app.page.send('Hi'), false);
});


test('conversation page, conversation mode prompt', async () => {
    const win = testWindow(chatApi({}), '#view=chat');
    const voice = new FakeChatVoice();
    voice.prompted = true;
    await chatApp(win, voice);
    query(win, '#ollama-chat-prompt').value = 'Hi';
    query(win, '.chat-send').click();
    await settle();
    assert.deepEqual(voice.calls.at(-1), ['conversationPrompt', 'Hi']);
    assert.deepEqual(win.calls, []);
    assert.equal(query(win, '#ollama-chat-prompt').value, '');
});


test('conversation page, no voice control', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#view=chat');
    const app = await chatApp(win, null);
    assert.equal(query(win, '.chat-conversation'), null);
    assert.equal(query(win, '.chat-conversation-mode').hidden, true);
    app.page.conversationModeChanged();

    // Send without conversation mode
    query(win, '#ollama-chat-prompt').value = 'Hi';
    const changed = hashChange(win);
    query(win, '.chat-send').click();
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&view=chat&chat-bottom');
    assert.equal(pageText(win).startsWith('Back | Top | Bottom | >> Hello'), true);
});


test('conversation page, unknown conversation', async () => {
    const win = testWindow(chatApi({}), '#id=c1&view=chat');
    const app = await chatApp(win);
    assert.equal(pageText(win), 'Back Ollama Chat ERROR: Unknown conversation ID');
    assert.deepEqual(win.calls, [['getConversation', {'id': 'c1'}, 'GET']]);

    // Rendered again - there's no prompt to keep
    await app.render(true);
    assert.equal(app.page.prompt, null);
    assert.equal(pageText(win), 'Back Ollama Chat ERROR: Unknown conversation ID');
});


test('conversation page, closed before render', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#view=chat');
    const app = await chatApp(win);
    const page = new ConversationPage(app, {'id': 'c1', 'view': 'chat'});
    page.close();
    await page.render();
    assert.equal(page.bottomElement, null);
    assert.equal(pageText(win), 'Back | Top | Bottom');
});


test('conversation page, conversation', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    await chatApp(win, voice);
    assert.equal(
        pageText(win),
        'Back | Top | Bottom | >> Hello Model: llm ' +
            'User: Next Hi Model: Read Aloud Hello there ' +
            'User: Previous | Next How are you? Model: Read Aloud | Show Thinking Fine ' +
            'Previous | Delete | Regenerate'
    );
    assert.equal(win.window.document.title, 'Hello');
    assert.deepEqual(
        [...win.window.document.querySelectorAll('main a[href]')].map((link) => link.getAttribute('href')),
        [
            '#',
            '#id=c1&view=chat&_top',
            '#id=c1&view=chat&chat-bottom',
            '#id=c1&menu=true&view=chat',
            '#id=c1&view=chat&chat-message-1',
            '#id=c1&view=chat&chat-message-0',
            '#id=c1&view=chat&chat-bottom',
            '#id=c1&think=1&view=chat',
            '#id=c1&view=chat&chat-message-1'
        ]
    );
    assert.notEqual(query(win, '#chat-message-0'), null);
    assert.notEqual(query(win, '#chat-message-1'), null);
    assert.notEqual(query(win, '#chat-bottom'), null);
    assert.equal(query(win, '.chat-bottom-space').style.height, '4em');
    assert.equal(win.timers.size, 0);
    assert.deepEqual(voice.calls.at(-1), ['conversationUpdate', false]);
});


test('conversation page, a message\'s instructions to the model, collapsed', async () => {
    const exchanges = [{'user': 'Hi', 'instructions': 'We\'re talking by voice.', 'model': 'Hello'}];
    const conversations = {'c1': conversation('c1', exchanges)};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    assert.equal(
        pageText(win),
        'Back | Top | Bottom | >> Hello Model: llm User: Next Hi Instructions to the model We\'re talking by voice. ' +
            'Model: Read Aloud Hello Previous | Delete | Regenerate'
    );
    const details = query(win, 'details.chat-instructions');
    assert.equal(details.open, false);
    assert.equal(details.querySelector('summary').textContent, 'Instructions to the model');
});


test('conversation page, no exchanges', async () => {
    const conversations = {'c1': conversation('c1', [])};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    assert.equal(pageText(win), 'Back | Top | Bottom | >> Hello Model: llm');
});


test('conversation page, thinking', async () => {
    const exchanges = twoExchanges();
    exchanges[0].thinking = 'Ponder';
    const conversations = {'c1': conversation('c1', exchanges)};
    const win = testWindow(chatApi(conversations), '#id=c1&think=1&view=chat');
    const app = await chatApp(win);
    assert.equal(
        pageText(win),
        'Back | Top | Bottom | >> Hello Model: llm ' +
            'User: Next Hi Model: Read Aloud | Show Thinking Hello there ' +
            'User: Previous | Next How are you? Model: Read Aloud | Hide Thinking <think> Hmm </think> Fine ' +
            'Previous | Delete | Regenerate'
    );
    assert.notEqual(query(win, 'main hr'), null);

    // The first exchange's thinking
    await navigate(win, '#id=c1&think=0&view=chat');
    assert.equal(
        pageText(win),
        'Back | Top | Bottom | >> Hello Model: llm ' +
            'User: Next Hi Model: Read Aloud | Hide Thinking <think> Ponder </think> Hello there ' +
            'User: Previous | Next How are you? Model: Read Aloud | Show Thinking Fine ' +
            'Previous | Delete | Regenerate'
    );

    // Empty thinking isn't shown
    exchanges[0].thinking = '';
    await app.render(true);
    assert.equal(pageText(win).includes('<think>'), false);
    assert.equal(pageText(win).includes('Hide Thinking'), true);
});


test('conversation page, text view', async () => {
    const exchanges = twoExchanges();
    exchanges[1].model = '**Fine**';
    const conversations = {'c1': conversation('c1', exchanges)};
    const win = testWindow(chatApi(conversations), '#id=c1&menu=true&text=true&think=1&view=chat');
    await chatApp(win);
    assert.equal(
        pageText(win),
        'Back | Top | Bottom | << | Title | Markdown | Download | Template | Delete Hello Model: llm ' +
            'User: Next Hi Model: Read Aloud Hello there ' +
            'User: Previous | Next How are you? Model: Read Aloud **Fine** ' +
            'Previous | Delete | Regenerate'
    );
    assert.equal(win.window.document.querySelectorAll('main pre').length, 2);
});


test('conversation page, menu', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges(), {'title': 'Bob\'s "Big" Day!'})};
    const win = testWindow(chatApi(conversations), '#id=c1&menu=true&view=chat');
    await chatApp(win);
    const menuText = 'Back | Top | Bottom | << | Title | Text | Download | Template | Delete';
    assert.equal(pageText(win).startsWith(`${menuText} Bob's "Big" Day!`), true);
    assert.deepEqual(
        [...win.window.document.querySelectorAll('.chat-menu a[href]')].map((link) => link.getAttribute('href')),
        [
            '#',
            '#id=c1&menu=true&view=chat&_top',
            '#id=c1&menu=true&view=chat&chat-bottom',
            '#id=c1&view=chat',
            '#action=title&id=c1&menu=true&view=chat',
            '#id=c1&menu=true&text=true&view=chat',
            '#'
        ]
    );

    // Download - the link's URL is the conversation's Markdown
    let blob = null;
    win.window.URL.createObjectURL = (value) => {
        blob = value;
        return 'blob:conversation';
    };
    const download = [...win.window.document.querySelectorAll('.chat-menu a')].find((link) => link.textContent === 'Download');
    assert.equal(download.getAttribute('download'), 'bobs-big-day.md');
    download.click();
    assert.equal(download.getAttribute('href'), 'blob:conversation');
    assert.equal(blob.type, 'text/markdown');
    assert.equal(await blob.text(), `\
# Bob\\'s \\"Big\\" Day!

**Model:** llm

## User:

Hi

## Model:

Hello there

## User:

How are you?

## Model:

Fine`);
});


test('conversation page, menu, create a template', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&menu=true&view=chat');
    await chatApp(win);
    const changed = hashChange(win);
    await clickText(win, 'Template');
    await changed;
    assert.deepEqual(win.calls[1], ['createTemplate', {'title': 'Hello', 'prompts': ['Hi', 'How are you?']}, 'POST']);
    assert.equal(win.window.location.hash, '#id=t1&view=template');
});


test('conversation page, menu, create a template, failure', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow({...chatApi(conversations), 'createTemplate': null}, '#id=c1&menu=true&view=chat');
    await chatApp(win);
    await clickText(win, 'Template');
    assert.deepEqual(win.calls.at(-1), ['createTemplate', {'title': 'Hello', 'prompts': ['Hi', 'How are you?']}, 'POST']);
    assert.equal(win.window.location.hash, '#id=c1&menu=true&view=chat');
});


test('conversation page, menu, delete the conversation', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&menu=true&view=chat');
    await chatApp(win);
    const changed = hashChange(win);
    await clickText(win, 'Delete', 0);
    await changed;
    assert.deepEqual(win.calls[1], ['deleteConversation', {'id': 'c1'}, 'POST']);
    assert.equal(win.window.location.hash, '');
});


test('conversation page, title', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#action=title&id=c1&menu=true&view=chat');
    const app = await chatApp(win);
    assert.equal(
        pageText(win).startsWith('Back | Top | Bottom | << | Title | Text | Download | Template | Delete Title: Update Cancel User:'),
        true
    );
    const title = query(win, '#ollama-chat-title');
    assert.equal(title.value, 'Hello');
    assert.equal(win.window.document.activeElement, title);
    assert.equal(app.page.dictationInput(), title);

    // The Title link toggles the title editor off, and Cancel leaves it
    const hrefs = [...win.window.document.querySelectorAll('main a[href]')].map((link) => link.getAttribute('href'));
    assert.equal(hrefs[4], '#id=c1&menu=true&view=chat');
    assert.equal(hrefs[7], '#id=c1&menu=true&view=chat');

    // Update the title with enter
    title.value = ' Goodbye ';
    let changed = hashChange(win);
    await keyUp(win, title, 'Enter');
    await changed;
    assert.deepEqual(win.calls[1], ['setConversationTitle', {'id': 'c1', 'title': 'Goodbye'}, 'POST']);
    assert.equal(win.window.location.hash, '#id=c1&menu=true&view=chat');

    // An empty title isn't set
    await navigate(win, '#action=title&id=c1&menu=true&view=chat');
    query(win, '#ollama-chat-title').value = '';
    changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.equal(win.calls.filter(([name]) => name === 'setConversationTitle').length, 1);
    assert.equal(win.window.location.hash, '#id=c1&menu=true&view=chat');
});


test('conversation page, title, new conversation', async () => {
    const win = testWindow(chatApi({}), '#action=title&view=chat');
    await chatApp(win);
    assert.equal(query(win, '#ollama-chat-title'), null);
    assert.equal(win.window.document.activeElement.id, 'ollama-chat-prompt');
});


test('conversation page, reply', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    query(win, '#ollama-chat-prompt').value = 'Bye';
    conversations.c1 = conversation('c1', [...twoExchanges(), {'user': 'Bye', 'model': ''}], {'generating': true});
    query(win, '.chat-send').click();
    await settle();
    assert.deepEqual(win.calls.slice(1), [
        ['replyConversation', {'id': 'c1', 'user': 'Bye'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
    assert.equal(query(win, '#ollama-chat-prompt').value, '');
    assert.deepEqual(win.scrolls.at(-1), 'chat-bottom');
    assert.notEqual(query(win, '.chat-stop'), null);
});


test('conversation page, reply with the voice control\'s instructions to the model', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    voice.instructions = 'We\'re talking by voice.';
    const app = await chatApp(win, voice);
    assert.equal(await app.page.send('Bye'), true);
    assert.deepEqual(voice.calls.filter(([name]) => name === 'messageInstructions'), [['messageInstructions', 2]]);
    assert.deepEqual(win.calls.slice(1, 2), [
        ['replyConversation', {'id': 'c1', 'user': 'Bye', 'instructions': 'We\'re talking by voice.'}, 'POST']
    ]);
});


test('conversation page, reply, failure', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow({...chatApi(conversations), 'replyConversation': null}, '#id=c1&view=chat');
    await chatApp(win);
    query(win, '#ollama-chat-prompt').value = 'Bye';
    query(win, '.chat-send').click();
    await settle();
    assert.deepEqual(win.calls.slice(1), [['replyConversation', {'id': 'c1', 'user': 'Bye'}, 'POST']]);
    assert.equal(query(win, '#ollama-chat-prompt').value, 'Bye');
});


test('conversation page, the prompt is kept for the same conversation', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges()), 'c2': conversation('c2', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    query(win, '#ollama-chat-prompt').value = 'Draft';
    await navigate(win, '#id=c1&menu=true&view=chat');
    assert.equal(query(win, '#ollama-chat-prompt').value, 'Draft');
    await navigate(win, '#id=c2&view=chat');
    assert.equal(query(win, '#ollama-chat-prompt').value, '');
});


test('conversation page, delete the last exchange and regenerate', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    await clickText(win, 'Delete');
    await clickText(win, 'Regenerate');
    assert.deepEqual(win.calls, [
        ['getConversation', {'id': 'c1'}, 'GET'],
        ['deleteConversationExchange', {'id': 'c1'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET'],
        ['regenerateConversationExchange', {'id': 'c1'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
});


test('conversation page, generating', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}, {'user': 'How are you?', 'model': 'Fi'}];
    const conversations = {'c1': conversation('c1', exchanges, {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);
    assert.equal(
        pageText(win),
        'Back | Top | Bottom Hello Model: llm User: Next Hi Model: Read Aloud Hello User: Previous How are you? Model: Read Aloud Fi'
    );
    assert.equal(query(win, '.chat-send'), null);
    assert.notEqual(query(win, '.chat-stop'), null);
    assert.equal(query(win, '.chat-bottom-space').style.height, '67vh');
    assert.deepEqual([...win.timers.values()].map(({ms}) => ms), [500]);
    assert.deepEqual(voice.calls.at(-1), ['conversationUpdate', true]);

    // Enter doesn't send while generating
    const prompt = query(win, '#ollama-chat-prompt');
    prompt.value = 'Draft';
    await keyUp(win, prompt, 'Enter');
    assert.equal(win.calls.length, 1);

    // Refresh - the response grew (only the bottom is rendered - the prompt is kept)
    conversations.c1 = conversation('c1', [exchanges[0], {'user': 'How are you?', 'model': 'Fine, thanks'}], {'generating': true});
    assert.deepEqual(await runTimers(win), [500]);
    assert.equal(pageText(win).endsWith('Model: Read Aloud Fine, thanks'), true);
    assert.equal(query(win, '#ollama-chat-prompt'), prompt);
    assert.equal(prompt.value, 'Draft');
    assert.deepEqual([...win.timers.values()].map(({ms}) => ms), [500]);
    assert.deepEqual(voice.calls.at(-1), ['conversationUpdate', true]);

    // Refresh - thinking started (rendered again)
    conversations.c1 = conversation(
        'c1', [exchanges[0], {'user': 'How are you?', 'model': 'Fine, thanks', 'thinking': 'Hm'}], {'generating': true}
    );
    await runTimers(win);
    assert.equal(pageText(win).endsWith('Model: Read Aloud | Show Thinking Fine, thanks'), true);
    assert.equal(query(win, '#ollama-chat-prompt').value, 'Draft');

    // Refresh - a new exchange (rendered again)
    conversations.c1 = conversation(
        'c1', [...conversations.c1.exchanges, {'user': 'And?', 'model': ''}], {'generating': true}
    );
    await runTimers(win);
    assert.equal(pageText(win).endsWith('User: Previous And? Model: Read Aloud'), true);

    // Refresh - done (rendered again)
    conversations.c1 = conversation('c1', [...conversations.c1.exchanges.slice(0, 2), {'user': 'And?', 'model': 'Done'}]);
    await runTimers(win);
    assert.equal(pageText(win).endsWith('Model: Read Aloud Done Previous | Delete | Regenerate'), true);
    assert.equal(win.timers.size, 0);
    assert.equal(app.page.generating, false);
});


test('conversation page, generating, stop', async () => {
    const conversations = {'c1': conversation('c1', [{'user': 'Hi', 'model': 'He'}], {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    conversations.c1 = conversation('c1', [{'user': 'Hi', 'model': 'He'}]);
    query(win, '.chat-stop').click();
    await settle();
    assert.deepEqual(win.calls.slice(1), [
        ['stopConversation', {'id': 'c1'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
    assert.notEqual(query(win, '.chat-send'), null);
});


test('conversation page, generating, refresh fails', async () => {
    const conversations = {'c1': conversation('c1', [{'user': 'Hi', 'model': 'He'}], {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);
    delete conversations.c1;
    await runTimers(win);
    assert.equal(pageText(win), 'Back Ollama Chat ERROR: Unknown conversation ID');
});


test('conversation page, generating, refresh after leaving the page', async () => {
    const conversations = {'c1': conversation('c1', [{'user': 'Hi', 'model': 'He'}], {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const app = await chatApp(win);
    const {page} = app;
    page.close();
    await page.refresh();
    assert.equal(pageText(win).endsWith('Model: Read Aloud He'), true);
    assert.equal(win.calls.length, 2);
});


test('conversation page, read aloud', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges()), 'c2': conversation('c2', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const app = await chatApp(win);
    const bar = query(win, '.chat-read-aloud');
    assert.equal(bar.hidden, true);
    assert.equal(query(win, '.chat-bottom-space').classList.contains('chat-bottom-space-bar'), false);

    // Read the first response aloud
    await clickText(win, 'Read Aloud', 0);
    const playback = FakePlayback.last;
    assert.deepEqual(playback.calls, [['speak', [{'text': 'Hello there', 'section': false}], true, {'id': 'c1', 'exchange': 0}]]);
    assert.equal(bar.hidden, false);
    assert.equal(bar.textContent.replace(/\s+/g, ' '), 'Pause | Stop | Voice: Michael | Speed: 1x');
    assert.equal(query(win, '.chat-bottom-space').classList.contains('chat-bottom-space-bar'), true);

    // Rendered again - the playback's text is synced, and its bar is rendered
    await app.render(true);
    assert.deepEqual(playback.calls.at(-1), ['setText', [{'text': 'Hello there', 'section': false}], true]);
    assert.equal(query(win, '.chat-read-aloud').hidden, false);
    assert.equal(query(win, '.chat-bottom-space').classList.contains('chat-bottom-space-bar'), true);

    // Another conversation - the playback is closed
    await navigate(win, '#id=c2&view=chat');
    assert.deepEqual(playback.calls.at(-1), ['close']);
    assert.equal(query(win, '.chat-read-aloud').hidden, true);

    // A new conversation - the playback is closed
    await clickText(win, 'Read Aloud', 0);
    assert.deepEqual(playback.calls.at(-1), ['speak', [{'text': 'Hello there', 'section': false}], true, {'id': 'c2', 'exchange': 0}]);
    await navigate(win, '#view=chat');
    assert.deepEqual(playback.calls.at(-1), ['close']);
    await navigate(win, '#id=c2&view=chat');

    // The exchange is gone - the playback is closed
    await clickText(win, 'Read Aloud', 1);
    assert.deepEqual(playback.calls.at(-1), ['speak', [{'text': 'Fine', 'section': false}], true, {'id': 'c2', 'exchange': 1}]);
    conversations.c2 = conversation('c2', twoExchanges().slice(0, 1));
    await app.render(true);
    assert.deepEqual(playback.calls.at(-1), ['close']);
    assert.equal(query(win, '.chat-bottom-space').classList.contains('chat-bottom-space-bar'), false);
});


test('conversation page, read aloud - its sentence is highlighted in its response', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const highlights = new Map();
    win.window.CSS.highlights = highlights;
    win.window.Highlight = class Highlight {
        constructor(range) {
            this.range = range;
        }
    };
    const highlighted = () => highlights.get('ollama-chat-read-aloud')?.range.toString() ?? null;
    const app = await chatApp(win);

    // The first response, then the last (rendered with the page's bottom)
    await clickText(win, 'Read Aloud', 0);
    assert.equal(highlighted(), 'Hello there');
    assert.equal(app.readAloud.range.startContainer.parentElement.closest('div').id, 'chat-response-0');
    await clickText(win, 'Read Aloud', 1);
    assert.equal(highlighted(), 'Fine');
    assert.equal(app.readAloud.range.startContainer.parentElement.closest('div').id, 'chat-response-1');

    // Rendered again - it's highlighted in the new response element
    await app.render(true);
    assert.equal(highlighted(), 'Fine');
    assert.equal(app.readAloud.range.startContainer.isConnected, true);

    // Another conversation's playback, or the text view (the response isn't Markdown) - it isn't highlighted
    assert.equal(app.page.readAloudElement({'id': 'c2', 'exchange': 1}), null);
    await navigate(win, '#id=c1&text=true&view=chat');
    await clickText(win, 'Read Aloud', 1);
    assert.equal(highlighted(), null);
});


test('conversation page, read aloud while generating', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}, {'user': 'How are you?', 'model': 'Fi'}];
    const conversations = {'c1': conversation('c1', exchanges, {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    await chatApp(win);

    // The last response isn't final, but the others are
    await clickText(win, 'Read Aloud', 1);
    const playback = FakePlayback.last;
    assert.deepEqual(playback.calls, [['speak', [{'text': 'Fi', 'section': false}], false, {'id': 'c1', 'exchange': 1}]]);
    await clickText(win, 'Read Aloud', 0);
    assert.deepEqual(playback.calls.at(-1), ['speak', [{'text': 'Hello', 'section': false}], true, {'id': 'c1', 'exchange': 0}]);
    await clickText(win, 'Read Aloud', 1);

    // The response grows - the playback's text grows
    conversations.c1 = conversation('c1', [exchanges[0], {'user': 'How are you?', 'model': 'Fine'}], {'generating': true});
    await runTimers(win);
    assert.deepEqual(playback.calls.at(-1), ['setText', [{'text': 'Fine', 'section': false}], false]);

    // The response is done
    conversations.c1 = conversation('c1', [exchanges[0], {'user': 'How are you?', 'model': 'Fine.'}]);
    await runTimers(win);
    assert.deepEqual(playback.calls.at(-1), ['setText', [{'text': 'Fine.', 'section': false}], true]);
});


test('conversation page, conversation mode', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    voice.mode = 'listening';
    const app = await chatApp(win, voice);
    const element = query(win, '.chat-conversation-mode');
    assert.equal(element.hidden, false);
    assert.equal(element.textContent.replace(/\s+/g, ' '), 'Listening - say your message | End');
    assert.notEqual(query(win, '.chat-conversation-listening'), null);

    // The mode changes
    voice.mode = 'sending';
    app.page.conversationModeChanged();
    assert.equal(element.textContent.replace(/\s+/g, ' '), 'Sending... | End');
    voice.mode = 'responding';
    app.page.conversationModeChanged();
    assert.equal(element.textContent.replace(/\s+/g, ' '), 'Responding - say "stop" to interrupt | End');

    // End it
    await clickText(win, 'End');
    assert.deepEqual(voice.calls.at(-1), ['endConversation']);
    voice.mode = null;
    app.page.conversationModeChanged();
    assert.equal(element.hidden, true);
    assert.equal(element.textContent, '');

    // A page that's been left isn't rendered
    const {page} = app;
    await navigate(win, '#id=c1&menu=true&view=chat');
    voice.mode = 'listening';
    page.conversationModeChanged();
    assert.equal(element.textContent, '');
    page.conversationElement = null;
    page.conversationModeChanged();
});


test('conversation page, voice actions, new conversation', async () => {
    const win = testWindow(chatApi({}), '#view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);
    const actions = app.page.voiceActions();
    assert.equal(actions.readAloud(), 'noResponse');
    assert.equal(actions.regenerate(), 'noResponse');
    assert.equal(actions.deleteExchange(), 'noResponse');
    assert.equal(actions.showThinking(), 'noResponse');
    assert.equal(actions.textView(), 'noConversation');
    assert.equal(actions.markdownView(), 'noConversation');
    assert.equal(actions.renameConversation(), 'noConversation');
    assert.equal(actions.makeTemplate(), 'noConversation');
    assert.equal(actions.deleteThisConversation(), 'noConversation');
    assert.equal(actions.pauseReading(), 'notReading');
    assert.equal(actions.resumeReading(), 'notReading');
    assert.equal(actions.stopReading(), 'notReading');
    assert.equal(actions.stop(), 'nothingToStop');
    assert.equal(actions.cancel(), 'nothingToCancel');
    assert.equal(actions.conversationMode(), 'conversationOn');
    assert.equal(actions.endConversation(), 'conversationOff');

    // Submit the prompt
    query(win, '#ollama-chat-prompt').value = 'Hi';
    const changed = hashChange(win);
    assert.equal(await actions.submit(), null);
    await changed;
    assert.equal(win.calls[0][0], 'startConversation');
    assert.equal(win.window.location.hash, '#id=c1&view=chat&chat-bottom');
});


test('conversation page, voice actions, reading aloud', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const app = await chatApp(win);
    const actions = app.page.voiceActions();

    // Read the last response aloud
    assert.equal(actions.readAloud(), null);
    const playback = FakePlayback.last;
    assert.deepEqual(playback.calls, [['speak', [{'text': 'Fine', 'section': false}], true, {'id': 'c1', 'exchange': 1}]]);

    // Pause, resume, faster, slower, and the voice
    assert.equal(actions.pauseReading(), null);
    assert.equal(app.readAloud.paused, true);
    assert.equal(actions.resumeReading(), null);
    assert.equal(app.readAloud.paused, false);
    assert.equal(actions.readFaster(), 'faster');
    assert.equal(playback.rate, 1.1);
    playback.setRate(1.5);
    assert.equal(actions.readFaster(), 'fastest');
    assert.equal(actions.readSlower(), 'slower');
    assert.equal(playback.rate, 1.2);
    playback.setRate(0.8);
    assert.equal(actions.readSlower(), 'slowest');
    assert.equal(actions.changeVoice(), 'voiceChanged {"voice":"Sarah"}');

    // Stop reading
    assert.equal(actions.stopReading(), null);
    assert.equal(app.readAloud.state(), null);

    // Stop - it stops the reading
    actions.readAloud();
    assert.equal(actions.stop(), null);
    assert.equal(app.readAloud.state(), null);
});


test('conversation page, voice actions, generating', async () => {
    const conversations = {'c1': conversation('c1', [{'user': 'Hi', 'model': 'He', 'thinking': 'Hm'}], {'generating': true})};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const app = await chatApp(win);
    const actions = app.page.voiceActions();
    assert.equal(actions.regenerate(), 'generating');
    assert.equal(actions.deleteExchange(), 'generating');
    assert.equal(actions.renameConversation(), 'generating');
    assert.equal(actions.makeTemplate(), 'generating');
    assert.equal(actions.deleteThisConversation(), 'generating');

    // Stop generating
    conversations.c1 = conversation('c1', [{'user': 'Hi', 'model': 'He', 'thinking': 'Hm'}]);
    assert.equal(await actions.stop(), null);
    assert.deepEqual(win.calls.slice(1), [
        ['stopConversation', {'id': 'c1'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
});


test('conversation page, voice actions', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);
    let actions = app.page.voiceActions();

    // Regenerate
    assert.equal(await actions.regenerate(), null);
    assert.deepEqual(win.calls.at(-2), ['regenerateConversationExchange', {'id': 'c1'}, 'POST']);

    // Delete the last exchange - no, then yes
    voice.yesNo = 'no';
    assert.equal(await actions.deleteExchange(), 'notDeleted');
    assert.deepEqual(voice.calls.at(-2), ['askYesNo', 'deleteExchange']);
    voice.yesNo = 'yes';
    assert.equal(await actions.deleteExchange(), 'deleted');
    assert.deepEqual(win.calls.at(-2), ['deleteConversationExchange', {'id': 'c1'}, 'POST']);

    // Show and hide the thinking
    actions = app.page.voiceActions();
    let changed = hashChange(win);
    assert.equal(actions.showThinking(), null);
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&think=1&view=chat');
    actions = app.page.voiceActions();
    changed = hashChange(win);
    assert.equal(actions.hideThinking(), null);
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&view=chat');

    // The text and Markdown views
    actions = app.page.voiceActions();
    changed = hashChange(win);
    assert.equal(actions.textView(), null);
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&text=true&view=chat');
    actions = app.page.voiceActions();
    changed = hashChange(win);
    assert.equal(actions.markdownView(), null);
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&view=chat');

    // Make a template
    actions = app.page.voiceActions();
    changed = hashChange(win);
    assert.equal(await actions.makeTemplate(), null);
    await changed;
    assert.equal(win.window.location.hash, '#id=t1&view=template');
});


test('conversation page, voice actions, no thinking', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges().slice(0, 1))};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const app = await chatApp(win);
    assert.equal(app.page.voiceActions().showThinking(), 'noThinking');
});


test('conversation page, voice actions, cancel the title edit', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#action=title&id=c1&view=chat');
    const app = await chatApp(win);
    const changed = hashChange(win);
    assert.equal(app.page.voiceActions().cancel(), 'okay');
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&view=chat');
});


test('conversation page, voice actions, rename the conversation', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);

    // Rename
    conversations.c1 = conversation('c1', twoExchanges(), {'title': 'New title'});
    assert.equal(await app.page.voiceActions().renameConversation(), 'renamed {"title":"New title"}');
    assert.deepEqual(voice.calls.find(([name]) => name === 'dictateText'), ['dictateText', 'newTitle']);
    assert.deepEqual(win.calls.slice(1), [
        ['setConversationTitle', {'id': 'c1', 'title': 'New title'}, 'POST'],
        ['getConversation', {'id': 'c1'}, 'GET']
    ]);
    assert.equal(pageText(win).includes('New title'), true);

    // Nothing dictated
    voice.dictated = null;
    assert.equal(await app.page.voiceActions().renameConversation(), null);
    assert.equal(win.calls.length, 3);

    // The page was left while dictating
    voice.dictated = 'Other';
    const actions = app.page.voiceActions();
    app.page.close();
    assert.equal(await actions.renameConversation(), null);
    assert.equal(win.calls.length, 3);
});


test('conversation page, voice actions, delete this conversation', async () => {
    const conversations = {'c1': conversation('c1', twoExchanges())};
    const win = testWindow(chatApi(conversations), '#id=c1&view=chat');
    const voice = new FakeChatVoice();
    const app = await chatApp(win, voice);

    // No
    voice.yesNo = 'no';
    assert.equal(await app.page.voiceActions().deleteThisConversation(), 'notDeleted');
    assert.deepEqual(voice.calls.at(-2), ['askYesNo', 'deleteConversation']);
    assert.equal(win.calls.length, 1);

    // Yes
    voice.yesNo = 'yes';
    const changed = hashChange(win);
    assert.equal(await app.page.voiceActions().deleteThisConversation(), 'deleted');
    await changed;
    assert.deepEqual(win.calls[1], ['deleteConversation', {'id': 'c1'}, 'POST']);
    assert.equal(win.window.location.hash, '');
});
