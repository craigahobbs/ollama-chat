// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {FakeVoiceCommands, clickText, deferred, hashChange, navigate, posts, runTimers, settle, testApp, testWindow} from './harness.js';
import assert from 'node:assert/strict';
import {formatDate} from '../lib/util.js';
import test from 'node:test';


// The available models JSON URL
const availableURL = 'https://craigahobbs.github.io/ollama-chat/models/models.json';

// The index page's response, with no model
const conversationsEmpty = {'conversations': [], 'templates': []};


// The block elements - their text is apart from the text around them
const blockTags = new Set(['BR', 'H1', 'H2', 'P', 'TABLE', 'TD', 'TH']);


// A node's text - its block elements' text apart, and its whitespace collapsed
function nodeText(node) {
    if (node.nodeType === node.TEXT_NODE) {
        return node.data;
    }
    const text = [...node.childNodes].map(nodeText).join('');
    return blockTags.has(node.tagName) ? ` ${text} ` : text;
}


// The texts of the elements matching a selector
function texts(win, selector) {
    return [...win.window.document.querySelectorAll(selector)].map((element) => nodeText(element).replace(/\s+/g, ' ').trim());
}


// The page's text
function mainText(win) {
    return texts(win, 'main')[0];
}


// The page's table rows - each an array of its cells' texts
function tableRows(win, ixTable = 0) {
    const table = win.window.document.querySelectorAll('table')[ixTable];
    return [...table.querySelectorAll('tr')].map((row) => [...row.cells].map((cell) => cell.textContent.replace(/\s+/g, ' ').trim()));
}


// A link's URL, by its text
function linkHref(win, text) {
    return [...win.window.document.querySelectorAll('a[href]')].find((link) => link.textContent === text)?.getAttribute('href') ?? null;
}


// The local date, a number of days ago ("2026-12-09")
function daysAgo(days) {
    const today = new Date();
    return formatDate(new Date(today.getFullYear(), today.getMonth(), today.getDate() - days));
}


// A downloaded model
const model7b = {'id': 'llm:7b', 'name': 'llm', 'parameters': 7e9, 'size': 5046586573, 'modified': '2026-12-01T12:00:00Z'};
const model1b = {'id': 'tiny:1b', 'name': 'tiny', 'parameters': 999e6, 'size': 104857600, 'modified': '2026-11-02T12:00:00Z'};


test('models page', async () => {
    const win = testWindow({
        'getModels': {'model': 'llm:7b', 'models': [model7b, model1b], 'downloading': []},
        'setModel': {},
        'deleteModel': {},
        'downloadModel': {},
        'getConversations': conversationsEmpty
    }, '#view=models');
    await testApp(win);
    assert.equal(win.window.document.title, 'Ollama Chat - Models');
    assert.deepEqual(texts(win, 'main > p, main > h1, main > h2'), [
        'Back', 'Ollama Chat - Models', 'Current Model: llm:7b', 'Download Models', 'Models'
    ]);
    assert.equal(linkHref(win, 'Back'), '#');
    assert.equal(linkHref(win, 'Download Models'), '#view=download');
    assert.deepEqual(tableRows(win), [
        ['', 'Model', 'Parameters', 'Size', 'Modified', ''],
        ['1.', 'llm:7b', '7.0B', '4.7GB', '2026-12-01', 'Select'],
        ['2.', 'tiny:1b', '999.0M', '100.0MB', '2026-11-02', 'Select']
    ]);
    assert.deepEqual(win.calls, [['getModels', null, 'GET']]);
    assert.equal(win.timers.size, 0);

    // Select a model's row
    let changed = hashChange(win);
    await clickText(win, 'Select');
    await changed;
    assert.equal(win.window.location.hash, '#action=model&actionID=llm%3A7b&view=models');
    assert.deepEqual(tableRows(win)[1], ['1.', 'llm:7b', '7.0B', '4.7GB', '2026-12-01', 'Cancel | Delete Update Info']);
    assert.equal(linkHref(win, 'Cancel'), '#view=models');
    assert.equal(linkHref(win, 'Info'), 'https://ollama.com/library/llm');

    // Delete it
    await clickText(win, 'Delete');
    assert.deepEqual(posts(win), [['deleteModel', {'model': 'llm:7b'}]]);
    assert.equal(win.calls.filter(([name]) => name === 'getModels').length, 3);

    // Update it - its download starts, and the models page is shown
    changed = hashChange(win);
    await clickText(win, 'Update');
    await changed;
    assert.deepEqual(posts(win).at(-1), ['downloadModel', {'model': 'llm:7b'}]);
    assert.equal(win.window.location.hash, '#view=models');

    // Select the current model - the index page is shown
    changed = hashChange(win);
    await clickText(win, 'tiny:1b');
    await changed;
    assert.deepEqual(posts(win).at(-1), ['setModel', {'model': 'tiny:1b'}]);
    assert.equal(win.window.location.hash, '');
    assert.match(mainText(win), /Welcome to Ollama Chat!/);
});


test('models page, no models', async () => {
    const win = testWindow({'getModels': {'models': [], 'downloading': []}}, '#view=models');
    await testApp(win);
    assert.deepEqual(texts(win, 'main > p, main > h1, main > h2'), [
        'Back', 'Ollama Chat - Models', 'Download Models', 'Models', 'There are no downloaded models.'
    ]);
});


test('models page, failure', async () => {
    const win = testWindow({'getModels': null}, '#view=models');
    await testApp(win);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Failed to get models Click here to install Ollama');
    assert.equal(linkHref(win, 'Back'), '#');
    assert.equal(linkHref(win, 'Click here to install Ollama'), 'https://ollama.com/download');
});


test('models page, download error', async () => {
    let downloadError = 'Download failed';
    const win = testWindow({'getModels': () => {
        const response = {'models': [model7b], 'downloading': [], downloadError};
        downloadError = undefined;
        return response;
    }}, '#view=models');
    await testApp(win);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Download failed');

    // Back renders the page again - the error is gone
    await clickText(win, 'Back');
    assert.deepEqual(tableRows(win)[1], ['1.', 'llm:7b', '7.0B', '4.7GB', '2026-12-01', 'Select']);
});


test('models page, downloading', async () => {
    const downloading = [
        {'id': 'new:8b', 'status': 'pulling', 'completed': 2621440, 'size': 5242880},
        {'id': 'other:1b', 'status': 'starting', 'completed': 0}
    ];
    const responses = [
        {'model': 'llm:7b', 'models': [model7b], downloading},
        // The same progress - not rendered again
        {'model': 'llm:7b', 'models': [model7b], 'downloading': [{...downloading[0], 'completed': 2621441}, downloading[1]]},
        // More progress - rendered again
        {'model': 'llm:7b', 'models': [model7b], 'downloading': [{...downloading[0], 'completed': 5242880}]},
        // Done - rendered again, and no more refresh
        {'model': 'llm:7b', 'models': [model7b], 'downloading': []}
    ];
    const win = testWindow({'getModels': () => responses.shift(), 'stopModelDownload': {}}, '#view=models');
    await testApp(win);
    assert.deepEqual(texts(win, 'main > h2'), ['Downloading', 'Models']);
    assert.deepEqual(tableRows(win, 0), [
        ['', 'Model', 'Progress', 'Status', ''],
        ['1.', 'new:8b', '50% of 5.0MB', 'pulling', 'Stop'],
        ['2.', 'other:1b', '0%', 'starting', 'Stop']
    ]);

    // The refresh, with the same progress - the page isn't rendered again
    const table = win.window.document.querySelector('table');
    assert.deepEqual(await runTimers(win), [2000]);
    assert.equal(win.window.document.querySelector('table'), table);
    assert.equal(win.timers.size, 1);

    // The refresh, with more progress
    assert.deepEqual(await runTimers(win), [2000]);
    assert.notEqual(win.window.document.querySelector('table'), table);
    assert.deepEqual(tableRows(win, 0)[1], ['1.', 'new:8b', '100% of 5.0MB', 'pulling', 'Stop']);

    // Stop the download
    responses.unshift({'model': 'llm:7b', 'models': [model7b], 'downloading': [downloading[1]]});
    await clickText(win, 'Stop');
    assert.deepEqual(posts(win), [['stopModelDownload', {'model': 'new:8b'}]]);
    assert.deepEqual(tableRows(win, 0)[1], ['1.', 'other:1b', '0%', 'starting', 'Stop']);
    assert.equal(win.timers.size, 1);

    // The refresh - done
    assert.deepEqual(await runTimers(win), [2000]);
    assert.deepEqual(texts(win, 'main > h2'), ['Models']);
    assert.equal(win.timers.size, 0);
    assert.equal(win.calls.length, 6);
});


test('models page, refresh failure and download error', async () => {
    const downloading = [{'id': 'new:8b', 'status': 'pulling', 'completed': 0, 'size': 100}];
    const responses = [
        {'models': [], downloading},
        {'models': [], downloading, 'downloadError': 'Download failed'},
        {'models': [], downloading},
        null
    ];
    const win = testWindow({'getModels': () => responses.shift()}, '#view=models');
    await testApp(win);
    assert.deepEqual(tableRows(win, 0)[1], ['1.', 'new:8b', '0% of 0.1KB', 'pulling', 'Stop']);

    // A download error - shown even though the progress is the same
    assert.deepEqual(await runTimers(win), [2000]);
    assert.equal(win.timers.size, 0);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Download failed');

    // Back renders the page again - then the refresh fails
    await clickText(win, 'Back');
    assert.deepEqual(await runTimers(win), [2000]);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Failed to get models Click here to install Ollama');
});


test('models page, left before its models arrive', async () => {
    const models = deferred();
    const win = testWindow({'getModels': () => models.promise, 'getConversations': conversationsEmpty});
    await testApp(win);
    await navigate(win, '#view=models');
    await navigate(win, '#');
    models.resolve({'models': [model7b], 'downloading': []});
    await settle();
    assert.match(mainText(win), /^Ollama Chat Welcome/);
});


test('models page, left before its refresh arrives', async () => {
    const refresh = deferred();
    const responses = [{'models': [], 'downloading': [{'id': 'new:8b', 'status': 'pulling', 'completed': 0}]}, refresh.promise];
    const win = testWindow({'getModels': () => responses.shift(), 'getConversations': conversationsEmpty}, '#view=models');
    await testApp(win);
    assert.deepEqual(await runTimers(win), [2000]);
    await navigate(win, '#');
    refresh.resolve({'models': [], 'downloading': []});
    await settle();
    assert.match(mainText(win), /^Ollama Chat Welcome/);
    assert.equal(win.timers.size, 0);
});


test('models page, voice actions', async () => {
    const win = testWindow({
        'getModels': {
            'model': 'llm:7b', 'models': [model7b, model1b], 'downloading': [{'id': 'new:8b', 'status': 'pulling', 'completed': 0}]
        },
        'setModel': {},
        'deleteModel': {},
        'downloadModel': {},
        'stopModelDownload': {},
        'getConversations': conversationsEmpty
    }, '#view=models');
    const app = await testApp(win);
    await app.voice.load();
    let actions = app.page.voiceActions();

    // Numbers that aren't on the page
    assert.equal(actions.selectModel({'number': 3}), 'noItem item=model number=3');
    assert.equal(actions.deleteModel({'number': 3}), 'noItem item=model number=3');
    assert.equal(actions.updateModel({'number': 0}), 'noItem item=model number=0');
    assert.equal(actions.stopDownload({'number': 2}), 'noItem item=download number=2');

    // Stop a download
    assert.equal(await actions.stopDownload({'number': 1}), 'okay');
    assert.deepEqual(posts(win), [['stopModelDownload', {'model': 'new:8b'}]]);

    // Delete a model - asked, and not deleted
    actions = app.page.voiceActions();
    let deleted = actions.deleteModel({'number': 2});
    await settle();
    assert.deepEqual(FakeVoiceCommands.last.calls.at(-1), ['ask', 'yesNo', true]);
    assert.deepEqual(win.spoken, ['deleteModel']);
    FakeVoiceCommands.last.answer('no');
    assert.equal(await deleted, 'notDeleted');
    assert.equal(posts(win).length, 1);

    // Delete a model - asked, and deleted
    deleted = actions.deleteModel({'number': 2});
    await settle();
    FakeVoiceCommands.last.answer('yes');
    assert.equal(await deleted, 'deleted');
    assert.deepEqual(posts(win).at(-1), ['deleteModel', {'model': 'tiny:1b'}]);

    // Update a model - the models page is shown (from a selected row)
    await navigate(win, '#action=model&actionID=llm%3A7b&view=models');
    let changed = hashChange(win);
    assert.equal(await app.page.voiceActions().updateModel({'number': 1}), 'downloading');
    await changed;
    assert.deepEqual(posts(win).at(-1), ['downloadModel', {'model': 'llm:7b'}]);
    assert.equal(win.window.location.hash, '#view=models');

    // Select a model - the index page is shown
    changed = hashChange(win);
    assert.equal(await app.page.voiceActions().selectModel({'number': 2}), 'modelSelected');
    await changed;
    assert.deepEqual(posts(win).at(-1), ['setModel', {'model': 'tiny:1b'}]);
    assert.equal(app.page.voiceContext, 'homePage');
});


// The available models - sorted by name: alpha, beta, delta, epsilon, gamma
const availableModels = [
    {
        'name': 'alpha', 'description': 'The alpha model', 'modified': daysAgo(10), 'downloads': 5000, 'capabilities': ['vision', 'tools'],
        'variants': [
            {'id': 'alpha:1b', 'size': '1b', 'parameters': 1e9},
            {'id': 'alpha:70b', 'size': '70b', 'parameters': 70e9},
            {'id': 'alpha:cloud', 'size': 'cloud', 'parameters': 600e9, 'cloud': true},
            {'id': 'alpha:7b-mlx', 'size': '7b-mlx', 'parameters': 7e9, 'mlx': true}
        ]
    },
    {
        'name': 'gamma', 'description': 'The gamma model', 'modified': daysAgo(400), 'downloads': 5000,
        'variants': [{'id': 'gamma:3b', 'size': '3b', 'parameters': 3e9}]
    },
    {
        'name': 'beta', 'description': 'The beta model', 'modified': daysAgo(100), 'downloads': 2e6, 'capabilities': ['embedding'],
        'variants': [{'id': 'beta:1b', 'size': '1b', 'parameters': 1e9}]
    },
    {
        'name': 'delta', 'description': 'The delta model', 'modified': daysAgo(400), 'downloads': 5000, 'capabilities': ['decision'],
        'variants': [{'id': 'delta:2b', 'size': '2b', 'parameters': 2e9}]
    },
    {
        'name': 'epsilon', 'description': 'The epsilon model', 'modified': daysAgo(400), 'downloads': 7000, 'capabilities': ['thinking'],
        'variants': [{'id': 'epsilon:cloud', 'size': 'cloud', 'parameters': 1e12, 'cloud': true}]
    }
];


// The download page's shown model names
function shownModels(win) {
    return texts(win, 'main > h2');
}


test('download page', async () => {
    const win = testWindow({
        'getSystemInfo': {'memory': 16e9, 'mlx': false},
        [availableURL]: availableModels,
        'downloadModel': {},
        'getModels': {'models': [], 'downloading': []}
    }, '#view=download');
    await testApp(win);
    assert.equal(win.window.document.title, 'Ollama Chat - Download');
    assert.deepEqual(win.calls, [['getSystemInfo', null, 'GET'], [availableURL, null, 'GET']]);
    assert.deepEqual(texts(win, 'main > p').slice(0, 6), [
        'Back',
        'Recent: 1 month | 3 months | 6 months | All',
        'Show: Compatible | All',
        'Type: All | Local | Cloud | MLX',
        'Capability: Chat | All | Vision | Tools | Thinking | Embedding | Audio | Decision',
        'Sort: Downloads | Modified | Name'
    ]);
    assert.equal(linkHref(win, 'Back'), '#view=models');

    // The default filters - the chat models of the last 6 months, their compatible variants
    assert.deepEqual(shownModels(win), ['1.alpha']);
    assert.deepEqual(texts(win, 'main > p').slice(6), [
        'The alpha model',
        `Variants: 1b, cloud Capabilities: vision, tools Downloads: 5.0K Modified: ${daysAgo(10)}`,
        'Download | Info'
    ]);
    assert.equal(linkHref(win, 'Info'), 'https://ollama.com/library/alpha');

    // The filter links - the current filters aren't links
    assert.deepEqual(
        ['1 month', '3 months', '6 months', 'All', 'Compatible', 'Local', 'Chat', 'Vision', 'Decision', 'Downloads', 'Modified', 'Name']
            .map((text) => linkHref(win, text)),
        [
            '#filterMonths=1&view=download', '#filterMonths=3&view=download', null, '#filterMonths=0&view=download', null,
            '#filterType=Local&view=download', null, '#filterCapability=vision&view=download',
            '#filterCapability=decision&view=download', '#sort=Downloads&view=download', null, '#sort=Name&view=download'
        ]
    );

    // Choose a model to download - its compatible variants
    let changed = hashChange(win);
    await clickText(win, 'Download');
    await changed;
    assert.equal(win.window.location.hash, '#action=model&actionID=alpha&view=download');
    assert.deepEqual(texts(win, 'main > p').slice(8), ['Cancel', '1.alpha:1b', '2.alpha:cloud']);
    assert.equal(linkHref(win, 'Cancel'), '#view=download');
    assert.equal(linkHref(win, 'Info'), null);

    // Download a variant - the models page is shown
    changed = hashChange(win);
    await clickText(win, 'alpha:cloud');
    await changed;
    assert.deepEqual(posts(win), [['downloadModel', {'model': 'alpha:cloud'}]]);
    assert.equal(win.window.location.hash, '#view=models');
});


test('download page, filters and sorts', async () => {
    const win = testWindow({'getSystemInfo': {'memory': 16e9, 'mlx': true}, [availableURL]: availableModels});
    await testApp(win);

    // All - sorted by modified
    await navigate(win, '#filterCapability=All&filterCompatible=false&filterMonths=0&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.beta', '3.epsilon', '4.delta', '5.gamma']);
    assert.match(mainText(win), /The alpha model Variants: 1b, 70b, cloud, 7b-mlx Capabilities/);
    assert.match(mainText(win), /The gamma model Variants: 3b Downloads: 5.0K Modified/);

    // Sorted by downloads, and by name
    await navigate(win, '#filterCapability=All&filterCompatible=false&filterMonths=0&sort=Downloads&view=download');
    assert.deepEqual(shownModels(win), ['1.beta', '2.epsilon', '3.alpha', '4.delta', '5.gamma']);
    await navigate(win, '#filterCapability=All&filterCompatible=false&filterMonths=0&sort=Name&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.beta', '3.delta', '4.epsilon', '5.gamma']);

    // The compatible models - MLX is supported
    await navigate(win, '#filterCapability=All&filterMonths=0&sort=Name&view=download');
    assert.match(mainText(win), /The alpha model Variants: 1b, cloud, 7b-mlx Capabilities/);

    // The recent models
    await navigate(win, '#filterCapability=All&filterMonths=1&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha']);
    await navigate(win, '#filterCapability=All&filterMonths=12&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.beta']);

    // The type filters
    await navigate(win, '#filterMonths=0&filterType=Cloud&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.epsilon']);
    assert.match(mainText(win), /The alpha model Variants: cloud Capabilities/);
    await navigate(win, '#filterMonths=0&filterType=MLX&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha']);
    assert.match(mainText(win), /The alpha model Variants: 7b-mlx Capabilities/);
    await navigate(win, '#filterMonths=0&filterType=Local&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.gamma']);

    // The capability filters - chat (the default) hides the decision and embedding models
    await navigate(win, '#filterMonths=0&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.epsilon', '3.gamma']);
    await navigate(win, '#filterCapability=embedding&filterMonths=0&view=download');
    assert.deepEqual(shownModels(win), ['1.beta']);
    await navigate(win, '#filterCapability=thinking&filterMonths=0&view=download');
    assert.deepEqual(shownModels(win), ['1.epsilon']);
    await navigate(win, '#filterCapability=audio&filterMonths=0&view=download');
    assert.deepEqual(shownModels(win), []);
});


test('download page, compatibility', async () => {
    let systemInfo = {'memory': -1, 'mlx': false};
    const win = testWindow({'getSystemInfo': () => systemInfo, [availableURL]: availableModels}, '#filterMonths=0&view=download');
    await testApp(win);

    // Unknown memory - only the MLX variants aren't compatible
    assert.match(mainText(win), /The alpha model Variants: 1b, 70b, cloud Capabilities/);

    // Little memory - only the cloud variants are compatible
    systemInfo = {'memory': 1e8, 'mlx': true};
    await navigate(win, '#filterMonths=0&sort=Name&view=download');
    assert.deepEqual(shownModels(win), ['1.alpha', '2.epsilon']);
    assert.match(mainText(win), /The alpha model Variants: cloud Capabilities/);
});


test('download page, failures', async () => {
    const win = testWindow({'getSystemInfo': null, [availableURL]: availableModels}, '#view=download');
    await testApp(win);
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Failed to get system info');

    win.api.getSystemInfo = {'memory': 16e9, 'mlx': false};
    win.api[availableURL] = null;
    await navigate(win, '#sort=Name&view=download');
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Failed to get available models');

    win.api[availableURL] = [];
    await navigate(win, '#sort=Downloads&view=download');
    assert.equal(mainText(win), 'Back Ollama Chat ERROR: Failed to get available models');
});


test('download page, left before its responses arrive', async () => {
    const systemInfo = deferred();
    const available = deferred();
    const win = testWindow({
        'getSystemInfo': () => systemInfo.promise,
        [availableURL]: () => available.promise,
        'getConversations': conversationsEmpty
    });
    await testApp(win);

    // Left before the system info arrives
    await navigate(win, '#view=download');
    await navigate(win, '#');
    systemInfo.resolve({'memory': 16e9, 'mlx': false});
    await settle();
    assert.match(mainText(win), /^Ollama Chat Welcome/);
    assert.equal(win.calls.filter(([name]) => name === availableURL).length, 0);

    // Left before the available models arrive
    await navigate(win, '#view=download');
    await navigate(win, '#');
    available.resolve(availableModels);
    await settle();
    assert.match(mainText(win), /^Ollama Chat Welcome/);
});


test('download page, static mode', async () => {
    const win = testWindow({[availableURL]: availableModels}, '#action=model&actionID=alpha&view=models');
    const app = await testApp(win, {'staticMode': true});
    assert.equal(app.voice, null);
    assert.equal(win.window.document.title, 'Ollama Models');
    assert.deepEqual(win.calls, [[availableURL, null, 'GET']]);

    // No Back link, no compatibility filter, all capabilities, no numbers, and no downloads
    assert.deepEqual(texts(win, 'main > p').slice(0, 4), [
        'Recent: 1 month | 3 months | 6 months | All',
        'Type: All | Local | Cloud | MLX',
        'Capability: Chat | All | Vision | Tools | Thinking | Embedding | Audio | Decision',
        'Sort: Downloads | Modified | Name'
    ]);
    assert.equal(linkHref(win, 'Back'), null);
    assert.equal(linkHref(win, 'Chat'), '#filterCapability=Chat&view=models');
    assert.deepEqual(shownModels(win), ['alpha', 'beta']);
    assert.deepEqual(texts(win, 'main > p').slice(4, 7), [
        'The alpha model',
        `Variants: 1b, 70b, cloud, 7b-mlx Capabilities: vision, tools Downloads: 5.0K Modified: ${daysAgo(10)}`,
        'Info'
    ]);
    assert.equal(win.window.document.querySelectorAll('.variant').length, 0);
});


test('download page, voice actions', async () => {
    const win = testWindow({
        'getSystemInfo': {'memory': 16e9, 'mlx': false},
        [availableURL]: availableModels,
        'downloadModel': {},
        'getModels': {'models': [], 'downloading': []}
    }, '#view=download');
    const app = await testApp(win);
    await app.voice.load();
    assert.equal(app.page.voiceContext, 'downloadPage');

    // A filter or sort - the page is shown with it
    const check = async (id, values, hash, said = 'okay') => {
        const changed = hashChange(win);
        assert.equal(app.page.voiceActions()[id](values), said);
        await changed;
        assert.equal(win.window.location.hash, hash);
    };
    await check('sortModels', {'sortBy': 'Name'}, '#sort=Name&view=download');
    await check(
        'filterModels', {'modelFilter': 'All'}, '#filterCapability=All&filterCompatible=false&filterMonths=0&sort=Name&view=download'
    );
    await check('filterModels', {'modelFilter': 'Compatible'}, '#filterCapability=All&filterMonths=0&sort=Name&view=download');
    await check('filterModels', {'modelFilter': 'MLX'}, '#filterCapability=All&filterMonths=0&filterType=MLX&sort=Name&view=download');
    await check(
        'filterModels', {'modelFilter': 'Vision'}, '#filterCapability=vision&filterMonths=0&filterType=MLX&sort=Name&view=download'
    );
    await check('filterModels', {'modelFilter': 'Chat'}, '#filterCapability=Chat&filterMonths=0&filterType=MLX&sort=Name&view=download');
    await check('recentModels', {'recent': '3'}, '#filterCapability=Chat&filterMonths=3&filterType=MLX&sort=Name&view=download');
    await check('resetFilters', {}, '#view=download');

    // Choose a model to download - not on the page, then on it
    let actions = app.page.voiceActions();
    assert.equal(actions.showModel({'number': 2}), 'noItem item=model number=2');
    assert.equal(actions.downloadVariant({'number': 1}), 'noItem item=variant number=1');
    await check('showModel', {'number': 1}, '#action=model&actionID=alpha&view=download', 'chooseVariant');

    // Download a variant - not on the page, then on it
    actions = app.page.voiceActions();
    assert.equal(actions.downloadVariant({'number': 3}), 'noItem item=variant number=3');
    const changed = hashChange(win);
    assert.equal(await actions.downloadVariant({'number': 2}), 'downloading');
    await changed;
    assert.deepEqual(posts(win), [['downloadModel', {'model': 'alpha:cloud'}]]);
    assert.equal(win.window.location.hash, '#view=models');
});
