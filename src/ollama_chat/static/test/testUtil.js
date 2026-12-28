// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {
    Page, appTitle, argsTypes, argsURL, buttonElements, formatCount, formatDate, formatSize, groupSeparator, hashURL, linkElements,
    linkSeparator, linkSpace, markdownTextElements, numberElements, parseDate, parseHash, textElements
} from '../lib/util.js';
import {runTimers, testWindow} from './harness.js';
import test, {mock} from 'node:test';
import assert from 'node:assert/strict';
import {renderElements} from 'element-model/lib/elementModel.js';


// Render element models in a test window's body
function render(elements) {
    const win = testWindow();
    renderElements(win.window.document.body, elements);
    return win;
}


// Dispatch a keyboard event on an element
function key(win, element, type, keyName) {
    element.dispatchEvent(new win.window.KeyboardEvent(type, {'key': keyName}));
}


test('appTitle and argsTypes', () => {
    assert.equal(appTitle, 'Ollama Chat');
    assert.deepEqual(Object.keys(argsTypes).sort(), ['OllamaChatArgs', 'OllamaChatFilterType', 'OllamaChatSort', 'OllamaChatView']);
});


test('parseHash', () => {
    const defaults = {
        'menu': false, 'multiline': false, 'text': false,
        'filterCompatible': true, 'filterMonths': 6, 'filterType': 'All', 'sort': 'Modified'
    };
    assert.deepEqual(parseHash(''), {'args': defaults, 'anchor': null});
    assert.deepEqual(parseHash('#'), {'args': defaults, 'anchor': null});
    assert.deepEqual(
        parseHash('#id=a%20b&menu=true&think=2&view=chat&chat-bottom'),
        {'args': {...defaults, 'id': 'a b', 'menu': true, 'think': 2, 'view': 'chat'}, 'anchor': 'chat-bottom'}
    );
    assert.deepEqual(parseHash('#_top'), {'args': defaults, 'anchor': '_top'});
    assert.deepEqual(parseHash('#view=models&a%20b'), {'args': {...defaults, 'view': 'models'}, 'anchor': 'a b'});
    assert.throws(
        () => parseHash('#view=bogus'),
        {'message': 'Invalid value "bogus" (type "string") for member "view", expected type "OllamaChatView"'}
    );
});


test('hashURL', () => {
    assert.equal(hashURL({}), '#');
    assert.equal(hashURL({}, 'chat-bottom'), '#chat-bottom');
    assert.equal(
        hashURL({'view': 'chat', 'id': 'a b', 'menu': false, 'filterMonths': 6, 'sort': 'Name', 'think': null, 'text': undefined}),
        '#id=a%20b&sort=Name&view=chat'
    );
    assert.equal(hashURL({'view': 'chat', 'id': '1'}, 'a b'), '#id=1&view=chat&a%20b');
});


test('argsURL', () => {
    const args = {...parseHash('#action=template&actionID=t1&menu=true&view=chat').args, 'id': 'c1'};
    assert.equal(argsURL(args), '#id=c1&menu=true&view=chat');
    assert.equal(argsURL(args, {'menu': null, 'think': 1}), '#id=c1&think=1&view=chat');
    assert.equal(argsURL(args, {'action': 'title'}), '#action=title&id=c1&menu=true&view=chat');
    assert.equal(argsURL(args, {'view': 'models'}, {'explicit': true}), '#view=models');
    assert.equal(argsURL(args, null, {'explicit': true}), '#');
    assert.equal(argsURL(args, null, {'anchor': 'chat-bottom'}), '#id=c1&menu=true&view=chat&chat-bottom');
});


test('separators', () => {
    assert.deepEqual(linkSeparator, {'text': '\u00a0|\u00a0'});
    assert.deepEqual(groupSeparator, {'text': '\u00a0\u00a0|\u00a0\u00a0'});
    assert.deepEqual(linkSpace, {'text': '\u00a0\u00a0'});
});


test('linkElements', () => {
    assert.deepEqual(linkElements('Back', '#'), {'html': 'a', 'attr': {'href': '#'}, 'elem': {'text': 'Back'}});
});


test('buttonElements', () => {
    let clicks = 0;
    const win = render(buttonElements('Go', () => {
        clicks += 1;
    }));
    const element = win.window.document.querySelector('a');
    assert.equal(element.outerHTML, '<a class="link-button" role="button" tabindex="0">Go</a>');
    element.click();
    assert.equal(clicks, 1);
    key(win, element, 'keydown', 'Enter');
    assert.equal(clicks, 2);
    key(win, element, 'keydown', 'a');
    assert.equal(clicks, 2);
});


test('textElements', () => {
    let enters = 0;
    const win = render([
        textElements('input1', 'Hello', () => {
            enters += 1;
        }),
        textElements('input2', null)
    ]);
    const input1 = win.window.document.getElementById('input1');
    const input2 = win.window.document.getElementById('input2');
    assert.equal(input1.outerHTML, '<input id="input1" type="text" size="50" value="Hello">');
    assert.equal(input2.outerHTML, '<input id="input2" type="text" size="50">');
    key(win, input1, 'keyup', 'Enter');
    assert.equal(enters, 1);
    key(win, input1, 'keyup', 'a');
    key(win, input2, 'keyup', 'Enter');
    assert.equal(enters, 1);
});


test('numberElements', () => {
    assert.deepEqual(numberElements(2), {'html': 'span', 'attr': {'class': 'voice-number'}, 'elem': {'text': '3.'}});
});


test('markdownTextElements', () => {
    const win = render(markdownTextElements('Hello *world*\n\n```\ncode\n```'));
    const {body} = win.window.document;
    assert.equal(body.querySelector('p').outerHTML, '<p>Hello <em>world</em></p>');
    assert.equal(body.querySelector('pre code').textContent, 'code\n');

    // Code blocks have copy links
    const pre = body.querySelector('pre');
    assert.match(pre.id, /^__markdown_copy_\d+$/);
    assert.match(pre.querySelector('svg').getAttribute('onclick'), /clipboard\.writeText/);
});


test('formatCount', () => {
    assert.equal(formatCount(0), '0.0K');
    assert.equal(formatCount(1500), '1.5K');
    assert.equal(formatCount(7.2e6), '7.2M');
    assert.equal(formatCount(70.6e9), '70.6B');
});


test('formatSize', () => {
    assert.equal(formatSize(1536), '1.5KB');
    assert.equal(formatSize(7.5 * 1048576), '7.5MB');
    assert.equal(formatSize(4.7 * 1073741824), '4.7GB');
});


test('formatDate and parseDate', () => {
    assert.equal(formatDate(new Date(2026, 11, 9)), '2026-12-09');
    assert.equal(formatDate(new Date(2026, 0, 31)), '2026-01-31');
    assert.equal(parseDate('2026-12-19').getTime(), new Date(2026, 11, 19).getTime());
    assert.equal(parseDate('2026-12-19T10:30:00Z').getTime(), Date.UTC(2026, 11, 19, 10, 30));
    assert.equal(formatDate(parseDate('2026-12-19')), '2026-12-19');
});


test('Page', async () => {
    const win = testWindow();
    const app = {'window': win.window};
    const page = new Page(app, {'view': 'chat'});
    assert.equal(page.app, app);
    assert.deepEqual(page.args, {'view': 'chat'});
    assert.equal(page.voiceContext, null);
    assert.equal(page.closed, false);

    // A later call replaces the one before it
    const replaced = mock.fn();
    const later = mock.fn();
    page.later(replaced, 100);
    page.later(later, 200);
    assert.deepEqual(await runTimers(win), [200]);
    assert.deepEqual([replaced.mock.callCount(), later.mock.callCount()], [0, 1]);

    // A closed page's timer is cleared
    page.later(mock.fn(), 300);
    page.close();
    assert.equal(page.closed, true);
    assert.equal(win.timers.size, 0);

    // A timer that runs after the page is closed does nothing
    const page2 = new Page(app, {});
    const closed = mock.fn();
    page2.later(closed, 400);
    const [{fn}] = win.timers.values();
    page2.closed = true;
    fn();
    assert.equal(closed.mock.callCount(), 0);
});
