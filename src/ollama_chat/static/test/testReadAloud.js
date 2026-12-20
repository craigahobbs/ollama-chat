// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {FakePlayback, testWindow} from './harness.js';
import {MarkdownUpVoice} from 'markdown-up/lib/voice.js';
import {ReadAloud} from '../lib/readAloud.js';
import assert from 'node:assert/strict';
import test from 'node:test';


// The saved voice and speaking rate's local storage key
const storageKey = 'ollama-chat-read-aloud';


// A fake application for the read aloud playback - its window, page, and voice control (each records its calls)
function fakeApp(win, {page = null, voice = null} = {}) {
    return {'window': win.window, page, voice};
}


// A fake page or voice control that records its read aloud changes
class ChangeRecorder {
    constructor() {
        this.changes = 0;
    }

    readAloudChanged() {
        this.changes += 1;
    }
}


// A fake page with the text that's read aloud - its element (it records the playback keys it's asked for)
class TextPage extends ChangeRecorder {
    constructor(element) {
        super();
        this.element = element;
        this.keys = [];
    }

    readAloudElement(key) {
        this.keys.push(key);
        return this.element;
    }
}


// A paragraphs element, connected to the document
function textElement(win, paragraphs) {
    const element = win.window.document.createElement('div');
    for (const text of paragraphs) {
        const paragraph = win.window.document.createElement('p');
        paragraph.textContent = text;
        element.append(paragraph);
    }
    win.window.document.body.append(element);
    return element;
}


// Fake CSS Custom Highlight API (jsdom has none) - returns a function that gets the highlighted text (or null)
function fakeHighlights(win) {
    const highlights = new Map();
    win.window.CSS.highlights = highlights;
    win.window.Highlight = class Highlight {
        constructor(range) {
            this.range = range;
        }
    };
    return () => highlights.get('ollama-chat-read-aloud')?.range.toString() ?? null;
}


// Render a playback bar element, connected to the document
function barElement(win) {
    const element = win.window.document.createElement('div');
    win.window.document.body.append(element);
    return element;
}


test('ReadAloud, default voice playback class', () => {
    const win = testWindow();
    const readAloud = new ReadAloud(fakeApp(win));
    assert.equal(readAloud.VoiceClass, MarkdownUpVoice);
    assert.equal(readAloud.state(), null);
    assert.equal(readAloud.text, '');
    assert.equal(readAloud.final, true);
    assert.equal(readAloud.paused, false);

    // No playback - these do nothing
    readAloud.close();
    readAloud.play();
    readAloud.pause();
    readAloud.setText('Hello', true);
    assert.equal(readAloud.voice, null);
    assert.equal(readAloud.text, '');
});


test('ReadAloud, speak, set text, play, pause, and close', () => {
    const win = testWindow();
    const page = new ChangeRecorder();
    const voice = new ChangeRecorder();
    const readAloud = new ReadAloud(fakeApp(win, {page, voice}), FakePlayback);

    // Speak
    const key = {'id': 'c1', 'exchange': 0};
    readAloud.speak('# Title\n\nHello', false, key);
    const playback = readAloud.voice;
    assert.equal(FakePlayback.last, playback);
    assert.deepEqual(playback.calls, [
        ['speak', [{'text': 'Title', 'section': true}, {'text': 'Hello', 'section': false}], false, key]
    ]);
    assert.deepEqual(readAloud.state(), {key, 'playing': true});
    assert.equal(readAloud.text, '# Title\n\nHello');
    assert.equal(readAloud.final, false);
    assert.equal(page.changes, 1);
    assert.equal(voice.changes, 1);

    // Set the text (as the response grows) - the voice control is told
    readAloud.setText('# Title\n\nHello there', true);
    assert.deepEqual(
        playback.calls.at(-1), ['setText', [{'text': 'Title', 'section': true}, {'text': 'Hello there', 'section': false}], true]
    );
    assert.equal(readAloud.text, '# Title\n\nHello there');
    assert.equal(readAloud.final, true);
    assert.equal(voice.changes, 2);

    // Pause (the user paused it)
    readAloud.pause();
    assert.equal(readAloud.paused, true);
    assert.deepEqual(readAloud.state(), {key, 'playing': false});
    assert.equal(page.changes, 2);

    // Play, not by the user - still paused by the user
    readAloud.play(false);
    assert.equal(readAloud.paused, true);
    assert.deepEqual(readAloud.state(), {key, 'playing': true});

    // Play by the user
    readAloud.pause();
    readAloud.play();
    assert.equal(readAloud.paused, false);
    assert.deepEqual(readAloud.state(), {key, 'playing': true});

    // Speak again - it's no longer paused
    readAloud.pause();
    readAloud.speak('Again', true, key);
    assert.equal(readAloud.paused, false);
    assert.equal(readAloud.voice, playback);

    // Close
    readAloud.close();
    assert.equal(readAloud.state(), null);
    assert.deepEqual(
        playback.calls.map(([name]) => name), ['speak', 'setText', 'pause', 'play', 'pause', 'play', 'pause', 'speak', 'close']
    );
});


test('ReadAloud, no page or voice control to tell of changes', () => {
    const win = testWindow();
    const app = fakeApp(win, {'page': {}});
    const readAloud = new ReadAloud(app, FakePlayback);
    readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    readAloud.setText('Hello there', true);
    assert.equal(readAloud.text, 'Hello there');
    app.page = null;
    readAloud.close();
    assert.equal(readAloud.state(), null);
});


test('ReadAloud, the sentence being read is highlighted', () => {
    const win = testWindow();
    const highlighted = fakeHighlights(win);
    const page = new TextPage(textElement(win, ['Title', 'Hello there.', 'Bye!']));
    const readAloud = new ReadAloud(fakeApp(win, {page}), FakePlayback);

    // Speak - its first sentence is highlighted
    const key = {'id': 'c1', 'exchange': 0};
    readAloud.speak('Title\n\nHello there.\n\nBye!', false, key);
    const playback = readAloud.voice;
    assert.equal(highlighted(), 'Title');
    assert.deepEqual(page.keys.at(-1), key);

    // It plays on into the next sentence - it's highlighted (through its ending punctuation)
    playback.next();
    assert.equal(highlighted(), 'Hello there.');
    assert.equal(readAloud.range.toString(), 'Hello there.');

    // Paused by the user, or caught up with the text that isn't complete - it stays highlighted
    readAloud.pause();
    assert.equal(highlighted(), 'Hello there.');
    readAloud.play();
    playback.end();
    assert.equal(highlighted(), 'Hello there.');

    // Past its sentences - none is highlighted
    playback.playback.index = 3;
    readAloud.highlight();
    assert.equal(highlighted(), null);
    assert.equal(readAloud.range, null);

    // The complete text, read to its end - none is highlighted
    playback.playback.index = 2;
    readAloud.highlight();
    assert.equal(highlighted(), 'Bye!');
    readAloud.setText('Title\n\nHello there.\n\nBye!', true);
    readAloud.highlight();
    assert.equal(highlighted(), null);

    // Played again - the text isn't on the page, then it is
    page.element = null;
    readAloud.play();
    assert.equal(highlighted(), null);
    page.element = textElement(win, ['Title', 'Hello there.', 'Bye!']);
    readAloud.highlight();
    assert.equal(highlighted(), 'Bye!');

    // Closed - none is highlighted
    readAloud.close();
    assert.equal(highlighted(), null);
    assert.equal(readAloud.range, null);
});


test('ReadAloud, the sentence being read, no CSS Custom Highlight API', () => {
    const win = testWindow();
    const page = new TextPage(textElement(win, ['Hello.']));
    const readAloud = new ReadAloud(fakeApp(win, {page}), FakePlayback);
    readAloud.speak('Hello.', true, {'id': 'c1', 'exchange': 0});
    assert.equal(readAloud.range.toString(), 'Hello.');
});


test('ReadAloud, the page follows the sentence being read', () => {
    const win = testWindow();
    const sentences = ['One.', 'Two.', 'Three.', 'Four.', 'Five.', 'Six.', 'Seven.', 'Eight.'];
    const page = new TextPage(textElement(win, sentences));
    const readAloud = new ReadAloud(fakeApp(win, {page}), FakePlayback);

    // The sentences' places in the window (768 pixels high) - [top, bottom]
    const rects = {
        'One.': [100, 120], 'Two.': [700, 720], 'Three.': [-50, -30], 'Four.': [300, 320], 'Five.': [400, 420],
        'Six.': [800, 820], 'Seven.': [900, 920], 'Eight.': [950, 970]
    };
    win.window.Range.prototype.getBoundingClientRect = function getBoundingClientRect() {
        const [top, bottom] = rects[this.toString()];
        return {top, bottom};
    };
    readAloud.speak(sentences.join('\n\n'), true, {'id': 'c1', 'exchange': 0});
    const playback = readAloud.voice;
    assert.deepEqual(win.scrolls, []);

    // The next sentence is near the window's bottom - it's scrolled to the window's top quarter
    playback.next();
    assert.deepEqual(win.scrolls, [['by', {'top': 700 - 192, 'behavior': 'smooth'}]]);

    // The next sentence is above the window's top - it's scrolled to the top quarter (instantly, with reduced motion)
    rects['Two.'] = [192, 212];
    win.window.matchMedia = (query) => ({'matches': query === '(prefers-reduced-motion: reduce)'});
    playback.next();
    assert.deepEqual(win.scrolls.at(-1), ['by', {'top': -50 - 192, 'behavior': 'instant'}]);

    // The sentence that was highlighted is above the window (the page is scrolled away) - it doesn't follow
    playback.next();
    assert.equal(win.scrolls.length, 2);

    // The next sentence is in the window - it doesn't scroll
    playback.next();
    assert.equal(win.scrolls.length, 2);

    // The next sentence is below the window, then the sentence that was highlighted is (scrolled away) - it doesn't follow
    playback.next();
    assert.equal(win.scrolls.length, 3);
    playback.next();
    assert.equal(win.scrolls.length, 3);

    // No sentence was highlighted (the text wasn't on the page) - it doesn't follow
    page.element = null;
    readAloud.highlight();
    page.element = textElement(win, sentences);
    rects['Eight.'] = [700, 720];
    playback.next();
    assert.equal(win.scrolls.length, 3);
    assert.equal(readAloud.range.toString(), 'Eight.');

    // Past its sentences - nothing to follow
    playback.next();
    assert.equal(readAloud.range, null);
    assert.equal(win.scrolls.length, 3);
});


test('ReadAloud, saved voice and rate', () => {
    const win = testWindow();
    win.window.localStorage.setItem(storageKey, JSON.stringify({'voice': 'sarah', 'rate': 1.2}));
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);
    readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    assert.deepEqual(readAloud.voice.calls.slice(0, 2), [['setVoice', 'sarah'], ['setRate', 1.2]]);
    assert.equal(readAloud.voice.voice, 'sarah');
    assert.equal(readAloud.voice.rate, 1.2);
});


test('ReadAloud, saved voice and rate, invalid', () => {
    const win = testWindow();
    win.window.localStorage.setItem(storageKey, JSON.stringify({'voice': 7, 'rate': 1.3}));
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);
    readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    assert.deepEqual(readAloud.voice.calls.map(([name]) => name), ['speak']);
    assert.equal(readAloud.voice.voice, null);
    assert.equal(readAloud.voice.rate, 1);
});


test('ReadAloud, saved voice and rate, bad JSON', () => {
    const win = testWindow();
    win.window.localStorage.setItem(storageKey, '{bad');
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);
    readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    assert.deepEqual(readAloud.voice.calls.map(([name]) => name), ['speak']);
});


test('ReadAloud, change rate', () => {
    const win = testWindow();
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);

    // Faster, to the fastest
    assert.equal(readAloud.changeRate(1), true);
    assert.equal(readAloud.voice.rate, 1.1);
    assert.equal(readAloud.changeRate(1), true);
    assert.equal(readAloud.changeRate(1), true);
    assert.equal(readAloud.voice.rate, 1.5);
    assert.equal(readAloud.changeRate(1), false);
    assert.equal(readAloud.voice.rate, 1.5);
    assert.deepEqual(JSON.parse(win.window.localStorage.getItem(storageKey)), {'voice': null, 'rate': 1.5});

    // Slower, to the slowest
    readAloud.voice.setRate(1);
    assert.equal(readAloud.changeRate(-1), true);
    assert.equal(readAloud.voice.rate, 0.8);
    assert.equal(readAloud.changeRate(-1), false);
    assert.deepEqual(JSON.parse(win.window.localStorage.getItem(storageKey)), {'voice': null, 'rate': 0.8});
});


test('ReadAloud, next voice', () => {
    const win = testWindow();
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);
    assert.equal(readAloud.nextVoice(), 'Sarah');
    assert.equal(readAloud.nextVoice(), 'Emma');
    assert.equal(readAloud.nextVoice(), 'Michael');
    assert.deepEqual(JSON.parse(win.window.localStorage.getItem(storageKey)), {'voice': 'michael', 'rate': 1});
});


test('ReadAloud, next voice, voices not loaded', () => {
    const win = testWindow();
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);
    const {voices} = FakePlayback;
    FakePlayback.voices = null;
    try {
        assert.equal(readAloud.nextVoice(), 'Michael');
        assert.deepEqual(readAloud.voice.calls, [['setVoice', 'michael']]);
    } finally {
        FakePlayback.voices = voices;
    }
});


test('ReadAloud, playback bar', () => {
    const win = testWindow();
    const readAloud = new ReadAloud(fakeApp(win), FakePlayback);

    // No bar element, or one that isn't on the page - nothing is rendered
    readAloud.renderBar();
    const element = win.window.document.createElement('div');
    readAloud.barElement = element;
    readAloud.speak('Hello', true, {'id': 'c1', 'exchange': 0});
    assert.equal(element.textContent, '');

    // The bar, while playing
    readAloud.barElement = barElement(win);
    readAloud.renderBar();
    const bar = readAloud.barElement;
    const barText = () => bar.textContent.replace(/\s+/g, ' ');
    const click = (text) => [...bar.querySelectorAll('.link-button')].find((button) => button.textContent === text).click();
    assert.equal(bar.hidden, false);
    assert.equal(barText(), 'Pause | Stop | Voice: Michael | Speed: 1x');

    // Pause and play
    click('Pause');
    assert.equal(readAloud.paused, true);
    assert.equal(barText(), 'Play | Stop | Voice: Michael | Speed: 1x');
    click('Play');
    assert.equal(readAloud.paused, false);
    assert.equal(barText(), 'Pause | Stop | Voice: Michael | Speed: 1x');

    // The voice and speed
    click('Voice: Michael');
    assert.equal(barText(), 'Pause | Stop | Voice: Sarah | Speed: 1x');
    click('Speed: 1x');
    assert.equal(barText(), 'Pause | Stop | Voice: Sarah | Speed: 1.5x');
    assert.deepEqual(JSON.parse(win.window.localStorage.getItem(storageKey)), {'voice': 'sarah', 'rate': 1.5});

    // Stop - the bar is hidden
    click('Stop');
    assert.equal(readAloud.state(), null);
    assert.equal(bar.hidden, true);
    assert.equal(barText(), '');
});
