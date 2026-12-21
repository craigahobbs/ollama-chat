// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

import {DownloadPage, ModelsPage} from '../lib/models.js';
import {
    FakePlayback, FakeResponses, FakeVoiceCommands, clickText, fakeModules, fakeSpeak, navigate, pageText, runTimers, settle, testApp,
    testWindow
} from './harness.js';
import {TemplatePage, VariablesPage} from '../lib/template.js';
import {VoiceControl, conversationEndInstructions, conversationInstructions, importVoice} from '../lib/voice.js';
import {readFileSync, readdirSync} from 'node:fs';
import {ConversationPage} from '../lib/conversation.js';
import {IndexPage} from '../lib/index.js';
import assert from 'node:assert/strict';
import commandsModel from '../commands.json' with {'type': 'json'};
import responsesModel from '../responses.json' with {'type': 'json'};
import test from 'node:test';


// The fake audio context - the voice control makes one (in a click) for its speech
class FakeAudioContext {
    constructor(options) {
        this.options = options;
        this.resumes = 0;
        FakeAudioContext.last = this;
    }

    resume() {
        this.resumes += 1;
    }
}
FakeAudioContext.last = null;


// The spoken replies - the fake's text (the key, with its values), for a key that's in responses.json
class CheckedResponses extends FakeResponses {
    text(key, values = {}) {
        assert.ok(key in responsesModel.responses, `Unknown response "${key}"`);
        return super.text(key, values);
    }
}


// The fake voice modules, with the checked spoken replies
const checkedModules = async () => ({...await fakeModules()(), 'Responses': CheckedResponses});


// The home page's conversations and templates
const conversationsResponse = {
    'model': 'llm',
    'conversations': [
        {'id': 'c1', 'title': 'One', 'model': 'llm', 'generating': false},
        {'id': 'c2', 'title': 'Two', 'model': 'llm', 'generating': true}
    ],
    'templates': [{'id': 't1', 'title': 'Plain'}, {'id': 't2', 'title': 'Variables'}]
};


// A conversation response - a copy of its exchanges, as the back-end's are
function conversationResponse(id, exchanges, generating = false) {
    return {'conversation': {
        id, 'model': 'llm', 'title': `Title ${id}`, generating, 'exchanges': exchanges.map((exchange) => ({...exchange}))
    }};
}


// Create the application in a test window, with the fake audio context and the checked spoken replies
async function voiceApp(api = {}, hash = '') {
    const win = testWindow({'getConversations': conversationsResponse, ...api}, hash);
    win.window.AudioContext = FakeAudioContext;
    FakeVoiceCommands.last = null;
    FakePlayback.last = null;
    const app = await testApp(win, {'voice': {'importModules': checkedModules, 'speak': fakeSpeak(win)}});
    return {win, app};
}


// Turn voice control on - the fake voice commands
async function voiceOn(app) {
    await app.voice.start();
    return FakeVoiceCommands.last;
}


// Wait for the next location hash change, and its page's render
function hashChange(win) {
    return new Promise((resolve) => {
        win.window.addEventListener('hashchange', resolve, {'once': true});
    }).then(settle);
}


// Finish the speeches that are being said
async function finishSpeech(win) {
    for (const speech of win.speeches) {
        speech.finish();
    }
    await settle();
}


// Act on a command (a choice event) - what's said (each speech is finished)
async function choose(win, id, values = {}) {
    const count = win.spoken.length;
    FakeVoiceCommands.last.emit('choice', {id, values});
    await settle();
    const said = win.spoken.slice(count);
    await finishSpeech(win);
    return said;
}


// The voice controls' elements
function controls(win) {
    const {document} = win.window;
    const caption = document.querySelector('.voice-caption');
    return {
        'button': document.querySelector('.voice-button'),
        'panelButton': document.querySelector('.voice-panel-button'),
        'panel': document.querySelector('.voice-panel'),
        caption,
        'heard': caption.querySelector('.voice-heard').textContent,
        'said': caption.querySelector('.voice-said').textContent,
        'answers': caption.querySelector('.voice-answers')
    };
}


// The caption timers' count
function captionTimers(win) {
    return [...win.timers.values()].filter(({ms}) => ms === 7000).length;
}


// The voice commands' calls of a method
function voiceCalls(voice, name) {
    return voice.calls.filter(([callName]) => callName === name);
}


test('voice control turns on with a click, and off', async () => {
    const {win, app} = await voiceApp();
    const {button, caption} = controls(win);
    assert.equal(button.dataset.state, 'off');
    assert.equal(button.getAttribute('aria-pressed'), 'false');
    assert.equal(button.title, 'Turn on voice control');
    assert.equal(caption.hidden, true);
    assert.equal(win.window.document.documentElement.classList.contains('voice-on'), false);

    // Turn it on - the home page refreshes while a conversation generates
    button.click();
    for (let tries = 0; tries < 100 && !(FakeVoiceCommands.last?.listening ?? false); tries++) {
        await new Promise((resolve) => {
            setTimeout(resolve, 5);
        });
    }
    await settle();
    const voice = FakeVoiceCommands.last;
    assert.equal(voice.listening, true);
    assert.deepEqual(voice.calls, [['setContext', 'homePage'], ['start']]);
    assert.equal(voice.commands, (await import('../voice/commands.js')).default);
    assert.deepEqual(voice.options, {'stopCommands': ['stop', 'cancel', 'stopReading']});
    assert.deepEqual(FakeAudioContext.last.options, {'sampleRate': 24000});
    assert.equal(FakeAudioContext.last.resumes, 2);
    assert.equal(button.dataset.state, 'listening');
    assert.equal(button.getAttribute('aria-pressed'), 'true');
    assert.equal(button.getAttribute('aria-label'), 'Listening - turn off voice control');
    assert.equal(win.window.document.documentElement.classList.contains('voice-on'), true);
    assert.equal(controls(win).heard, '');
    assert.equal(controls(win).said, 'Listening - say "help" to hear what you can say.');
    assert.equal(win.window.document.querySelector('.voice-said').classList.contains('voice-quiet'), true);
    assert.equal(caption.hidden, false);

    // The caption is hidden after a few seconds
    assert.deepEqual(await runTimers(win), [2000, 7000]);
    assert.equal(caption.hidden, true);

    // Turn it off
    button.click();
    await settle();
    assert.equal(voice.listening, false);
    assert.deepEqual(voiceCalls(voice, 'stop'), [['stop']]);
    assert.equal(button.dataset.state, 'off');
    assert.equal(win.window.document.documentElement.classList.contains('voice-on'), false);
    assert.equal(FakeAudioContext.last.resumes, 3);
    assert.equal(app.voice.loading !== null, true);
});


test('voice control fails to load', async () => {
    const win = testWindow({'getConversations': conversationsResponse});
    win.window.AudioContext = FakeAudioContext;
    let imports = 0;
    const failing = fakeModules('Bad module');
    const importModules = () => {
        imports += 1;
        return failing();
    };
    const app = await testApp(win, {'voice': {importModules, 'speak': fakeSpeak(win)}});
    await app.voice.start();
    assert.equal(controls(win).button.dataset.state, 'off');
    assert.equal(controls(win).heard, '');
    assert.equal(controls(win).said, 'Voice control failed to load: Bad module');
    assert.equal(app.voice.voice, null);
    assert.equal(app.voice.loading, null);

    // It tries again
    await app.voice.toggle();
    assert.equal(imports, 2);
    assert.equal(controls(win).button.dataset.state, 'off');

    // The conversation mode button tries, too - there's no conversation mode
    await navigate(win, '#view=chat');
    await app.voice.toggleConversation();
    assert.equal(imports, 3);
    assert.equal(app.voice.conversationState(), null);
    assert.equal(controls(win).said, 'Voice control failed to load: Bad module');
});


test('voice control fails to start', async () => {
    const {win, app} = await voiceApp();
    FakeVoiceCommands.startError = 'No microphone';
    try {
        await assert.rejects(app.voice.start(), {'message': 'No microphone'});
    } finally {
        FakeVoiceCommands.startError = null;
    }
    assert.equal(controls(win).button.dataset.state, 'loading');

    // The voice commands report a start failure as an error, and turn off - no listening caption
    const voice = FakeVoiceCommands.last;
    voice.start = () => {
        voice.stop();
        voice.emit('error', {'message': 'The microphone is busy'});
        return Promise.resolve();
    };
    await app.voice.start();
    assert.equal(controls(win).button.dataset.state, 'off');
    assert.equal(controls(win).said, 'The microphone is busy');
    assert.equal(controls(win).panel.dataset.status, 'Error: The microphone is busy');
});


test('voice event handlers', async () => {
    const {win, app} = await voiceApp();
    const voice = await voiceOn(app);
    const {button, panel} = controls(win);

    // The state's message
    voice.emit('state', {'state': 'listening', 'message': 'Listening to the microphone'});
    assert.equal(panel.dataset.status, 'Listening to the microphone');

    // Audio level
    voice.emit('speech', {});
    assert.equal(button.dataset.state, 'hearing');
    voice.emit('level', {'level': 30, 'noise': 15});
    assert.equal(button.style.getPropertyValue('--level'), '0.50');
    voice.emit('level', {'level': 90, 'noise': 15});
    assert.equal(button.style.getPropertyValue('--level'), '1.00');
    voice.emit('level', {'level': 10, 'noise': 15});
    assert.equal(button.style.getPropertyValue('--level'), '0.00');
    assert.equal(button.getAttribute('aria-label'), 'Hearing you');

    // Transcripts - not a command
    const transcript = {'text': 'what', 'match': null, 'filler': false, 'echo': null, 'acted': false, 'dictation': null};
    voice.emit('transcript', transcript);
    assert.equal(button.dataset.state, 'listening');
    assert.equal(button.style.getPropertyValue('--level'), '0');
    assert.equal(controls(win).heard, '"what"');
    assert.equal(controls(win).said, 'Not a command - say "help" to hear what you can say.');

    // A match
    voice.emit('transcript', {...transcript, 'text': 'go home', 'match': {'id': 'home'}});
    assert.equal(controls(win).heard, '"go home"');
    assert.equal(controls(win).said, '');

    // Acted
    voice.emit('transcript', {...transcript, 'text': 'yes', 'acted': true});
    assert.equal(controls(win).heard, '"yes"');

    // Dictated
    voice.emit('transcript', {...transcript, 'text': 'hello', 'dictation': 'Hello there'});
    assert.equal(controls(win).heard, '"Hello there"');

    // A filler, an echo, and nothing - the caption is unchanged (but for the filler's)
    voice.emit('transcript', {...transcript, 'text': 'um', 'match': {'id': 'home'}, 'filler': true});
    assert.equal(controls(win).heard, '"um"');
    voice.emit('transcript', {...transcript, 'text': 'echo', 'echo': 'the page said'});
    assert.equal(controls(win).heard, '"um"');
    voice.emit('transcript', {...transcript, 'text': ''});
    assert.equal(controls(win).heard, '"um"');

    // While speaking, the state stays speaking
    const said = app.voice.say('Hello');
    assert.equal(button.dataset.state, 'speaking');
    assert.equal(captionTimers(win), 0);
    voice.emit('speech', {});
    voice.emit('transcript', transcript);
    assert.equal(button.dataset.state, 'speaking');
    assert.equal(button.getAttribute('aria-label'), 'Speaking');
    assert.deepEqual(voiceCalls(voice, 'speaking'), [['speaking', 'Hello']]);

    // Talking over the speech (an answer) stops it
    voice.emit('answer', {'id': 'yes'});
    assert.equal(win.speeches[0].stopped, true);
    assert.equal(app.voice.speech, null);
    await said;
    assert.equal(button.dataset.state, 'speaking');

    // A transcript when not listening
    voice.listening = false;
    voice.emit('transcript', transcript);
    assert.equal(button.dataset.state, 'off');

    // An error
    voice.emit('error', {'message': 'Something broke'});
    assert.equal(panel.dataset.status, 'Error: Something broke');
    assert.equal(controls(win).heard, '');
    assert.equal(controls(win).said, 'Something broke');
});


test('voice say and its caption', async () => {
    const {win, app} = await voiceApp();
    await voiceOn(app);
    await runTimers(win);

    // Say nothing
    await app.voice.say(null);
    assert.deepEqual(win.spoken, []);

    // Say something - the caption stays while it's said
    const said = app.voice.say('Hello');
    assert.deepEqual(win.spoken, ['Hello']);
    assert.equal(controls(win).said, 'Hello');
    assert.equal(controls(win).caption.hidden, false);
    assert.equal(captionTimers(win), 0);

    // Saying something else stops it
    const said2 = app.voice.say('Goodbye');
    assert.equal(win.speeches[0].stopped, true);
    await said;
    assert.equal(controls(win).button.dataset.state, 'speaking');
    await finishSpeech(win);
    await said2;
    assert.equal(controls(win).button.dataset.state, 'listening');
    assert.equal(captionTimers(win), 1);
    await runTimers(win);
    assert.equal(controls(win).caption.hidden, true);

    // A speech that fails
    const failed = app.voice.say('Oops');
    win.speeches.at(-1).finish(Promise.reject(new Error('No audio')));
    await failed;
    assert.equal(controls(win).button.dataset.state, 'listening');

    // A speech that finishes after voice control is off
    const offSaid = app.voice.say('Bye');
    FakeVoiceCommands.last.listening = false;
    await finishSpeech(win);
    await offSaid;
    assert.equal(controls(win).button.dataset.state, 'off');
});


test('voice questions', async () => {
    const {win, app} = await voiceApp();
    const voice = await voiceOn(app);
    await runTimers(win);

    // A question shows its answers (the caption stays while it's open)
    const asked = app.voice.askYesNo('Delete it?');
    await settle();
    assert.deepEqual(voiceCalls(voice, 'ask'), [['ask', 'yesNo', true]]);
    assert.equal(controls(win).answers.hidden, false);
    await finishSpeech(win);
    assert.equal(captionTimers(win), 0);

    // The answers' links
    await clickText(win, 'Yes');
    assert.deepEqual(voiceCalls(voice, 'answer'), [['answer', 'yes']]);
    assert.equal(await asked, 'yes');
    assert.equal(controls(win).answers.hidden, true);
    assert.equal(captionTimers(win), 1);
    const asked2 = app.voice.askYesNo('Delete it?');
    await settle();
    await clickText(win, 'No');
    assert.deepEqual(voiceCalls(voice, 'answer'), [['answer', 'yes'], ['answer', 'no']]);
    assert.equal(await asked2, 'no');

    // No question is open - an answer's link does nothing
    assert.equal(voice.answer('yes'), false);

    // Help, with the question open
    const asked4 = app.voice.askYesNo('Delete it?');
    await settle();
    assert.deepEqual(await choose(win, 'help'), ['help homePage yesNo']);
    voice.closeQuestion(null);
    assert.equal(await asked4, null);
});


test('voice panel', async () => {
    const {win, app} = await voiceApp();
    const {panel, panelButton} = controls(win);
    assert.equal(panel.hidden, true);
    assert.equal(panelButton.getAttribute('aria-expanded'), 'false');

    // Show it - voice control is off
    panelButton.click();
    assert.equal(panel.hidden, false);
    assert.equal(panelButton.getAttribute('aria-expanded'), 'true');
    assert.equal(
        panel.textContent,
        'Voice control: Off' +
            'Turn on voice control (the microphone button), then say "help" to hear what you can say.' +
            'Speech is recognized in this page - no audio leaves your computer.'
    );

    // Voice control on - the page's help
    const voice = await voiceOn(app);
    voice.emit('state', {'state': 'listening', 'message': 'Listening'});
    assert.equal(
        panel.textContent,
        'Voice control: ListeningHelp homePageSpeech is recognized in this page - no audio leaves your computer.'.replace('Help', 'help')
    );

    // Another page's help
    await navigate(win, '#view=chat');
    assert.equal(panel.querySelectorAll('p')[1].textContent, 'help chatPage');

    // Hide it - it isn't rendered
    panelButton.click();
    assert.equal(panel.hidden, true);
    assert.equal(panelButton.getAttribute('aria-expanded'), 'false');
    voice.emit('state', {'state': 'listening', 'message': 'Still listening'});
    assert.equal(panel.dataset.status, 'Still listening');
    assert.equal(panel.querySelector('p').textContent, 'Voice control: Listening');
});


test('voice application actions', async () => {
    const {win, app} = await voiceApp({'getModels': null});
    const voice = await voiceOn(app);

    // Navigation
    let changed = hashChange(win);
    assert.deepEqual(await choose(win, 'models'), ['going page=the models']);
    await changed;
    assert.equal(win.window.location.hash, '#view=models');
    assert.deepEqual(voice.calls.at(-1), ['setContext', 'modelsPage']);
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'downloadModels'), ['going page=the model downloads']);
    await changed;
    assert.equal(win.window.location.hash, '#view=download');
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'chat'), ['going page=a new conversation']);
    await changed;
    assert.equal(win.window.location.hash, '#view=chat');
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'home'), ['going page=the home page']);
    await changed;
    assert.equal(win.window.location.hash, '');
    assert.equal(pageText(win).startsWith('Ollama Chat'), true);

    // Home again - it's rendered again
    const getCount = win.calls.filter(([name]) => name === 'getConversations').length;
    assert.deepEqual(await choose(win, 'home'), ['going page=the home page']);
    assert.equal(win.calls.filter(([name]) => name === 'getConversations').length, getCount + 1);

    // Back
    let backs = 0;
    win.window.history.back = () => {
        backs += 1;
    };
    assert.deepEqual(await choose(win, 'goBack'), []);
    assert.equal(backs, 1);

    // Help
    assert.deepEqual(await choose(win, 'help'), ['help homePage']);

    // Scrolling
    win.scrolls.length = 0;
    assert.deepEqual(await choose(win, 'scrollUp'), []);
    assert.deepEqual(await choose(win, 'scrollDown'), []);
    assert.deepEqual(await choose(win, 'scrollTop'), []);
    assert.deepEqual(await choose(win, 'scrollBottom'), []);
    const height = win.window.innerHeight;
    assert.deepEqual(win.scrolls, [['by', 0, -0.8 * height], ['by', 0, 0.8 * height], [0, 0], [0, 0]]);

    // Nothing to do here
    assert.deepEqual(await choose(win, 'stop'), ['nothingToStop']);
    assert.deepEqual(await choose(win, 'cancel'), ['nothingToCancel']);
    assert.deepEqual(await choose(win, 'submit'), ['nothingToSend']);
    assert.deepEqual(await choose(win, 'readAloud'), ['notHere']);

    // Social
    assert.deepEqual(await choose(win, 'greeting'), ['greeting']);
    assert.deepEqual(await choose(win, 'thanks'), ['thanks']);
    assert.deepEqual(await choose(win, 'frustration'), ['frustration']);

    // Stop listening - after saying so
    voice.emit('choice', {'id': 'stopListening', 'values': {}});
    await settle();
    assert.deepEqual(win.spoken.at(-1), 'stopListening');
    assert.equal(voice.listening, true);
    await finishSpeech(win);
    assert.equal(voice.listening, false);
    assert.equal(controls(win).button.dataset.state, 'off');
});


test('voice dictation', async () => {
    const {win, app} = await voiceApp({}, '#view=chat');

    // The prompt had the focus
    const prompt = win.window.document.getElementById('ollama-chat-prompt');
    assert.equal(app.voice.lastInput, prompt);
    const voice = await voiceOn(app);

    // Focusing a button isn't dictation's input
    win.window.document.querySelector('.voice-button').focus();
    assert.equal(app.voice.lastInput, prompt);

    // Dictate into the prompt
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    assert.deepEqual(win.spoken, ['dictate']);
    assert.deepEqual(voiceCalls(voice, 'dictate'), [['dictate', ['cancel', 'stopListening', 'help'], true]]);
    assert.equal(captionTimers(win), 0);
    await finishSpeech(win);
    assert.equal(captionTimers(win), 0);
    voice.dictated('Hello there');
    await settle();
    assert.equal(prompt.value, 'Hello there');
    assert.equal(win.window.document.activeElement, prompt);

    // Dictate more - it's added
    prompt.value = 'Hello there  ';
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    voice.dictated('friend');
    await settle();
    assert.equal(prompt.value, 'Hello there friend');

    // No dictation
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    voice.closeDictation(null);
    await settle();
    assert.equal(prompt.value, 'Hello there friend');

    // The page's input, when none had the focus
    app.voice.lastInput = null;
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    voice.dictated('again');
    await settle();
    assert.equal(prompt.value, 'Hello there friend again');

    // The input is gone when the dictation comes
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    prompt.remove();
    voice.dictated('lost');
    await settle();
    assert.equal(prompt.value, 'Hello there friend again');
    assert.deepEqual(await choose(win, 'dictate'), ['noInput']);

    // The dictation is closed on a new page
    await app.render(true);
    voice.emit('choice', {'id': 'dictate', 'values': {}});
    await settle();
    assert.equal(voice.dictating, true);
    await navigate(win, '#view=models');
    assert.equal(voice.dictating, false);
    assert.deepEqual(await choose(win, 'dictate'), ['noInput']);
});


test('voice home actions', async () => {
    const api = {
        'deleteConversation': {},
        'deleteTemplate': {},
        'moveConversation': {},
        'getTemplate': ({id}) => (
            id === 't2' ? {'id': id, 'title': 'Variables', 'variables': [{'name': 'topic', 'label': 'Topic'}]} : null
        ),
        'createTemplate': {'id': 't9'},
        'getModels': null,
        'getConversation': ({id}) => conversationResponse(id, [{'user': 'Hi', 'model': 'Hello'}])
    };
    const {win, app} = await voiceApp(api);
    const voice = await voiceOn(app);
    const calls = (name) => win.calls.filter(([callName]) => callName === name);

    // Open a conversation - a generating conversation's bottom
    let changed = hashChange(win);
    assert.deepEqual(await choose(win, 'openConversation', {'number': 1}), []);
    await changed;
    assert.equal(win.window.location.hash, '#id=c1&view=chat');
    await navigate(win, '');
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'openConversation', {'number': 2}), []);
    await changed;
    assert.equal(win.window.location.hash, '#id=c2&view=chat&chat-bottom');
    await navigate(win, '');
    assert.deepEqual(await choose(win, 'openConversation', {'number': 3}), ['noItem item=conversation number=3']);

    // Delete a conversation - no
    voice.emit('choice', {'id': 'deleteConversation', 'values': {'number': 1}});
    await settle();
    assert.deepEqual(win.spoken.at(-1), 'deleteConversation');
    assert.deepEqual(voiceCalls(voice, 'ask'), [['ask', 'yesNo', true]]);
    voice.answer('no');
    await settle();
    assert.equal(win.spoken.at(-1), 'notDeleted');
    await finishSpeech(win);
    assert.deepEqual(calls('deleteConversation'), []);

    // Delete a conversation - yes (on the home page, it's rendered again)
    const getCount = calls('getConversations').length;
    voice.emit('choice', {'id': 'deleteConversation', 'values': {'number': 1}});
    await settle();
    voice.answer('yes');
    await settle();
    assert.equal(win.spoken.at(-1), 'deleted');
    await finishSpeech(win);
    assert.deepEqual(calls('deleteConversation'), [['deleteConversation', {'id': 'c1'}, 'POST']]);
    assert.equal(calls('getConversations').length, getCount + 2);

    // Another page - they're the home page's (its numbers)
    await navigate(win, '#id=c1&view=chat');
    assert.deepEqual(await choose(win, 'deleteConversation', {'number': 1}), ['notHere']);
    await navigate(win, '');

    // Move conversations
    assert.deepEqual(await choose(win, 'moveConversationUp', {'number': 2}), ['okay']);
    assert.deepEqual(await choose(win, 'moveConversationDown', {'number': 1}), ['okay']);
    assert.deepEqual(calls('moveConversation'), [
        ['moveConversation', {'id': 'c2', 'down': false}, 'POST'],
        ['moveConversation', {'id': 'c1', 'down': true}, 'POST']
    ]);
    assert.deepEqual(await choose(win, 'moveConversationDown', {'number': 5}), ['noItem item=conversation number=5']);

    // Run templates - one with variables, one that's not found
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'runTemplate', {'number': 2}), []);
    await changed;
    assert.equal(win.window.location.hash, '#id=t2&view=variables');
    await navigate(win, '');
    assert.deepEqual(await choose(win, 'runTemplate', {'number': 1}), ['notStarted']);
    assert.deepEqual(await choose(win, 'runTemplate', {'number': 3}), ['noItem item=template number=3']);

    // Edit a template
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'editTemplate', {'number': 1}), []);
    await changed;
    assert.equal(win.window.location.hash, '#id=t1&view=template');
    await navigate(win, '');

    // Delete a template
    voice.emit('choice', {'id': 'deleteTemplate', 'values': {'number': 2}});
    await settle();
    assert.deepEqual(win.spoken.at(-1), 'deleteTemplate');
    voice.answer('yes');
    await settle();
    await finishSpeech(win);
    assert.deepEqual(calls('deleteTemplate'), [['deleteTemplate', {'id': 't2'}, 'POST']]);

    // Add a template
    changed = hashChange(win);
    assert.deepEqual(await choose(win, 'addTemplate'), ['templateAdded']);
    await changed;
    assert.equal(win.window.location.hash, '#id=t9&view=template');
    await navigate(win, '');
    win.api.createTemplate = null;
    assert.deepEqual(await choose(win, 'addTemplate'), ['notAdded']);

    // The conversations can't be had
    win.api.getConversations = null;
    assert.deepEqual(await choose(win, 'openConversation', {'number': 1}), ['noItem item=conversation number=1']);
});


test('voice runs a template with no variables', async () => {
    const api = {
        'getTemplate': {'id': 't1', 'title': 'Plain'},
        'startTemplate': {'id': 'c9'},
        'getConversation': conversationResponse('c9', [{'user': 'Go', 'model': ''}], true)
    };
    const {win, app} = await voiceApp(api);
    await voiceOn(app);
    const changed = hashChange(win);
    assert.deepEqual(await choose(win, 'runTemplate', {'number': 1}), []);
    await changed;
    assert.equal(win.window.location.hash, '#id=c9&view=chat&chat-bottom');
});


test('voice ducks the read aloud playback for a command', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}, {'user': 'More', 'model': 'More hello'}];
    const {win, app} = await voiceApp({'getConversation': conversationResponse('c1', exchanges)}, '#id=c1&view=chat');
    const voice = await voiceOn(app);
    const {readAloud} = app;
    const playCount = () => FakePlayback.last.calls.filter(([name]) => name === 'play').length;

    // Read aloud, then ask for help - the reading pauses, and resumes after
    await clickText(win, 'Read Aloud', 1);
    assert.deepEqual(readAloud.state(), {'key': {'id': 'c1', 'exchange': 1}, 'playing': true});
    assert.deepEqual(voiceCalls(voice, 'speaking'), [['speaking', 'More hello']]);
    voice.emit('choice', {'id': 'help', 'values': {}});
    await settle();
    assert.equal(readAloud.state().playing, false);
    assert.equal(readAloud.paused, true);
    assert.deepEqual(win.spoken, ['help chatPage']);
    await finishSpeech(win);
    assert.equal(readAloud.state().playing, true);
    assert.equal(readAloud.paused, false);
    assert.equal(playCount(), 1);
    assert.deepEqual(voiceCalls(voice, 'speaking').map(([, text]) => text), ['More hello', 'help chatPage', 'More hello']);

    // A playback command doesn't pause it - and isn't resumed
    assert.deepEqual(await choose(win, 'pauseReading'), []);
    assert.equal(readAloud.state().playing, false);
    assert.equal(playCount(), 1);
    assert.deepEqual(await choose(win, 'resumeReading'), []);
    assert.equal(readAloud.state().playing, true);
    assert.equal(playCount(), 2);

    // A newer command - the reading resumes after it
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    voice.emit('choice', {'id': 'thanks', 'values': {}});
    await settle();
    assert.deepEqual(win.spoken.slice(-2), ['greeting', 'thanks']);
    assert.equal(win.speeches.at(-2).stopped, true);
    assert.equal(readAloud.state().playing, false);
    assert.equal(playCount(), 2);
    await finishSpeech(win);
    assert.equal(readAloud.state().playing, true);
    assert.equal(playCount(), 3);

    // A playback command after - it's not resumed
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    assert.deepEqual(await choose(win, 'pauseReading'), []);
    await finishSpeech(win);
    assert.equal(readAloud.state().playing, false);
    assert.equal(playCount(), 3);
    assert.deepEqual(await choose(win, 'resumeReading'), []);

    // The reading closes - it's not resumed
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    readAloud.close();
    await finishSpeech(win);
    assert.equal(readAloud.state(), null);

    // Another reading - it's not resumed
    await clickText(win, 'Read Aloud', 1);
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    readAloud.speak('Other', true, {'id': 'c1', 'exchange': 0});
    readAloud.pause();
    const plays = playCount();
    await finishSpeech(win);
    assert.equal(playCount(), plays);

    // A question opens - it's not resumed
    readAloud.play();
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    const asked = voice.ask('yesNo');
    await finishSpeech(win);
    assert.equal(readAloud.state().playing, false);
    voice.closeQuestion(null);
    await asked;

    // A dictation opens - it's not resumed
    readAloud.play();
    voice.emit('choice', {'id': 'greeting', 'values': {}});
    await settle();
    const dictated = voice.dictate();
    await finishSpeech(win);
    assert.equal(readAloud.state().playing, false);
    voice.closeDictation(null);
    await dictated;

    // Not reading - nothing to resume
    readAloud.close();
    assert.deepEqual(await choose(win, 'greeting'), ['greeting']);
    assert.equal(app.voice.ducked, null);
});


test('voice reading aloud tells the voice commands what it says', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}];
    let generating = true;
    const api = {'getConversation': () => conversationResponse('c1', exchanges, generating)};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');

    // Read aloud before voice is on
    await clickText(win, 'Read Aloud');
    assert.equal(app.readAloud.state().playing, true);
    const voice = await voiceOn(app);
    assert.deepEqual(voiceCalls(voice, 'speaking'), []);

    // The text grows as it's read
    exchanges[0].model = 'Hello there';
    await runTimers(win);
    assert.deepEqual(voiceCalls(voice, 'speaking'), [['speaking', 'Hello there']]);
    const {finished} = app.voice.reading;
    exchanges[0].model = 'Hello there, friend';
    await runTimers(win);
    assert.deepEqual(voiceCalls(voice, 'speaking'), [['speaking', 'Hello there'], ['speaking', 'Hello there, friend']]);
    assert.equal(app.voice.reading.finished, finished);

    // The same text - not told again
    await runTimers(win);
    assert.equal(voiceCalls(voice, 'speaking').length, 2);

    // It reads on - the sentence being read, and the one before it (not all of the text)
    exchanges[0].model = 'Hello there, friend\n\nHow are you?\n\nFine, thanks.';
    await runTimers(win);
    FakePlayback.last.next();
    FakePlayback.last.next();
    assert.deepEqual(voiceCalls(voice, 'speaking').slice(2), [
        ['speaking', 'Hello there, friend How are you?'], ['speaking', 'How are you? Fine, thanks.']
    ]);

    // It stops - the speech is finished
    let done = false;
    finished.then(() => {
        done = true;
    }, null);
    app.readAloud.pause();
    await settle();
    assert.equal(done, true);
    assert.equal(app.voice.reading, null);
    generating = false;
    await runTimers(win);
    assert.equal(voiceCalls(voice, 'speaking').length, 4);
});


test('voice help on a conversation - with a message to send, how to send it first', async () => {
    const {win, app} = await voiceApp({'getConversation': null}, '#view=chat');
    await voiceOn(app);

    // No message - the page's help
    assert.deepEqual(await choose(win, 'help'), ['help chatPage']);

    // A message - how to send it, first
    win.window.document.getElementById('ollama-chat-prompt').value = ' What is the capital of France? ';
    assert.deepEqual(await choose(win, 'help'), ['sendHelp help chatPage']);

    // An unknown conversation - no prompt
    await navigate(win, '#id=missing&view=chat');
    assert.deepEqual(await choose(win, 'help'), ['help chatPage']);
});


test('voice - stop said over a spoken reply stops it, and does nothing else', async () => {
    const api = {'getConversation': () => conversationResponse('c1', [{'user': 'Hi', 'model': 'Hello'}])};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');
    const voice = await voiceOn(app);
    const {button} = controls(win);
    const stopMatch = {'id': 'stop', 'exact': true, 'values': {}};
    const transcript = {'text': 'stop', 'match': stopMatch, 'filler': false, 'echo': null, 'acted': true, 'dictation': null};

    // Over a reply that says "stop" - a stop command (voice-commands' stopCommands) acts, though the reply says it: it
    // stops the reply, and its choice doesn't act (nothing's said) - but the next one does
    app.voice.ducked = {'id': 'c1', 'exchange': 0};
    let said = app.voice.say('Say stop to stop.');
    voice.emit('transcript', {...transcript, 'echo': 'stop'});
    assert.equal(win.speeches.at(-1).stopped, true);
    assert.equal(app.voice.speech, null);
    assert.equal(app.voice.ducked, null);
    assert.equal(button.dataset.state, 'listening');
    assert.equal(controls(win).heard, '"stop"');
    assert.equal(controls(win).said, '');
    assert.deepEqual(await choose(win, 'stop'), []);
    await said;
    assert.deepEqual(await choose(win, 'stop'), ['nothingToStop']);

    // "Cancel", "stop reading" - they stop it too
    for (const id of ['cancel', 'stopReading']) {
        said = app.voice.say('Hello');
        voice.emit('transcript', {...transcript, 'text': id, 'match': {...stopMatch, id}});
        assert.equal(win.speeches.at(-1).stopped, true);
        assert.deepEqual(await choose(win, id), []);
        await said;
    }

    // Not a stop - another command, a stop that doesn't act, nothing, and dictation
    said = app.voice.say('Say stop listening to stop listening.');
    voice.emit('transcript', {...transcript, 'text': 'stop listening', 'match': {...stopMatch, 'id': 'stopListening'}, 'acted': false});
    voice.emit('transcript', {...transcript, 'acted': false});
    voice.emit('transcript', {...transcript, 'text': 'what', 'match': null, 'acted': false});
    voice.emit('transcript', {...transcript, 'text': 'stop it', 'match': null, 'acted': false, 'dictation': 'stop it'});
    assert.equal(win.speeches.at(-1).stopped, false);
    assert.equal(button.dataset.state, 'speaking');
    await finishSpeech(win);
    await said;

    // Not over a reply - nothing stops, and the command acts
    voice.emit('transcript', transcript);
    assert.deepEqual(await choose(win, 'stop'), ['nothingToStop']);

    // In conversation mode, as it listens - the command closed its dictation, so it listens again
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    const dictates = voiceCalls(voice, 'dictate').length;
    said = app.voice.say('Help');
    voice.emit('transcript', transcript);
    voice.closeDictation(null);
    assert.deepEqual(await choose(win, 'stop'), []);
    await said;
    assert.equal(app.voice.conversationState(), 'listening');
    assert.equal(voiceCalls(voice, 'dictate').length, dictates + 1);
    assert.equal(voice.dictating, true);

    // ...and if its dictation is still open, it keeps it
    said = app.voice.say('Help');
    voice.emit('transcript', transcript);
    assert.deepEqual(await choose(win, 'stop'), []);
    await said;
    assert.equal(voiceCalls(voice, 'dictate').length, dictates + 1);
    assert.equal(app.voice.conversationState(), 'listening');
});


test('voice playback commands', async () => {
    const api = {'getConversation': conversationResponse('c1', [{'user': 'Hi', 'model': 'Hello'}])};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');
    await voiceOn(app);

    // Read it aloud by voice
    assert.deepEqual(await choose(win, 'readAloud'), []);
    assert.deepEqual(FakePlayback.last.calls[0], ['speak', [{'text': 'Hello', 'section': false}], true, {'id': 'c1', 'exchange': 0}]);

    // The voice - none until the voices load
    FakePlayback.voices = null;
    try {
        assert.deepEqual(await choose(win, 'changeVoice'), ['voiceChanged voice=Michael']);
    } finally {
        FakePlayback.voices = ['michael', 'sarah', 'emma'];
    }
    assert.deepEqual(await choose(win, 'changeVoice'), ['voiceChanged voice=Sarah']);
    assert.deepEqual(await choose(win, 'readFaster'), ['faster']);
    assert.equal(FakePlayback.last.rate, 1.1);

    // The playback bar's speed
    await clickText(win, 'Speed: 1.1x');
    assert.equal(FakePlayback.last.rate, 1.5);
    assert.equal(
        win.window.document.querySelector('.chat-read-aloud').textContent.replace(/\s+/g, ' '),
        'Pause | Stop | Voice: Sarah | Speed: 1.5x'
    );
    await clickText(win, 'Speed: 1.5x');
    assert.equal(FakePlayback.last.rate, 0.8);
    await clickText(win, 'Stop');
    assert.equal(app.readAloud.state(), null);
});


test('voice conversation mode - listen, send, read the response, and listen again', async () => {
    const exchanges = [];
    let generating = false;
    const api = {
        'startConversation': {'id': 'n1'},
        'replyConversation': {},
        'getConversation': ({id}) => conversationResponse(id, exchanges, generating)
    };
    const {win, app} = await voiceApp(api, '#view=chat');
    const voice = await voiceOn(app);
    const modeElement = () => win.window.document.querySelector('.chat-conversation-mode');
    const modeText = () => modeElement().textContent.replace(/\s+/g, ' ');
    const dictates = () => voiceCalls(voice, 'dictate').length;
    assert.equal(app.voice.conversationState(), null);
    assert.equal(modeElement().hidden, true);

    // Start conversation mode with its button - it listens
    win.window.document.querySelector('.chat-conversation').click();
    await settle();
    assert.equal(app.voice.conversationState(), 'listening');
    assert.deepEqual(win.spoken, ['conversationOn']);
    assert.deepEqual(voiceCalls(voice, 'dictate'), [['dictate', ['stop', 'cancel', 'endConversation', 'stopListening', 'help'], true]]);
    assert.equal(modeElement().hidden, false);
    assert.equal(modeText(), 'Listening - say your message | End');
    await finishSpeech(win);

    // A render as it listens - it keeps listening
    await app.render(true);
    assert.equal(app.voice.conversationState(), 'listening');

    // The message is said - it's sent, with conversation mode's instructions, and the response is read as it's generated
    exchanges.push({'user': 'Hello', 'instructions': conversationInstructions, 'model': 'Hi'});
    generating = true;
    const changed = hashChange(win);
    voice.dictated('Hello');
    await settle();
    assert.equal(app.voice.conversationState(), 'sending');
    await changed;
    assert.deepEqual(win.calls.filter(([name]) => name === 'startConversation'), [
        ['startConversation', {'user': 'Hello', 'instructions': conversationInstructions}, 'POST']
    ]);
    assert.equal(win.window.location.hash, '#id=n1&view=chat&chat-bottom');
    assert.equal(app.voice.conversation.id, 'n1');
    assert.equal(app.voice.conversationState(), 'responding');
    assert.equal(modeText(), 'Responding - say "stop" to interrupt | End');
    assert.deepEqual(app.readAloud.state(), {'key': {'id': 'n1', 'exchange': 0}, 'playing': true});
    assert.equal(app.readAloud.final, false);
    assert.deepEqual(voiceCalls(voice, 'speaking').at(-1), ['speaking', 'Hi']);

    // The reading catches up with the response - it reads on
    FakePlayback.last.end();
    assert.equal(app.readAloud.state().playing, true);
    assert.deepEqual(FakePlayback.last.calls.at(-1), ['play']);
    assert.equal(app.readAloud.paused, false);

    // The response grows
    exchanges[0].model = 'Hi there';
    await runTimers(win);
    assert.deepEqual(voiceCalls(voice, 'speaking').at(-1), ['speaking', 'Hi there']);
    assert.equal(app.voice.conversationState(), 'responding');

    // The response is done, and read to its end - it listens again
    generating = false;
    await runTimers(win);
    assert.equal(app.readAloud.final, true);
    assert.equal(app.voice.conversationState(), 'responding');
    FakePlayback.last.end();
    assert.equal(app.voice.conversationState(), 'listening');
    assert.equal(dictates(), 2);

    // The reply is typed - it's what was said (the model has the instructions)
    const prompt = win.window.document.getElementById('ollama-chat-prompt');
    prompt.value = 'Tell me more';
    exchanges.push({'user': 'Tell me more', 'model': 'More'});
    generating = true;
    win.window.document.querySelector('.chat-send').click();
    await settle();
    await settle();
    assert.equal(prompt.value, '');
    assert.deepEqual(win.calls.filter(([name]) => name === 'replyConversation'), [
        ['replyConversation', {'id': 'n1', 'user': 'Tell me more'}, 'POST']
    ]);
    assert.equal(app.voice.conversationState(), 'responding');
    assert.deepEqual(app.readAloud.state(), {'key': {'id': 'n1', 'exchange': 1}, 'playing': true});

    // The user pauses the reading - it waits
    app.readAloud.pause();
    assert.equal(app.voice.conversationState(), 'responding');
    app.readAloud.play();

    // Stop - the reading closes, generating stops, and it listens
    win.api.stopConversation = {};
    generating = false;
    assert.deepEqual(await choose(win, 'stop'), []);
    assert.equal(app.readAloud.state(), null);
    assert.deepEqual(win.calls.filter(([name]) => name === 'stopConversation'), [['stopConversation', {'id': 'n1'}, 'POST']]);
    assert.equal(app.voice.conversationState(), 'listening');

    // Typed as it listens - once
    exchanges.push({'user': 'Hello', 'model': 'Hey'});
    generating = true;
    assert.equal(app.voice.conversationPrompt('Hello'), true);
    assert.equal(app.voice.conversationPrompt('Hello'), false);
    await settle();
    assert.equal(app.voice.conversationState(), 'responding');
    assert.deepEqual(app.readAloud.state(), {'key': {'id': 'n1', 'exchange': 2}, 'playing': true});

    // Not typed as it responds
    assert.equal(app.voice.conversationPrompt('Hello'), false);

    // End it with its End link
    await clickText(win, 'End');
    assert.equal(app.voice.conversationState(), null);
    assert.equal(modeElement().hidden, true);
    assert.equal(app.voice.conversationPrompt('Hello'), false);

    // A message is typed - it has conversation mode's end
    generating = false;
    await app.render(true);
    exchanges.push({'user': 'Typed', 'instructions': conversationEndInstructions, 'model': 'Hi, reader'});
    win.window.document.getElementById('ollama-chat-prompt').value = 'Typed';
    win.window.document.querySelector('.chat-send').click();
    await settle();
    assert.deepEqual(win.calls.filter(([name]) => name === 'replyConversation').at(-1), [
        'replyConversation', {'id': 'n1', 'user': 'Typed', 'instructions': conversationEndInstructions}, 'POST'
    ]);

    // Start it again - its first message has the instructions again - and end it with its button
    win.window.document.querySelector('.chat-conversation').click();
    await settle();
    assert.equal(app.voice.conversationState(), 'listening');
    await finishSpeech(win);
    exchanges.push({'user': 'Again', 'instructions': conversationInstructions, 'model': 'Hi again'});
    assert.equal(app.voice.conversationPrompt('Again'), true);
    await settle();
    assert.deepEqual(win.calls.filter(([name]) => name === 'replyConversation').at(-1), [
        'replyConversation', {'id': 'n1', 'user': 'Again', 'instructions': conversationInstructions}, 'POST'
    ]);
    win.window.document.querySelector('.chat-conversation').click();
    await settle();
    assert.equal(app.voice.conversationState(), null);
});


test('voice conversation mode - the instructions', () => {
    assert.match(conversationInstructions, /^We're talking by voice, in conversation mode/);
    assert.match(conversationInstructions, /sound it out: break the words into their sounds/);
    assert.match(conversationInstructions, /no Markdown/);
    assert.match(conversationInstructions, /Here's what I said:$/);
    assert.match(conversationEndInstructions, /^Conversation mode is over: I'm typing my messages again/);
    assert.match(conversationEndInstructions, /Here's my message:$/);
});


test('voice conversation mode - a message\'s instructions, when the model\'s view of conversation mode is wrong', () => {
    // The message's instructions, after exchanges with these instructions (null for none)
    const voiceControl = new VoiceControl({});
    const exchange = (text) => (text === null ? {'user': 'Hi', 'model': 'Hello'} : {'user': 'Hi', 'instructions': text, 'model': 'Hello'});
    const instructions = (...texts) => voiceControl.messageInstructions(texts.map(exchange));

    // Conversation mode is off - its end, if the model's last instructions are conversation mode's
    assert.equal(instructions(), null);
    assert.equal(instructions(null), null);
    assert.equal(instructions(conversationInstructions, null), conversationEndInstructions);
    assert.equal(instructions(conversationInstructions, conversationEndInstructions, null), null);

    // Conversation mode is on - its instructions, unless they're the model's last (it's on again before a typed message)
    voiceControl.conversation = {};
    assert.equal(instructions(), conversationInstructions);
    assert.equal(instructions(null), conversationInstructions);
    assert.equal(instructions(conversationInstructions, null), null);
    assert.equal(instructions(conversationInstructions, conversationEndInstructions, null), conversationInstructions);
});


test('voice conversation mode - a message that isn\'t sent', async () => {
    const {win, app} = await voiceApp({'startConversation': null}, '#view=chat');
    const voice = await voiceOn(app);
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    voice.dictated('Hello');
    await settle();
    assert.equal(win.spoken.at(-1), 'notSent');
    assert.equal(app.voice.conversationState(), 'listening');
    assert.equal(voiceCalls(voice, 'dictate').length, 2);

    // Already on
    assert.deepEqual(await choose(win, 'conversationMode'), []);
    assert.equal(voiceCalls(voice, 'dictate').length, 2);

    // Not sent, after it ended
    win.api.startConversation = () => {
        app.voice.endConversation();
        return null;
    };
    voice.dictated('Hello');
    await settle();
    assert.equal(app.voice.conversationState(), null);
    assert.equal(voiceCalls(voice, 'dictate').length, 2);

    // A message that isn't sent doesn't change the model's view - each try has the instructions
    assert.deepEqual(win.calls.filter(([name]) => name === 'startConversation'), [
        ['startConversation', {'user': 'Hello', 'instructions': conversationInstructions}, 'POST'],
        ['startConversation', {'user': 'Hello', 'instructions': conversationInstructions}, 'POST']
    ]);
});


test('voice conversation mode - stop and cancel', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}];
    const api = {'getConversation': () => conversationResponse('c1', exchanges, false), 'stopConversation': {}};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');
    const voice = await voiceOn(app);

    // Cancel, as it listens - conversation mode ends
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    assert.equal(voice.dictating, true);
    assert.deepEqual(await choose(win, 'cancel'), ['conversationOff']);
    assert.equal(app.voice.conversationState(), null);
    assert.equal(voice.dictating, false);

    // Stop, as it responds - the response stops
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    app.voice.respond(0);
    assert.equal(app.voice.conversationState(), 'responding');
    assert.deepEqual(await choose(win, 'cancel'), []);
    assert.equal(app.voice.conversationState(), 'listening');

    // End conversation mode by voice - and again, when it's off (nothing's said)
    assert.deepEqual(await choose(win, 'endConversation'), ['conversationOff']);
    assert.deepEqual(await choose(win, 'endConversation'), []);

    // Responding - end it without closing a dictation
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    app.voice.respond(0);
    const {dictating} = voice;
    assert.equal(app.voice.endConversation(), 'conversationOff');
    assert.equal(voice.dictating, dictating);
    voice.closeDictation(null);
    await settle();
});


test('voice conversation mode - the response generates as it listens (regenerated)', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}];
    let generating = false;
    const api = {'getConversation': () => conversationResponse('c1', exchanges, generating)};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');
    const voice = await voiceOn(app);
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    assert.equal(app.voice.conversationState(), 'listening');

    // A stale page's update - nothing
    app.voice.conversationUpdate({});
    assert.equal(app.voice.conversationState(), 'listening');

    // Regenerated - it reads the response
    generating = true;
    exchanges[0].model = '';
    await app.render(true);
    await settle();
    assert.equal(voice.dictating, false);
    assert.equal(app.voice.conversationState(), 'responding');
    assert.deepEqual(app.readAloud.state(), {'key': {'id': 'c1', 'exchange': 0}, 'playing': true});
    assert.equal(voiceCalls(voice, 'dictate').length, 1);

    // A dictation that closes with nothing, as it listens - it waits
    app.readAloud.close();
    assert.equal(app.voice.conversationState(), 'listening');
    voice.closeDictation(null);
    await settle();
    assert.equal(app.voice.conversationState(), 'listening');

    // Leave the page - conversation mode ends
    await navigate(win, '');
    assert.equal(app.voice.conversationState(), null);
});


test('voice conversation mode - start while generating, from off, and not on the conversation page', async () => {
    const exchanges = [{'user': 'Hi', 'model': 'Hello'}];
    const api = {'getConversation': () => conversationResponse('c1', exchanges, true)};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');

    // Voice control is turned on - the response being generated is read
    await app.voice.toggleConversation();
    const voice = FakeVoiceCommands.last;
    assert.equal(voice.listening, true);
    assert.equal(app.voice.conversationState(), 'responding');
    assert.deepEqual(win.spoken, []);
    assert.deepEqual(app.readAloud.state(), {'key': {'id': 'c1', 'exchange': 0}, 'playing': true});

    // Voice control turned off - conversation mode ends
    voice.stop();
    assert.equal(app.voice.conversationState(), null);

    // Voice control fails to start - no conversation mode
    voice.start = () => Promise.resolve();
    assert.equal(await app.voice.startConversation(), null);
    assert.equal(app.voice.conversationState(), null);

    // Not the conversation page
    await navigate(win, '');
    voice.listening = true;
    assert.equal(await app.voice.startConversation(), null);
    assert.equal(app.voice.conversationState(), null);
});


test('voice conversation mode - another conversation\'s page ends it', async () => {
    const api = {'getConversation': ({id}) => conversationResponse(id, [{'user': 'Hi', 'model': 'Hello'}])};
    const {win, app} = await voiceApp(api, '#id=c1&view=chat');
    await voiceOn(app);
    assert.deepEqual(await choose(win, 'conversationMode'), ['conversationOn']);
    await navigate(win, '#id=c2&view=chat');
    assert.equal(app.voice.conversationState(), null);
});


test('voice control without voice playback hooks', async () => {
    const {win, app} = await voiceApp();
    await voiceOn(app);
    await assert.rejects(clickText(win, 'Nothing'), {'message': 'No "Nothing" link (0)'});

    // Pages without conversation mode, dictation input, or voice actions
    const control = new VoiceControl(app);
    assert.equal(control.importModules, importVoice);
    app.page.voiceActions = undefined;
    assert.deepEqual(await choose(win, 'greeting'), ['greeting']);
    assert.equal(app.voice.dictationInput(), null);
});


test('voice imports the vendored modules', async () => {
    const modules = await importVoice();
    assert.deepEqual(Object.keys(modules), ['VoiceCommands', 'Responses', 'spokenHelp', 'commands']);
    assert.equal(typeof modules.VoiceCommands, 'function');
    assert.equal(typeof modules.spokenHelp, 'function');
    assert.equal(modules.spokenHelp(modules.commands, {'context': 'chatPage'}).startsWith('Here you can'), true);

    // The real spoken replies accept the responses
    const responses = new modules.Responses(responsesModel);
    assert.equal(responses.text('noItem', {'item': 'conversation', 'number': 3}), 'There\'s no conversation 3.');
    assert.deepEqual(responses.speech(), {'voice': 'female'});
    const {checkResponses} = await import('../voice/voice-commands/lib/index.js');
    assert.deepEqual(checkResponses(responsesModel), []);
});


test('voice control\'s stop commands, question, answers, and dictation commands are the real voice commands\'', async () => {
    const win = testWindow({'getConversations': conversationsResponse}, '#view=chat');
    const app = await testApp(win, {'voice': {'importModules': importVoice, 'speak': fakeSpeak(win)}});

    // The compiled commands and the stop commands - the real voice commands throw if they aren't theirs
    await app.voice.load();
    const {voice} = app.voice;
    assert.equal(voice.context, 'chatPage');

    // The question, and its answers' links
    for (const answer of ['Yes', 'No']) {
        const asked = app.voice.askYesNo('Delete it?');
        assert.equal(voice.question, 'yesNo');
        await clickText(win, answer);
        assert.equal(await asked, answer.toLowerCase());
    }

    // Dictation's commands, and conversation mode's
    const dictated = app.voice.dictateText('Go ahead.');
    assert.equal(voice.dictating, true);
    assert.equal(voice.answerDictation('Hello'), true);
    assert.equal(await dictated, 'Hello');
    app.voice.conversation = {'id': null, 'state': null, 'turn': null, 'exchange': null, 'generating': false};
    app.voice.listen();
    assert.equal(voice.dictating, true);
    assert.equal(app.voice.endConversation(), 'Conversation mode off.');
    assert.equal(voice.dictating, false);
});


test('voice commands are compiled from commands.json', async () => {
    const {'default': compiled} = await import('../voice/commands.js');
    const flatten = (commands, parent) => commands.flatMap((command) => [
        {'id': command.id, parent},
        ...flatten(command.commands ?? [], command.id)
    ]);
    const expected = [
        ...flatten(commandsModel.commands, null),
        ...commandsModel.questions.flatMap((question) => question.answers.map(({id}) => ({id, 'parent': question.id})))
    ];
    assert.deepEqual(compiled.commands.map(({id, parent}) => ({id, parent})), expected);
});


test('voice commands each have an action, and each action a command', async () => {
    const {app} = await voiceApp();
    const pages = [
        new IndexPage(app, {}),
        new ConversationPage(app, {}),
        new ModelsPage(app, {}),
        new DownloadPage(app, {}),
        new VariablesPage(app, {}),
        new TemplatePage(app, {})
    ];
    const actionIds = new Set([...Object.keys(app.voice.actions()), ...pages.flatMap((page) => Object.keys(page.voiceActions()))]);
    const questionIds = new Set(commandsModel.questions.flatMap((question) => question.answers.map(({id}) => id)));
    const {'default': compiled} = await import('../voice/commands.js');
    const said = compiled.commands.filter(({examples}) => examples.length > 0);  // (not the pages, which aren't said)
    const commandIds = new Set(said.map(({id}) => id).filter((id) => !questionIds.has(id)));
    assert.deepEqual([...actionIds].filter((id) => !commandIds.has(id)), []);
    assert.deepEqual([...commandIds].filter((id) => !actionIds.has(id)), []);
});


test('voice spoken help - the page\'s commands, then those that work anywhere (not another page\'s)', async () => {
    const {spokenHelp} = await import('../voice/voice-commands/lib/index.js');
    const {'default': compiled} = await import('../voice/commands.js');
    const help = (context) => spokenHelp(compiled, {context});
    const anywhere = 'And anywhere, you can go home, dictate a message, send it, scroll up or down, scroll to the top or bottom, ' +
        'go back, or stop listening.';
    assert.equal(
        help('chatPage'),
        `Here you can read the response aloud, stop the response, regenerate the response, or start or end conversation mode. ${anywhere}`
    );

    // Starting a new conversation - only on the pages with its link or button (the home page, and a template's variables)
    assert.equal(
        help('homePage'),
        `Here you can open conversation 1, run template 1, choose a model, or start a new conversation. ${anywhere}`
    );
    assert.equal(help('startPages'), `Here you can start a new conversation. ${anywhere}`);
    assert.equal(help('modelsPage'), `Here you can select model 1 or download models. ${anywhere}`);
    assert.equal(help('downloadPage'), `Here you can download model 1, sort by name, or show only vision models. ${anywhere}`);
    assert.equal(help('templatePage'), `Here you can edit the title, add a prompt, or edit prompt 1. ${anywhere}`);
    assert.equal(help(null), `You can ${anywhere.slice('And anywhere, you can '.length)}`);
});


test('voice replies are each in responses.json, and each response is used', () => {
    const libDir = new URL('../lib/', import.meta.url);
    const source = readdirSync(libDir).filter((name) => name.endsWith('.js')).
        map((name) => readFileSync(new URL(name, libDir), 'utf8')).join('\n');
    const replied = new Set([...source.matchAll(/reply\('(\w+)'/g)].map(([, key]) => key));
    const responseKeys = Object.keys(responsesModel.responses);
    assert.deepEqual([...replied].filter((key) => !responseKeys.includes(key)), []);
    const literals = new Set([...source.matchAll(/'(\w+)'/g)].map(([, key]) => key));
    assert.deepEqual(responseKeys.filter((key) => !literals.has(key)), []);
});
