// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// The voice command worker: microphone audio in, what was heard and the command it matches out (the listening is
// lib/listener.js)
//
// Messages in:
//   {type: 'load', commands, picohear, stopCommands} - the compiled commands, PicoHear's module URL (null - imported by
//     name: a bundler's), and the stop commands' IDs (lib/listener.js)
//   {type: 'start', port, sampleRate} - audio blocks arrive on the port (from the capture audio worklet)
//   {type: 'stop'}
//   {type: 'context', id, question} - the current page's command ID (its child commands become active), and the question
//     being asked (its answers become active), or null
//   {type: 'hold', on} - ignore the microphone (while the page speaks), dropping any speech in progress
//   {type: 'saying', text} - the page's words while it speaks (null when it's done): speech that overlaps them is
//     checked for them (an echo)
//   (context, hold, saying, and dictation while the model loads apply once it has)
//   {type: 'dictation', commands} - dictation is open (commands - the IDs of the commands that may act), or not (null)
// Messages out:
//   {type: 'loaded', ms}
//   {type: 'level'}, {type: 'speech'}, {type: 'transcript'} - see lib/listener.js
//   {type: 'error', message}
import {Listener, SAMPLE_RATE} from './listener.js';
import {CommandChooser} from './chooser.js';

let listener = null;
let ready = null;
let port = null;
let resampler = null;
let Resampler = null;


globalThis.onmessage = async ({data}) => {
    try {
        if (data.type === 'load') {
            ready = load(data);
            await ready;
        } else if (data.type === 'start') {
            await ready;
            port?.close();
            ({port} = data);
            resampler = new Resampler(data.sampleRate, SAMPLE_RATE);
            listener.reset();
            port.onmessage = (event) => listener.process(resampler.process(event.data));
        } else if (data.type === 'stop') {
            port?.close();
            port = null;
            listener?.reset();
        } else if (data.type === 'context') {
            await ready;
            listener.chooser.setContext(data.id, data.question ?? null);
        } else if (data.type === 'hold') {
            await ready;
            listener?.hold(data.on);
        } else if (data.type === 'saying') {
            await ready;
            listener?.saying(data.text);
        } else if (data.type === 'dictation') {
            await ready;
            listener.dictate(data.commands);
        }
    } catch (error) {
        globalThis.postMessage({'type': 'error', 'message': `${error.message}`});
    }
};


async function load({commands, picohear, stopCommands}) {
    const start = performance.now();

    // PicoHear - its model is in its code; the hearing favors the site's phrases (but not in dictation)
    let module;
    try {
        module = await (picohear === null ? import('picohear') : import(picohear));
    } catch (error) {
        throw new Error(
            `Could not import PicoHear - ${error.message} (a page without a bundler maps "picohear" in its import map)`, {'cause': error}
        );
    }
    ({Resampler} = module);
    const hearer = new module.PicoHear();
    hearer.expect(commands.expect);
    const post = (message) => globalThis.postMessage(message);
    listener = new Listener(hearer, new CommandChooser(commands), {stopCommands, post});

    // Warm up the JIT with a second of quiet audio
    hearer.transcribe(new Float32Array(SAMPLE_RATE).map((zero, ix) => 0.001 * Math.sin(ix / 7)));
    post({'type': 'loaded', 'ms': performance.now() - start});
}
