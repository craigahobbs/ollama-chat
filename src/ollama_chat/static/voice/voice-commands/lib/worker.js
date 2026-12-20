// The voice command worker: microphone audio in, what was heard and the command it matches out (the listening is
// lib/listener.js)
//
// Messages in:
//   {type: 'load', picohearUrl, modelUrl, wordsUrl, commandsUrl} - PicoHear's module, its network and word files, and the
//     compiled commands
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
//   {type: 'progress', loaded, total}, {type: 'loaded', bytes, ms, commands: [{id, parent}]}
//   {type: 'level'}, {type: 'speech'}, {type: 'transcript'} - see lib/listener.js
//   {type: 'error', message}
import {Listener, SAMPLE_RATE} from './listener.js';
import {CommandChooser} from './chooser.js';
import {Hearing} from './hearing.js';
import {Resampler} from './audio.js';

let listener = null;
let ready = null;
let port = null;
let resampler = null;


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


async function load({picohearUrl, modelUrl, wordsUrl, commandsUrl}) {
    const start = performance.now();
    const [[model, words], commands, picohear] = await Promise.all([
        fetchFiles([modelUrl, wordsUrl]),
        import(commandsUrl).then((module) => module.default),
        import(picohearUrl)
    ]);

    // The hearing favors the site's phrases - but not in dictation
    const hearer = new Hearing(picohear, model, words, commands.expect);
    listener = new Listener(hearer, new CommandChooser(commands), {'post': (message) => globalThis.postMessage(message)});

    // Warm up the JIT with a second of quiet audio
    hearer.transcribe(new Float32Array(SAMPLE_RATE).map((zero, ix) => 0.001 * Math.sin(ix / 7)));
    globalThis.postMessage({
        'type': 'loaded', 'bytes': model.length + words.length, 'ms': performance.now() - start,
        'commands': commands.commands.map(({id, parent}) => ({id, parent}))
    });
}


// Fetch files at once, posting their progress together - each file's bytes
function fetchFiles(urls) {
    const loaded = urls.map(() => 0);
    const totals = urls.map(() => 0);
    const sum = (values) => values.reduce((total, value) => total + value, 0);
    return Promise.all(urls.map(async (url, index) => {
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Could not load ${url} (${response.status})`);
        }

        // The total is unknown (0) unless every file's size is known - and smaller than what loads if the server
        // compressed a file (Content-Length is then the compressed size)
        totals[index] = Number(response.headers.get('Content-Length') ?? 0);
        const reader = response.body.getReader();
        const chunks = [];
        for (;;) {
            const {done, value} = await reader.read();
            if (done) {
                break;
            }
            chunks.push(value);
            loaded[index] += value.length;
            globalThis.postMessage({'type': 'progress', 'loaded': sum(loaded), 'total': totals.includes(0) ? 0 : sum(totals)});
        }
        const bytes = new Uint8Array(loaded[index]);
        let offset = 0;
        for (const chunk of chunks) {
            bytes.set(chunk, offset);
            offset += chunk.length;
        }
        return bytes;
    }));
}
