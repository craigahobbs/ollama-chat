// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// Listening - 16 kHz microphone audio in, each utterance's transcript out. This is the voice command worker's pipeline
// (lib/worker.js), apart from the worker so the tests can run it: it detects speech, and when the speech ends, hears it
// (PicoHear) and matches what it heard to the active commands.
//
// While the page speaks, the microphone can hear it - echo cancellation takes out most of it, but not always all. The
// page's words are taken out of the transcript of an utterance that overlaps its speech: match and filler are for the
// rest (match is the exact match of the longest run of the user's words that matches one), and echo is the words taken
// out (or null).
//
// The page acts on the match - unless it's a filler sound ("hmm"), and if the page's words were taken out, only on an
// exact match. A stop command (stopCommands - "stop", "cancel") acts on an exact match of all that was heard over the
// page's speech, on any page, even when the page says its words ("stop" over help that says "stop" - all of it is taken
// out).
//
// Dictation: while it's open, speech is free text - a message, say - with the commands that may act (an exact match of
// the whole utterance - "stop", "cancel"). Speech may pause longer before it ends, and go on longer. An utterance that
// isn't one of those commands is heard again as general speech (not favoring the site's phrases): its text is the
// transcript's dictation - unless it's a filler sound, or it overlaps the page's speech (its echo garbles it). Speech
// that pauses as long as a command's end is heard then - what's heard if it ends (the rest of its pause isn't), so its
// transcript is ready when it does; if the speech goes on, it's heard again at its next pause.
//
// Messages (to post):
//   {type: 'level', level, noise, speaking} - dBFS
//   {type: 'speech'} - speech started
//   {type: 'transcript', text, match, filler, echo, acted, dictation, commandWords, words, seconds, ms} - speech ended:
//     what was heard, the command it matches ({id, exact, values} or null), whether it's only a filler sound ("hmm"), the
//     page's own words taken out, whether the page acts on the match, the dictated text (null if none), how many of its
//     words begin like a command's phrase (of how many), the speech's length, and the time it took to hear
import {isFiller, removeEcho} from './chooser.js';
import {VoiceDetector} from './audio.js';

export const SAMPLE_RATE = 16000;
const FRAME = 320;
const PREROLL_FRAMES = 15;
const MAX_SECONDS = 6;

// In dictation, the silence that ends speech (20 ms frames - a second; commands end after half a second) and the longest
// speech (s)
const DICTATION_END_FRAMES = 50;
const DICTATION_MAX_SECONDS = 30;

// While the page speaks, speech must be this much louder (dB) - so its echo, if any, isn't speech
const SAYING_RAISE = 10;


export class Listener {
    // hearer - a PicoHear (or anything with its transcribe), chooser - a CommandChooser, stopCommands - the stop commands' IDs
    constructor(hearer, chooser, {sayingRaise = SAYING_RAISE, stopCommands = [], post}) {
        this.hearer = hearer;
        this.chooser = chooser;
        this.stopCommands = chooser.commands.flatMap((command, ix) => (stopCommands.includes(command.id) ? [ix] : []));
        this.sayingRaise = sayingRaise;
        this.post = post;
        this.detector = new VoiceDetector();
        this.endFrames = this.detector.endFrames;
        this.holding = false;
        this.said = null;
        this.dictation = null;
        this.levelFrames = 0;
        this.reset();
    }

    reset() {
        this.leftover = new Float32Array(0);
        this.preroll = [];
        this.speech = null;
        this.heard = null;
        this.overlap = [];
        this.detector.reset();
    }

    // Ignore the microphone (on), dropping any speech in progress
    hold(on) {
        this.holding = on;
        this.reset();
    }

    // Open dictation (commands - the IDs of the commands that may act), or close it (null)
    dictate(commands) {
        this.dictation = commands;
        this.detector.endFrames = commands === null ? this.endFrames : DICTATION_END_FRAMES;
    }

    // The page's words while it speaks, or null when it's done
    saying(text) {
        this.said = text;
        this.detector.raise = text === null ? 0 : this.sayingRaise;
        if (text !== null && this.speech !== null) {
            this.overlap.push(text);
        }
    }

    // Audio: split into 20 ms frames, detect speech, and keep it until it ends
    process(audio) {
        if (this.holding) {
            return;
        }
        const samples = new Float32Array(this.leftover.length + audio.length);
        samples.set(this.leftover);
        samples.set(audio, this.leftover.length);
        let offset = 0;
        for (; offset + FRAME <= samples.length; offset += FRAME) {
            const frame = samples.slice(offset, offset + FRAME);
            const state = this.detector.process(frame);
            if (++this.levelFrames % 5 === 0) {
                this.post({'type': 'level', 'level': this.detector.level, 'noise': this.detector.noise, 'speaking': state !== 'silence'});
            }
            if (state === 'silence') {
                this.preroll.push(frame);
                if (this.preroll.length > PREROLL_FRAMES) {
                    this.preroll.shift();
                }
            } else if (state === 'start') {
                this.speech = [...this.preroll, frame];
                this.preroll = [];
                this.overlap = this.said === null ? [] : [this.said];
                this.post({'type': 'speech'});
            } else if (this.speech !== null) {
                this.speech.push(frame);
                const maxSeconds = this.dictation === null ? MAX_SECONDS : DICTATION_MAX_SECONDS;
                if (state === 'end' || this.speech.length * FRAME >= maxSeconds * SAMPLE_RATE) {
                    this.finish();
                } else if (this.detector.count === 0) {
                    this.heard = null;
                } else if (this.detector.count === this.endFrames) {
                    // In dictation, a pause as long as a command's end - hear the speech now (a command has ended)
                    this.heard = concat(this.speech);
                    this.hearer.transcribe(this.heard);
                }
            }
        }
        this.leftover = samples.slice(offset);
    }

    // Speech ended: hear it, and match what was heard - in dictation, hear it again as free speech if it doesn't act
    finish() {
        const {chooser, overlap, dictation} = this;
        const start = performance.now();
        const audio = this.heard ?? concat(this.speech);

        // The utterance is over, whatever comes of hearing it - an error isn't met again at its next frame
        this.speech = null;
        this.heard = null;
        this.overlap = [];
        this.detector.reset();
        const text = this.hearer.transcribe(audio);
        const said = overlap.join(' ');
        const {'text': rest, parts, echo} = overlap.length > 0 ? removeEcho(text, said) : {text, 'parts': null, 'echo': null};
        const stops = overlap.length === 0 ? [] : this.stopCommands
            .map((ix) => ({'id': chooser.commands[ix].id, 'exact': true, 'values': chooser.slotValues(ix, text, 'exact')}))
            .filter(({values}) => values !== null);
        const match = stops.length === 1 ? stops[0] : (echo === null ? chooser.matchText(rest) : chooser.matchWithin(parts, said));
        const filler = isFiller(rest);
        // (in dictation, only its commands act, on an exact match)
        const exact = match?.exact === true;
        const acted = match !== null && !filler && (dictation === null ? echo === null || exact : exact && dictation.includes(match.id));
        let dictated = null;
        if (dictation !== null && !acted && echo === null) {
            const free = this.hearer.transcribe(audio, {'expected': false});
            dictated = free.trim() === '' || isFiller(free) ? null : free;
        }
        this.post({
            'type': 'transcript', text, match, filler, echo, acted, 'dictation': dictated,
            'commandWords': echo === null ? chooser.commandStart(rest) : 0, 'words': rest.split(' ').filter((word) => word !== '').length,
            'seconds': audio.length / SAMPLE_RATE, 'ms': performance.now() - start
        });
    }
}


function concat(frames) {
    const out = new Float32Array(frames.reduce((total, frame) => total + frame.length, 0));
    let offset = 0;
    for (const frame of frames) {
        out.set(frame, offset);
        offset += frame.length;
    }
    return out;
}
