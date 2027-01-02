// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/index */

// PicoHear - speech to text in pure JavaScript: the front end (lib/features.js), the network (lib/model.js), the decoder
// (lib/decoder.js) and its words (lib/words.js), and the written form (lib/numbers.js) - the model in code
// (lib/models/)

import {Decoder, phraseModel} from './decoder.js';
import {SAMPLE_RATE, SILENCE, logMel} from './features.js';
import {addWords, parseWords} from './words.js';
import {Hearer} from './model.js';
import {networkModel} from './models/networkModel.js';
import {resample} from './resample.js';
import {wordModel} from './models/wordModel.js';
import {writtenText} from './numbers.js';

export {PHONES, phraseModel, phraseTriples} from './decoder.js';
export {Resampler} from './resample.js';
export {SAMPLE_RATE} from './features.js';


// Whether a value is an object (not null)
function isObject(value) {
    return typeof value === 'object' && value !== null;
}


// A model module's bytes (base64 - its line breaks ignored)
function modelBytes(base64) {
    const binary = atob(base64.replace(/\s+/gu, ''));
    const bytes = new Uint8Array(binary.length);
    for (let ix = 0; ix < binary.length; ix += 1) {
        bytes[ix] = binary.charCodeAt(ix);
    }
    return bytes;
}


/**
 * An expected phrase with a word that isn't in the word list - its words, each with its phones
 *
 * @typedef {Object} Phrase
 * @property {string} text - Its spoken-form words, lowercase ("transfer fifty dollars")
 * @property {string} phones - Their phones (PHONES - ARPAbet without stress digits), " | " between words
 *     ("T R AE N S F ER | F IH F T IY | D AA L ER Z")
 */


/**
 * Speech to text - the model is built in
 */
export class PicoHear {
    #hearer;
    #words;
    #general;
    #decoder;
    #phones = null;
    #last = null;

    constructor() {
        this.#hearer = new Hearer(modelBytes(networkModel));
        this.#words = parseWords(modelBytes(wordModel));
        this.#general = new Decoder(this.#words);
        this.#decoder = this.#general;
    }


    /**
     * Favor expected phrases - a site's commands, say - in place of any before. A word not in the word list is added.
     *
     * @param {Array<string|Phrase>|Object} phrases - The phrases: each its spoken-form words ("go back", "show page
     *     two" - any case), each in the word list - or its words and their phones; or their model (phraseModel's, made
     *     ahead - a site's build, say). None ([]) expects nothing.
     * @param {Object} [options]
     * @param {number} [options.weight] - The phrases' share of the language model, from 0 up to (not including) 1 - by
     *     default 0.88 if they have triples (two words that narrow the words after them), 0.97 if not (more finds more
     *     of them, and hears more speech that isn't one as one)
     * @throws {TypeError} The phrases aren't a list or a model, or a phrase isn't its words, or its words and their phones
     * @throws {Error} A phrase's word isn't in the word list (give its phones), or its phones aren't PHONES
     * @throws {RangeError} The weight isn't from 0 up to 1 - whatever is thrown, the phrases before are kept
     */
    expect(phrases, {weight} = {}) {
        const model = Array.isArray(phrases) ? phraseModel(phrases.map((phrase) => this.#phrase(phrase))) : phrases;
        if (!isObject(model?.words) || !Array.isArray(model.pairs) ||
            (model.triples !== undefined && (!isObject(model.triples?.contexts) || !Array.isArray(model.triples.distributions)))) {
            throw new TypeError("PicoHear: the phrases are a list, or their model (phraseModel's)");
        }
        const decoder = new Decoder(addWords(this.#words, model.words));
        decoder.expect(model, weight);
        this.#decoder = model.pairs.length === 0 ? this.#general : decoder;
    }

    // An expected phrase, with its phones - a string's from the word list
    #phrase(phrase) {
        if (typeof phrase !== 'string') {
            return phrase;
        }
        this.#phones ??= new Map(this.#words.words.map((word, ix) => [word, this.#words.phones[ix]]));
        const words = phrase.toLowerCase().split(/\s+/u).filter((word) => word !== '');
        const missing = words.filter((word) => !this.#phones.has(word));
        if (missing.length > 0) {
            const quoted = missing.map((word) => `"${word}"`).join(', ');
            throw new Error(`PicoHear: the phrase "${phrase}" has words that aren't in the word list (${quoted}) - give its phones`);
        }
        return {'text': words.join(' '), 'phones': words.map((word) => this.#phones.get(word)).join(' | ')};
    }


    /**
     * The text of an utterance - a whole one, after a voice detector hears its end. Hearing the same audio again
     * (unchanged - as general speech, after its expected phrases) reuses the network's work.
     *
     * @param {Float32Array} audio - The utterance's samples, from -1 to 1
     * @param {Object} [options]
     * @param {number} [options.sampleRate=16000] - The audio's sample rate (Hz), from 8000 to 192000 - it's heard at 16
     *     kHz
     * @param {boolean} [options.expected=true] - Favor the expected phrases (expect's) - false hears general speech (a
     *     message, dictated)
     * @returns {string} The text - the words (lowercase, as the word list and the phrases have them - filler sounds too:
     *     "um", "hmm"), numbers as digits
     * @throws {TypeError} The audio isn't a Float32Array
     * @throws {RangeError} A sample isn't a finite number, or the sample rate isn't from 8000 to 192000
     */
    transcribe(audio, {sampleRate = SAMPLE_RATE, expected = true} = {}) {
        if (!(audio instanceof Float32Array)) {
            throw new TypeError('PicoHear: the audio is a Float32Array');
        }
        if (typeof sampleRate !== 'number' || !(sampleRate >= 8000 && sampleRate <= 192000)) {
            throw new RangeError(`PicoHear: the sample rate is ${sampleRate}, not from 8000 to 192000`);
        }

        // The network's phone log-probabilities - the last utterance's are kept
        const last = this.#last;
        const same = last !== null && last.sampleRate === sampleRate && last.audio.length === audio.length &&
            last.audio.every((sample, ix) => sample === audio[ix]);
        if (!same) {
            const {frames, count} = logMel(sampleRate === SAMPLE_RATE ? audio : resample(audio, sampleRate), SILENCE);
            this.#last = {'audio': audio.slice(), sampleRate, 'logProbs': this.#hearer.logProbs(frames, count)};
        }
        return writtenText((expected ? this.#decoder : this.#general).decode(this.#last.logProbs).join(' '));
    }
}
