// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/index */

// PicoHear - speech to text in pure JavaScript: the front end (lib/features.js), the network (lib/model.js), the decoder
// (lib/decoder.js) and its words (lib/words.js), and the written form (lib/numbers.js)

import {addWords, parseWords} from './words.js';
import {Decoder} from './decoder.js';
import {Hearer} from './model.js';
import {logMel} from './features.js';
import {writtenText} from './numbers.js';

export {BANDS, SAMPLE_RATE, logMel} from './features.js';
export {Decoder, PHONES, phraseModel} from './decoder.js';
export {Hearer, parseSafetensors} from './model.js';
export {addWords, encodeWords, parseWords} from './words.js';
export {writtenText} from './numbers.js';


// A file's bytes - a Uint8Array, or an ArrayBuffer (fetch's arrayBuffer())
function fileBytes(bytes, name) {
    if (bytes instanceof ArrayBuffer) {
        return new Uint8Array(bytes);
    }
    if (!(bytes instanceof Uint8Array)) {
        throw new TypeError(`PicoHear: the ${name} file's bytes are a Uint8Array or an ArrayBuffer`);
    }
    return bytes;
}


/**
 * Speech to text
 */
export class PicoHear {
    /**
     * @param {Uint8Array|ArrayBuffer} model - The network (model/picohear.safetensors)
     * @param {Uint8Array|ArrayBuffer} words - The words and language model (model/words.bin)
     * @throws {Error} A file is truncated, or isn't the file it should be
     */
    constructor(model, words) {
        this.hearer = new Hearer(fileBytes(model, 'model'));
        this.words = parseWords(fileBytes(words, 'word'));
        this.decoder = new Decoder(this.words);
    }


    /**
     * Favor a site's expected phrases (its commands), in place of any before: their words not in the word list are
     * added (lib/words.js's addWords), and the language model favors the phrases (lib/decoder.js's Decoder.expect)
     *
     * @param {Object} model - The phrases' model (lib/decoder.js's phraseModel - made when the site is built)
     * @param {number} [weight] - The phrases' share of the language model (Decoder.expect's)
     * @throws {Error} A phrase has a phone that isn't one of PHONES, or the weight isn't from 0 to 1 - the phrases before
     *     are kept
     */
    expect(model, weight) {
        const decoder = new Decoder(addWords(this.words, model.words));
        decoder.expect(model, weight);
        this.decoder = decoder;
    }


    /**
     * The text of an utterance
     *
     * @param {Float32Array} audio - The utterance's 16 kHz samples, from -1 to 1
     * @param {Object} [options] - The decoder's options (lib/decoder.js's Decoder.decode)
     * @returns {string} The text - the words (lowercase, as the word list and phrases have them - filler sounds too:
     *     "um", "hmm"), numbers as digits
     * @throws {TypeError} The audio isn't a Float32Array
     * @throws {RangeError} A sample isn't a finite number
     */
    transcribe(audio, options) {
        if (!(audio instanceof Float32Array)) {
            throw new TypeError('PicoHear: the audio is a Float32Array of 16 kHz samples');
        }
        const {frames, count} = logMel(audio);
        return writtenText(this.decoder.decode(this.hearer.logProbs(frames, count), options).join(' '));
    }
}
