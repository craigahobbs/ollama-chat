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


/**
 * Speech to text
 */
export class PicoHear {
    /**
     * @param {Uint8Array} model - The network (train/src/picohear_train/export.py's safetensors file)
     * @param {Uint8Array} words - The words and language model (tools/words.js's word file)
     */
    constructor(model, words) {
        this.hearer = new Hearer(model);
        this.words = parseWords(words);
        this.decoder = new Decoder(this.words);
    }


    /**
     * Favor a site's expected phrases (its commands), in place of any before: their words not in the word list are
     * added (lib/words.js's addWords), and the language model favors the phrases (lib/decoder.js's Decoder.expect)
     *
     * @param {Object} model - The phrases' model (lib/decoder.js's phraseModel - made when the site is built)
     * @param {number} [weight] - The phrases' share of the language model (Decoder.expect's)
     */
    expect(model, weight) {
        this.decoder = new Decoder(addWords(this.words, model.words));
        this.decoder.expect(model, weight);
    }


    /**
     * The text of an utterance
     *
     * @param {Float32Array} audio - The utterance's 16 kHz samples, from -1 to 1
     * @param {Object} [options] - The decoder's options (lib/decoder.js's Decoder.decode)
     * @returns {string} The text - lowercase words, numbers as digits
     */
    transcribe(audio, options) {
        const {frames, count} = logMel(audio);
        return writtenText(this.decoder.decode(this.hearer.logProbs(frames, count), options).join(' '));
    }
}
