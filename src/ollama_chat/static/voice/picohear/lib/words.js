// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/words */

// The word file: the words, their phones, and the language model (lib/decoder.js's Decoder takes it parsed) - in bytes,
// in order:
//
// - "PHW" (the bytes 0x50, 0x48, 0x57), then the format's version, 1
// - the word count, N
// - each word: its UTF-8 bytes' count, then the bytes
// - each word's phones: their count, then each phone's class (lib/decoder.js's PHONES index plus one)
// - the N + 1 unigrams (the last, the boundary's - the sentence's end)
// - the N + 1 contexts (each word, then the boundary - the sentence's start): the count of its pairs, and if any, its
//   backoff, then each pair's word (ascending, as the difference from the one before) and its log-probability
//
// Counts and word differences are unsigned LEB128 varints. Log-probabilities (all at most zero) are one byte each,
// tenths of a nat: -0.1 times the byte.

import {PHONES} from './decoder.js';


// The word file's first bytes: "PHW", and the format's version
const MAGIC = [0x50, 0x48, 0x57];
const VERSION = 1;


// A log-probability's byte, and the byte's log-probability
const STEP = 0.1;
const quantize = (value) => Math.min(255, Math.round(-value / STEP));
const dequantize = (byte) => Number((-byte * STEP).toFixed(1));


/**
 * The word file of words (as lib/decoder.js's Decoder takes them - log-probabilities rounded to tenths)
 *
 * @param {Object} words - {words, phones, unigrams, backoffs, bigrams}
 * @returns {Uint8Array}
 */
export function encodeWords(words) {
    const bytes = [...MAGIC, VERSION];
    const varint = (number) => {
        let rest = number;
        while (rest >= 128) {
            bytes.push((rest % 128) + 128);
            rest = Math.floor(rest / 128);
        }
        bytes.push(rest);
    };
    const encoder = new TextEncoder();
    varint(words.words.length);
    for (const word of words.words) {
        const utf8 = encoder.encode(word);
        varint(utf8.length);
        bytes.push(...utf8);
    }
    for (const [word, phones] of words.phones.entries()) {
        const classes = phones.split(' ').map((phone) => PHONES.indexOf(phone) + 1);
        if (classes.includes(0)) {
            throw new Error(`PicoHear: "${words.words[word]}" has a phone that isn't one of PHONES ("${phones}")`);
        }
        varint(classes.length);
        bytes.push(...classes);
    }
    for (const unigram of words.unigrams) {
        bytes.push(quantize(unigram));
    }
    for (let context = 0; context <= words.words.length; context += 1) {
        const pairs = [...(words.bigrams[context] ?? [])].sort((first, second) => first[0] - second[0]);
        varint(pairs.length);
        if (pairs.length > 0) {
            bytes.push(quantize(words.backoffs[context]));
            let previous = 0;
            for (const [word, value] of pairs) {
                varint(word - previous);
                bytes.push(quantize(value));
                previous = word;
            }
        }
    }
    return new Uint8Array(bytes);
}


// A word file that isn't one - truncated, or another file
function corrupt(why) {
    return new Error(`PicoHear: the word file is truncated or corrupt (${why})`);
}


/**
 * The words of a word file
 *
 * @param {Uint8Array} bytes - The word file (tools/words.js's)
 * @returns {Object} {words, phones, unigrams, backoffs, bigrams}, as lib/decoder.js's Decoder takes them
 * @throws {Error} The file is truncated, isn't a word file, or is another version's
 */
export function parseWords(bytes) {
    if (MAGIC.some((byte, ix) => bytes[ix] !== byte)) {
        throw corrupt('not a word file');
    }
    if (bytes[3] !== VERSION) {
        throw new Error(`PicoHear: the word file is format version ${bytes[3]}, not ${VERSION}`);
    }

    // The next bytes, the next byte, and the next varint - each within the file
    let offset = 4;
    const span = (length) => {
        if (length > bytes.length - offset) {
            throw corrupt('it ends early');
        }
        offset += length;
        return bytes.subarray(offset - length, offset);
    };
    const byte = () => {
        if (offset === bytes.length) {
            throw corrupt('it ends early');
        }
        offset += 1;
        return bytes[offset - 1];
    };
    const varint = () => {
        let number = 0;
        for (let scale = 1, value = 128; value >= 128; scale *= 128) {
            value = byte();
            number += (value % 128) * scale;
        }
        return number;
    };

    // The words and their phones (each word at least its length's byte, its phones' count's, its unigram's, and its
    // context's)
    const count = varint();
    if (4 * count > bytes.length - offset) {
        throw corrupt('its word count');
    }
    const decoder = new TextDecoder('utf-8', {'fatal': true});
    const words = Array.from({'length': count}, () => {
        const word = span(varint());
        try {
            return decoder.decode(word);
        } catch {
            throw corrupt('a word');
        }
    });
    const phones = Array.from({'length': count}, () => [...span(varint())].map((phoneClass) => {
        if (phoneClass < 1 || phoneClass > PHONES.length) {
            throw corrupt('a phone');
        }
        return PHONES[phoneClass - 1];
    }).join(' '));

    // The language model
    const unigrams = [...span(count + 1)].map(dequantize);
    const backoffs = {};
    const bigrams = {};
    for (let context = 0; context <= count; context += 1) {
        const pairCount = varint();
        if (pairCount > 0) {
            backoffs[context] = dequantize(byte());
            const pairs = [];
            let word = 0;
            for (let pair = 0; pair < pairCount; pair += 1) {
                word += varint();
                if (word > count) {
                    throw corrupt('a word pair');
                }
                pairs.push([word, dequantize(byte())]);
            }
            bigrams[context] = pairs;
        }
    }
    if (offset !== bytes.length) {
        throw corrupt('bytes after its end');
    }
    return {words, phones, unigrams, backoffs, bigrams};
}


/**
 * Words with more words added (a site's - its phrase model's - those not in the word list already): each with the
 * least unigram (the language model knows nothing of them - expected phrases favor them in context). The sentence
 * boundary's index moves past them.
 *
 * @param {Object} words - {words, phones, unigrams, backoffs, bigrams} (parseWords's)
 * @param {Object<string, string>} added - Each word's phones
 * @returns {Object} The words
 */
export function addWords(words, added) {
    const known = new Set(words.words);
    const fresh = Object.entries(added).filter(([word]) => !known.has(word));
    const boundary = words.words.length;
    const moved = (word) => (word === boundary ? boundary + fresh.length : word);
    const least = words.unigrams.reduce((minimum, value) => Math.min(minimum, value), 0);
    return {
        'words': [...words.words, ...fresh.map(([word]) => word)],
        'phones': [...words.phones, ...fresh.map(([, phones]) => phones)],
        'unigrams': [...words.unigrams.slice(0, boundary), ...fresh.map(() => least), words.unigrams[boundary]],
        'backoffs': Object.fromEntries(Object.entries(words.backoffs).map(([context, value]) => [moved(Number(context)), value])),
        'bigrams': Object.fromEntries(Object.entries(words.bigrams).map(([context, pairs]) => [
            moved(Number(context)), pairs.map(([word, value]) => [moved(word), value])
        ]))
    };
}
