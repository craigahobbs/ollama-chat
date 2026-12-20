// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/words */

// The word file: the words, their phones, and the language model (lib/decoder.js's Decoder takes it parsed) - in bytes,
// in order:
//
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
    const bytes = [];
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
    for (const phones of words.phones) {
        const classes = phones.split(' ').map((phone) => PHONES.indexOf(phone) + 1);
        varint(classes.length);
        bytes.push(...classes);
    }
    bytes.push(...words.unigrams.map(quantize));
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


/**
 * The words of a word file
 *
 * @param {Uint8Array} bytes - The word file (tools/words.js's)
 * @returns {Object} {words, phones, unigrams, backoffs, bigrams}, as lib/decoder.js's Decoder takes them
 */
export function parseWords(bytes) {
    let offset = 0;
    const varint = () => {
        let number = 0;
        let scale = 1;
        let byte = 128;
        while (byte >= 128) {
            byte = bytes[offset];
            offset += 1;
            number += (byte % 128) * scale;
            scale *= 128;
        }
        return number;
    };
    const decoder = new TextDecoder();
    const count = varint();
    const words = Array.from({'length': count}, () => {
        const length = varint();
        offset += length;
        return decoder.decode(bytes.subarray(offset - length, offset));
    });
    const phones = Array.from({'length': count}, () => {
        const length = varint();
        offset += length;
        return [...bytes.subarray(offset - length, offset)].map((phoneClass) => PHONES[phoneClass - 1]).join(' ');
    });
    const unigrams = [...bytes.subarray(offset, offset + count + 1)].map(dequantize);
    offset += count + 1;
    const backoffs = {};
    const bigrams = {};
    for (let context = 0; context <= count; context += 1) {
        const pairCount = varint();
        if (pairCount > 0) {
            backoffs[context] = dequantize(bytes[offset]);
            offset += 1;
            const pairs = [];
            let word = 0;
            for (let pair = 0; pair < pairCount; pair += 1) {
                word += varint();
                pairs.push([word, dequantize(bytes[offset])]);
                offset += 1;
            }
            bigrams[context] = pairs;
        }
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
