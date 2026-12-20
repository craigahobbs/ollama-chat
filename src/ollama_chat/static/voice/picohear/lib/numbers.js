// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/numbers */

// The text's written form: spoken numbers as digits - "transfer one hundred dollars" is "transfer 100 dollars". The
// decoder hears words (the network hears sounds, and a number is said as words); this is the last step. It inverts
// PicoVox's numberWords (how PicoVox says a number, and how the training's labels spell one): its tests turn every
// number PicoVox says back into its digits.


// The number words
const ones = [
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen',
    'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'
];
const tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const scales = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9, 'trillion': 1e12};
const wordValues = new Map([
    ...ones.map((word, value) => [word, value]),
    ...tens.slice(2).map((word, ix) => [word, 10 * (ix + 2)]),
    ['hundred', 100],
    ...Object.entries(scales)
]);

// The words after which a lone "one" is a number ("one dollar") - otherwise, unless another number is beside it ("one two
// three"), it's a word ("which one", "no one")
const units = new Set([
    'dollar', 'dollars', 'cent', 'cents', 'buck', 'bucks', 'percent', 'pound', 'pounds', 'euro', 'euros', 'point'
]);


// A word's kind: zero, unit (one to nine), teen (ten to nineteen), tens, hundred, scale, or null (not a number word)
function wordKind(word) {
    const value = wordValues.get(word);
    if (value === undefined) {
        return null;
    }
    return value === 0 ? 'zero' : value < 10 ? 'unit' : value < 20 ? 'teen' : value < 100 ? 'tens' : value === 100 ? 'hundred' : 'scale';
}


// The number at words[start] - {value, end} (the index after its last word), or null if none starts there. Its words
// follow English's order: "a" only before "hundred" or a scale; "and" only after "hundred" or a scale, before more of
// the number; a unit after tens; "hundred" after one to ninety-nine; and scales decreasing ("five hundred thousand").
function readNumber(words, start) {
    let total = 0;
    let group = 0;
    let last = null;
    let lastScale = Infinity;
    let ix = start;
    for (; ix < words.length; ix += 1) {
        const word = words[ix];
        const next = wordKind(words[ix + 1]);
        const kind = wordKind(word);
        if (word === 'a' && last === null && (next === 'hundred' || next === 'scale')) {
            group = 1;
            last = 'a';
        } else if (word === 'and' && (last === 'hundred' || last === 'scale') && (next === 'unit' || next === 'teen' || next === 'tens')) {
            last = 'and';
        } else if (kind === 'zero' && last === null) {
            return {'value': 0, 'end': ix + 1};
        } else if (kind === 'unit' && (last === null || last === 'tens' || last === 'hundred' || last === 'scale' || last === 'and')) {
            group += wordValues.get(word);
            last = kind;
        } else if ((kind === 'teen' || kind === 'tens') && (last === null || last === 'hundred' || last === 'scale' || last === 'and')) {
            group += wordValues.get(word);
            last = kind;
        } else if (kind === 'hundred' && group > 0 && group < 100 && last !== 'hundred') {
            group *= 100;
            last = kind;
        } else if (kind === 'scale' && group > 0 && wordValues.get(word) < lastScale) {
            lastScale = wordValues.get(word);
            total += group * lastScale;
            group = 0;
            last = kind;
        } else {
            break;
        }
    }
    if (last === null || last === 'a') {
        return null;
    }
    return {'value': total + group, 'end': ix};
}


/**
 * The written form of spoken-form text: each spoken number as digits ("transfer one hundred dollars" is "transfer 100
 * dollars", "two point five" is "2.5"). A lone "one" stays a word ("which one", "no one") unless a unit follows it
 * ("one dollar" is "1 dollar") or another number is beside it ("one two three" is "1 2 3").
 *
 * @param {string} text - Spoken-form text - lowercase words separated by spaces
 * @returns {string} The text, its numbers as digits
 */
export function writtenText(text) {
    const words = text.split(' ').filter((word) => word !== '');
    const out = [];
    for (let ix = 0; ix < words.length;) {
        const number = readNumber(words, ix);
        const loneOne = number !== null && number.end === ix + 1 && words[ix] === 'one';
        const besideNumber = wordKind(words[ix + 1]) !== null || /^\d/.test(out.at(-1) ?? '');
        if (number === null || (loneOne && !besideNumber && !units.has(words[ix + 1]))) {
            out.push(words[ix]);
            ix += 1;
            continue;
        }

        // A decimal: "point" and single digits
        let digits = '';
        let {end} = number;
        if (words[end] === 'point') {
            while (wordKind(words[end + 1 + digits.length]) === 'unit' || wordKind(words[end + 1 + digits.length]) === 'zero') {
                digits += String(wordValues.get(words[end + 1 + digits.length]));
            }
            if (digits !== '') {
                end += 1 + digits.length;
            }
        }
        out.push(digits === '' ? String(number.value) : `${number.value}.${digits}`);
        ix = end;
    }
    return out.join(' ');
}
