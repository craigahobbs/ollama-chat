// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/decoder */

// The decoder: the words whose phones best fit the network's, weighted by the language model. The network gives each
// 20 ms frame's phone log-probabilities (CTC: the phones and a blank - "no new phone"); the decoder is a beam search
// over the word list's phones as a tree (a word's phones a path from the root, the word at the path's end). A
// hypothesis is the words so far and a node of the tree (the current word's phones so far); each frame, each one may
// stay (a blank, or its last phone again), go on into its word, or end its word (the language model scores it) and
// begin the next. The best few (the beam) go on - of those with the same last word at the same node, the best only (the
// language model sees one word back, so their futures are the same).


/**
 * The network's phones (its classes 1 to 39 - class 0 is CTC's blank), in train/src/picohear_train/data.py's order
 */
export const PHONES = [
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH', 'EH', 'ER', 'EY', 'F', 'G', 'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y', 'Z', 'ZH'
];
const CLASSES = PHONES.length + 1;


// The log of the sum of two probabilities' exponentials (logs)
function logAdd(first, second) {
    if (first === -Infinity) {
        return second;
    }
    if (second === -Infinity) {
        return first;
    }
    return first > second ? first + Math.log1p(Math.exp(second - first)) : second + Math.log1p(Math.exp(first - second));
}


/**
 * An expected phrase (a site's command)
 *
 * @typedef {Object} Phrase
 * @property {string} text - Its spoken-form words
 * @property {string} phones - Their phones (" | " between words)
 */


/**
 * The model of expected phrases (phraseModel's)
 *
 * @typedef {Object} PhraseModel
 * @property {Object<string, string>} words - Each word's phones
 * @property {Array<Array>} pairs - How often each word follows another - [word, next word, count]
 */


/**
 * The model of expected phrases (a site's commands - Decoder.expect's): their words' phones, and how often each word
 * follows another ('' is a phrase's start, as the word before, and its end, as the next word)
 *
 * @param {Phrase[]} phrases - The phrases - each with its phones (PicoHear.expect takes a phrase's words alone, each
 *     in its word list)
 * @returns {PhraseModel}
 * @throws {TypeError} The phrases aren't a list, or a phrase isn't its words and their phones
 * @throws {Error} A phrase's phones aren't its words', each word's
 */
export function phraseModel(phrases) {
    if (!Array.isArray(phrases)) {
        throw new TypeError('PicoHear: the phrases are a list');
    }
    const words = {};
    const counts = new Map();
    for (const [index, phrase] of phrases.entries()) {
        if (typeof phrase?.text !== 'string' || typeof phrase.phones !== 'string') {
            throw new TypeError(`PicoHear: phrase ${index} isn't its words and their phones ({'text', 'phones'})`);
        }
        const {text, phones} = phrase;
        const groups = phones.split(' | ');
        const path = ['', ...text.split(' '), ''];
        if (path.length - 2 !== groups.length || path.slice(1, -1).includes('')) {
            throw new Error(`PicoHear: the phrase "${text}" isn't its words, each with its phones ("${phones}")`);
        }
        for (let ix = 1; ix < path.length; ix += 1) {
            if (ix < path.length - 1) {
                words[path[ix]] ??= groups[ix - 1];
            }
            const following = counts.get(path[ix - 1]) ?? new Map();
            counts.set(path[ix - 1], following.set(path[ix], (following.get(path[ix]) ?? 0) + 1));
        }
    }
    const pairs = [...counts.entries()].flatMap(
        ([word, following]) => [...following.entries()].map(([next, count]) => [word, next, count])
    );
    return {words, pairs};
}


/**
 * The decoder - a word list, each word's phones, and a bigram language model (parseWords of the word file - lib/models/wordModel.js)
 */
export class Decoder {
    /**
     * @param {Object} words - {words, phones, unigrams, backoffs, bigrams}, as parseWords returns them
     */
    constructor(words) {
        this.words = words.words;
        this.boundary = words.words.length;
        this.unigrams = words.unigrams;
        this.backoffs = new Map(Object.entries(words.backoffs).map(([context, value]) => [Number(context), value]));
        this.bigrams = new Map(Object.entries(words.bigrams).map(([context, list]) => [Number(context), new Map(list)]));
        this.phrases = null;
        this.phraseWeight = 0;
        this.phraseLookahead = new Map();

        // The tree of the words' phones: each node's children (by phone class), its parent, its phone, and the words
        // ending there - and each word's node
        const classes = new Map(PHONES.map((phone, ix) => [phone, ix + 1]));
        this.children = [new Map()];
        this.parents = [-1];
        this.nodePhone = [0];
        this.nodeWords = [[]];
        this.wordNodes = new Int32Array(this.words.length);
        for (const [word, phones] of words.phones.entries()) {
            let node = 0;
            for (const phone of phones.split(' ')) {
                const phoneClass = classes.get(phone);
                if (phoneClass === undefined) {
                    throw new Error(`PicoHear: "${this.words[word]}" has a phone that isn't one of PHONES ("${phones}")`);
                }
                let child = this.children[node].get(phoneClass);
                if (child === undefined) {
                    child = this.children.length;
                    this.children.push(new Map());
                    this.parents.push(node);
                    this.nodePhone.push(phoneClass);
                    this.nodeWords.push([]);
                    this.children[node].set(phoneClass, child);
                }
                node = child;
            }
            this.nodeWords[node].push(word);
            this.wordNodes[word] = node;
        }

        // Each node's look-ahead: the best unigram log-probability of the words at or below it - a partial word's
        // language model estimate while the search prunes (the word's own score replaces it at its end)
        this.lookahead = new Float64Array(this.children.length);
        for (let node = this.children.length - 1; node > 0; node -= 1) {
            let best = -Infinity;
            for (const word of this.nodeWords[node]) {
                best = Math.max(best, this.unigrams[word]);
            }
            for (const child of this.children[node].values()) {
                best = Math.max(best, this.lookahead[child]);
            }
            this.lookahead[node] = best;
        }
    }


    /**
     * Favor expected phrases (a site's commands): the language model becomes a mixture of itself and the phrases' own
     * bigram model - a phrase's next word is likelier, and any other word's probability is multiplied by 1 - weight (0.03
     * by default). The look-ahead follows: a
     * partial word after a context is the better of its general estimate (the general model's share of it) and its
     * phrases' next words' at or below it - so a rare expected word ("dollars" after "fifty") isn't pruned before its
     * end.
     *
     * @param {PhraseModel} model - The phrases' model (phraseModel's) - its pairs with a word not in the word list are
     *     skipped
     * @param {number} [weight=0.97] - The phrases' share of the mixture, from 0 up to (not including) 1 (chosen on the
     *     bank site's commands: more finds more commands, and acts on more speech that isn't one)
     * @throws {RangeError} The weight isn't from 0 up to 1
     */
    expect({pairs}, weight = 0.97) {
        if (typeof weight !== 'number' || !(weight >= 0 && weight < 1)) {
            throw new RangeError(`PicoHear: the phrases' weight is ${weight}, not from 0 up to 1`);
        }
        const index = new Map([...this.words.map((word, ix) => [word, ix]), ['', this.boundary]]);
        const counts = new Map();
        for (const [word, next, count] of pairs) {
            const [context, following] = [index.get(word), index.get(next)];
            if (context !== undefined && following !== undefined) {
                counts.set(context, (counts.get(context) ?? new Map()).set(following, count));
            }
        }
        this.phrases = new Map([...counts.entries()].map(([context, following]) => {
            const total = [...following.values()].reduce((sum, count) => sum + count, 0);
            return [context, new Map([...following.entries()].map(([word, count]) => [word, count / total]))];
        }));
        this.phraseWeight = weight;

        // Each context's look-ahead for its phrases' next words: each node of a next word's phones has the best
        // log(weight x probability) of the next words at or below it
        this.phraseLookahead = new Map([...this.phrases.entries()].map(([context, following]) => {
            const nodes = new Map();
            for (const [word, probability] of following) {
                const value = Math.log(weight * probability);
                for (let node = word === this.boundary ? 0 : this.wordNodes[word]; node > 0; node = this.parents[node]) {
                    nodes.set(node, Math.max(nodes.get(node) ?? -Infinity, value));
                }
            }
            return [context, nodes];
        }));
    }


    /**
     * The language model's log-probability of a word after another (the boundary - words.length - is the sentence's
     * start as the context, and its end as the word)
     *
     * @param {number} context - The previous word's index
     * @param {number} word - The word's index
     * @returns {number}
     */
    languageModel(context, word) {
        const general = this.bigrams.get(context)?.get(word) ?? (this.backoffs.get(context) ?? 0) + this.unigrams[word];
        if (this.phrases === null) {
            return general;
        }
        const phrase = this.phrases.get(context)?.get(word) ?? 0;
        return Math.log((1 - this.phraseWeight) * Math.exp(general) + this.phraseWeight * phrase);
    }


    /**
     * The words of the network's phone log-probabilities
     *
     * @param {Float32Array} logProbs - Each frame's class log-probabilities (frames x 40: blank, then PHONES)
     * @param {Object} [options]
     * @param {number} [options.beam=64] - The hypotheses kept each frame
     * @param {number} [options.lmWeight=0.8] - The language model's weight
     * @param {number} [options.wordBonus=0] - A bonus for each word (more words, fewer merged)
     * @param {number} [options.threshold=-10] - A frame's phones less likely than this (log-probability) are skipped
     * @param {number} [options.blankPenalty=1] - Subtracted from each frame's blank log-probability (the network says
     *     blank a little too readily)
     * @returns {string[]} The words
     */
    decode(logProbs, {beam = 64, lmWeight = 0.8, wordBonus = 0, threshold = -10, blankPenalty = 1} = {}) {
        // The word histories, shared: each history's last word and its previous history (0 is none)
        const historyWord = [-1];
        const historyPrevious = [-1];
        const historyIds = new Map();
        const extend = (history, word) => {
            const key = history * this.boundary + word;
            let id = historyIds.get(key);
            if (id === undefined) {
                id = historyWord.length;
                historyWord.push(word);
                historyPrevious.push(history);
                historyIds.set(key, id);
            }
            return id;
        };

        // Each frame, the hypotheses: {history, context (the last word), node, blank and phone (log-probabilities of
        // the frames so far ending in a blank or the node's phone), lm (the language model's score so far)}
        let hypotheses = [{'history': 0, 'context': this.boundary, 'node': 0, 'blank': 0, 'phone': -Infinity, 'lm': 0}];

        // The general model's share of the language model (all of it without expected phrases)
        const general = Math.log(1 - this.phraseWeight);
        const frames = logProbs.length / CLASSES;
        for (let frame = 0; frame < frames; frame += 1) {
            const row = frame * CLASSES;
            const candidates = [];
            for (let phoneClass = 1; phoneClass < CLASSES; phoneClass += 1) {
                if (logProbs[row + phoneClass] > threshold) {
                    candidates.push(phoneClass);
                }
            }
            const next = new Map();
            const hypothesis = (history, context, node, lm) => {
                const key = history * this.children.length + node;
                let found = next.get(key);
                if (found === undefined) {
                    found = {history, context, node, 'blank': -Infinity, 'phone': -Infinity, lm};
                    next.set(key, found);
                }
                return found;
            };
            for (const {history, context, node, blank, phone, lm} of hypotheses) {
                const total = logAdd(blank, phone);
                const last = this.nodePhone[node];

                // Stay: a blank, or the last phone again
                const same = hypothesis(history, context, node, lm);
                same.blank = logAdd(same.blank, total + logProbs[row] - blankPenalty);
                if (node !== 0) {
                    same.phone = logAdd(same.phone, phone + logProbs[row + last]);
                }

                // A new phone - the same phone again only after a blank
                for (const phoneClass of candidates) {
                    const from = phoneClass === last ? blank : total;
                    if (from === -Infinity) {
                        continue;
                    }
                    const score = from + logProbs[row + phoneClass];

                    // Go on into the word
                    const child = this.children[node].get(phoneClass);
                    if (child !== undefined) {
                        const into = hypothesis(history, context, child, lm);
                        into.phone = logAdd(into.phone, score);
                    }

                    // End the word - each of the node's words (homophones: "to", "two", "too") - and begin the next
                    const start = this.children[0].get(phoneClass);
                    if (node !== 0 && start !== undefined) {
                        for (const word of this.nodeWords[node]) {
                            const wordLm = lm + lmWeight * this.languageModel(context, word) + wordBonus;
                            const begun = hypothesis(extend(history, word), word, start, wordLm);
                            begun.phone = logAdd(begun.phone, score);
                        }
                    }
                }
            }

            // Each hypothesis's score, and of those with the same last word at the same node - the same future, as the
            // language model sees one word back - the best only: the beam holds different futures
            const futures = new Map();
            for (const item of next.values()) {
                const expected = this.phraseLookahead.get(item.context)?.get(item.node) ?? -Infinity;
                const lookahead = Math.max(this.lookahead[item.node] + general, expected);
                item.score = logAdd(item.blank, item.phone) + item.lm + lmWeight * lookahead;
                const key = item.context * this.children.length + item.node;
                const found = futures.get(key);
                if (found === undefined || item.score > found.score) {
                    futures.set(key, item);
                }
            }
            hypotheses = [...futures.values()];

            // The beam: the best, in order - those below the beam's least score left out first (the scores alone
            // sort faster than the hypotheses do)
            if (hypotheses.length > beam) {
                const scores = new Float64Array(hypotheses.length);
                for (let ix = 0; ix < scores.length; ix += 1) {
                    scores[ix] = hypotheses[ix].score;
                }
                const least = scores.sort()[scores.length - beam];
                hypotheses = hypotheses.filter((item) => item.score >= least);
            }
            hypotheses.sort((first, second) => second.score - first.score);
            hypotheses.length = Math.min(hypotheses.length, beam);
        }

        // The end: each hypothesis ends its word (each of the node's words, or none at the root), then the sentence
        let best = null;
        for (const {history, context, node, blank, phone, lm} of hypotheses) {
            const acoustic = logAdd(blank, phone) + lm;
            const endings = node === 0 ? [{'ended': history, 'lastWord': context, 'score': acoustic}]
                : this.nodeWords[node].map((word) => ({
                    'ended': extend(history, word),
                    'lastWord': word,
                    'score': acoustic + lmWeight * this.languageModel(context, word) + wordBonus
                }));
            for (const {ended, lastWord, score} of endings) {
                const total = score + lmWeight * this.languageModel(lastWord, this.boundary);
                if (best === null || total > best.score) {
                    best = {'score': total, 'history': ended};
                }
            }
        }
        const words = [];
        for (let history = best?.history ?? 0; history !== 0; history = historyPrevious[history]) {
            words.push(this.words[historyWord[history]]);
        }
        return words.reverse();
    }
}
