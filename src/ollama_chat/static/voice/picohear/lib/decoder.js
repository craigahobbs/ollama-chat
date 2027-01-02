// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/decoder */

// The decoder: the words whose phones best fit the network's, weighted by the language model. The network gives each
// 20 ms frame's phone log-probabilities (CTC: the phones and a blank - "no new phone"); the decoder is a beam search
// over the word list's phones as a tree (a word's phones a path from the root, the word at the path's end). A
// hypothesis is the words so far and a node of the tree (the current word's phones so far); each frame, each one may
// stay (a blank, or its last phone again), go on into its word, or end its word (the language model scores it) and
// begin the next. The best few (the beam) go on - of those with the same future at the same node, the best only: the same
// last word (the language model sees one word back), and the same expected words after the last two (where the expected
// phrases have them - their triples).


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


// The scores' rank-th largest (0 is the largest) - a quickselect, which reorders them: each round, the scores larger
// than a pivot before those smaller, then on in the part with the rank-th
function largest(scores, rank) {
    let [left, right] = [0, scores.length - 1];
    while (left < right) {
        const pivot = scores[(left + right) >> 1];
        let [low, high] = [left, right];
        while (low <= high) {
            while (scores[low] > pivot) {
                low += 1;
            }
            while (scores[high] < pivot) {
                high -= 1;
            }
            if (low <= high) {
                [scores[low], scores[high]] = [scores[high], scores[low]];
                low += 1;
                high -= 1;
            }
        }
        if (rank <= high) {
            right = high;
        } else if (rank >= low) {
            left = low;
        } else {
            break;
        }
    }
    return scores[rank];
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
 * @property {PhraseTriples} [triples] - The next words after two words (phraseTriples') - without them, after one
 */


/**
 * The next words after two words (phraseTriples'): each two words' next words, as one of the distributions
 *
 * @typedef {Object} PhraseTriples
 * @property {Object<string, Array>} contexts - Each first word's second words, each with its next words' distribution
 *     (its index) - [second word, distribution, second word, distribution, ...]
 * @property {Array<Array>} distributions - The next words' probabilities - [word, probability, word, probability, ...]
 */


/**
 * The triples of a phrase model (PhraseModel's - a site's build makes them, from its phrases): each two words' next
 * words' probabilities, where the two narrow them (fewer next words than the pairs have after the second word - otherwise
 * the pairs' are close), each to two digits, two words with the same probabilities sharing them
 *
 * @param {Array<Array>} pairs - How often each word follows another - [word, next word, count]
 * @param {Array<Array>} triples - How often each word follows two others - [word, word, next word, count]
 * @returns {PhraseTriples}
 */
export function phraseTriples(pairs, triples) {
    const support = new Map();
    for (const [word] of pairs) {
        support.set(word, (support.get(word) ?? 0) + 1);
    }
    const following = new Map();
    for (const [first, second, next, count] of triples) {
        const key = `${first} ${second}`;
        (following.get(key) ?? following.set(key, []).get(key)).push([next, count]);
    }
    const contexts = new Map();
    const distributions = new Map();
    for (const [key, nexts] of following) {
        const [first, second] = key.split(' ');
        if (nexts.length < support.get(second)) {
            const total = nexts.reduce((sum, [, count]) => sum + count, 0);
            const distribution = JSON.stringify(nexts.map(([next, count]) => [next, Number((count / total).toPrecision(2))])
                .sort(([one], [two]) => (one < two ? -1 : 1)).flat());
            const index = distributions.get(distribution) ?? distributions.set(distribution, distributions.size).get(distribution);
            (contexts.get(first) ?? contexts.set(first, []).get(first)).push(second, index);
        }
    }
    return {
        'contexts': Object.fromEntries(contexts),
        'distributions': [...distributions.keys()].map((distribution) => JSON.parse(distribution))
    };
}


/**
 * The model of expected phrases (a site's commands - Decoder.expect's): their words' phones, and how often each word
 * follows another, and two others ('' is a phrase's start, as the word before, and its end, as the next word)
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
    const tripleCounts = new Map();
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
            if (ix > 1) {
                const key = path.slice(ix - 2, ix + 1).join(' ');
                tripleCounts.set(key, (tripleCounts.get(key) ?? 0) + 1);
            }
        }
    }
    const pairs = [...counts.entries()].flatMap(
        ([word, following]) => [...following.entries()].map(([next, count]) => [word, next, count])
    );
    const triples = phraseTriples(pairs, [...tripleCounts].map(([key, count]) => [...key.split(' '), count]));
    return {words, pairs, triples};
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
        this.tripleContexts = new Map();
        this.tripleNext = [];
        this.tripleLookahead = [];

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
     * model - a phrase's next word is likelier, and any other word's probability is multiplied by 1 - weight (0.07 or
     * 0.03 by default). The phrases' model is their pairs' (the next word after one), or after two words where it has
     * their triples. The look-ahead follows: a partial word after a context is the better of its general estimate (the general
     * model's share of it) and its phrases' next words' at or below it - so a rare expected word ("dollars" after
     * "fifty") isn't pruned before its end.
     *
     * @param {PhraseModel} model - The phrases' model (phraseModel's) - its pairs and triples with a word not in the word
     *     list are skipped
     * @param {number} [weight] - The phrases' share of the mixture, from 0 up to (not including) 1 - by default 0.88 if
     *     the model has triples, 0.97 if not (chosen on commands-dev and the sites' dev cases: more finds more commands,
     *     and acts on more speech that isn't one - triples hold the phrases more closely, as more weight does)
     * @throws {RangeError} The weight isn't from 0 up to 1
     */
    expect({pairs, triples = {'contexts': {}, 'distributions': []}}, weight = triples.distributions.length > 0 ? 0.88 : 0.97) {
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
        const lookahead = (following) => {
            const nodes = new Map();
            for (const [word, probability] of following) {
                const value = Math.log(weight * probability);
                for (let node = word === this.boundary ? 0 : this.wordNodes[word]; node > 0; node = this.parents[node]) {
                    nodes.set(node, Math.max(nodes.get(node) ?? -Infinity, value));
                }
            }
            return nodes;
        };
        this.phraseLookahead = new Map([...this.phrases.entries()].map(([context, following]) => [context, lookahead(following)]));

        // The triples: each distribution's next words' probabilities, and their look-ahead - and each two words'
        // distribution (by first word x (words + 1) + second word)
        this.tripleNext = triples.distributions.map((distribution) => {
            const following = new Map();
            for (let ix = 0; ix < distribution.length; ix += 2) {
                const word = index.get(distribution[ix]);
                if (word !== undefined) {
                    following.set(word, distribution[ix + 1]);
                }
            }
            return following;
        });
        this.tripleLookahead = this.tripleNext.map(lookahead);
        this.tripleContexts = new Map();
        for (const [first, seconds] of Object.entries(triples.contexts)) {
            for (let ix = 0; ix < seconds.length; ix += 2) {
                const [context, word] = [index.get(first), index.get(seconds[ix])];
                if (context !== undefined && word !== undefined) {
                    this.tripleContexts.set(context * (this.boundary + 1) + word, seconds[ix + 1]);
                }
            }
        }
    }


    /**
     * The phrases' next words after two words - their distribution's index (expect's triples), or -1 if the phrases
     * have none (the next words are the pairs' after the second word)
     *
     * @param {number} context - The first word's index
     * @param {number} word - The second word's index
     * @returns {number}
     */
    tripleAfter(context, word) {
        return this.tripleContexts.get(context * (this.boundary + 1) + word) ?? -1;
    }


    /**
     * The language model's log-probability of a word after another (the boundary - words.length - is the sentence's
     * start as the context, and its end as the word), and the two before it (the phrases' triple, if they have one)
     *
     * @param {number} context - The previous word's index
     * @param {number} word - The word's index
     * @param {number} [triple=-1] - The phrases' next words after the two words before (tripleAfter's), or -1 (none)
     * @returns {number}
     */
    languageModel(context, word, triple = -1) {
        const general = this.bigrams.get(context)?.get(word) ?? (this.backoffs.get(context) ?? 0) + this.unigrams[word];
        if (this.phrases === null) {
            return general;
        }
        const phrase = (triple < 0 ? this.phrases.get(context) : this.tripleNext[triple])?.get(word) ?? 0;
        return Math.log((1 - this.phraseWeight) * Math.exp(general) + this.phraseWeight * phrase);
    }


    /**
     * The words of the network's phone log-probabilities
     *
     * @param {Float32Array} logProbs - Each frame's class log-probabilities (frames x 40: blank, then PHONES)
     * @param {Object} [options]
     * @param {number} [options.beam=64] - The hypotheses kept each frame
     * @param {number} [options.lmWeight=0.95] - The language model's weight
     * @param {number} [options.wordBonus=0] - A bonus for each word (more words, fewer merged)
     * @param {number} [options.threshold=-10] - A frame's phones less likely than this (log-probability) are skipped
     * @param {number} [options.blankPenalty=1.75] - Subtracted from each frame's blank log-probability (the network says
     *     blank a little too readily)
     * @returns {string[]} The words
     */
    decode(logProbs, {beam = 64, lmWeight = 0.95, wordBonus = 0, threshold = -10, blankPenalty = 1.75} = {}) {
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

        // Each frame, the hypotheses: {history, context (the last word), triple (the phrases' next words after the last
        // two - tripleAfter's), node, blank and phone (log-probabilities of the frames so far ending in a blank or the
        // node's phone), lm (the language model's score so far)}
        let hypotheses = [
            {'history': 0, 'context': this.boundary, 'triple': -1, 'node': 0, 'blank': 0, 'phone': -Infinity, 'lm': 0}
        ];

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
            const hypothesis = (history, context, triple, node, lm) => {
                const key = history * this.children.length + node;
                let found = next.get(key);
                if (found === undefined) {
                    found = {history, context, triple, node, 'blank': -Infinity, 'phone': -Infinity, lm};
                    next.set(key, found);
                }
                return found;
            };
            for (const {history, context, triple, node, blank, phone, lm} of hypotheses) {
                const total = logAdd(blank, phone);
                const last = this.nodePhone[node];

                // Stay: a blank, or the last phone again
                const same = hypothesis(history, context, triple, node, lm);
                same.blank = logAdd(same.blank, total + logProbs[row] - blankPenalty);
                if (node !== 0) {
                    same.phone = logAdd(same.phone, phone + logProbs[row + last]);
                }

                // A new phone - the same phone again only after a blank
                let ended = null;
                for (const phoneClass of candidates) {
                    const from = phoneClass === last ? blank : total;
                    if (from === -Infinity) {
                        continue;
                    }
                    const score = from + logProbs[row + phoneClass];

                    // Go on into the word
                    const child = this.children[node].get(phoneClass);
                    if (child !== undefined) {
                        const into = hypothesis(history, context, triple, child, lm);
                        into.phone = logAdd(into.phone, score);
                    }

                    // End the word - each of the node's words (homophones: "to", "two", "too"), each its history, triple,
                    // and language model score the same for every next phone - and begin the next
                    const start = this.children[0].get(phoneClass);
                    if (node !== 0 && start !== undefined) {
                        ended ??= this.nodeWords[node].map((word) => [
                            extend(history, word), word, this.tripleAfter(context, word),
                            lm + lmWeight * this.languageModel(context, word, triple) + wordBonus
                        ]);
                        for (const [wordHistory, word, wordTriple, wordLm] of ended) {
                            const begun = hypothesis(wordHistory, word, wordTriple, start, wordLm);
                            begun.phone = logAdd(begun.phone, score);
                        }
                    }
                }
            }

            // Each hypothesis's score, and of those with the same last word and expected next words at the same node -
            // the same future - the best only: the beam holds different futures
            const futures = new Map();
            for (const item of next.values()) {
                const expected = (item.triple < 0 ? this.phraseLookahead.get(item.context) : this.tripleLookahead[item.triple])
                    ?.get(item.node) ?? -Infinity;
                const lookahead = Math.max(this.lookahead[item.node] + general, expected);
                item.score = logAdd(item.blank, item.phone) + item.lm + lmWeight * lookahead;
                const key = ((item.triple + 1) * (this.boundary + 1) + item.context) * this.children.length + item.node;
                const found = futures.get(key);
                if (found === undefined || item.score > found.score) {
                    futures.set(key, item);
                }
            }
            hypotheses = [...futures.values()];

            // The beam: the best, in order - those below the beam's least score left out first (selected from the scores
            // alone - faster than sorting them, and they faster than the hypotheses)
            if (hypotheses.length > beam) {
                const scores = new Float64Array(hypotheses.length);
                for (let ix = 0; ix < scores.length; ix += 1) {
                    scores[ix] = hypotheses[ix].score;
                }
                const least = largest(scores, beam - 1);
                hypotheses = hypotheses.filter((item) => item.score >= least);
            }
            hypotheses.sort((first, second) => second.score - first.score);
            hypotheses.length = Math.min(hypotheses.length, beam);
        }

        // The end: each hypothesis ends its word (each of the node's words, or none at the root), then the sentence
        let best = null;
        for (const {history, context, triple, node, blank, phone, lm} of hypotheses) {
            const acoustic = logAdd(blank, phone) + lm;
            const endings = node === 0 ? [{'ended': history, 'lastWord': context, 'lastTriple': triple, 'score': acoustic}]
                : this.nodeWords[node].map((word) => ({
                    'ended': extend(history, word),
                    'lastWord': word,
                    'lastTriple': this.tripleAfter(context, word),
                    'score': acoustic + lmWeight * this.languageModel(context, word, triple) + wordBonus
                }));
            for (const {ended, lastWord, lastTriple, score} of endings) {
                const total = score + lmWeight * this.languageModel(lastWord, this.boundary, lastTriple);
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
