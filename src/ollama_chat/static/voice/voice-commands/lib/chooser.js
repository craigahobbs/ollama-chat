// Match what the page heard (the transcript) to the active commands of a compiled command tree - each command's
// regular expressions, exact phrases first, then phrases with gaps ("... help ..."). Commands with slots - numbers
// ("bet {amount}") and lists ("to {payee}") - have the matched values. And spoken help: what can be said now.


// A filler sound - "hmm", "huh", "um", "uh huh" - not a command
const FILLER = /^(?:h?m+|m*hm+|uh+|um+|huh|ah+|oh+|er+m?)(?: (?:h?m+|m*hm+|uh+|um+|huh|ah+|oh+|er+m?))*$/;
export function isFiller(text) {
    return FILLER.test(normalizeText(text));
}


// Normalize text for matching - lowercase words, apostrophes kept, numbers in digits ("twenty five" is "25"),
// separated by single spaces
export function normalizeText(text) {
    const words = text.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/(\d),(?=\d{3}\b)/g, '$1').replace(/[^a-z0-9']+/g, ' ')
        .trim().split(' ');
    const result = [];
    for (let ix = 0; ix < words.length;) {
        // A run of number words - "a" only before "hundred" or "thousand", "and" only within a number
        let total = 0;
        let current = 0;
        let end = ix;
        for (let jx = ix; jx < words.length; jx++) {
            const word = words[jx];
            const next = words[jx + 1];
            if (word in NUMBER_WORDS) {
                current += NUMBER_WORDS[word];
            } else if (word === 'hundred' && jx > ix) {
                current = (current || 1) * 100;
            } else if (word === 'thousand' && jx > ix) {
                total += (current || 1) * 1000;
                current = 0;
            } else if (word === 'a' && jx === ix && (next === 'hundred' || next === 'thousand')) {
                current = 1;
            } else if (!(word === 'and' && jx > ix && next in NUMBER_WORDS)) {
                break;
            }
            end = jx + 1;
        }
        if (end > ix) {
            result.push(String(total + current));
            ix = end;
        } else {
            result.push(words[ix++]);
        }
    }
    return result.join(' ');
}


// Take the page's own words - heard through the microphone while it spoke - out of a transcript: {text, parts, echo},
// the rest, its runs of words between the page's, and the words taken out (normalized text; echo is null if none). Its
// words are the transcript's words in common with what it said (a longest common subsequence of similar words - the
// model mishears "signed" as "sign") in runs of two or more - or all of them, if every word is in common: "shall I send
// it yes" is "yes", but a lone "to" in "to my mom" is the user's.
export function removeEcho(text, said) {
    const heard = normalizeText(text).split(' ').filter((word) => word !== '');
    const words = normalizeText(said).split(' ');
    const common = Array.from({'length': heard.length + 1}, () => new Array(words.length + 1).fill(0));
    for (let ix = heard.length - 1; ix >= 0; ix--) {
        for (let jx = words.length - 1; jx >= 0; jx--) {
            common[ix][jx] = similarWords(heard[ix], words[jx]) ? common[ix + 1][jx + 1] + 1
                : Math.max(common[ix + 1][jx], common[ix][jx + 1]);
        }
    }
    const inCommon = heard.map(() => false);
    for (let ix = 0, jx = 0; ix < heard.length && jx < words.length;) {
        if (similarWords(heard[ix], words[jx])) {
            inCommon[ix++] = true;
            jx++;
        } else if (common[ix + 1][jx] >= common[ix][jx + 1]) {
            ix++;
        } else {
            jx++;
        }
    }
    const all = inCommon.every((isCommon) => isCommon);
    const isEcho = inCommon.map((isCommon, ix) => isCommon && (all || inCommon[ix - 1] === true || inCommon[ix + 1] === true));
    const echo = heard.filter((word, ix) => isEcho[ix]);
    const parts = heard.map((word, ix) => (isEcho[ix] ? '\n' : word)).join(' ').split('\n').map((part) => part.trim())
        .filter((part) => part !== '');
    return {'text': parts.join(' '), parts, 'echo': echo.length > 0 ? echo.join(' ') : null};
}

// Similar words: the same, one starting the other (three letters or more - "sign" and "signed"), or one letter
// different (four letters or more - "send" and "sent")
function similarWords(one, two) {
    if (one === two || (Math.min(one.length, two.length) >= 3 && (one.startsWith(two) || two.startsWith(one)))) {
        return true;
    }
    if (Math.min(one.length, two.length) < 4 || Math.abs(one.length - two.length) > 1) {
        return false;
    }
    const [short, long] = one.length <= two.length ? [one, two] : [two, one];
    let ix = 0;
    while (ix < short.length && short[ix] === long[ix]) {
        ix++;
    }
    return short.slice(short.length === long.length ? ix + 1 : ix) === long.slice(ix + 1);
}


// Spoken help - what can be said now, from the compiled tree's help phrases (each a command's or question's - what to say
// of it after "you can"). With a question open: its help and the help of the commands under the context (the page) and
// its ancestors - "You can say yes or no, or cancel the transfer." Otherwise those commands' help, then the top-level
// commands' - "Here you can show only deposits or show them all. And anywhere, you can check your balance, ... or sign
// out." The context and its ancestors aren't mentioned (you're there), nor the unavailable commands (sign in, when
// signed in). Null if there's nothing to say.
export function spokenHelp(compiled, {context = null, question = null, unavailable = []} = {}) {
    const {commands, help} = compiled;
    const chain = [];
    const find = (id) => commands.find((item) => item.id === id);
    for (let command = find(context); command; command = find(command.parent)) {
        chain.push(command.id);
    }
    const skip = new Set([...chain, ...unavailable]);
    const helpUnder = (parent) => commands
        .filter((command) => command.parent === parent && command.id in help && !skip.has(command.id))
        .map((command) => help[command.id]);
    const here = chain.flatMap(helpUnder);
    const anywhere = helpUnder(null);
    if (question in help) {
        return `You can ${help[question]}${here.length > 0 ? `, or ${spokenList(here)}` : ''}.`;
    }
    if (here.length > 0) {
        return `Here you can ${spokenList(here)}.${anywhere.length > 0 ? ` And anywhere, you can ${spokenList(anywhere)}.` : ''}`;
    }
    return anywhere.length > 0 ? `You can ${spokenList(anywhere)}.` : null;
}

// A spoken list - "a", "a or b", "a, b, or c"
const spokenList = (items) => (items.length < 3 ? items.join(' or ') : `${items.slice(0, -1).join(', ')}, or ${items.at(-1)}`);


const isNumberWord = (word) => word in NUMBER_WORDS || word === 'hundred' || word === 'thousand' || word === 'and' || word === 'a';
const NUMBER_WORDS = Object.fromEntries([
    ...['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen',
        'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'].map((word, ix) => [word, ix]),
    ...['twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'].map((word, ix) => [word, 20 + 10 * ix])
]);


export class CommandChooser {
    // compiled - from tools/compileCommands.js
    constructor(compiled) {
        this.commands = compiled.commands;
        this.patterns = compiled.commands.map(({exact, loose}) => ({'exact': new RegExp(exact), 'loose': new RegExp(loose ?? exact)}));
        this.slots = compiled.slots;
        this.lists = compiled.lists;

        // The words that follow each word in the expected phrases ('' - a phrase's start)
        this.following = new Map();
        for (const [word, next] of compiled.expect.pairs) {
            this.following.set(word, (this.following.get(word) ?? new Set()).add(next));
        }
        this.setContext(null);
    }


    // Set the context - the top-level commands are active, plus the commands under the context command and its ancestors,
    // and the answers of the question being asked, if any
    setContext(id, question = null) {
        const ancestors = new Set([id, question].filter((item) => item !== null));
        const find = (commandId) => this.commands.find((item) => item.id === commandId);
        for (let command = find(id); command; command = find(command.parent)) {
            ancestors.add(command.id);
        }
        this.context = id;
        this.active = this.commands.map((command) => command.parent === null || ancestors.has(command.parent));
    }


    // How many of a transcript's first words go as the expected phrases go (each follows the word before in one) -
    // "Show me my mortgage" begins like "show me my balance" (3 words), "I wonder what's for dinner" like nothing. A
    // number (digits) is any run of number words.
    commandStart(text) {
        const next = (words) => new Set([...words].flatMap((item) => [...this.following.get(item) ?? []]));

        // The number words that follow words, and those that follow them, and so on
        const numberWords = (words) => {
            const found = new Set([...next(words)].filter(isNumberWord));
            for (let more = found; more.size > 0;) {
                more = new Set([...next(more)].filter((item) => isNumberWord(item) && !found.has(item)));
                for (const item of more) {
                    found.add(item);
                }
            }
            return found;
        };

        let previous = new Set(['']);
        let count = 0;
        for (const word of normalizeText(text).split(' ')) {
            const found = /^\d+$/.test(word) ? numberWords(previous) : new Set([...next(previous)].filter((item) => item === word));
            if (found.size === 0) {
                break;
            }
            previous = found;
            count += 1;
        }
        return count;
    }


    // Match a transcript to an active command - an exact phrase, or else a phrase with gaps. Returns {id, exact,
    // values}, or null if no command (or more than one) matches.
    matchText(text) {
        for (const kind of ['exact', 'loose']) {
            const matches = this.commands.map((command, ix) => (this.active[ix] ? this.slotValues(ix, text, kind) : null))
                .map((values, ix) => ({'id': this.commands[ix].id, values}))
                .filter(({values}) => values !== null);
            if (matches.length > 0) {
                return matches.length === 1 ? {'id': matches[0].id, 'exact': kind === 'exact', 'values': matches[0].values} : null;
            }
        }
        return null;
    }


    // The exact match of the longest run of words, within any of the parts, that matches one - for a transcript with the
    // page's own words (said) taken out, whose parts can keep bits of them ("yes please oh"), or null (none, or more than
    // one). A run of only the page's words doesn't count ("commands", of "the full list of boys commands").
    matchWithin(parts, said) {
        const saidWords = normalizeText(said).split(' ');
        const isUsers = (span) => span.split(' ').some((word) => !saidWords.some((saidWord) => similarWords(word, saidWord)));
        const partWords = parts.map((part) => part.split(' '));
        for (let length = Math.max(0, ...partWords.map((words) => words.length)); length > 0; length--) {
            const spans = (words) => Array.from(
                {'length': Math.max(0, words.length - length + 1)},
                (unused, start) => words.slice(start, start + length).join(' ')
            );
            const matches = partWords.flatMap(spans)
                .filter(isUsers).map((span) => this.matchText(span)).filter((match) => match?.exact === true);
            if (matches.length > 0) {
                return new Set(matches.map(({id}) => id)).size === 1 ? matches[0] : null;
            }
        }
        return null;
    }


    // Match text to a command's patterns ("exact" or "loose") - its slot values ({} without slots), or null if the
    // text doesn't match or a value is out of its slot's range
    slotValues(command, text, kind) {
        const match = this.patterns[command][kind].exec(`${normalizeText(text)} `);
        if (match === null || match[0] === ' ') {
            return null;
        }
        const values = {};
        for (const [group, value] of Object.entries(match.groups ?? {})) {
            const list = group.match(/^l(\d+)v(\d+)_/);
            if (value !== undefined && list !== null) {
                values[this.lists[Number(list[1])].name] = this.lists[Number(list[1])].values[Number(list[2])];
            } else if (value !== undefined) {
                const slot = this.slots[Number(group.slice(1, group.indexOf('_')))];
                const number = Number(value);
                if (number < slot.min || number > slot.max) {
                    return null;
                }
                values[slot.name] = number;
            }
        }
        return values;
    }
}
