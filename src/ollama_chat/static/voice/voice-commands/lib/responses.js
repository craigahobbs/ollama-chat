// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// Spoken responses, with styles - what a site says back. The site's base responses, by key, and styles that override
// some of them: styles the person chooses ("short replies"), and styles on during dates (holidays, a campaign).
//
//     {
//         "speech": {"voice": "female"},
//         "responses": {"going": "Going to {page}.", "intro": ["Hi! How can I help?", "Hello! What can I do for you?"]},
//         "styles": [
//             {"id": "short", "description": "Short replies", "speech": {"rate": 1.1}, "responses": {"going": "{page}."}},
//             {"id": "holidays", "description": "Winter holidays", "from": "12-15", "to": "01-02", "responses": {...}}
//         ]
//     }
//
// - A response is a text, or a list of texts - one is chosen at random, and not the one said last time.
// - {name} is a value the site gives. A style's response may use only the values its base response uses.
// - A style may override only the base's keys, and its "speech" options (for the speech synthesizer) override the base's.
// - A style with "from" and "to" is on from the one date to the other, inclusive: month-day ("12-15") for every year,
//   or year-month-day ("2027-01-01") for once.
// - The person's chosen styles come first, in order, then the styles on today, in the file's order, then the base.
//
// Keep responses short (maxWords, 15 by default - about five seconds): a person waits for a reply to end, and what they
// say over it is heard less well.


const PLACEHOLDER = /\{(\w+)\}/g;
const MONTH_DAY = /^(\d\d)-(\d\d)$/;
const DATE = /^\d{4}-\d\d-\d\d$/;


// A response's texts - a text or a list of texts
const texts = (response) => (typeof response === 'string' ? [response] : response);

// A response's values - the {name}s of its texts
const valueNames = (response) => new Set(texts(response).flatMap((text) => [...text.matchAll(PLACEHOLDER)].map((match) => match[1])));

// A date's local year-month-day
const localDate = (date) =>
    `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;

// Is a date (year-month-day) in a style's dates?
function inDates(date, from, to) {
    if (MONTH_DAY.test(from)) {
        const monthDay = date.slice(5);
        return from <= to ? from <= monthDay && monthDay <= to : monthDay >= from || monthDay <= to;
    }
    return from <= date && date <= to;
}

// Is a style date valid - month-day (in a leap year) or year-month-day?
function validDate(date) {
    if (typeof date !== 'string') {
        return false;
    }
    if (MONTH_DAY.test(date)) {
        return validDate(`2000-${date}`);
    }
    return DATE.test(date) && !Number.isNaN(Date.parse(date)) && new Date(`${date}T00:00Z`).toISOString().startsWith(date);
}


/**
 * Check a responses model - the problems, if any
 *
 * @param {Object} model - The responses model
 * @param {number} [maxWords = 15] - The most words in a response's text (a value counts as one)
 * @returns {string[]} The problems
 */
export function checkResponses(model, maxWords = 15) {
    const problems = [];
    const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
    const checkResponse = (where, response) => {
        const isTexts = Array.isArray(response) && response.length > 0 && response.every((text) => typeof text === 'string');
        if (!(typeof response === 'string' || isTexts)) {
            problems.push(`${where} must be a text or a list of texts`);
            return false;
        }
        const said = new Set();
        for (const text of texts(response)) {
            if (said.has(text)) {
                problems.push(`${where} has the text "${text}" twice`);
            }
            said.add(text);
            const words = text.trim().split(/\s+/).filter(Boolean).length;
            if (words === 0) {
                problems.push(`${where} has an empty text`);
            } else if (words > maxWords) {
                problems.push(`${where} has ${words} words, more than ${maxWords}: "${text}"`);
            }
        }
        return true;
    };

    if (!isObject(model?.responses) || Object.keys(model.responses).length === 0) {
        return ['"responses" must be an object of responses, by key'];
    }
    const base = new Map();
    for (const [key, response] of Object.entries(model.responses)) {
        if (checkResponse(`"${key}"`, response)) {
            base.set(key, valueNames(response));
        }
    }
    if (model.speech !== undefined && !isObject(model.speech)) {
        problems.push('"speech" must be an object of speech options');
    }

    const styles = model.styles ?? [];
    if (!Array.isArray(styles)) {
        return [...problems, '"styles" must be a list of styles'];
    }
    const ids = new Set();
    for (const [index, style] of styles.entries()) {
        const name = typeof style?.id === 'string' ? `style "${style.id}"` : `style ${index + 1}`;
        if (typeof style?.id !== 'string' || style.id === '') {
            problems.push(`${name} needs an id`);
        } else if (ids.has(style.id)) {
            problems.push(`${name} is defined twice`);
        }
        ids.add(style?.id);
        if (typeof style?.description !== 'string' || style.description === '') {
            problems.push(`${name} needs a description`);
        }
        if (style?.speech !== undefined && !isObject(style.speech)) {
            problems.push(`${name}'s "speech" must be an object of speech options`);
        }

        // Dates - both or neither, of the same form
        if (style?.from !== undefined || style?.to !== undefined) {
            if (!validDate(style.from) || !validDate(style.to)) {
                problems.push(`${name} needs "from" and "to" dates, month-day ("12-15") or year-month-day ("2027-01-01")`);
            } else if (MONTH_DAY.test(style.from) !== MONTH_DAY.test(style.to)) {
                problems.push(`${name}'s "from" and "to" dates must both be month-day or both year-month-day`);
            } else if (!MONTH_DAY.test(style.from) && style.from > style.to) {
                problems.push(`${name}'s "from" date is after its "to" date`);
            }
        }

        // Responses - the base's keys, with the base's values
        if (!isObject(style?.responses)) {
            problems.push(`${name} needs "responses", an object of responses by key`);
            continue;
        }
        for (const [key, response] of Object.entries(style.responses)) {
            if (!Object.hasOwn(model.responses, key)) {
                problems.push(`${name} overrides "${key}", which isn't a base response`);
            } else if (checkResponse(`${name}'s "${key}"`, response) && base.has(key)) {
                for (const value of valueNames(response)) {
                    if (!base.get(key).has(value)) {
                        problems.push(`${name}'s "${key}" uses {${value}}, which the base response doesn't`);
                    }
                }
            }
        }
    }
    return problems;
}


/**
 * A site's spoken responses, in its styles
 */
export class Responses {
    /**
     * @param {Object} model - The responses model (responses.json) - an invalid model throws an error
     * @param {Object} [options]
     * @param {string[]} [options.styles = []] - The person's chosen styles' ids, first first
     * @param {?Date} [options.date = null] - The date that decides the dated styles (null for today)
     * @param {function(): number} [options.random = Math.random] - The random numbers that choose among a response's texts
     * @param {number} [options.maxWords = 15] - The most words in a response's text (checkResponses')
     */
    constructor(model, {styles = [], date = null, random = Math.random, maxWords = 15} = {}) {
        const problems = checkResponses(model, maxWords);
        if (problems.length > 0) {
            throw new Error(`Invalid responses: ${problems.join('; ')}`);
        }
        this.model = model;
        this.styles = styles;
        this.date = date;
        this.random = random;
        this.byId = new Map((model.styles ?? []).map((style) => [style.id, style]));
        this.last = new Map();
    }

    /**
     * A style
     *
     * @param {string} id - The style's id
     * @returns {?Object} The style, or null if there's no such style
     */
    style(id) {
        return this.byId.get(id) ?? null;
    }

    /**
     * The styles on now, first first - the chosen ones, then the ones on today
     *
     * @returns {string[]} The styles' ids
     */
    active() {
        const today = localDate(this.date ?? new Date());
        const dated = (this.model.styles ?? []).filter((style) => style.from !== undefined && inDates(today, style.from, style.to));
        return [...new Set([...this.styles.filter((id) => this.byId.has(id)), ...dated.map((style) => style.id)])];
    }

    /**
     * The speech options now - the base's, overridden by the styles on now
     *
     * @returns {Object} The speech options
     */
    speech() {
        return Object.assign({}, this.model.speech, ...this.active().map((id) => this.byId.get(id).speech).reverse());
    }

    /**
     * A response's text now, with its values (its first letter capitalized)
     *
     * @param {string} key - The response's key
     * @param {Object} [values = {}] - The response's values, by name
     * @returns {string} The text
     * @throws {Error} The key is unknown, or a value is missing
     */
    text(key, values = {}) {
        if (!Object.hasOwn(this.model.responses, key)) {
            throw new Error(`Unknown response "${key}"`);
        }
        const style = this.active().map((id) => this.byId.get(id)).find((active) => Object.hasOwn(active.responses, key));
        const choices = texts(style ? style.responses[key] : this.model.responses[key]);
        const fresh = choices.length > 1 ? choices.filter((text) => text !== this.last.get(key)) : choices;
        const text = fresh[Math.floor(this.random() * fresh.length)];
        this.last.set(key, text);
        const said = text.replace(PLACEHOLDER, (match, name) => {
            if (!Object.hasOwn(values, name) || values[name] === undefined) {
                throw new Error(`The response "${key}" needs the value "${name}"`);
            }
            return `${values[name]}`;
        });
        return said.charAt(0).toUpperCase() + said.slice(1);
    }
}
