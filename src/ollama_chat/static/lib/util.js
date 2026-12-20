// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/util */

import {
    markdownElements, markdownParse, schemaParse, schemaValidate, urlDecodeQueryString, urlEncodeQueryString
} from 'bare-script/lib/include.js';


/**
 * The application title
 *
 * @type {string}
 */
export const appTitle = 'Ollama Chat';


/**
 * The application's hash arguments' type model - the "OllamaChatArgs" struct
 *
 * @type {Object}
 */
export const argsTypes = schemaParse(`\
# The Ollama Chat application's hash arguments
struct OllamaChatArgs

    # The view (the index page if none)
    optional OllamaChatView view

    # The conversation or template ID
    optional string id

    # A page's action, and its item - an item that's selected or edited (not kept by links)
    optional string action
    optional string actionID

    # The conversation page's menu, multiline prompt, text view, and the exchange whose thinking is shown
    optional bool menu
    optional bool multiline
    optional bool text
    optional int(>= 0) think

    # The download page's filters and sort
    optional string filterCapability
    optional bool filterCompatible
    optional int(>= 0) filterMonths
    optional OllamaChatFilterType filterType
    optional OllamaChatSort sort


# An Ollama Chat view
enum OllamaChatView
    chat
    download
    models
    template
    variables


# A download page model type filter
enum OllamaChatFilterType
    All
    Local
    Cloud
    MLX


# A download page sort
enum OllamaChatSort
    Downloads
    Modified
    Name
`);


// The arguments' defaults - left out of URLs
const argsDefaults = {
    'menu': false, 'multiline': false, 'text': false, 'filterCompatible': true, 'filterMonths': 6, 'filterType': 'All', 'sort': 'Modified'
};

// The arguments that links don't keep - a page's action and its item
const argsExplicit = ['action', 'actionID'];


/**
 * Parse a location hash - its arguments (validated, with defaults) and its anchor, if any (the last part, without a
 * value: "#view=chat&id=1&chat-bottom")
 *
 * @param {string} hash - The location hash
 * @returns {Object} The arguments, and the anchor (null if none) - {args, anchor}
 * @throws {Error} The arguments aren't valid
 */
export function parseHash(hash) {
    const parts = hash.replace(/^#/, '').split('&');
    const last = parts.at(-1);
    const anchor = last !== '' && !last.includes('=') ? decodeURIComponent(parts.pop()) : null;
    const args = schemaValidate(argsTypes, 'OllamaChatArgs', urlDecodeQueryString(parts.join('&')));
    return {'args': {...argsDefaults, ...args}, anchor};
}


/**
 * Create a location hash URL - the arguments that aren't their defaults, and the anchor, if any
 *
 * @param {Object} args - The arguments (null values are left out)
 * @param {?string} [anchor = null] - The anchor
 * @returns {string} The hash URL
 */
export function hashURL(args, anchor = null) {
    const query = Object.fromEntries(
        Object.entries(args).filter(([name, value]) => value !== null && value !== undefined && value !== argsDefaults[name])
    );
    const parts = [urlEncodeQueryString(query), ...(anchor !== null ? [encodeURIComponent(anchor)] : [])];
    return `#${parts.filter((part) => part !== '').join('&')}`;
}


/**
 * Create a hash URL from the current arguments - with values added (null removes one). A page's action and its item
 * aren't kept, unless given. With explicit, only the values are.
 *
 * @param {Object} args - The current arguments
 * @param {?Object} [values = null] - The values to add or remove
 * @param {Object} [options = {}] - The options
 * @param {boolean} [options.explicit = false] - If true, the URL has only the values
 * @param {?string} [options.anchor = null] - The anchor
 * @returns {string} The hash URL
 */
export function argsURL(args, values = null, {explicit = false, anchor = null} = {}) {
    const kept = explicit ? {} : Object.fromEntries(Object.entries(args).filter(([name]) => !argsExplicit.includes(name)));
    return hashURL({...kept, ...values}, anchor);
}


// A non-breaking space
const nbsp = '\u00a0';


/**
 * The separator between links - " | "
 *
 * @type {Object}
 */
export const linkSeparator = {'text': `${nbsp}|${nbsp}`};


/**
 * The wide separator between link groups - "  |  "
 *
 * @type {Object}
 */
export const groupSeparator = {'text': `${nbsp}${nbsp}|${nbsp}${nbsp}`};


/**
 * The space between links
 *
 * @type {Object}
 */
export const linkSpace = {'text': `${nbsp}${nbsp}`};


/**
 * A link's element model
 *
 * @param {string} text - The link text
 * @param {string} href - The link URL
 * @returns {Object} The element model
 */
export function linkElements(text, href) {
    return {'html': 'a', 'attr': {href}, 'elem': {'text': text}};
}


/**
 * A link button's element model - a link that calls a function when clicked (or on enter)
 *
 * @param {string} text - The button text
 * @param {function} onClick - The click function
 * @returns {Object} The element model
 */
export function buttonElements(text, onClick) {
    return {
        'html': 'a',
        'attr': {'class': 'link-button', 'role': 'button', 'tabindex': '0'},
        'elem': {'text': text},
        'callback': (element) => {
            element.addEventListener('click', onClick);
            element.addEventListener('keydown', (event) => {
                if (event.key === 'Enter') {
                    onClick();
                }
            });
        }
    };
}


/**
 * A text input's element model
 *
 * @param {string} id - The input element ID
 * @param {?string} value - The input value
 * @param {function} [onEnter = null] - The function called when enter is pressed
 * @returns {Object} The element model
 */
export function textElements(id, value, onEnter = null) {
    return {
        'html': 'input',
        'attr': {id, 'type': 'text', 'size': '50', 'value': value},
        'callback': onEnter === null ? null : (element) => element.addEventListener('keyup', (event) => {
            if (event.key === 'Enter') {
                onEnter();
            }
        })
    };
}


/**
 * A list item's number, shown while voice control is on - "3." ("open conversation 3")
 *
 * @param {number} index - The item's index
 * @returns {Object} The element model
 */
export function numberElements(index) {
    return {'html': 'span', 'attr': {'class': 'voice-number'}, 'elem': {'text': `${index + 1}.`}};
}


/**
 * Markdown text's element model
 *
 * @param {string} text - The Markdown text
 * @returns {Object[]} The element model
 */
export function markdownTextElements(text) {
    return markdownElements(markdownParse(text), {'copyLinks': true});
}


/**
 * Format a count - "1.5K", "7.2M", "70.6B"
 *
 * @param {number} count - The count
 * @returns {string} The formatted count
 */
export function formatCount(count) {
    if (count < 1e6) {
        return `${(count / 1e3).toFixed(1)}K`;
    } else if (count < 1e9) {
        return `${(count / 1e6).toFixed(1)}M`;
    }
    return `${(count / 1e9).toFixed(1)}B`;
}


/**
 * Format a size in bytes - "1.5KB", "7.2MB", "4.7GB"
 *
 * @param {number} size - The size, in bytes
 * @returns {string} The formatted size
 */
export function formatSize(size) {
    if (size < 1048576) {
        return `${(size / 1024).toFixed(1)}KB`;
    } else if (size < 1073741824) {
        return `${(size / 1048576).toFixed(1)}MB`;
    }
    return `${(size / 1073741824).toFixed(1)}GB`;
}


/**
 * Format a date - its local year-month-day ("2026-12-19")
 *
 * @param {Date} date - The date
 * @returns {string} The formatted date
 */
export function formatDate(date) {
    return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}


/**
 * Parse a date - a year-month-day is the local date ("2026-12-19"); otherwise, an ISO date-time
 *
 * @param {string} text - The date text
 * @returns {Date} The date
 */
export function parseDate(text) {
    const match = text.match(/^(\d{4})-(\d\d)-(\d\d)$/);
    return match !== null ? new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3])) : new Date(text);
}


/**
 * A page of the application - rendered, and its polling stopped when the page is left. A page class has these methods:
 *
 * - render() - render the page
 * - voiceActions() - optional - the page's voice actions: by command ID, each a function of the command's values that
 *   returns what to say (or null), or a promise of it
 * - dictationInput() - optional - the input that dictation goes into, if none has had the focus
 * - voiceHelp() - optional - what voice help says first (or null), before the page's commands
 * - readAloudChanged() - optional - the read aloud playback started, stopped, or closed
 * - readAloudElement(key) - optional - the element of the text that the read aloud playback (by its key) reads, if it's
 *   on the page - its sentence is highlighted
 * - conversationModeChanged() - optional - the conversation mode started, ended, or changed state
 *
 * @property {Object} app - The application
 * @property {Object} args - The page's hash arguments
 * @property {?string} voiceContext - The page's voice command context - its command ID (its commands are active)
 * @property {boolean} closed - True when the page has been left
 */
export class Page {
    /**
     * @param {Object} app - The application
     * @param {Object} args - The page's hash arguments
     */
    constructor(app, args) {
        this.app = app;
        this.args = args;
        this.voiceContext = null;
        this.closed = false;
        this.timer = null;
    }


    /**
     * Call a function after a time, unless the page is left by then
     *
     * @param {function} fn - The function
     * @param {number} ms - The time, in milliseconds
     */
    later(fn, ms) {
        this.app.window.clearTimeout(this.timer);
        this.timer = this.app.window.setTimeout(() => {
            if (!this.closed) {
                fn();
            }
        }, ms);
    }


    /**
     * Leave the page - its polling stops
     */
    close() {
        this.closed = true;
        this.app.window.clearTimeout(this.timer);
    }
}
