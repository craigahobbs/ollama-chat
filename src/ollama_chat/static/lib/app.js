// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/app */

import {DownloadPage, ModelsPage} from './models.js';
import {Page, appTitle, buttonElements, linkElements, parseHash} from './util.js';
import {TemplatePage, VariablesPage} from './template.js';
import {ConversationPage} from './conversation.js';
import {IndexPage} from './index.js';
import {ReadAloud} from './readAloud.js';
import {VoiceControl} from './voice.js';
import {renderElements} from 'element-model/lib/elementModel.js';
import {urlEncodeQueryString} from 'bare-script/lib/include.js';


// The page classes, by view
const pageClasses = {
    'chat': ConversationPage,
    'download': DownloadPage,
    'models': ModelsPage,
    'template': TemplatePage,
    'variables': VariablesPage
};


/**
 * Run the Ollama Chat application in a window's page
 *
 * @param {Object} window - The web browser window object
 * @param {Object} [options = {}] - The [application options]{@link module:lib/app~OllamaChat}
 * @returns {Promise<module:lib/app~OllamaChat>} The application, once its first page is rendered
 */
export async function main(window, options = {}) {
    const app = new OllamaChat(window, options);
    await app.run();
    return app;
}


/**
 * The Ollama Chat application - a page for each view, chosen by the location hash's arguments
 * ("#view=chat&id=..."), that calls the Ollama Chat back-end's API
 *
 * @property {Object} window - The web browser window object
 * @property {boolean} staticMode - If true, the application is a static web page with no back-end (the download page)
 * @property {?module:lib/util~Page} page - The current page
 * @property {module:lib/readAloud~ReadAloud} readAloud - The read aloud playback
 * @property {?module:lib/voice~VoiceControl} voice - The voice control (none in static mode)
 */
export class OllamaChat {
    /**
     * @param {Object} window - The web browser window object
     * @param {Object} [options = {}] - The options
     * @param {boolean} [options.staticMode = false] - If true, the application is a static web page (the download
     *     page), with no back-end
     * @param {?function} [options.MarkdownUpVoice = null] - The voice playback class (MarkdownUp's, by default)
     * @param {Object} [options.voice = {}] - The [voice control options]{@link module:lib/voice~VoiceControl}
     */
    constructor(window, {staticMode = false, MarkdownUpVoice = null, voice = {}} = {}) {
        this.window = window;
        this.staticMode = staticMode;
        this.page = null;
        this.pageElement = null;
        this.readAloud = new ReadAloud(this, MarkdownUpVoice);
        this.voice = staticMode ? null : new VoiceControl(this, voice);
    }


    /**
     * Run the application - render the page, and again as the location hash changes
     */
    async run() {
        const {document} = this.window;
        this.pageElement = document.createElement('main');
        document.body.prepend(this.pageElement);
        this.voice?.renderControls();
        this.window.addEventListener('hashchange', () => this.render());

        // A link to the page's current location doesn't change the hash - scroll to its anchor again
        document.addEventListener('click', (event) => {
            const link = event.target.closest('a[href^="#"]');
            if (link !== null && link.getAttribute('href') === this.window.location.hash) {
                this.scrollToAnchor(parseHash(link.getAttribute('href')).anchor);
            }
        });
        await this.render();
    }


    /**
     * Render the page for the location hash. If its arguments haven't changed, the page isn't rendered again (unless
     * forced) - it scrolls to the hash's anchor, if any.
     *
     * @param {boolean} [force = false] - If true, render the page even if its arguments haven't changed
     */
    async render(force = false) {
        // Parse the location hash
        const previous = this.page;
        let args;
        let anchor;
        try {
            ({args, anchor} = parseHash(this.window.location.hash));
        } catch ({message}) {
            previous?.close();
            this.page = new Page(this, {});
            this.voice?.pageChanged(this.page);
            this.errorPage(message);
            return;
        }

        // The same page? Scroll to its anchor.
        if (!force && previous !== null && JSON.stringify(previous.args) === JSON.stringify(args)) {
            this.scrollToAnchor(anchor);
            return;
        }

        // Render the page - leaving the conversation page ends its read aloud playback
        previous?.close();
        const PageClass = this.staticMode ? DownloadPage : (pageClasses[args.view] ?? IndexPage);
        const page = new PageClass(this, args, previous);
        this.page = page;
        if (args.view !== 'chat') {
            this.readAloud.close();
        }
        this.voice?.pageChanged(page);
        await page.render();

        // Scroll to the anchor, if any - or, on a new page, to its top
        if (!page.closed) {
            if (anchor !== null) {
                this.scrollToAnchor(anchor);
            } else if (previous === null || previous.args.view !== args.view || previous.args.id !== args.id) {
                this.window.scrollTo(0, 0);
            }
        }
    }


    /**
     * Scroll to an anchor - an element ID, or "_top"
     *
     * @param {?string} anchor - The anchor (null for none)
     */
    scrollToAnchor(anchor) {
        if (anchor === '_top') {
            this.window.scrollTo(0, 0);
        } else if (anchor !== null) {
            this.window.document.getElementById(anchor)?.scrollIntoView();
        }
    }


    /**
     * Go to a location hash URL - the page is rendered again if it's where the page is now
     *
     * @param {string} url - The hash URL
     */
    async go(url) {
        if (url === this.window.location.hash || (url === '#' && this.window.location.hash === '')) {
            await this.render(true);
        } else {
            this.window.location.href = url;
        }
    }


    /**
     * Render the page's elements
     *
     * @param {?(Object|Array)} elements - The element model
     */
    show(elements) {
        renderElements(this.pageElement, elements);
    }


    /**
     * Set the page title
     *
     * @param {string} title - The title
     */
    setTitle(title) {
        this.window.document.title = title;
    }


    /**
     * Focus an input element, with the cursor at its end
     *
     * @param {string} id - The input element ID
     */
    focus(id) {
        const element = this.window.document.getElementById(id);
        if (element !== null) {
            element.focus();
            element.selectionStart = element.value.length;
            element.selectionEnd = element.value.length;
        }
    }


    /**
     * Get an input element's value, trimmed - empty if there's no such element
     *
     * @param {string} id - The input element ID
     * @returns {string} The trimmed value
     */
    inputValue(id) {
        return this.window.document.getElementById(id)?.value.trim() ?? '';
    }


    /**
     * Render the error page
     *
     * @param {string} message - The error message
     * @param {?function} [backFn = null] - The Back button's function - if null, the Back link goes to the index page
     * @param {?(Object|Array)} [more = null] - More elements, after the error
     */
    errorPage(message, backFn = null, more = null) {
        this.setTitle(appTitle);
        this.show([
            {'html': 'p', 'elem': backFn !== null ? buttonElements('Back', backFn) : linkElements('Back', '#')},
            {'html': 'h1', 'elem': {'text': appTitle}},
            {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'ERROR:'}}, {'text': ` ${message}`}]},
            more
        ]);
    }


    /**
     * Call a back-end API with GET (or get any URL) - its JSON response, or null if it fails
     *
     * @param {string} url - The API name (or URL)
     * @param {?Object} [query = null] - The query string arguments
     * @returns {Promise<?Object>} The response
     */
    get(url, query = null) {
        return this.fetchJSON(query !== null ? `${url}?${urlEncodeQueryString(query)}` : url);
    }


    /**
     * Call a back-end API with POST - its JSON response, or null if it fails
     *
     * @param {string} api - The API name
     * @param {Object} body - The request body
     * @returns {Promise<?Object>} The response
     */
    post(api, body) {
        return this.fetchJSON(api, {'method': 'POST', 'headers': {'Content-Type': 'application/json'}, 'body': JSON.stringify(body)});
    }


    async fetchJSON(url, options = undefined) {
        try {
            const response = await this.window.fetch(url, options);
            return response.ok ? await response.json() : null;
        } catch {
            return null;
        }
    }
}
