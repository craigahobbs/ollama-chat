// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/readAloud */

import {MarkdownUpVoice, voiceElementsParagraphs, voiceRates, voiceTextRange} from 'markdown-up/lib/voice.js';
import {buttonElements, linkSeparator, markdownTextElements} from './util.js';
import {renderElements} from 'element-model/lib/elementModel.js';


// The local storage key of the playback's voice and speaking rate
const storageKey = 'ollama-chat-read-aloud';


// The name of the highlight of the sentence being read (the CSS Custom Highlight API's)
const highlightName = 'ollama-chat-read-aloud';


// Markdown text's paragraphs to read aloud
function markdownParagraphs(markdown) {
    return voiceElementsParagraphs(markdownTextElements(markdown));
}


/**
 * The read aloud playback - a model response read aloud, with MarkdownUp's voice playback (PicoVox speech synthesis),
 * and its playback bar. The sentence being read is highlighted, and the page follows it, as MarkdownUp's does.
 *
 * @property {string} text - The Markdown text read aloud
 * @property {boolean} final - True if the text is complete (the response isn't still generating)
 * @property {boolean} paused - True if the playback was paused by the user
 * @property {?Object} range - The DOM range of the highlighted sentence, if any
 */
export class ReadAloud {
    /**
     * @param {Object} app - The application
     * @param {?function} [VoiceClass = null] - The voice playback class (MarkdownUp's, by default)
     */
    constructor(app, VoiceClass = null) {
        this.app = app;
        this.VoiceClass = VoiceClass ?? MarkdownUpVoice;
        this.voice = null;
        this.text = '';
        this.final = true;
        this.paused = false;
        this.barElement = null;
        this.range = null;
    }


    // The voice playback, created on first use - with the saved voice and speaking rate
    playback() {
        if (this.voice === null) {
            this.voice = new this.VoiceClass(this.app.window, (sentencePlayed) => this.changed(sentencePlayed));
            let saved = {};
            try {
                saved = JSON.parse(this.app.window.localStorage.getItem(storageKey)) ?? {};
            } catch {
                // Ignore a bad saved value
            }
            if (typeof saved.voice === 'string') {
                this.voice.setVoice(saved.voice);
            }
            if (voiceRates.includes(saved.rate)) {
                this.voice.setRate(saved.rate);
            }
        }
        return this.voice;
    }


    /**
     * The playback's state - {key, playing}, or null if there's no playback
     *
     * @returns {?Object} The playback state
     */
    state() {
        return this.voice?.state() ?? null;
    }


    /**
     * Start reading Markdown text aloud (from a user gesture), closing any playback
     *
     * @param {string} markdown - The Markdown text
     * @param {boolean} final - True if the text is complete
     * @param {Object} key - The playback's key - {id, exchange} (the conversation ID and the exchange index)
     */
    speak(markdown, final, key) {
        this.text = markdown;
        this.final = final;
        this.paused = false;
        this.playback().speak(markdownParagraphs(markdown), final, key);
    }


    /**
     * Set the playback's text - it grows as the response is generated
     *
     * @param {string} markdown - The Markdown text
     * @param {boolean} final - True if the text is complete
     */
    setText(markdown, final) {
        if (this.state() !== null) {
            this.text = markdown;
            this.final = final;
            this.voice.setText(markdownParagraphs(markdown), final);
            this.app.voice?.readAloudChanged();
        }
    }


    /**
     * Close the playback, if any
     */
    close() {
        this.voice?.close();
    }


    /**
     * Play (resume) the playback
     *
     * @param {boolean} [user = true] - True if the user resumed it (and not the conversation mode, as speech catches up
     *     with the response)
     */
    play(user = true) {
        if (user) {
            this.paused = false;
        }
        this.voice?.play();
    }


    /**
     * Pause the playback
     */
    pause() {
        this.paused = true;
        this.voice?.pause();
    }


    /**
     * Change the playback's speaking rate - faster or slower (it stays at the fastest or slowest)
     *
     * @param {number} change - 1 for faster, -1 for slower
     * @returns {boolean} False if the rate didn't change
     */
    changeRate(change) {
        const voice = this.playback();
        const rate = voiceRates[voiceRates.indexOf(voice.rate) + change];
        if (rate === undefined) {
            return false;
        }
        voice.setRate(rate);
        this.save();
        return true;
    }


    /**
     * Change the playback's voice to the next voice
     *
     * @returns {string} The voice's label
     */
    nextVoice() {
        const voice = this.playback();
        voice.setVoice(voice.voiceNext() ?? voice.voiceKey());
        this.save();
        return voice.voiceLabel();
    }


    save() {
        this.app.window.localStorage.setItem(storageKey, JSON.stringify({'voice': this.voice.voice, 'rate': this.voice.rate}));
    }


    // The playback changed - render its bar, tell the page and the voice control, and highlight its sentence
    changed(sentencePlayed) {
        this.renderBar();
        this.app.page?.readAloudChanged?.();
        this.app.voice?.readAloudChanged();
        this.highlight(sentencePlayed);
    }


    /**
     * The text being read - the sentence being read, and the one before it (its echo may be heard as the next starts)
     *
     * @returns {string} The text
     */
    readingText() {
        const {sentences, index} = this.voice.sentences();
        return sentences.slice(Math.max(0, index - 1), index + 1).map(({text}) => text).join(' ');
    }


    /**
     * Highlight the sentence being read, in its text on the page (the page's readAloudElement), if the browser can (it
     * has the CSS Custom Highlight API) - not once the complete text has been read to its end. As the playback plays on
     * into another sentence, the page follows it - if the sentence that was highlighted is in the window (the page isn't
     * scrolled away from it).
     *
     * @param {boolean} [sentencePlayed = false] - True if the playback played on into another sentence
     */
    highlight(sentencePlayed = false) {
        const {window} = this.app;
        const state = this.state();
        const ended = state === null || (!state.playing && !this.paused && this.final);
        const element = ended ? null : this.app.page?.readAloudElement?.(state.key) ?? null;
        const reading = element !== null ? this.voice.sentences() : null;
        const range = reading !== null && reading.index < reading.sentences.length
            ? voiceTextRange(window, element, () => false, reading.sentences, reading.index)
            : null;
        const rangePrev = this.range;
        this.range = range;

        // Highlight the sentence
        const highlights = window.CSS.highlights ?? null;
        if (highlights !== null) {
            if (range !== null) {
                highlights.set(highlightName, new window.Highlight(range));
            } else {
                highlights.delete(highlightName);
            }
        }

        // Follow the sentence - if it's near the window's bottom (where the playback bar and the prompt are) or above its
        // top, the page scrolls it to the window's top quarter
        if (sentencePlayed && range !== null && rangePrev !== null) {
            const {innerHeight} = window;
            const rectPrev = rangePrev.getBoundingClientRect();
            const {top, bottom} = range.getBoundingClientRect();
            if (rectPrev.bottom > 0 && rectPrev.top < innerHeight && (top < 0 || bottom > innerHeight * 3 / 4)) {
                const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                window.scrollBy({'top': top - innerHeight / 4, 'behavior': reducedMotion ? 'instant' : 'smooth'});
            }
        }
    }


    /**
     * Render the playback bar (or nothing, if there's no playback) in its element, if it's on the page
     */
    renderBar() {
        const element = this.barElement;
        if (element === null || !element.isConnected) {
            return;
        }
        const state = this.state();
        if (state === null) {
            renderElements(element, null);
            element.hidden = true;
            return;
        }
        const voice = this.playback();
        element.hidden = false;
        renderElements(element, [
            state.playing ? buttonElements('Pause', () => this.pause()) : buttonElements('Play', () => this.play()),
            linkSeparator,
            buttonElements('Stop', () => this.close()),
            linkSeparator,
            buttonElements(`Voice: ${voice.voiceLabel()}`, () => this.nextVoice()),
            linkSeparator,
            buttonElements(`Speed: ${voice.rate}x`, () => {
                voice.setRate(voice.rateNext());
                this.save();
            })
        ]);
    }
}
