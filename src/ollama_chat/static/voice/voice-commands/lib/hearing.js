// Hearing - PicoHear's network and two decoders of its words: one favors the site's expected phrases (its commands), and
// one doesn't (dictation - free speech, heard with the general language model alone). An utterance heard both ways runs
// the network once.


export class Hearing {
    // picohear - PicoHear's module (its exports), model and words - its network and word files' bytes, expect - the
    // site's phrase model (the compiled commands' expect)
    constructor(picohear, model, words, expect) {
        this.picohear = picohear;
        this.network = new picohear.Hearer(model);
        const parsed = picohear.parseWords(words);
        this.general = new picohear.Decoder(parsed);
        this.commands = new picohear.Decoder(picohear.addWords(parsed, expect.words));
        this.commands.expect(expect);
        this.audio = null;
        this.logProbs = null;
    }

    // An utterance's text, favoring the site's phrases - lowercase words, numbers as digits
    transcribe(audio) {
        return this.text(this.commands, audio);
    }

    // An utterance's text as free speech
    dictate(audio) {
        return this.text(this.general, audio);
    }

    text(decoder, audio) {
        // The network's phone log-probabilities - the last utterance's are kept, so it's heard once
        if (audio !== this.audio) {
            const {frames, count} = this.picohear.logMel(audio);
            this.logProbs = this.network.logProbs(frames, count);
            this.audio = audio;
        }
        return this.picohear.writtenText(decoder.decode(this.logProbs).join(' '));
    }
}
