// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// Audio utilities for the voice worker: voice activity detection (resampling is PicoHear's)


// The RMS level of samples, in dBFS (-100 for silence)
export function audioLevel(samples) {
    let sum = 0;
    for (const sample of samples) {
        sum += sample * sample;
    }
    return samples.length && sum ? Math.max(-100, 10 * Math.log10(sum / samples.length)) : -100;
}


// The voice detector's high-pass filter - a second-order Butterworth filter at 150 Hz, for 16 kHz audio: its biquad's
// coefficients, normalized (b2 is b0)
const HIGH_PASS = (() => {
    const omega = 2 * Math.PI * 150 / 16000;
    const alpha = Math.sin(omega) / Math.SQRT2;
    const cos = Math.cos(omega);
    const norm = 1 + alpha;
    return {'b0': (1 + cos) / 2 / norm, 'b1': -(1 + cos) / norm, 'a1': -2 * cos / norm, 'a2': (1 - alpha) / norm};
})();


// An energy-based voice activity detector. A frame's level is of its sound above 150 Hz (a high-pass filter): a room's
// rumble and hum (a fan, the mains) are below speech, and they swing from frame to frame - enough to seem like speech
// that never ends. It tracks the background noise floor and detects speech as frames louder than the floor by a
// threshold - a lower one once speech starts, so quiet sounds within speech don't end it. Speech ends after a quiet
// stretch - a loud sound breaks the stretch only if it lasts (resumeFrames), as speech does and a click doesn't. The
// floor starts at the first frame's level, drops at once to quieter frames, and rises slowly on every frame - speech or
// not - so a louder background (a fan, a far microphone) can't be mistaken for endless speech. process() returns
// "start", "speech", "end", or "silence" - level is the frame's (dBFS). raise (dB) raises both thresholds, and the least
// level - while the page speaks, so its echo isn't speech, in a quiet room too.
export class VoiceDetector {
    constructor({threshold = 12, holdThreshold = 6, minLevel = -55, startFrames = 4, endFrames = 25, resumeFrames = 3, rise = 0.04} = {}) {
        this.threshold = threshold;
        this.holdThreshold = holdThreshold;
        this.minLevel = minLevel;
        this.startFrames = startFrames;
        this.endFrames = endFrames;
        this.resumeFrames = resumeFrames;
        this.rise = rise;
        this.noise = Infinity;
        this.level = -100;
        this.raise = 0;
        this.speaking = false;
        this.count = 0;
        this.loud = 0;
        this.filter = [0, 0];
    }

    process(frame) {
        const level = audioLevel(this.highPass(frame));
        this.level = level;
        this.noise = level < this.noise ? level : this.noise + this.rise;
        const isSpeech = level > Math.max(this.noise + (this.speaking ? this.holdThreshold : this.threshold), this.minLevel) + this.raise;
        if (this.speaking) {
            this.loud = isSpeech ? this.loud + 1 : 0;
            this.count = this.loud >= this.resumeFrames ? 0 : this.count + 1;
            if (this.count < this.endFrames) {
                return 'speech';
            }
            this.speaking = false;
            this.count = 0;
            return 'end';
        }
        this.count = isSpeech ? this.count + 1 : 0;
        if (this.count < this.startFrames) {
            return 'silence';
        }
        this.speaking = true;
        this.count = 0;
        this.loud = this.startFrames;
        return 'start';
    }

    // A frame's samples above 150 Hz - the filter's state carries over from frame to frame (transposed direct form II)
    highPass(frame) {
        const {b0, b1, a1, a2} = HIGH_PASS;
        let [state1, state2] = this.filter;
        const out = new Float32Array(frame.length);
        for (let ix = 0; ix < frame.length; ix++) {
            const sample = frame[ix];
            const filtered = b0 * sample + state1;
            state1 = b1 * sample - a1 * filtered + state2;
            state2 = b0 * sample - a2 * filtered;
            out[ix] = filtered;
        }
        this.filter = [state1, state2];
        return out;
    }

    reset() {
        this.speaking = false;
        this.count = 0;
    }
}
