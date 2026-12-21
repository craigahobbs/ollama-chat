// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/resample */

// Resampling (windowed-sinc low-pass interpolation) - a microphone's 48 kHz, say, to the network's 16 kHz

import {SAMPLE_RATE} from './features.js';


/**
 * A streaming resampler - audio blocks in, as they come (a microphone's), each block's samples at the other rate out
 */
export class Resampler {
    /**
     * @param {number} inRate - The audio's sample rate (Hz)
     * @param {number} [outRate=16000] - The rate to resample it to (Hz) - PicoHear's by default
     * @throws {RangeError} A rate isn't a positive number
     */
    constructor(inRate, outRate = SAMPLE_RATE) {
        for (const rate of [inRate, outRate]) {
            if (typeof rate !== 'number' || !(rate > 0 && rate < Infinity)) {
                throw new RangeError(`PicoHear: the sample rate is ${rate}, not a positive number`);
            }
        }

        // The filter's half width is 8 samples of the lower rate
        this.step = inRate / outRate;
        this.width = Math.ceil(8 * Math.max(1, this.step));
        this.buffer = new Float32Array(0);
        this.time = 0;

        // The kernel - a low-pass filter below the lower Nyquist frequency, sampled every 1/128 input sample
        const cutoff = 0.45 * Math.min(inRate, outRate) / inRate;
        this.resolution = 128;
        this.kernel = new Float32Array(2 * this.width * this.resolution + 1);
        for (let ix = 0; ix < this.kernel.length; ix += 1) {
            const distance = ix / this.resolution - this.width;
            const phase = 2 * cutoff * distance;
            const sinc = phase === 0 ? 1 : Math.sin(Math.PI * phase) / (Math.PI * phase);
            const window = 0.42 + 0.5 * Math.cos(Math.PI * distance / this.width) + 0.08 * Math.cos(2 * Math.PI * distance / this.width);
            this.kernel[ix] = 2 * cutoff * sinc * window;
        }
    }


    /**
     * Resample the next block - its samples at the other rate, as far as the filter reaches (the last few input samples'
     * output comes with the next block)
     *
     * @param {Float32Array} input - The next block's samples
     * @returns {Float32Array}
     */
    process(input) {
        const buffer = new Float32Array(this.buffer.length + input.length);
        buffer.set(this.buffer);
        buffer.set(input, this.buffer.length);
        const out = [];
        while (Math.floor(this.time) + this.width < buffer.length) {
            const center = Math.floor(this.time);
            const fraction = this.time - center;
            let sum = 0;
            for (let offset = 1 - this.width; offset <= this.width; offset += 1) {
                const index = center + offset;
                if (index >= 0) {
                    sum += buffer[index] * this.kernel[Math.round((offset - fraction + this.width) * this.resolution)];
                }
            }
            out.push(sum);
            this.time += this.step;
        }
        const drop = Math.max(0, Math.floor(this.time) - this.width);
        this.buffer = buffer.slice(drop);
        this.time -= drop;
        return Float32Array.from(out);
    }
}


// A whole utterance at 16 kHz - the filter's reach past its end is quiet
export function resample(audio, inRate) {
    const resampler = new Resampler(inRate);
    const padded = new Float32Array(audio.length + resampler.width + 1);
    padded.set(audio);
    return resampler.process(padded).subarray(0, Math.round(audio.length * SAMPLE_RATE / inRate));
}
