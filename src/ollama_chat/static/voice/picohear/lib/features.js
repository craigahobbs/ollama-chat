// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/features */

// The front end: 16 kHz audio to log-mel frames, as train/src/picohear_train/features.py computes them - 32 ms
// (512-sample) Hann windows every 10 ms (the first window at the first sample, a frame for each window that fits), 80
// mel bands from 60 to 7600 Hz, each band's mean over the utterance removed.


/** The audio's sample rate (Hz) */
export const SAMPLE_RATE = 16000;
/** The mel bands */
export const BANDS = 80;
/** The silence the package hears before an utterance (samples - 0.1 s): the network loses the first phone of speech that
 * starts at the first sample */
export const SILENCE = 1600;
const WINDOW = 512;
const HOP = 160;
const BINS = WINDOW / 2 + 1;
const LOW_HZ = 60;
const HIGH_HZ = 7600;


// The mel scale (HTK)
const mel = (hz) => 2595 * Math.log10(1 + hz / 700);
const melHz = (value) => 700 * (10 ** (value / 2595) - 1);


// The mel filterbank: each band's first bin and its weights
function filterbank() {
    const edges = Array.from({'length': BANDS + 2}, (_unused, ix) => melHz(mel(LOW_HZ) + (mel(HIGH_HZ) - mel(LOW_HZ)) * ix / (BANDS + 1)));
    const bands = [];
    for (let band = 0; band < BANDS; band += 1) {
        const [low, center, high] = [edges[band], edges[band + 1], edges[band + 2]];
        const weights = Array.from({'length': BINS}, (_unused, bin) => {
            const hz = bin * SAMPLE_RATE / WINDOW;
            return Math.max(0, Math.min((hz - low) / (center - low), (high - hz) / (high - center)));
        });
        const first = Math.max(0, weights.findIndex((weight) => weight > 0));
        const last = weights.findLastIndex((weight) => weight > 0);
        bands.push({first, 'weights': Float64Array.from(weights.slice(first, last + 1))});
    }
    return bands;
}


// The Hann window (periodic, as torch.hann_window), the FFT's bit reversal and twiddles
const HANN = Float64Array.from({'length': WINDOW}, (_unused, ix) => 0.5 - 0.5 * Math.cos(2 * Math.PI * ix / WINDOW));
const BANKS = filterbank();
const REVERSED = Uint16Array.from({'length': WINDOW}, (_unused, ix) => {
    let reversed = 0;
    for (let bit = 1, rest = ix; bit < WINDOW; bit <<= 1, rest >>= 1) {
        reversed = (reversed << 1) | (rest & 1);
    }
    return reversed;
});
const COS = Float64Array.from({'length': WINDOW / 2}, (_unused, ix) => Math.cos(2 * Math.PI * ix / WINDOW));
const SIN = Float64Array.from({'length': WINDOW / 2}, (_unused, ix) => -Math.sin(2 * Math.PI * ix / WINDOW));


// The power spectrum (BINS) of a window of samples at offset - an in-place radix-2 FFT
function powerSpectrum(audio, offset, real, imag, power) {
    for (let ix = 0; ix < WINDOW; ix += 1) {
        real[REVERSED[ix]] = audio[offset + ix] * HANN[ix];
        imag[ix] = 0;
    }
    for (let size = 2; size <= WINDOW; size <<= 1) {
        const half = size >> 1;
        const step = WINDOW / size;
        for (let start = 0; start < WINDOW; start += size) {
            for (let ix = 0; ix < half; ix += 1) {
                const [cos, sin] = [COS[ix * step], SIN[ix * step]];
                const [even, odd] = [start + ix, start + ix + half];
                const oddReal = real[odd] * cos - imag[odd] * sin;
                const oddImag = real[odd] * sin + imag[odd] * cos;
                real[odd] = real[even] - oddReal;
                imag[odd] = imag[even] - oddImag;
                real[even] += oddReal;
                imag[even] += oddImag;
            }
        }
    }
    for (let bin = 0; bin < BINS; bin += 1) {
        power[bin] = real[bin] * real[bin] + imag[bin] * imag[bin];
    }
}


/**
 * The log-mel frames of 16 kHz audio - each band's mean over the utterance removed
 *
 * @param {Float32Array} audio - The samples, from -1 to 1
 * @param {number} [silence=0] - Samples of silence to add before the audio (SILENCE, as the package hears)
 * @returns {{frames: Float32Array, count: number}} The frames (count x BANDS, frame-major) and their count
 * @throws {RangeError} A sample isn't a finite number (it would be in every band's mean)
 */
export function logMel(audio, silence = 0) {
    for (let ix = 0; ix < audio.length; ix += 1) {
        if (!Number.isFinite(audio[ix])) {
            throw new RangeError(`PicoHear: the audio's sample ${ix} is ${audio[ix]}, not a finite number`);
        }
    }
    const samples = new Float32Array(silence + audio.length);
    samples.set(audio, silence);
    const count = samples.length < WINDOW ? 0 : Math.floor((samples.length - WINDOW) / HOP) + 1;
    const frames = new Float32Array(count * BANDS);
    const means = new Float64Array(BANDS);
    const [real, imag, power] = [new Float64Array(WINDOW), new Float64Array(WINDOW), new Float64Array(BINS)];
    for (let frame = 0; frame < count; frame += 1) {
        powerSpectrum(samples, frame * HOP, real, imag, power);
        for (let band = 0; band < BANDS; band += 1) {
            const {first, weights} = BANKS[band];
            let energy = 0;
            for (let ix = 0; ix < weights.length; ix += 1) {
                energy += weights[ix] * power[first + ix];
            }
            frames[frame * BANDS + band] = Math.log(energy + 1e-6);
            means[band] += frames[frame * BANDS + band];
        }
    }
    for (let frame = 0; frame < count; frame += 1) {
        for (let band = 0; band < BANDS; band += 1) {
            frames[frame * BANDS + band] -= means[band] / count;
        }
    }
    return {frames, count};
}
