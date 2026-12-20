// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/model */

// The network: log-mel frames (every 10 ms) to phone log-probabilities (every 20 ms), as train/src/picohear_train/model.py
// computes them, its batch norms folded into the convolutions (train/src/picohear_train/export.py) - a strided
// convolution, residual blocks of a dilated depthwise convolution and a pointwise one, then the phone scores. Each
// layer's frames are its own (time-major: a frame's channels together); past the utterance's ends are zeros.

import {BANDS} from './features.js';


// The typed arrays of safetensors dtypes - float16 is read as its bits, then converted to float32 (not every runtime
// has Float16Array)
const DTYPES = {'F32': Float32Array, 'F16': Uint16Array, 'U8': Uint8Array};


// A float16's value, from its bits
function halfValue(bits) {
    const exponent = (bits >> 10) & 0x1f;
    const fraction = bits & 0x3ff;
    let magnitude = (1024 + fraction) * 2 ** (exponent - 25);
    if (exponent === 0) {
        magnitude = fraction * 2 ** -24;
    } else if (exponent === 31) {
        magnitude = fraction === 0 ? Infinity : NaN;
    }
    return (bits & 0x8000) === 0 ? magnitude : -magnitude;
}


// A model file that isn't one - truncated, or another file
function corrupt(why) {
    return new Error(`PicoHear: the model file is truncated or corrupt (${why})`);
}


/**
 * The tensors and metadata of a safetensors file (float32, float16 - as float32 - and uint8 tensors)
 *
 * @param {Uint8Array} bytes - The file's bytes
 * @returns {{tensors: Object<string, {shape: number[], data: Float32Array|Uint8Array}>, metadata: Object<string, string>}}
 * @throws {Error} The file is truncated or isn't a safetensors file of those dtypes
 */
export function parseSafetensors(bytes) {
    if (bytes.length < 8) {
        throw corrupt('no header');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const headerSize = Number(view.getBigUint64(0, true));
    if (headerSize > bytes.length - 8) {
        throw corrupt('its header is longer than the file');
    }
    let header;
    try {
        header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerSize)));
    } catch {
        throw corrupt('its header is not JSON');
    }
    const dataSize = bytes.length - 8 - headerSize;
    const tensors = {};
    for (const [name, entry] of Object.entries(header).filter(([key]) => key !== '__metadata__')) {
        const {dtype, shape, 'data_offsets': [start, end]} = entry;
        const Type = DTYPES[dtype];
        if (Type === undefined) {
            throw corrupt(`tensor ${name}'s dtype ${dtype}, not F32, F16, or U8`);
        }
        const size = shape.reduce((product, length) => product * length, Type.BYTES_PER_ELEMENT);
        if (!(start >= 0 && end - start === size && end <= dataSize)) {
            throw corrupt(`tensor ${name}`);
        }
        const data = new Type(size / Type.BYTES_PER_ELEMENT);
        new Uint8Array(data.buffer).set(bytes.subarray(8 + headerSize + start, 8 + headerSize + end));
        tensors[name] = {shape, 'data': dtype === 'F16' ? Float32Array.from(data, halfValue) : data};
    }
    return {tensors, 'metadata': header.__metadata__ ?? {}};
}


// A quantized weight's values (train/src/picohear_train/export.py's --bits): each packed integer, less 2^(bits-1) - 1,
// times its group's scale - each row's (the first dimension's) groups of 32, the last short if need be
const GROUP = 32;

function dequantize(packed, scales, bits, shape) {
    const top = 2 ** (bits - 1) - 1;
    const width = shape.slice(1).reduce((product, size) => product * size, 1);
    const rowGroups = Math.ceil(width / GROUP);
    const out = new Float32Array(shape[0] * width);
    for (let ix = 0; ix < out.length; ix += 1) {
        let integer = 0;
        for (let bit = 0; bit < bits; bit += 1) {
            const position = ix * bits + bit;
            integer += ((packed[position >> 3] >> (position & 7)) & 1) << bit;
        }
        const row = Math.floor(ix / width);
        out[ix] = (integer - top) * scales[row * rowGroups + Math.floor((ix - row * width) / GROUP)];
    }
    return out;
}


// The frames of a pointwise convolution's tile
const TILE = 4;


// A matrix [rows][cols] transposed to [cols][rows]
function transpose(data, rows, cols) {
    const out = new Float32Array(rows * cols);
    for (let row = 0; row < rows; row += 1) {
        for (let col = 0; col < cols; col += 1) {
            out[col * rows + row] = data[row * cols + col];
        }
    }
    return out;
}


/**
 * The network
 */
export class Hearer {
    /**
     * @param {Uint8Array} bytes - The exported model's safetensors file (its weights float32, or quantized)
     * @throws {Error} The file is truncated, or isn't a PicoHear model
     */
    constructor(bytes) {
        const {'tensors': stored, metadata} = parseSafetensors(bytes);
        const json = (name) => {
            try {
                return JSON.parse(metadata[name]);
            } catch {
                throw corrupt(`no ${name}`);
            }
        };
        const tensors = {...stored};
        if (metadata.bits !== undefined) {
            const bits = Number(metadata.bits);
            for (const [name, shape] of Object.entries(json('shapes'))) {
                const [packed, scales] = [stored[name]?.data, stored[`${name}.scales`]?.data];
                const width = shape.slice(1).reduce((product, size) => product * size, 1);
                if (packed?.length !== Math.ceil(shape[0] * width * bits / 8) || scales?.length !== shape[0] * Math.ceil(width / GROUP)) {
                    throw corrupt(`tensor ${name}`);
                }
                tensors[name] = {shape, 'data': dequantize(packed, scales, bits, shape)};
            }
        }
        this.channels = Number(metadata.channels);
        this.dilations = json('dilations');
        const {channels} = this;

        // Each tensor the network needs, its shape as it needs it (null - any size)
        const tensor = (name, ...shape) => {
            const found = tensors[name]?.shape;
            if (found?.length !== shape.length || shape.some((size, ix) => size !== null && found[ix] !== size)) {
                throw corrupt(`tensor ${name}`);
            }
            return tensors[name];
        };
        const inputWeight = tensor('input.weight', channels, BANDS, null);
        const [, , kernel] = inputWeight.shape;
        this.kernel = kernel;

        // The input convolution's weights as [kernel tap][band][channel]
        const input = inputWeight.data;
        this.input = new Float32Array(kernel * BANDS * channels);
        for (let channel = 0; channel < channels; channel += 1) {
            for (let band = 0; band < BANDS; band += 1) {
                for (let tap = 0; tap < kernel; tap += 1) {
                    this.input[(tap * BANDS + band) * channels + channel] = input[(channel * BANDS + band) * kernel + tap];
                }
            }
        }
        this.inputBias = tensor('input.bias', channels).data;

        // The blocks: depthwise weights [channel][tap] as [tap][channel], pointwise [out][in] as [in][out]
        this.blocks = this.dilations.map((dilation, ix) => ({
            dilation,
            'depthwise': transpose(tensor(`blocks.${ix}.depthwise.weight`, channels, kernel).data, channels, kernel),
            'pointwise': tensor(`blocks.${ix}.pointwise.weight`, channels, channels).data,
            'bias': tensor(`blocks.${ix}.pointwise.bias`, channels).data
        }));
        [this.classes] = tensor('output.weight', null, channels).shape;
        this.output = transpose(tensors['output.weight'].data, this.classes, channels);
        this.outputBias = tensor('output.bias', this.classes).data;
    }


    /**
     * The phone log-probabilities of log-mel frames
     *
     * @param {Float32Array} frames - The frames (count x BANDS - lib/features.js's logMel)
     * @param {number} count - The frame count
     * @returns {Float32Array} Each output frame's class log-probabilities (outputs x classes - every 20 ms)
     */
    logProbs(frames, count) {
        const {channels, kernel, classes} = this;
        const pad = (kernel - 1) >> 1;
        const outputs = count === 0 ? 0 : Math.floor((count - 1) / 2) + 1;

        // The input convolution (stride 2), ReLU
        const hidden = new Float32Array(outputs * channels);
        for (let out = 0; out < outputs; out += 1) {
            const row = hidden.subarray(out * channels, (out + 1) * channels);
            row.set(this.inputBias);
            for (let tap = 0; tap < kernel; tap += 1) {
                const frame = 2 * out + tap - pad;
                if (frame >= 0 && frame < count) {
                    for (let band = 0; band < BANDS; band += 1) {
                        const value = frames[frame * BANDS + band];
                        const weights = (tap * BANDS + band) * channels;
                        for (let channel = 0; channel < channels; channel += 1) {
                            row[channel] += this.input[weights + channel] * value;
                        }
                    }
                }
            }
            for (let channel = 0; channel < channels; channel += 1) {
                row[channel] = Math.max(0, row[channel]);
            }
        }

        // The blocks: depthwise (dilated) over all the frames, then pointwise, ReLU, and the residual - TILE frames at a
        // time, each pointwise weight read once per tile (mixed has TILE rows of zeros past the last frame)
        const mixed = new Float32Array((outputs + TILE) * channels);
        for (const {dilation, depthwise, pointwise, bias} of this.blocks) {
            mixed.fill(0);
            for (let out = 0; out < outputs; out += 1) {
                const row = out * channels;
                for (let tap = 0; tap < kernel; tap += 1) {
                    const frame = out + (tap - pad) * dilation;
                    if (frame >= 0 && frame < outputs) {
                        const source = frame * channels;
                        const weights = tap * channels;
                        for (let channel = 0; channel < channels; channel += 1) {
                            mixed[row + channel] += depthwise[weights + channel] * hidden[source + channel];
                        }
                    }
                }
            }
            for (let start = 0; start < outputs; start += TILE) {
                const base = start * channels;
                const tileCount = Math.min(TILE, outputs - start);
                for (let target = 0; target < channels; target += 1) {
                    const weights = target * channels;
                    let sum0 = bias[target];
                    let sum1 = sum0;
                    let sum2 = sum0;
                    let sum3 = sum0;
                    for (let channel = 0; channel < channels; channel += 1) {
                        const weight = pointwise[weights + channel];
                        sum0 += weight * mixed[base + channel];
                        sum1 += weight * mixed[base + channels + channel];
                        sum2 += weight * mixed[base + 2 * channels + channel];
                        sum3 += weight * mixed[base + 3 * channels + channel];
                    }
                    hidden[base + target] += Math.max(0, sum0);
                    if (tileCount > 1) {
                        hidden[base + channels + target] += Math.max(0, sum1);
                    }
                    if (tileCount > 2) {
                        hidden[base + 2 * channels + target] += Math.max(0, sum2);
                    }
                    if (tileCount > 3) {
                        hidden[base + 3 * channels + target] += Math.max(0, sum3);
                    }
                }
            }
        }

        // The phone scores, log-softmax
        const out = new Float32Array(outputs * classes);
        for (let frame = 0; frame < outputs; frame += 1) {
            const scores = out.subarray(frame * classes, (frame + 1) * classes);
            scores.set(this.outputBias);
            for (let channel = 0; channel < channels; channel += 1) {
                const value = hidden[frame * channels + channel];
                for (let phone = 0; phone < classes; phone += 1) {
                    scores[phone] += this.output[channel * classes + phone] * value;
                }
            }
            let max = -Infinity;
            for (let phone = 0; phone < classes; phone += 1) {
                max = Math.max(max, scores[phone]);
            }
            let total = 0;
            for (let phone = 0; phone < classes; phone += 1) {
                total += Math.exp(scores[phone] - max);
            }
            const shift = max + Math.log(total);
            for (let phone = 0; phone < classes; phone += 1) {
                scores[phone] -= shift;
            }
        }
        return out;
    }
}
