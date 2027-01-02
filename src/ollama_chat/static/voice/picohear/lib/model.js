// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/model */

// The network: log-mel frames (every 10 ms) to phone log-probabilities (every 20 ms), as train/src/picohear_train/model.py
// computes them, its batch norms folded into the convolutions (train/src/picohear_train/export.py) - a strided
// convolution, residual blocks of a dilated depthwise convolution and a pointwise one, each channel scaled by what the
// utterance's average says (squeeze-and-excitation), then the phone scores. Each layer's frames are its own (time-major:
// a frame's channels together); past the utterance's ends are zeros.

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


// The activations - SiLU, and the sigmoid
const silu = (value) => value / (1 + Math.exp(-value));
const sigmoid = (value) => 1 / (1 + Math.exp(-value));


// A dense layer's outputs - its weights [out][in], and its biases
function dense({weights, biases}, inputs) {
    return biases.map((bias, out) => {
        let sum = bias;
        for (let ix = 0; ix < inputs.length; ix += 1) {
            sum += inputs[ix] * weights[out * inputs.length + ix];
        }
        return sum;
    });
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

        // The blocks: depthwise weights [channel][tap] as [tap][channel], the others [out][in]
        this.blocks = this.dilations.map((dilation, ix) => {
            const depthwise = tensor(`blocks.${ix}.depthwise.weight`, channels, null);
            const [, taps] = depthwise.shape;
            const squeezeBias = tensor(`blocks.${ix}.squeeze.bias`, null);
            const [squeezed] = squeezeBias.shape;
            return {
                dilation,
                taps,
                'depthwise': transpose(depthwise.data, channels, taps),
                'pointwise': tensor(`blocks.${ix}.pointwise.weight`, channels, channels).data,
                'bias': tensor(`blocks.${ix}.pointwise.bias`, channels).data,
                'squeeze': {'weights': tensor(`blocks.${ix}.squeeze.weight`, squeezed, channels).data, 'biases': squeezeBias.data},
                'excite': {
                    'weights': tensor(`blocks.${ix}.excite.weight`, channels, squeezed).data,
                    'biases': tensor(`blocks.${ix}.excite.bias`, channels).data
                }
            };
        });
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
        const {channels, kernel, classes, input} = this;
        const pad = (kernel - 1) >> 1;
        const outputs = count === 0 ? 0 : Math.floor((count - 1) / 2) + 1;

        // The input convolution (stride 2) - four bands at a time - and ReLU
        const hidden = new Float32Array(outputs * channels);
        for (let out = 0; out < outputs; out += 1) {
            const row = hidden.subarray(out * channels, (out + 1) * channels);
            row.set(this.inputBias);
            for (let tap = 0; tap < kernel; tap += 1) {
                const frame = 2 * out + tap - pad;
                if (frame >= 0 && frame < count) {
                    for (let band = 0; band < BANDS; band += 4) {
                        const [value0, value1, value2, value3] = frames.subarray(frame * BANDS + band, frame * BANDS + band + 4);
                        const weights = (tap * BANDS + band) * channels;
                        for (let channel = 0; channel < channels; channel += 1) {
                            row[channel] += input[weights + channel] * value0 +
                                input[weights + channels + channel] * value1 +
                                input[weights + 2 * channels + channel] * value2 +
                                input[weights + 3 * channels + channel] * value3;
                        }
                    }
                }
            }
            for (let channel = 0; channel < channels; channel += 1) {
                row[channel] = Math.max(0, row[channel]);
            }
        }

        // The blocks: depthwise (dilated) over all the frames; pointwise, TILE frames and two channels (they are even) at a
        // time, so each weight and each frame's value is read once per tile (mixed and heard have TILE rows past the last
        // frame); SiLU; and each channel, scaled by what the utterance's average says, added to the residual
        const mixed = new Float32Array((outputs + TILE) * channels);
        const heard = new Float32Array((outputs + TILE) * channels);
        for (const block of this.blocks) {
            const {dilation, taps, depthwise, pointwise, bias} = block;
            const blockPad = (taps - 1) >> 1;
            mixed.fill(0);
            for (let out = 0; out < outputs; out += 1) {
                const row = out * channels;
                for (let tap = 0; tap < taps; tap += 1) {
                    const frame = out + (tap - blockPad) * dilation;
                    if (frame >= 0 && frame < outputs) {
                        const source = frame * channels;
                        const weights = tap * channels;
                        for (let channel = 0; channel < channels; channel += 1) {
                            mixed[row + channel] += depthwise[weights + channel] * hidden[source + channel];
                        }
                    }
                }
            }
            for (let base = 0; base < outputs * channels; base += TILE * channels) {
                for (let target = 0; target < channels; target += 2) {
                    const weights = target * channels;
                    let sum0 = bias[target];
                    let sum1 = sum0;
                    let sum2 = sum0;
                    let sum3 = sum0;
                    let next0 = bias[target + 1];
                    let next1 = next0;
                    let next2 = next0;
                    let next3 = next0;
                    for (let channel = 0; channel < channels; channel += 1) {
                        const weight = pointwise[weights + channel];
                        const nextWeight = pointwise[weights + channels + channel];
                        const mixed0 = mixed[base + channel];
                        const mixed1 = mixed[base + channels + channel];
                        const mixed2 = mixed[base + 2 * channels + channel];
                        const mixed3 = mixed[base + 3 * channels + channel];
                        sum0 += weight * mixed0;
                        sum1 += weight * mixed1;
                        sum2 += weight * mixed2;
                        sum3 += weight * mixed3;
                        next0 += nextWeight * mixed0;
                        next1 += nextWeight * mixed1;
                        next2 += nextWeight * mixed2;
                        next3 += nextWeight * mixed3;
                    }
                    heard[base + target] = sum0;
                    heard[base + channels + target] = sum1;
                    heard[base + 2 * channels + target] = sum2;
                    heard[base + 3 * channels + target] = sum3;
                    heard[base + target + 1] = next0;
                    heard[base + channels + target + 1] = next1;
                    heard[base + 2 * channels + target + 1] = next2;
                    heard[base + 3 * channels + target + 1] = next3;
                }
            }
            const averages = new Float32Array(channels);
            for (let row = 0; row < outputs * channels; row += channels) {
                for (let channel = 0; channel < channels; channel += 1) {
                    const value = silu(heard[row + channel]);
                    heard[row + channel] = value;
                    averages[channel] += value / outputs;
                }
            }
            const scales = dense(block.excite, dense(block.squeeze, averages).map(silu)).map(sigmoid);
            for (let row = 0; row < outputs * channels; row += channels) {
                for (let channel = 0; channel < channels; channel += 1) {
                    hidden[row + channel] += heard[row + channel] * scales[channel];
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
