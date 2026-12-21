// Licensed under the MIT License
// https://github.com/craigahobbs/voice-commands/blob/main/LICENSE

// The microphone capture audio worklet - it sends blocks of samples to the MessagePort it is given (the voice worker)
class VoiceCapture extends globalThis.AudioWorkletProcessor {
    constructor() {
        super();
        this.target = null;
        this.block = new Float32Array(2048);
        this.length = 0;
        this.port.onmessage = ({data}) => {
            this.target = data;
        };
    }

    process(inputs) {
        const channel = inputs[0]?.[0];
        if (channel && this.target !== null) {
            for (const sample of channel) {
                this.block[this.length++] = sample;
                if (this.length === this.block.length) {
                    this.target.postMessage(this.block, [this.block.buffer]);
                    this.block = new Float32Array(2048);
                    this.length = 0;
                }
            }
        }
        return true;
    }
}

globalThis.registerProcessor('voice-capture', VoiceCapture);
