# PicoHear's model

The package's two model files, as the modules it imports (`networkModel.js` and `wordModel.js` - each file's bytes as
base64, `tools/modelModule.js`).


## The network - picohear.safetensors (networkModel.js)

Log-mel frames to the 39 ARPAbet phones (and CTC's blank), every 20 ms: a strided convolution, eleven residual blocks
of a dilated depthwise convolution (dilations 1, 2, 4, 1, 2, 4, ...) and a pointwise one, 384 channels - 1,816,744
weights, batch norm folded into them, quantized to 4 bits (each output channel's groups of 32 weights share a float16
scale). 1.05 MB.

Trained (`make train`, then `make quantize` and `make export`) for 20 epochs on 127 hours of speech:

- people: [LibriSpeech](https://www.openslr.org/12) train-clean-100 - 100.6 hours, 251 people reading (Panayotov,
  Chen, Povey, and Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015;
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) - the network was trained on it, unchanged but for its
  features)
- generated: the corpus's sentences (below) spoken by Phonon, PicoVox, and macOS voices

Then 3 epochs with its weights quantized as exported (quantization-aware). The best epoch of each was chosen on
LibriSpeech dev-clean.


## The words and language model - words.bin (wordModel.js)

The 40,000 most common words of 20.7 million words of text, and the filler sounds (`tools/fillers.js`), each with its
phones (PicoVox's G2P); and an interpolated Kneser-Ney word bigram, its 120,000 pairs that most change it kept. The text:
the sentences of ten Project Gutenberg books (public domain; `train/data/books.json`), and every 40th line of
LibriSpeech's language model text ([openslr.org/11](https://www.openslr.org/11) - 14,500 public domain books, those
LibriSpeech's dev and test sets read left out). 0.98 MB (0.51 MB with brotli).


## Results

Measured once on speech the training never heard, as the package hears it (the decoder's defaults):

| Test | Result |
| --- | --- |
| LibriSpeech test-clean (40 people reading) | 19.1% word error |
| A banking site's 302 command cases, eight macOS voices (voice-commands' bank) | 88.2% found, 0.4% wrong |
| ... with the 0.3 s of sound before the speech that a page's voice detector keeps | 92.0% found |
| ... its 64 cases that aren't commands | 0.4% acted on |

PLAN.md has the details: each run, the quantization, and the decoder's settings.
