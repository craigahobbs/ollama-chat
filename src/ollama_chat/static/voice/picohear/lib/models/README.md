# PicoHear's Model

The package's two model files, as the modules it imports (`networkModel.js` and `wordModel.js` - each file's bytes as
base64, `tools/modelModule.js`).


## The Network - picohear.safetensors (networkModel.js)

Log-mel frames to the 39 ARPAbet phones (and CTC's blank), every 20 ms: a strided convolution, eleven residual blocks
of a dilated depthwise convolution (kernels of 9, dilations 1, 2, 4, 1, 2, 4, ...), a pointwise one, SiLU, and
squeeze-and-excitation (24 squeezed channels), 384 channels - 2,040,880 weights, batch norm folded into them, quantized
to 4 bits (each output channel's groups of 32 weights share a float16 scale; the depthwise kernels are float16). 1.25 MB.

Trained (`make train`, `make tune`, then `make quantize` and `make export`) for 40 epochs, its weights averaged, on about
137 hours of speech, and then for 10 more with 15 hours of everyday sentences added, each source licensed to allow it:

- people: [LibriSpeech](https://www.openslr.org/12) train-clean-100 - 100.6 hours, 251 people reading (Panayotov,
  Chen, Povey, and Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015;
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) - the network was trained on it, unchanged but for its
  features)
- generated: the corpus's sentences (below), short fragments of them, filler sounds, short replies, and the everyday
  sentences (below), spoken by [Phonon](https://ollama.com/library/phonon) (Gradium's local
  text-to-speech model, through Ollama - its checkpoint `58f58601e4e8`: Apache 2.0, its model and voices),
  [PicoVox](https://github.com/craigahobbs/picovox) (MIT), and
  [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Kokoro-82M by hexgrad - Apache 2.0, its model and voices; its
  card says it was trained on permissive or non-copyrighted audio, some of it synthetic) voices - 51.2 hours; not
  macOS's, whose license is for personal, non-commercial use (they only measure, below)

Then 3 epochs with its weights quantized as exported (quantization-aware). The best epoch of each was chosen on
LibriSpeech dev-clean.


## The Words and Language Model - words.bin (wordModel.js)

The 40,000 most common words of 22.9 million words of text, and the filler sounds (`tools/fillers.js`), each with its
phones (PicoVox's G2P - "hmm" as it's said aloud, with a vowel); and an interpolated Kneser-Ney word bigram, its 120,000
pairs that most change it kept. 0.99 MB (0.54 MB with brotli). The text is two sources:

- books (65% of the model): the sentences of ten Project Gutenberg books (public domain; `train/data/books.json`), and
  every 40th line of LibriSpeech's language model text ([openslr.org/11](https://www.openslr.org/11) - 14,500 public
  domain books, those LibriSpeech's dev and test sets read left out)
- everyday sentences (35%), 2.25 million words (`tools/everyday.js`), the test sets' left out: those written by
  [Qwen 4](https://ollama.com/library/qwen4) 35B (Alibaba's local language model, through Ollama - its checkpoint
  `a6ea9e374c39`: Apache 2.0), [Tatoeba](https://tatoeba.org)'s CC0 English sentences, and those volunteers contributed
  to Mozilla's [Common Voice](https://github.com/common-voice/common-voice) (CC0)


## Results

Measured on speech the training never heard, as the package hears it (the decoder's defaults - `tools/hear.js`,
then `tools/wer.js`; the commands with `tools/hear.js --lead-in`, then `tools/commands.js`):

| Test | Result |
| --- | --- |
| LibriSpeech test-clean (40 people reading) | 13.4% word error |
| 200 sentences people wrote (Common Voice's, CC0), eight synthetic voices | 18.9% word error |
| 204 everyday sentences (messages, reminders, questions - written by a language model, as is much of the language model's text, so this flatters it), the same voices | 8.2% word error |
| A banking site's 302 command cases, eight macOS voices (voice-commands' bank), with the 0.3 s of sound before the speech that a page's voice detector keeps | 95.4% found, 0.3% wrong |
| ... its 64 cases that aren't commands | 0.4% acted on |
| The commands, each starting at its clip's first sample | 94.8% found, 0.2% wrong |

The voices of the sentences people wrote and the everyday ones are six macOS voices, and one each of Phonon's and Kokoro's
that the training never heard; none of those sentences is in the training's text. The macOS voices are engines the training
never heard.

On the same clips: without the everyday sentences (the text's, and the training speech's), 13.3%, 26.4%, and 24.0% word
error, 94.8% of the commands found, and 93.6% at the first sample. Version 1.1's network (1.05 MB - no
squeeze-and-excitation, 20 epochs), 16.2% word error on test-clean, 92.9% of the commands found, 0.8% acted on, and 85.8%
found at the first sample. Test-clean and the commands are measured at each version, and choose nothing: the development
sets do.

PLAN.md has the details: each run, the quantization, and the decoder's settings.
