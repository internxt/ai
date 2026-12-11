# Transcribe audio in Spanish with whisper.cpp

whisper.cpp is a program that runs Whisper, a speech recognition model, without a GPU or an internet connection. Here it is built to use **only the CPU**.

## Install

You need git, CMake, a C++ compiler and ffmpeg (on a Mac: `brew install cmake ffmpeg`). All the commands run from the `audio` folder.

Download whisper.cpp, in the version that was tested:

```bash
git clone https://github.com/ggml-org/whisper.cpp && git -C whisper.cpp checkout 197887742188b0ca0368e350b6815e57a80e1375
```

Build it:

```bash
cmake -S whisper.cpp -B whisper.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF
```

```bash
cmake --build whisper.cpp/build --config Release -j 10
```

- `GGML_METAL=OFF` turns off the Apple GPU.
- `GGML_BLAS=OFF` and `GGML_ACCELERATE=OFF` turn off the Apple math library, which will not exist on other devices.
- `BUILD_SHARED_LIBS=OFF` puts everything inside each program, so that it does not depend on the disk path.

The program is built for the CPU you are on. For another device it has to be built again; copying the executables does not work.

Download a model (`small` or `base`):

```bash
./whisper.cpp/models/download-ggml-model.sh small
```

Quantize it, to make it smaller. Change the model name and `q8_0` to create the others:

```bash
./whisper.cpp/build/bin/whisper-quantize whisper.cpp/models/ggml-small.bin whisper.cpp/models/ggml-small-q8_0.bin q8_0
```

## First test

The repository has no audio. On a Mac you can create an example with a synthetic voice:

```bash
mkdir -p examples && say -v Mónica -o examples/test_es.m4a --data-format=aac "Hola, esta es una prueba de transcripción en español. Mañana por la mañana iré al médico con mi hermana pequeña. El año pasado gastamos doscientos cincuenta euros en la reparación del coche. ¿Crees que el ordenador entenderá bien todas las palabras?"
```

```bash
./transcribe.sh examples/test_es.m4a small-q8_0
```

You will see the text on screen, where it was saved and how long it took.

## Try it in the browser

```bash
./server.sh
```

It uses the model `base-q5_0`, so download `base` and quantize it to `q5_0` first. It opens the page `app_demo/audio.html`. Record with the microphone or upload a file, and press **Transcribe**. To close it, press Ctrl+C in the terminal.

- To try another model, stop it and start it with the model name: `./server.sh small-q8_0`.
- The audio does not leave the computer: the page sends it to `whisper-server`, which only listens on `127.0.0.1:8040`.
- The text is only shown on the page. To save it in a `.txt`, use `transcribe.sh`.
- The "Analyze" button does not do anything yet.

## Detect human voice in the browser

Open the page `app_demo/voicedetector.html` in the browser. It needs no server and no whisper.cpp. Record with the microphone or upload one or more files, and press **Analyze**. Each clip gets a card that says whether it has a human voice and shows where, on a timeline. Click a stretch of speech to listen to it.

- It uses Silero VAD, a voice activity detection model, run in the browser by ONNX Runtime Web.
- The first time you press **Analyze** after opening the page, it downloads ONNX Runtime Web and the model from the jsDelivr CDN, so it needs an internet connection. The audio is never uploaded.

## Try it with your own audio in the terminal

Type `./transcribe.sh `, drag the audio from the Finder to the terminal so that its path is written, and add the model at the end:

```bash
./transcribe.sh "/path/to/my audio.mp3" small-q8_0
```

Put the path in quotes if you type it by hand and it has spaces. To compare models, repeat with the same audio:

```bash
./transcribe.sh "/path/to/my audio.mp3" base
```

```bash
./transcribe.sh "/path/to/my audio.mp3" small
```

Each model saves its own file, so you can open the texts and compare them.

## The models

They are all multilingual. The ones ending in `.en` only work for English.

| Model | Disk | Peak RAM | Time | Errors without noise | Errors with noise |
|---|---|---|---|---|---|
| `base-q5_0` | 55 MB | 266 MB | 13.4 s | 2.4% | 6.7% |
| `base-q8_0` | 82 MB | 295 MB | 8.9 s | 2.4% | 5.6% |
| `base` | 148 MB | 359 MB | 17.7 s | 3.7% | 5.3% |
| `small-q5_0` | 175 MB | 543 MB | 45.2 s | 1.3% | 3.2% |
| `small-q8_0` | 264 MB | 633 MB | 27.8 s | 1.6% | 2.7% |
| `small` | 488 MB | 856 MB | 64.8 s | 1.6% | 3.2% |

- **`base-q5_0`**: the smallest one. For devices with very little memory.
- **`base-q8_0`**: the fastest on an M4 Mac and almost as small.
- **`small-q5_0` and `small-q8_0`**: they make about half as many errors as the `base` ones, but need twice the RAM.
- **`base` and `small`**: the originals, at 16 bits. They serve as a reference and to create the others.

**Quantizing** means storing the numbers of the model with less precision so that it takes up less space: about 5 bits in `q5_0` and about 8 in `q8_0`, instead of 16.

**How it was measured:** a 125-word text read by three synthetic Mac voices, without noise and with added background noise. That is 6 audio files and 252 seconds in total, with 4 threads. The percentage counts wrong, added or missing words.

**How far to trust it:** the difference between `base` and `small` is clear. The differences between a model and its quantized versions are a few words, too small to say which one is better. With real voices there will be more errors in all of them, so decide with your own recordings.

### Use even less RAM

By default, `whisper-cli` compares five possible versions of the text. With `-bs 1 -bo 1` it considers only one: `base-q5_0` goes down from 266 to 215 MB and takes a third less time, but errors go up from 2.4% to 4.3% without noise and from 6.7% to 8.0% with noise. `transcribe.sh` does not use it. To try it, with a WAV created by `convert.sh`:

```bash
./whisper.cpp/build/bin/whisper-cli -m whisper.cpp/models/ggml-base-q5_0.bin -f converted/test_es.wav -l es -bs 1 -bo 1
```

## The scripts

### transcribe.sh

```bash
./transcribe.sh AUDIO MODEL
```

1. Looks at the format of the audio and converts it only if needed. The converted copy is temporary and is deleted at the end.
2. Transcribes it with `whisper-cli` in Spanish (`-l es`).
3. Saves the text in `transcripts/NAME_MODEL.txt`.
4. Shows the length of the audio and the time whisper took, not counting the conversion.

- If you run it on its own, it shows the available models.
- If you repeat the same audio with the same model, the previous `.txt` is replaced. The same happens with two audio files with the same name, such as `note.mp3` and `note.ogg`.
- It uses 4 CPU threads. To simulate a computer with fewer, change `THREADS`:

```bash
THREADS=2 ./transcribe.sh examples/test_es.m4a base
```

### convert.sh

```bash
./convert.sh AUDIO
```

It turns any audio into a 16 kHz, mono, 16-bit WAV and saves it in `converted/`. To choose another destination, add it at the end. It never overwrites an existing file.

There is no need to use it before `transcribe.sh`, which already converts on its own. It is useful if you want to keep the WAV.

## Speed test

`whisper-bench` measures the model without using any audio. Results on an Apple M4 with 16 GB of RAM and 4 threads, median of 3 runs:

| Model | Encode 30 s of audio | Generate each token | Test total |
|---|---|---|---|
| `base` | 0.66 s | 2.2 ms | 5.1 s |
| `small-q8_0` | 0.83 s | 5.9 ms | 6.5 s |
| `small-q5_0` | 2.20 s | 5.6 ms | 12.5 s |
| `small` | 2.83 s | 7.7 ms | 16.2 s |

- **Encoding** is analyzing the sound. Whisper works in blocks of 30 seconds.
- **Generating** is writing the text. A token is a word or a piece of a word.

How to read these numbers:

- **They are approximate.** The Mac was running on battery (24%) and each run was a bit slower than the previous one. The difference between the first and the last was between 10% and 19%. For a cleaner measure, repeat it with the charger connected.
- **They do not predict the speed on a modest device.** The M4 is much faster. Besides, the advantage of `small-q8_0` is probably due to instructions for 8-bit numbers that this CPU has and others do not. The test will have to be repeated on the target device.

To repeat it:

```bash
./whisper.cpp/build/bin/whisper-bench -m whisper.cpp/models/ggml-base.bin -t 4
```

```bash
./whisper.cpp/build/bin/whisper-bench -m whisper.cpp/models/ggml-small.bin -t 4
```
