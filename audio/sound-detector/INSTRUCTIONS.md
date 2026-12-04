# Sound detector (MFCC + LSTM)

It listens to an audio and says which sounds are in it, at which seconds and with what confidence. It recognizes seven:

| Name | Sound |
|---|---|
| `dog_bark` | dog barking |
| `alarm_clock` | alarm clock |
| `siren` | siren |
| `door_knock` | knocks on a door |
| `glass_breaking` | breaking glass |
| `car_horn` | car horn |
| `baby_cry` | baby crying |

Everything else falls into the `other` class, which is not shown.

It is independent of whisper.cpp. It only uses `../convert.sh` to turn the audio into 16 kHz mono.

> **This is a model to learn with, not to rely on.** It was trained with 24 clips per sound: on the test set it detects 31 of 56 sounds (55%) and gives false alarms. See "Results" and "Known limits".

## Install

It needs Python 3.12 and ffmpeg. All the commands run from the `audio/sound-detector` folder. In total it takes up about 4 GB: 1.3 GB of libraries and 2.6 GB of audio.

The repository has neither the audio nor the trained models, because the license of ESC-50 does not allow commercial use. You have to download the data and train: it takes about three minutes on an M4 Mac.

```bash
python3.12 -m venv .venv
```

On Linux, install PyTorch without GPU support now, to save several GB: `.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
mkdir -p data/esc50 && curl -fL -o data/esc50/ESC-50-master.zip https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip
```

```bash
unzip -q data/esc50/ESC-50-master.zip -d data/esc50
```

The speech is another two zips (1.04 GB) that do not have to be unzipped:

```bash
mkdir -p data/speech && curl -fL -o data/speech/es_ve_female.zip https://www.openslr.org/resources/75/es_ve_female.zip
```

```bash
curl -fL -o data/speech/es_ve_male.zip https://www.openslr.org/resources/75/es_ve_male.zip
```

`ESC-50-master.zip` can be deleted once it is unzipped. Do not delete the two speech zips: `1_prepare.py` takes the phrases from there.

## Train

```bash
.venv/bin/python 1_prepare.py
```

```bash
.venv/bin/python 3_train_baseline.py
```

```bash
.venv/bin/python 4_train_lstm.py
```

```bash
.venv/bin/python 5_export_onnx.py
```

```bash
.venv/bin/python 6_evaluate.py
```

```bash
.venv/bin/python 7_choose_threshold.py
```

- The models are saved in `models/`, and the charts and metrics in `results/`. Training again **overwrites** them: copy both folders first if you want to keep them.
- If you change `audio` or `data` in `config.json`, start from 1. If you change `mfcc`, start from 3 and also run `check_mfcc.py`. If you only change `training`, start from 4 (except `seed`, which also chooses the `other` clips: start from 1).
- `5_export_onnx.py` shows two warnings (old exporter and batch size). They are normal: the script then checks that the result is correct.
- Choose improvements by looking at **validation**, not at test. If you tune things until the test score goes up, it stops being an honest measure.

## First test

Create `examples/demo.wav`, 70 s with one clip of each sound, picked at random among those the model has never heard. It also says what is playing at each moment:

```bash
.venv/bin/python 8_create_example.py
```

```bash
.venv/bin/python detect.py examples/demo.wav
```

## Try it with your own audio

Any format ffmpeg understands works (m4a, mp3, wav, video…), and any length. Put the path in quotes:

```bash
.venv/bin/python detect.py "/path/to/my audio.m4a"
```

To change the confidence threshold (from 0 to 1):

```bash
.venv/bin/python detect.py "/path/to/my audio.m4a" --threshold 0.5
```

- **Lower threshold:** finds more sounds, but with more false alarms.
- **Higher threshold:** fewer false alarms, but it misses more sounds.
- If you do not set it, it uses the one in `config.json` (0.9).

To see what the model thinks in each 2 s window:

```bash
.venv/bin/python detect.py "/path/to/my audio.m4a" --details
```

The times are approximate, because the model listens to 2 s chunks. Sometimes it marks only part of the sound: in `demo.wav`, the glass is audible for almost 5 s and it marks half a second.

## Results

Measured on the test set: 1079 windows of 2 s that were not used to train or to choose anything. 825 come from fold 5 of ESC-50 and 254 from five people speaking (OpenSLR 75).

| | Always `other` | Baseline | LSTM |
|---|---|---|---|
| **Macro F1** | 0.113 | 0.506 | 0.499 |
| Margin of error of the macro F1 (95%) | | 0.39 – 0.57 | 0.38 – 0.56 |
| **Macro F1 with background noise** | | 0.422 | **0.483** |
| Accuracy | 0.830 | 0.838 | 0.766 |
| Model size | | 3.6 KB | 311 KB |
| Model time per window | | about 0.1 ms | about 0.1 ms |

Add 0.14 ms to both times to compute the MFCC. They were measured on an M4 Mac with a single CPU thread: **on a modest device they will be higher and have to be measured there**. The whole `detect.py` program uses about 62 MB of RAM, also with a one-hour audio.

| Sound | Windows | Baseline: precision / recall / F1 | LSTM: precision / recall / F1 |
|---|---|---|---|
| `dog_bark` | 29 | 0.30 / 0.28 / 0.29 | 0.54 / 0.72 / **0.62** |
| `alarm_clock` | 32 | 0.94 / 1.00 / **0.97** | 0.56 / 0.75 / 0.64 |
| `siren` | 32 | 0.56 / 0.44 / **0.49** | 0.38 / 0.38 / 0.38 |
| `door_knock` | 22 | 0.44 / 0.50 / **0.47** | 0.27 / 0.86 / 0.41 |
| `glass_breaking` | 11 | 0.35 / 0.55 / **0.43** | 0.26 / 0.64 / 0.37 |
| `car_horn` | 25 | 0.08 / 0.08 / 0.08 | 0.17 / 0.36 / **0.23** |
| `baby_cry` | 32 | 0.46 / 0.38 / 0.41 | 0.40 / 0.62 / **0.49** |
| `other` | 896 | 0.91 / 0.91 / **0.91** | 0.94 / 0.80 / 0.86 |

How to read it:

- **Precision:** of the times it reports a sound, how many are right. **Recall:** of the times the sound plays, how many it detects. **F1:** combines both.
- **Accuracy is misleading here.** 83% of the windows are `other`, so a useless model that always says `other` already gets 0.830. That is why the **macro F1** is used: it gives every sound the same weight.
- **Does the LSTM win?** With clean audio, no: they are tied. With background noise (−50 dBFS), like that of a real microphone, probably yes, but with so little data it is not certain.

### Before and after adding speech to `other`

The first version only used ESC-50, which has no spoken voice, and it sometimes mistook people speaking for alarms or car horns. The second one adds to `other` 12 phrases from each of 23 people. Each version uses the threshold chosen for it on validation.

| On test | Without speech (threshold 0.7) | With speech (threshold 0.9) |
|---|---|---|
| **False alarms on people speaking** | 5 (0.9 per minute) | **0** |
| Speech windows mistaken for another sound, without threshold | 18.5% | **6.3%** |
| Sounds detected | **33 of 56** | 31 of 56 |
| False alarms on other noises | 36 (1.9 per minute) | 34 (1.8 per minute) |
| Macro F1, ESC-50 only | **0.562** | 0.503 |
| Macro F1 with noise, ESC-50 only | **0.547** | 0.482 |

- **What improves:** speech. With `../examples/test_es.m4a` the first version gave 3 false alarms and the second one, none.
- **What gets worse:** the macro F1 of the other sounds. In cross-validation the drop was smaller (from 0.634 to 0.616).
- **In practice,** with its threshold, the new version detects almost the same sounds and stops reacting to speech.

To go back to the first version, set `speech_phrases_per_speaker` to 0 and `confidence_threshold` to 0.7 in `config.json`, and train again from step 1. You get exactly the same model on the same computer.

Images that the scripts save in `results/`:

| File | What it shows |
|---|---|
| `examples/comparison.png` | waveform, spectrogram, mel spectrogram and MFCC of each sound |
| `examples/<sound>.png` | the same, with three examples of that sound |
| `lstm_curves.png` | loss, accuracy and F1 during training |
| `confusion_baseline.png`, `confusion_lstm.png` | what each model mistakes each sound for |

## Known limits

- **It only knows clean, read speech.** It gives no false alarms with the five people in the test set, but that is about 5 minutes of phrases read in good conditions. It has not been tried with shouting, laughter, children, the TV or several people at once.
- **Very few examples.** With 8 test clips per sound, one more or one less changes the score a lot. The most direct way to improve is to have more recordings, ideally made with the microphone of the target device.
- **Car horn and siren** are the ones it misses the most: it detects 36% and 38% of their windows, and with many false alarms.
- **It mixes up similar sounds.** In `demo.wav`, for example, it takes some frogs for a bark and someone drinking for knocks.
- **License.** ESC-50 is [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/): it does not allow commercial use. This model should not go into a product; for that it would have to be retrained with data that allows it. The authors of each clip are in `data/esc50/ESC-50-master/LICENSE`. The speech comes from [OpenSLR 75](https://www.openslr.org/75/) (Google, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), which does allow commercial use if you credit the authors.

## What each script does

The numbered ones run in order.

| Script | What it does |
|---|---|
| `1_prepare.py` | Chooses the clips, converts them to 16 kHz mono, cuts them into windows and splits them into train, validation and test |
| `2_visualize.py` | Draws the examples of each class |
| `3_train_baseline.py` | Trains the simple model: mean and standard deviation of the MFCC + logistic regression |
| `4_train_lstm.py` | Trains the LSTM, saves the best one on validation and draws the curves |
| `5_export_onnx.py` | Exports the LSTM to ONNX and checks that it matches PyTorch |
| `6_evaluate.py` | Compares the two models on test |
| `7_choose_threshold.py` | Tries several thresholds on validation and measures the chosen one on test |
| `8_create_example.py` | Creates `examples/demo.wav` and says what plays at each moment |
| `detect.py` | **The detector:** goes through an audio with the ONNX model |
| `check_mfcc.py` | Checks that our MFCC match the ones from librosa |

These are used by the others and are not run directly: `features.py` (reads `config.json` and computes the MFCC), `dataset.py` (loads and augments the audio), `model.py` (the network) and `style.py` (the charts).

## The parameters in config.json

All the scripts read the parameters from here. The model keeps a copy of `audio` and `mfcc` inside, and `detect.py` refuses to run if they do not match: with different MFCC it would give bad results without any warning.

**`audio`**

| Parameter | Value | Why |
|---|---|---|
| `sample_rate` | 16000 | Covers up to 8 kHz, enough for these sounds, with a third of the data of 44.1 kHz |
| `channels` | 1 | Mono: knowing which side the sound comes from does not help |
| `window_duration_s` | 2.0 | Fits a bark or several knocks in a row, and the answer does not take too long |
| `overlap` | 0.5 | For training, one window per second: a sound cut in one window is whole in another |
| `silence_dbfs` | -60 | Below this volume it counts as silence and the model is not used |

**`mfcc`**

| Parameter | Value | Why |
|---|---|---|
| `n_fft` | 1024 | Analyzes 64 ms chunks: good at telling apart the tones of an alarm or a siren |
| `hop_length` | 512 | One chunk every 32 ms: 61 steps per window. With 256 the computation doubles and it barely improved |
| `n_mels` | 64 | Frequency bands, finer in the low range, like the ear |
| `n_mfcc` | 20 | Numbers that summarize each instant. With 13 the result was similar and with 40 the improvement was small |
| `fmin`, `fmax` | 50, 8000 | Removes the lowest hum; 8000 is the maximum possible at 16 kHz |
| `power_floor` | 1e-06 | Minimum level. Many ESC-50 clips end in perfect zeros, which a microphone never gives; without this floor, the network could use them as a clue |

To compute them the same way in another language you also need: periodic Hann window, power spectrum, no padding at the edges (`center=False`), Slaney mel filters with normalized area, `10·log10` and orthonormal DCT-II. `features.py` is the reference.

**`data`**

| Parameter | Why |
|---|---|
| `folds` | Which ESC-50 folds go to each split. Fragments of the same recording are never spread over several splits |
| `classes` | Our name and the ESC-50 name of each sound |
| `other_clips_per_class_and_fold` | Clips of each of the other 43 ESC-50 classes that make up `other` |
| `speech_phrases_per_speaker` | Phrases from each of the 23 people added to `other`. With 0, no speech is used. Each person is in a single fold |
| `energy_margin_db` | Discards the windows 25 dB quieter than the loudest one of their clip: the sound can no longer be heard there |

**`training`**

| Parameter | Why |
|---|---|
| `seed` | The same seed on the same computer gives the same model |
| `max_epochs`, `patience` | At most 80 passes over the data; it stops after 15 without improving on validation |
| `batch_size`, `learning_rate` | How many windows it looks at before each adjustment and how big the adjustment is |
| `weight_decay`, `dropout` | They hold back memorization |
| `lstm_units` | Size of the LSTM memory (128) |
| `augmentation` | Random changes of volume, noise and mixing with other sounds, so that it does not memorize. Without them the result was worse |

The size of the network and the strength of the augmentation were chosen with cross-validation on folds 1 to 4, comparing 13 variants, without using the test set and before adding speech. The average macro F1 went from 0.569 in the first configuration to 0.634 in the chosen one; the baseline had 0.523.

**`detection`**

| Parameter | Why |
|---|---|
| `overlap` | 0.75: when detecting, one window every half second, to locate the sounds better |
| `confidence_threshold` | 0.9: the best balance on validation according to `7_choose_threshold.py`. On a tie it picks the lowest one, which detects more sounds |

## Take it to the target device

Only four files are needed: `detect.py`, `features.py`, `config.json` and `models/detector.onnx`. And two libraries: `numpy` and `onnxruntime`. It does not need PyTorch or librosa.

If the audio is already a 16 kHz, mono, 16-bit WAV, ffmpeg is not needed either. For other formats, `convert.sh` has to be in the parent folder.

It has not been tried on any device yet: only on an M4 Mac.
