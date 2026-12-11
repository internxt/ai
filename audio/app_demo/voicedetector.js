/**
 * Audio Analysis demo: page logic for voicedetector.html.
 *
 * The page lets the user record from the microphone or upload audio files
 * and find out whether each one contains a human voice, and where. Audio
 * never leaves the browser. Each recording or file gets a card with its
 * player; Analyze finds the speech in each input with Silero VAD, run in
 * the browser by ONNX Runtime Web, and shows it in the input's card. The
 * runtime and the model are fetched from the jsDelivr CDN the first time
 * they are needed. The page has no build step and also works from a
 * file:// URL.
 *
 * The script runs once, at the end of the body, inside an IIFE so nothing
 * leaks into the global scope. It is split into sections, in this order:
 * shared helpers, audio processing, inputs list, upload, recording, level
 * meter, voice detection, analysis, playback and start-up. Each section holds
 * its constants, state and functions, plus a bind...Events() function when
 * it listens to events. init(), at the end, wires everything up.
 */
(() => {
  'use strict';

  /*
   * Shared helpers.
   *
   * Small utilities used by several sections. ICONS holds the inline SVG
   * markup of the icons inside elements that the script builds.
   */
  const ICONS = {
    close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
    noVoice: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 5.5a3 3 0 0 1 6 .5v5"/><path d="M14.4 14.4A3 3 0 0 1 9 12V9"/><path d="M5 11a7 7 0 0 0 11.6 5.3M19 11a7 7 0 0 1-.4 2.3"/><path d="M12 18v3M4 4l16 16"/></svg>',
    alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/></svg>',
    play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15a1 1 0 0 0 1.5.9l12-7.5a1 1 0 0 0 0-1.8l-12-7.5A1 1 0 0 0 7 4.5z" fill="currentColor"/></svg>',
  };

  /**
   * Shorthand for querySelector.
   *
   * @param {string} selector CSS selector to look for.
   * @param {ParentNode} [root=document] Element or document to search in.
   * @returns {Element|null} The first match, or null when there is none.
   */
  function $(selector, root = document) {
    return root.querySelector(selector);
  }

  /**
   * Creates a unique id for an input.
   *
   * Uses crypto.randomUUID when the browser has it (it needs a secure
   * context, so it is missing on plain HTTP other than localhost); otherwise
   * builds one from the current time and a random suffix, which is unique
   * enough for this page.
   *
   * @returns {string} A new id.
   */
  function makeId() {
    if (window.crypto && typeof window.crypto.randomUUID === 'function') return window.crypto.randomUUID();
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }

  /**
   * Finds the element that shows an input, its row in the inputs list or its
   * result, by the input's id.
   *
   * Both kinds of element store the id in data-id. The id is escaped, so any
   * string is safe to use in the selector.
   *
   * @param {ParentNode} root Container to search in.
   * @param {string} id Id of the input.
   * @returns {Element|null} The element, or null when it is not in root.
   */
  function byId(root, id) {
    return root.querySelector(`[data-id="${CSS.escape(id)}"]`);
  }

  /**
   * Formats seconds as the clock of the live recording timer, e.g. 01:07.
   *
   * Minutes and seconds always have two digits. Fractions are dropped and
   * negative values show as 00:00.
   *
   * @param {number} seconds Time elapsed.
   * @returns {string} The time as mm:ss.
   */
  function formatClock(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }

  /**
   * Formats a duration for the inputs list, e.g. 1:07.
   *
   * Rounds to the nearest second. Returns an empty string when the duration
   * is not known yet, so the caller can leave it out.
   *
   * @param {number} seconds Duration, or NaN when unknown.
   * @returns {string} The duration as m:ss, or ''.
   */
  function formatDuration(seconds) {
    if (!Number.isFinite(seconds)) return '';
    const s = Math.max(0, Math.round(seconds));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }

  /**
   * Formats a file size for the inputs list, e.g. 512 B, 34 KB or 2.5 MB.
   *
   * @param {number} bytes Size in bytes.
   * @returns {string} The size with the largest unit that keeps it above 1.
   */
  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  /**
   * Formats a sample rate for display, e.g. 44100 as "44.1 kHz" and 16000 as
   * "16 kHz". Keeps at most one decimal and drops it when it is zero.
   *
   * @param {number} hz Sample rate in Hz.
   * @returns {string} The rate in kHz.
   */
  function formatRate(hz) {
    return `${Number((hz / 1000).toFixed(1))} kHz`;
  }

  /**
   * Formats a position in the audio with tenths of a second, e.g. 1:07.3,
   * for the speech segments of an analysis.
   *
   * @param {number} seconds Position from the start of the audio.
   * @returns {string} The position as m:ss.s.
   */
  function formatTimestamp(seconds) {
    const tenths = Math.max(0, Math.round(seconds * 10)) / 10;
    const minutes = Math.floor(tenths / 60);
    return `${minutes}:${(tenths - minutes * 60).toFixed(1).padStart(4, '0')}`;
  }

  /**
   * Formats a length of time for the analysis summary: "4.2 s" under a
   * minute, "1:07" from a minute up.
   *
   * @param {number} seconds Length of time.
   * @returns {string} The length, with its unit under a minute.
   */
  function formatSeconds(seconds) {
    return seconds < 60 ? `${seconds.toFixed(1)} s` : formatDuration(seconds);
  }

  /*
   * Audio processing.
   *
   * Decoding, resampling and WAV encoding with the Web Audio API.
   * RECORDING_RATE is the sample rate, in Hz, that every new recording is
   * saved at.
   */
  const RECORDING_RATE = 44100;

  /**
   * Decodes compressed audio (webm, mp4, mp3...) into raw samples.
   *
   * Uses a throwaway AudioContext, closed as soon as decoding ends, whether it
   * succeeds or fails. The result has the sample rate of that context, which
   * is the device's default output rate, not necessarily the file's.
   *
   * @param {Blob} blob Audio in any format the browser can decode.
   * @returns {Promise<AudioBuffer>} The decoded audio.
   */
  async function decodeAudio(blob) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const decodeCtx = new AudioCtx();
    try {
      return await decodeCtx.decodeAudioData(await blob.arrayBuffer());
    } finally {
      decodeCtx.close().catch(() => {});
    }
  }

  /**
   * Resamples decoded audio to another sample rate and mixes it down to mono.
   *
   * Plays the audio into a one-channel OfflineAudioContext running at the
   * target rate, which does both the resampling and the down-mix faster than
   * real time.
   *
   * @param {AudioBuffer} decoded Audio to convert.
   * @param {number} targetRate Sample rate of the result, in Hz.
   * @returns {Promise<AudioBuffer>} A mono buffer at targetRate.
   */
  function resample(decoded, targetRate) {
    const length = Math.ceil(decoded.duration * targetRate);
    const offline = new OfflineAudioContext(1, length, targetRate);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    return offline.startRendering();
  }

  /**
   * Writes an ASCII string byte by byte into a DataView.
   *
   * Used for the four-letter chunk ids of the WAV header.
   *
   * @param {DataView} view View to write into.
   * @param {number} offset Byte position of the first character.
   * @param {string} text ASCII text to write.
   */
  function writeAscii(view, offset, text) {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  }

  /**
   * Encodes audio as a mono, 16-bit PCM WAV file.
   *
   * Only the first channel is written and the buffer's sample rate is kept.
   * The file is a 44-byte header followed by the samples, all little-endian:
   *   - RIFF chunk: "RIFF", the file size minus 8, "WAVE".
   *   - fmt chunk: "fmt ", its size (16), format 1 (PCM), 1 channel, the
   *     sample rate, bytes per second (rate × 2), bytes per sample frame (2)
   *     and bits per sample (16).
   *   - data chunk: "data", the size of the samples in bytes, then each
   *     sample clamped to [-1, 1] and scaled to a signed 16-bit integer.
   *
   * @param {AudioBuffer} audioBuffer Audio to encode.
   * @returns {Blob} The WAV file, of type audio/wav.
   */
  function encodeWav(audioBuffer) {
    const samples = audioBuffer.getChannelData(0);
    const sampleRate = audioBuffer.sampleRate;
    const dataSize = samples.length * 2;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);

    writeAscii(view, 0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeAscii(view, 8, 'WAVE');
    writeAscii(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(view, 36, 'data');
    view.setUint32(40, dataSize, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  /*
   * Inputs list.
   *
   * Every recording and uploaded file becomes an Input, kept in `inputs`
   * newest first and shown in that order as a card of #inputs-list: its
   * name, duration and size, a remove button, its player and its analysis.
   * The Analyze button is enabled only while at least one input is waiting
   * to be analyzed and no analysis is running. #input-msg shows the errors
   * of recording and uploading.
   */

  /**
   * A recorded or uploaded audio clip.
   *
   * @typedef {object} Input
   * @property {string} id Unique id, also stored in the row's data-id.
   * @property {'recording'|'file'} kind Whether it was recorded or uploaded.
   * @property {string} name Label shown in the list.
   * @property {Blob} blob The audio itself.
   * @property {string} url Object URL of the blob for the audio player,
   *   revoked when the input is removed.
   * @property {number} size Size of the blob in bytes.
   * @property {number} duration Length in seconds, NaN until it is known.
   * @property {number} sampleRate Sample rate in Hz of a recording, NaN for
   *   an uploaded file.
   */

  /**
   * Every input, newest first, the order of the cards.
   *
   * @type {Input[]}
   */
  const inputs = [];

  const inputsList = $('#inputs-list');
  const inputMsg = $('#input-msg');
  const analyzeBtn = $('#analyze-btn');
  const analyzeHint = $('#analyze-hint');

  /**
   * Shows an error under the record and upload buttons, replacing any
   * earlier one. The element has role="alert", so screen readers announce it.
   *
   * @param {string} text Message for the user.
   */
  function showInputMessage(text) {
    inputMsg.textContent = text;
    inputMsg.hidden = false;
  }

  /**
   * Hides the error under the record and upload buttons. Called before every
   * new recording or upload so an old error does not linger.
   */
  function clearInputMessage() {
    inputMsg.hidden = true;
    inputMsg.textContent = '';
  }

  /**
   * Adds a recording or an uploaded file to the inputs, with its card at
   * the top of the list, right under the input panel.
   *
   * @param {object} options
   * @param {'recording'|'file'} options.kind Whether it was recorded or uploaded.
   * @param {string} options.name Label shown in the list.
   * @param {Blob} options.blob The audio.
   * @param {number} [options.duration=NaN] Length in seconds, if already known.
   * @param {number} [options.sampleRate=NaN] Sample rate in Hz, if known.
   */
  function addInput({ kind, name, blob, duration = NaN, sampleRate = NaN }) {
    const input = { id: makeId(), kind, name, blob, url: URL.createObjectURL(blob), size: blob.size, duration, sampleRate };
    inputs.unshift(input);
    inputsList.prepend(buildInputItem(input));
    updateInputsState();
  }

  /**
   * Builds the card of an input: name, duration and size and a remove
   * button, then the audio player, then the input's analysis.
   *
   * The name is set as text, never as HTML, because it can be a file name
   * chosen by anyone. When the duration is not known yet (uploaded files), it
   * is filled in, both in the input and in the card, once the player has read
   * the file's metadata.
   *
   * @param {Input} input Input to show.
   * @returns {HTMLLIElement} The card, not yet in the page.
   */
  function buildInputItem(input) {
    const item = document.createElement('li');
    item.className = 'input-item';
    item.dataset.id = input.id;
    item.innerHTML = `
      <div class="input-row">
        <span class="input-name"></span>
        <span class="input-meta"></span>
        <button type="button" class="icon-btn input-remove">${ICONS.close}</button>
      </div>
      <audio controls preload="metadata"></audio>
      <div class="input-analysis"></div>`;

    const nameEl = $('.input-name', item);
    nameEl.textContent = input.name;
    nameEl.title = input.name;

    const audio = $('audio', item);
    audio.src = input.url;
    audio.setAttribute('aria-label', `Play ${input.name}`);
    $('.input-remove', item).setAttribute('aria-label', `Remove ${input.name}`);

    const metaEl = $('.input-meta', item);
    renderInputMeta(metaEl, input);
    if (!Number.isFinite(input.duration)) {
      audio.addEventListener('loadedmetadata', () => {
        if (Number.isFinite(audio.duration)) {
          input.duration = audio.duration;
          renderInputMeta(metaEl, input);
        }
      }, { once: true });
    }
    renderInputAnalysis(input, item);
    return item;
  }

  /**
   * Writes the duration and size of an input into its row, e.g. "1:07 · 2.5 MB".
   * The duration is left out while it is unknown.
   *
   * @param {Element} metaEl The row's .input-meta element.
   * @param {Input} input Input the row shows.
   */
  function renderInputMeta(metaEl, input) {
    metaEl.textContent = [formatDuration(input.duration), formatBytes(input.size)].filter(Boolean).join(' · ');
  }

  /**
   * Removes an input and its card, drops its analysis, which also stops it
   * if it is running, stops its player and frees its object URL. Does
   * nothing if the id is not in the list.
   *
   * @param {string} id Id of the input to remove.
   */
  function removeInput(id) {
    const index = inputs.findIndex((input) => input.id === id);
    if (index === -1) return;
    const [input] = inputs.splice(index, 1);
    results.delete(id);
    const item = byId(inputsList, id);
    if (item) {
      releasePlayer($('audio', item));
      item.remove();
    }
    URL.revokeObjectURL(input.url);
    updateInputsState();
  }

  /**
   * Brings everything that depends on the inputs up to date: the list, which
   * is hidden while empty, the Analyze button and its hint.
   *
   * While an analysis runs the button stays disabled and the hint is left to
   * runAnalysis, which shows its progress there.
   */
  function updateInputsState() {
    const count = inputs.length;
    const pending = inputs.filter((input) => isPendingAnalysis(input.id)).length;
    inputsList.hidden = count === 0;
    analyzeBtn.disabled = pending === 0 || analysisRunning;
    if (analysisRunning) return;
    if (count === 0) analyzeHint.textContent = 'Add a recording or a file to enable analysis.';
    else if (pending === 0) analyzeHint.textContent = 'Every input has been analyzed.';
    else analyzeHint.textContent = `${pending} ${pending === 1 ? 'input' : 'inputs'} ready to analyze.`;
  }

  /**
   * Handles clicks anywhere in the inputs list and removes the input whose
   * remove button was clicked. One listener on the list serves every card,
   * including cards added later.
   *
   * @param {MouseEvent} event The click.
   */
  function onInputsListClick(event) {
    const button = event.target.closest('.input-remove');
    if (button) removeInput(button.closest('.input-item').dataset.id);
  }

  /**
   * Attaches the event listeners of the inputs list.
   */
  function bindInputEvents() {
    inputsList.addEventListener('click', onInputsListClick);
  }

  /*
   * Upload.
   *
   * Files come in through the Upload button, which opens the file dialog, or
   * are dropped anywhere on the input panel (#dropzone). A file counts as
   * audio when its MIME type says so or its extension is in AUDIO_EXTENSIONS,
   * because the browser can leave the type empty for some formats. Other
   * files are skipped with a message. dragDepth counts nested dragenter and
   * dragleave events, so the highlight does not flicker while the pointer
   * crosses the panel's children.
   */
  const dropzone = $('#dropzone');
  const uploadBtn = $('#upload-btn');
  const fileInput = $('#file-input');
  const AUDIO_EXTENSIONS = /\.(mp3|wav|wave|m4a|aac|ogg|oga|opus|flac|webm|aif|aiff|caf)$/i;
  let dragDepth = 0;

  /**
   * Tells whether a file looks like audio, by its MIME type or its extension.
   *
   * @param {File} file File to check.
   * @returns {boolean} True when it should be accepted.
   */
  function isAudioFile(file) {
    return file.type.startsWith('audio/') || AUDIO_EXTENSIONS.test(file.name);
  }

  /**
   * Adds every audio file of a selection or a drop as an input. The other
   * files are skipped and named in a message (or counted, when there are
   * several).
   *
   * @param {FileList|File[]} fileList Files to add.
   */
  function handleFiles(fileList) {
    clearInputMessage();
    const rejected = [];
    for (const file of fileList) {
      if (isAudioFile(file)) addInput({ kind: 'file', name: file.name, blob: file });
      else rejected.push(file.name);
    }
    if (rejected.length === 1) showInputMessage(`Skipped "${rejected[0]}": it is not an audio file.`);
    else if (rejected.length > 1) showInputMessage(`Skipped ${rejected.length} files that are not audio.`);
  }

  /**
   * Opens the browser's file dialog through the hidden file input.
   */
  function openFilePicker() {
    fileInput.click();
  }

  /**
   * Adds the files picked in the file dialog, then clears the file input so
   * picking the same file again fires another change event.
   */
  function onFileInputChange() {
    handleFiles(fileInput.files);
    fileInput.value = '';
  }

  /**
   * Highlights the drop zone when a drag enters it or one of its children.
   *
   * @param {DragEvent} event The drag entering.
   */
  function onDragEnter(event) {
    event.preventDefault();
    dragDepth += 1;
    dropzone.classList.add('is-dragover');
  }

  /**
   * Accepts the drag over the drop zone and shows the copy cursor.
   * Without preventDefault here the browser would not allow the drop.
   *
   * @param {DragEvent} event The drag moving over the zone.
   */
  function onDragOver(event) {
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
  }

  /**
   * Removes the highlight once the drag has left the drop zone and all of its
   * children.
   */
  function onDragLeave() {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropzone.classList.remove('is-dragover');
  }

  /**
   * Adds the files dropped on the drop zone and removes the highlight.
   *
   * @param {DragEvent} event The drop.
   */
  function onDrop(event) {
    event.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove('is-dragover');
    if (event.dataTransfer && event.dataTransfer.files.length) handleFiles(event.dataTransfer.files);
  }

  /**
   * Refuses drags over the rest of the page. By default the browser opens a
   * file dropped anywhere in the tab, which would replace the page and lose
   * the inputs and the recording; outside the drop zone the cursor shows that
   * dropping is not allowed.
   *
   * @param {DragEvent} event The drag moving over the page.
   */
  function onWindowDragOver(event) {
    event.preventDefault();
    if (!dropzone.contains(event.target) && event.dataTransfer) event.dataTransfer.dropEffect = 'none';
  }

  /**
   * Cancels a drop anywhere on the page so the browser does not open the
   * file. Drops on the drop zone are handled by onDrop first.
   *
   * @param {DragEvent} event The drop.
   */
  function onWindowDrop(event) {
    event.preventDefault();
  }

  /**
   * Attaches the event listeners of the Upload button, the file input, the
   * drop zone and the page-wide drag guard.
   */
  function bindUploadEvents() {
    uploadBtn.addEventListener('click', openFilePicker);
    fileInput.addEventListener('change', onFileInputChange);
    dropzone.addEventListener('dragenter', onDragEnter);
    dropzone.addEventListener('dragover', onDragOver);
    dropzone.addEventListener('dragleave', onDragLeave);
    dropzone.addEventListener('drop', onDrop);
    window.addEventListener('dragover', onWindowDragOver);
    window.addEventListener('drop', onWindowDrop);
  }

  /*
   * Recording.
   *
   * Records from the microphone with MediaRecorder. `rec` holds the state of
   * the recording in progress; rec.state goes idle, starting, recording,
   * stopping and back to idle, and the record button only acts when idle or
   * recording. When a recording stops it is decoded and saved as a WAV at
   * RECORDING_RATE. recordingCount numbers the recordings in their names.
   */
  const recorder = $('#recorder');
  const recordBtn = $('#record-btn');
  const recLabel = $('#rec-label');
  const recTime = $('#rec-time');
  const recHint = $('#rec-hint');
  let recordingCount = 0;

  /**
   * State of the recording in progress and of its level meter.
   *
   * @typedef {object} RecorderState
   * @property {'idle'|'starting'|'recording'|'stopping'} state Stage of the
   *   recording: starting while waiting for microphone permission, stopping
   *   until MediaRecorder hands over the last chunk.
   * @property {MediaStream|null} stream Microphone stream.
   * @property {MediaRecorder|null} recorder Recorder filling `chunks`.
   * @property {Blob[]} chunks Encoded audio received so far.
   * @property {number} startedAt performance.now() when recording started.
   * @property {number} duration Length in seconds, set when recording stops.
   * @property {AudioContext|null} audioCtx Context that feeds the level meter.
   * @property {AnalyserNode|null} analyser Node the level meter reads from,
   *   null when the meter could not be set up.
   * @property {Uint8Array|null} samples Buffer the analyser fills with the
   *   current waveform.
   * @property {number[]} levels One level per meter bar, from 0 to 1, oldest
   *   first.
   * @property {number} lastLevelAt Time of the last level reading, in ms.
   * @property {number} frame Id of the pending animation frame, 0 when none.
   */

  /**
   * The recording in progress, or the idle state between recordings.
   *
   * @type {RecorderState}
   */
  const rec = {
    state: 'idle',
    stream: null,
    recorder: null,
    chunks: [],
    startedAt: 0,
    duration: 0,
    audioCtx: null,
    analyser: null,
    samples: null,
    levels: [],
    lastLevelAt: 0,
    frame: 0,
  };

  /**
   * Picks the first recording format this browser supports, preferring Opus
   * in WebM (Chrome, Firefox) and then MP4 (Safari).
   *
   * @returns {string} A MIME type for MediaRecorder, or '' to let the browser
   *   choose.
   */
  function pickMimeType() {
    if (typeof MediaRecorder.isTypeSupported !== 'function') return '';
    const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || '';
  }

  /**
   * Turns a getUserMedia error into a message the user can act on.
   *
   * @param {DOMException|Error|undefined} error The error getUserMedia threw.
   * @returns {string} Message for the user.
   */
  function micErrorMessage(error) {
    switch (error && error.name) {
      case 'NotAllowedError':
      case 'SecurityError':
        return 'Microphone access was blocked. Allow it in your browser settings to record.';
      case 'NotFoundError':
      case 'OverconstrainedError':
        return 'No microphone was found.';
      case 'NotReadableError':
        return 'The microphone is being used by another app.';
      default:
        return 'Could not access the microphone.';
    }
  }

  /**
   * Asks for the microphone and starts recording and the level meter.
   *
   * Does nothing unless idle. The button is disabled while the permission
   * prompt is open. The AudioContext for the level meter is created right
   * away, inside the click and before the first await, because browsers only
   * let an AudioContext run when it is created by a user gesture. If the
   * microphone is refused or MediaRecorder cannot start, everything opened so
   * far is closed, the state goes back to idle and the reason is shown under
   * the buttons. Once recording, it logs the sample rates of the microphone and
   * of the AudioContext to the console.
   *
   * @returns {Promise<void>}
   */
  async function startRecording() {
    if (rec.state !== 'idle') return;
    clearInputMessage();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === 'undefined') {
      showInputMessage('Recording is not supported in this browser.');
      return;
    }

    rec.state = 'starting';
    recordBtn.disabled = true;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const audioCtx = AudioCtx ? new AudioCtx() : null;

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      if (audioCtx) audioCtx.close().catch(() => {});
      rec.state = 'idle';
      recordBtn.disabled = false;
      showInputMessage(micErrorMessage(error));
      return;
    }

    const mimeType = pickMimeType();
    let recorder;
    try {
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    } catch {
      stream.getTracks().forEach((track) => track.stop());
      if (audioCtx) audioCtx.close().catch(() => {});
      rec.state = 'idle';
      recordBtn.disabled = false;
      showInputMessage('Could not start recording in this browser.');
      return;
    }

    rec.stream = stream;
    rec.recorder = recorder;
    rec.chunks = [];
    recorder.addEventListener('dataavailable', (event) => {
      if (event.data && event.data.size > 0) rec.chunks.push(event.data);
    });
    recorder.addEventListener('stop', () => finishRecording(recorder.mimeType || mimeType || 'audio/webm'));
    recorder.start();

    const track = stream.getAudioTracks()[0];
    console.log('Microphone sample rate:', track.getSettings().sampleRate);
    console.log('AudioContext sample rate:', audioCtx.sampleRate);

    rec.startedAt = performance.now();
    rec.state = 'recording';
    recordBtn.disabled = false;
    setRecordingUi(true);
    startMeter(stream, audioCtx);
  }

  /**
   * Stops the recording in progress, releases the microphone and stops the
   * level meter.
   *
   * MediaRecorder then delivers the last chunk and fires "stop", which runs
   * finishRecording. Does nothing unless recording.
   */
  function stopRecording() {
    if (rec.state !== 'recording') return;
    rec.state = 'stopping';
    rec.duration = (performance.now() - rec.startedAt) / 1000;
    rec.recorder.stop();
    rec.stream.getTracks().forEach((track) => track.stop());
    stopMeter();
    setRecordingUi(false);
  }

  /**
   * Turns the recorded chunks into an input: a WAV at RECORDING_RATE.
   *
   * Joins the chunks into one file and resets the recorder state to idle, so
   * a new recording can start while this one is being converted. Then decodes
   * the file, resamples it to RECORDING_RATE and adds it as an input named
   * after the recording number and its rate. An empty recording, or one that
   * cannot be decoded, shows a message instead. The decoded rate is logged to
   * the console.
   *
   * @param {string} type MIME type MediaRecorder recorded in.
   * @returns {Promise<void>}
   */
  async function finishRecording(type) {
    const original = new Blob(rec.chunks, { type });
    rec.chunks = [];
    rec.recorder = null;
    rec.stream = null;
    rec.state = 'idle';
    if (original.size === 0) {
      showInputMessage('The recording was empty. Please try again.');
      return;
    }

    let decoded;
    let audio;
    try {
      decoded = await decodeAudio(original);
      audio = await resample(decoded, RECORDING_RATE);
    } catch (error) {
      console.error('Could not convert the recording:', error);
      showInputMessage('Could not process the recording. Please try again.');
      return;
    }

    console.log('Recording decoded at', decoded.sampleRate, 'Hz');
    recordingCount += 1;
    addInput({
      kind: 'recording',
      name: `Recording ${recordingCount} · ${formatRate(audio.sampleRate)}`,
      blob: encodeWav(audio),
      duration: audio.duration,
      sampleRate: audio.sampleRate,
    });
  }

  /**
   * Switches the recorder between its recording and idle looks: button
   * color, icon and label, hint and timer.
   *
   * @param {boolean} recording True while recording.
   */
  function setRecordingUi(recording) {
    recorder.classList.toggle('is-recording', recording);
    recLabel.textContent = recording ? 'Stop' : 'Record';
    recHint.textContent = recording ? 'Recording. Press Stop when you are done.' : 'Record from your microphone, or drop audio files here.';
    if (!recording) recTime.textContent = '00:00';
  }

  /**
   * Handles a click on the record button: stops when recording, starts when
   * idle, and ignores the click while starting or stopping.
   */
  function toggleRecording() {
    if (rec.state === 'recording') stopRecording();
    else if (rec.state === 'idle') startRecording();
  }

  /**
   * Attaches the event listeners of the record button.
   */
  function bindRecordingEvents() {
    recordBtn.addEventListener('click', toggleRecording);
  }

  /*
   * Level meter.
   *
   * Draws the live microphone level as a row of bars on the #wave canvas,
   * newest on the right. A level is read every LEVEL_INTERVAL_MS from an
   * AnalyserNode. Bars are BAR_WIDTH pixels wide with BAR_GAP between them,
   * as many as fit in the canvas. When not recording the canvas shows a flat
   * grey baseline.
   */
  const wave = $('#wave');
  const waveCtx = wave.getContext('2d');
  const BAR_WIDTH = 3;
  const BAR_GAP = 2;
  const LEVEL_INTERVAL_MS = 60;

  /**
   * Number of bars that fit in the canvas at its current width, at least 8.
   *
   * @returns {number} The bar count.
   */
  function barCount() {
    return Math.max(8, Math.floor((wave.clientWidth + BAR_GAP) / (BAR_WIDTH + BAR_GAP)));
  }

  /**
   * Matches the canvas resolution to its size on screen and the device pixel
   * ratio, so the bars stay sharp on high-density screens. Drawing code keeps
   * working in CSS pixels. Resizing clears the canvas.
   */
  function sizeWave() {
    const ratio = window.devicePixelRatio || 1;
    wave.width = Math.round(wave.clientWidth * ratio);
    wave.height = Math.round(wave.clientHeight * ratio);
    waveCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  /**
   * Draws the meter: one centered, rounded bar per level, red with older bars
   * more transparent. With no levels it draws the grey idle baseline. The row
   * of bars is centered horizontally and every bar is at least 3px tall.
   *
   * @param {number[]|null} levels Levels from 0 to 1, oldest first, or null
   *   for the idle baseline.
   */
  function drawWave(levels) {
    const width = wave.clientWidth;
    const height = wave.clientHeight;
    const count = barCount();
    const step = BAR_WIDTH + BAR_GAP;
    const offset = (width - (count * step - BAR_GAP)) / 2;
    waveCtx.clearRect(0, 0, width, height);
    for (let i = 0; i < count; i += 1) {
      const level = levels ? (levels[i] || 0) : 0;
      const barHeight = Math.max(3, level * (height - 4));
      const x = offset + i * step;
      const y = (height - barHeight) / 2;
      waveCtx.fillStyle = levels ? `rgba(220, 38, 38, ${0.3 + 0.7 * (i / count)})` : '#e5e5e5';
      waveCtx.beginPath();
      if (typeof waveCtx.roundRect === 'function') waveCtx.roundRect(x, y, BAR_WIDTH, barHeight, 1.5);
      else waveCtx.rect(x, y, BAR_WIDTH, barHeight);
      waveCtx.fill();
    }
  }

  /**
   * Starts the level meter and the recording timer for a microphone stream.
   *
   * Connects the stream to an AnalyserNode in the given AudioContext. If that
   * fails, or there is no AudioContext, the timer still runs and the meter
   * stays flat. Starts with every bar at zero and draws on every animation
   * frame until stopMeter is called.
   *
   * @param {MediaStream} stream Microphone stream being recorded.
   * @param {AudioContext|null} audioCtx Context created by startRecording;
   *   the meter takes ownership and closes it in stopMeter.
   */
  function startMeter(stream, audioCtx) {
    if (audioCtx) {
      try {
        const source = audioCtx.createMediaStreamSource(stream);
        rec.analyser = audioCtx.createAnalyser();
        rec.analyser.fftSize = 1024;
        source.connect(rec.analyser);
        rec.samples = new Uint8Array(rec.analyser.fftSize);
        rec.audioCtx = audioCtx;
        if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      } catch {
        audioCtx.close().catch(() => {});
        rec.analyser = null;
      }
    }
    sizeWave();
    rec.levels = new Array(barCount()).fill(0);
    rec.lastLevelAt = 0;
    rec.frame = requestAnimationFrame(drawMeterFrame);
  }

  /**
   * Reads the current microphone level from the analyser.
   *
   * Takes the RMS of the waveform (the analyser gives bytes centered on 128),
   * scales it by 5 so speaking at a normal volume gives clearly visible bars,
   * and caps it at 1.
   *
   * @returns {number} The level, from 0 to 1.
   */
  function readLevel() {
    rec.analyser.getByteTimeDomainData(rec.samples);
    let sum = 0;
    for (const value of rec.samples) {
      const x = (value - 128) / 128;
      sum += x * x;
    }
    const rms = Math.sqrt(sum / rec.samples.length);
    return Math.min(1, rms * 5);
  }

  /**
   * Draws one animation frame of the meter and schedules the next one.
   *
   * Updates the timer. If the canvas width changed, adds or drops bars at the
   * oldest end so the newest levels stay visible. At most every
   * LEVEL_INTERVAL_MS it reads a new level, appends it and drops the oldest,
   * which scrolls the bars to the left. Then redraws the canvas.
   *
   * @param {DOMHighResTimeStamp} now Frame time from requestAnimationFrame.
   */
  function drawMeterFrame(now) {
    recTime.textContent = formatClock((now - rec.startedAt) / 1000);
    const count = barCount();
    while (rec.levels.length < count) rec.levels.unshift(0);
    while (rec.levels.length > count) rec.levels.shift();
    if (rec.analyser && now - rec.lastLevelAt >= LEVEL_INTERVAL_MS) {
      rec.levels.push(readLevel());
      rec.levels.shift();
      rec.lastLevelAt = now;
    }
    drawWave(rec.levels);
    rec.frame = requestAnimationFrame(drawMeterFrame);
  }

  /**
   * Stops the meter animation, closes its AudioContext and goes back to the
   * idle baseline.
   */
  function stopMeter() {
    cancelAnimationFrame(rec.frame);
    rec.frame = 0;
    if (rec.audioCtx) rec.audioCtx.close().catch(() => {});
    rec.audioCtx = null;
    rec.analyser = null;
    drawWave(null);
  }

  /**
   * Keeps the canvas sharp when its size changes. While recording the next
   * frame redraws it; otherwise the idle baseline is drawn again, since
   * resizing clears the canvas.
   */
  function onWaveResize() {
    sizeWave();
    if (rec.state !== 'recording') drawWave(null);
  }

  /**
   * Starts watching the canvas size.
   */
  function bindLevelMeterEvents() {
    new ResizeObserver(onWaveResize).observe(wave);
  }

  /*
   * Voice detection.
   *
   * Finds human speech in audio with Silero VAD, a small neural network, run
   * in the browser by ONNX Runtime Web. The runtime and the model are fetched
   * from the jsDelivr CDN, at the pinned versions below, the first time an
   * analysis runs; loading them from the CDN rather than from files next to
   * the page keeps it working from a file:// URL. Only those files are
   * downloaded: the audio itself never leaves the browser.
   *
   * The model reads 16 kHz mono audio in windows of VAD_WINDOW samples
   * (32 ms), each preceded by the last VAD_CONTEXT samples of the window
   * before, and carries a recurrent state from one window to the next. For
   * every window it returns the probability that it holds speech. Those
   * probabilities become speech segments by the rules of Silero's own
   * get_speech_timestamps: speech starts at VAD_THRESHOLD and ends below
   * VAD_NEG_THRESHOLD, segments shorter than VAD_MIN_SPEECH_MS are dropped,
   * pauses shorter than VAD_MIN_SILENCE_MS do not split a segment, and each
   * segment is widened by VAD_SPEECH_PAD_MS on both sides.
   */
  const ORT_VERSION = '1.31.1';
  const ORT_BASE_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const VAD_MODEL_URL = 'https://cdn.jsdelivr.net/gh/snakers4/silero-vad@6.2.3/src/silero_vad/data/silero_vad.onnx';
  const VAD_RATE = 16000;
  const VAD_WINDOW = 512;
  const VAD_CONTEXT = 64;
  const VAD_STATE_SIZE = 2 * 128;
  const VAD_THRESHOLD = 0.5;
  const VAD_NEG_THRESHOLD = Math.max(VAD_THRESHOLD - 0.15, 0.01);
  const VAD_MIN_SPEECH_MS = 250;
  const VAD_MIN_SILENCE_MS = 100;
  const VAD_SPEECH_PAD_MS = 30;
  const VAD_YIELD_EVERY = 100;
  const CURVE_POINTS = 240;

  /**
   * The model session once it is loading or loaded, shared by every
   * analysis; null before the first analysis and after a failed load, so the
   * next analysis tries again.
   *
   * @type {Promise<object>|null}
   */
  let vadSessionPromise = null;

  /**
   * What voice detection found in one clip.
   *
   * @typedef {object} VoiceSummary
   * @property {number} duration Length of the clip in seconds.
   * @property {{start: number, end: number}[]} segments Stretches of speech,
   *   in seconds from the start, in order.
   * @property {number} speechSeconds Total length of the segments.
   * @property {number} peak Highest speech probability of any window, 0 to 1.
   * @property {number[]} curve Speech probability over time, reduced to at
   *   most CURVE_POINTS values for drawing.
   */

  /**
   * Loads a classic script from a URL by adding a script element to the head.
   *
   * @param {string} src URL of the script.
   * @returns {Promise<void>} Resolves once the script has run; rejects, and
   *   removes the element, if it cannot be loaded.
   */
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.crossOrigin = 'anonymous';
      script.addEventListener('load', () => resolve(), { once: true });
      script.addEventListener('error', () => {
        script.remove();
        reject(new Error(`Could not load ${src}`));
      }, { once: true });
      document.head.append(script);
    });
  }

  /**
   * Loads ONNX Runtime Web and the Silero VAD model and opens a session.
   *
   * Uses the WebAssembly build of the runtime on a single thread: running on
   * several threads needs a cross-origin isolated page, which a page opened
   * from a file:// URL never is. Checks that the model has the inputs the
   * detection code feeds.
   *
   * @returns {Promise<object>} The ort.InferenceSession.
   */
  async function createVadSession() {
    if (!window.ort) await loadScript(`${ORT_BASE_URL}ort.wasm.min.js`);
    const { ort } = window;
    ort.env.wasm.wasmPaths = ORT_BASE_URL;
    ort.env.wasm.numThreads = 1;

    const response = await fetch(VAD_MODEL_URL);
    if (!response.ok) throw new Error(`The model download failed with HTTP ${response.status}.`);
    const model = new Uint8Array(await response.arrayBuffer());
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });

    const missing = ['input', 'state', 'sr'].filter((name) => !session.inputNames.includes(name));
    if (missing.length) throw new Error(`Unexpected model inputs: ${session.inputNames.join(', ')}.`);
    return session;
  }

  /**
   * Returns the model session, loading it on the first call. Concurrent
   * calls share one load; a failed load is forgotten so a later call retries.
   *
   * @returns {Promise<object>} The ort.InferenceSession.
   */
  function getVadSession() {
    if (!vadSessionPromise) {
      vadSessionPromise = createVadSession().catch((error) => {
        vadSessionPromise = null;
        throw error;
      });
    }
    return vadSessionPromise;
  }

  /**
   * Runs the model over a whole clip and returns the speech probability of
   * every window.
   *
   * The last window is padded with silence. Every VAD_YIELD_EVERY windows it
   * reports progress, checks whether it should stop, and pauses for a moment
   * so the page can repaint and stay responsive during long clips.
   *
   * @param {object} session The ort.InferenceSession.
   * @param {Float32Array} samples Mono audio at VAD_RATE.
   * @param {object} hooks
   * @param {(fraction: number) => void} hooks.onProgress Called with the
   *   share of the clip done so far, from 0 to 1.
   * @param {() => boolean} hooks.isCancelled Returns true when the result is
   *   no longer wanted.
   * @returns {Promise<Float32Array|null>} One probability per window, or null
   *   when cancelled.
   */
  async function speechProbabilities(session, samples, { onProgress, isCancelled }) {
    const { ort } = window;
    const count = Math.ceil(samples.length / VAD_WINDOW);
    const probs = new Float32Array(count);
    const frame = new Float32Array(VAD_CONTEXT + VAD_WINDOW);
    const sr = new ort.Tensor('int64', BigInt64Array.from([BigInt(VAD_RATE)]), []);
    let state = new ort.Tensor('float32', new Float32Array(VAD_STATE_SIZE), [2, 1, 128]);
    const [probName, stateName] = session.outputNames;

    for (let i = 0; i < count; i += 1) {
      frame.copyWithin(0, VAD_WINDOW, VAD_WINDOW + VAD_CONTEXT);
      frame.fill(0, VAD_CONTEXT);
      frame.set(samples.subarray(i * VAD_WINDOW, (i + 1) * VAD_WINDOW), VAD_CONTEXT);
      const input = new ort.Tensor('float32', frame.slice(), [1, frame.length]);
      const output = await session.run({ input, state, sr });
      probs[i] = output[probName].data[0];
      state = output[stateName];

      if ((i + 1) % VAD_YIELD_EVERY === 0) {
        if (isCancelled()) return null;
        onProgress((i + 1) / count);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }
    onProgress(1);
    return probs;
  }

  /**
   * Turns window probabilities into speech segments, following Silero's
   * get_speech_timestamps (see the section comment for the rules).
   *
   * @param {Float32Array} probs Speech probability of every window.
   * @param {number} totalSamples Length of the clip in samples.
   * @returns {{start: number, end: number}[]} Segments in seconds, in order.
   */
  function speechSegments(probs, totalSamples) {
    const minSpeech = (VAD_RATE * VAD_MIN_SPEECH_MS) / 1000;
    const minSilence = (VAD_RATE * VAD_MIN_SILENCE_MS) / 1000;
    const pad = (VAD_RATE * VAD_SPEECH_PAD_MS) / 1000;
    const segments = [];
    let start = -1;
    let silenceStart = -1;

    for (let i = 0; i < probs.length; i += 1) {
      const position = i * VAD_WINDOW;
      if (probs[i] >= VAD_THRESHOLD) {
        silenceStart = -1;
        if (start === -1) start = position;
      } else if (start !== -1 && probs[i] < VAD_NEG_THRESHOLD) {
        if (silenceStart === -1) silenceStart = position;
        if (position - silenceStart < minSilence) continue;
        if (silenceStart - start > minSpeech) segments.push({ start, end: silenceStart });
        start = -1;
        silenceStart = -1;
      }
    }
    if (start !== -1 && totalSamples - start > minSpeech) segments.push({ start, end: totalSamples });

    segments.forEach((segment, i) => {
      if (i === 0) segment.start = Math.max(0, segment.start - pad);
      const next = segments[i + 1];
      if (!next) {
        segment.end = Math.min(totalSamples, segment.end + pad);
        return;
      }
      const gap = next.start - segment.end;
      if (gap < 2 * pad) {
        segment.end += Math.floor(gap / 2);
        next.start = Math.max(0, next.start - Math.floor(gap / 2));
      } else {
        segment.end = Math.min(totalSamples, segment.end + pad);
        next.start = Math.max(0, next.start - pad);
      }
    });
    return segments.map((segment) => ({ start: segment.start / VAD_RATE, end: segment.end / VAD_RATE }));
  }

  /**
   * Reduces the window probabilities to at most CURVE_POINTS values for
   * drawing, keeping the highest probability of each group so short bursts
   * of speech still show.
   *
   * @param {Float32Array} probs Speech probability of every window.
   * @returns {number[]} The reduced curve.
   */
  function probabilityCurve(probs) {
    if (probs.length <= CURVE_POINTS) return Array.from(probs);
    const curve = [];
    for (let p = 0; p < CURVE_POINTS; p += 1) {
      const from = Math.floor((p * probs.length) / CURVE_POINTS);
      const to = Math.floor(((p + 1) * probs.length) / CURVE_POINTS);
      let max = 0;
      for (let i = from; i < to; i += 1) if (probs[i] > max) max = probs[i];
      curve.push(max);
    }
    return curve;
  }

  /**
   * Decodes a clip and converts it to mono at VAD_RATE, the format Silero
   * reads.
   *
   * @param {Blob} blob The audio, in any format the browser can decode.
   * @returns {Promise<Float32Array>} The samples.
   */
  async function decodeForAnalysis(blob) {
    try {
      return (await resample(await decodeAudio(blob), VAD_RATE)).getChannelData(0);
    } catch (error) {
      console.error('Could not decode the audio:', error);
      throw new Error('This audio could not be decoded.');
    }
  }

  /**
   * Finds the speech in a clip: runs the model and summarizes what it found.
   *
   * Errors are rethrown with a message for the user; the original error goes
   * to the console.
   *
   * @param {object} session The ort.InferenceSession.
   * @param {Float32Array} samples Mono audio at VAD_RATE.
   * @param {object} hooks Progress and cancellation hooks, as for
   *   speechProbabilities.
   * @returns {Promise<VoiceSummary|null>} The summary, or null when cancelled.
   */
  async function detectVoice(session, samples, hooks) {
    let probs;
    try {
      probs = await speechProbabilities(session, samples, hooks);
    } catch (error) {
      console.error('Voice detection failed:', error);
      throw new Error('The voice model failed on this audio.');
    }
    if (!probs) return null;

    const segments = speechSegments(probs, samples.length);
    let peak = 0;
    for (const prob of probs) if (prob > peak) peak = prob;
    return {
      duration: samples.length / VAD_RATE,
      segments,
      speechSeconds: segments.reduce((sum, segment) => sum + segment.end - segment.start, 0),
      peak,
      curve: probabilityCurve(probs),
    };
  }

  /*
   * Analysis.
   *
   * Analyze finds the speech in each input with Silero, and each card shows
   * the analysis of its input in its .input-analysis element. `results` maps
   * an input's id to its AnalysisResult. An input with no result or a failed
   * one is pending: the next run analyzes it again. A run takes the inputs
   * that were pending when it started, one at a time, in the order of the
   * cards; inputs added meanwhile wait for the next run. Removing an input
   * drops its result, which stops its analysis if it is in progress. The
   * hint next to Analyze follows the run, and #analysis-msg, under it, shows
   * an error that stopped a whole run.
   *
   * A finished result has a verdict with figures, a timeline of the speech
   * probability with the speech segments and the playhead on it, and one
   * button per segment; the Playback section makes them play.
   */
  const analysisMsg = $('#analysis-msg');
  const analyzeLabel = $('#analyze-label');

  /**
   * The analysis of one input.
   *
   * @typedef {object} AnalysisResult
   * @property {'queued'|'running'|'done'|'error'} status Stage of the
   *   analysis.
   * @property {string} stepLabel What is happening while queued or running,
   *   shown in the verdict, e.g. "Detecting voice 40%".
   * @property {number} progress Share done while running, from 0 to 1.
   * @property {string} [error] Message for the user when status is 'error'.
   * The VoiceSummary properties are added when status is 'done'.
   */

  /**
   * Analysis of each input, by input id.
   *
   * @type {Map<string, AnalysisResult>}
   */
  const results = new Map();
  let analysisRunning = false;

  /**
   * Tells whether an input still has to be analyzed: it has no result yet or
   * its last analysis failed.
   *
   * @param {string} id Id of the input.
   * @returns {boolean} True when the next run should analyze it.
   */
  function isPendingAnalysis(id) {
    const result = results.get(id);
    return !result || result.status === 'error';
  }

  /**
   * Switches the Analyze button and the cards between their running and
   * idle looks. While running, the list is marked busy so screen readers
   * wait for the results instead of reading every progress step.
   *
   * @param {boolean} running True while an analysis runs.
   */
  function setAnalysisRunning(running) {
    analysisRunning = running;
    analyzeLabel.textContent = running ? 'Analyzing…' : 'Analyze';
    inputsList.setAttribute('aria-busy', String(running));
    updateInputsState();
  }

  /**
   * Analyzes every pending input, one after the other.
   *
   * Loads Silero first; if that fails, the run stops, its inputs become
   * pending again and the reason is shown under the Analyze button. For each
   * input it detects the speech; an input that fails gets an error result
   * and the run goes on. The hint next to the Analyze button shows which
   * input is being analyzed.
   *
   * @returns {Promise<void>}
   */
  async function runAnalysis() {
    if (analysisRunning) return;
    const queue = inputs.filter((input) => isPendingAnalysis(input.id));
    if (!queue.length) return;

    analysisMsg.hidden = true;
    queue.forEach((input) => {
      results.set(input.id, { status: 'queued', stepLabel: 'Queued', progress: 0 });
      renderInputAnalysis(input);
    });
    setAnalysisRunning(true);
    analyzeHint.textContent = 'Loading the voice detector…';

    let session;
    try {
      session = await getVadSession();
    } catch (error) {
      console.error('Could not load the voice model:', error);
      queue.forEach((input) => {
        if (results.get(input.id)?.status !== 'queued') return;
        results.delete(input.id);
        renderInputAnalysis(input);
      });
      analysisMsg.textContent = 'Could not load the voice model. Check your internet connection and try again.';
      analysisMsg.hidden = false;
      setAnalysisRunning(false);
      return;
    }

    for (const [index, input] of queue.entries()) {
      const result = results.get(input.id);
      if (!result || result.status !== 'queued') continue;
      const isCancelled = () => results.get(input.id) !== result;
      Object.assign(result, { status: 'running', stepLabel: 'Detecting voice' });
      renderInputAnalysis(input);
      analyzeHint.textContent = `Analyzing ${index + 1} of ${queue.length}…`;

      try {
        await analyzeInput(input, result, session, isCancelled);
      } catch (error) {
        if (isCancelled()) continue;
        Object.assign(result, { status: 'error', error: error.message });
      }
      if (!isCancelled()) renderInputAnalysis(input);
    }

    setAnalysisRunning(false);
  }

  /**
   * Analyzes one input into its result: decodes it and detects the speech.
   * The verdict and progress bar follow the detection. The samples are only
   * kept while the input is analyzed. When the input is removed midway,
   * stops and leaves the result alone.
   *
   * @param {Input} input The input to analyze.
   * @param {AnalysisResult} result Its result, with status 'running'.
   * @param {object} session The Silero session.
   * @param {() => boolean} isCancelled Returns true once the input is gone.
   * @returns {Promise<void>} Rejects with a message for the user when the
   *   audio cannot be decoded or the voice detection fails.
   */
  async function analyzeInput(input, result, session, isCancelled) {
    const step = (label, fraction) => setResultProgress(input.id, result, label, fraction);

    step('Detecting voice', 0);
    const samples = await decodeForAnalysis(input.blob);
    const summary = await detectVoice(session, samples, {
      onProgress: (fraction) => step(`Detecting voice ${Math.round(fraction * 100)}%`, fraction),
      isCancelled,
    });
    if (!summary || isCancelled()) return;
    Object.assign(result, summary, { status: 'done' });
  }

  /**
   * Rebuilds the analysis in the card of one input from its result. Only
   * the .input-analysis element is rebuilt, so the card's player keeps
   * playing and the other cards keep their state (and focus). The playhead
   * of a new timeline is put at the player's position right away.
   *
   * @param {Input} input Input whose result changed.
   * @param {Element|null} [item] The input's card; looked up in the list
   *   when left out, and passed while the card is not in the page yet.
   */
  function renderInputAnalysis(input, item = byId(inputsList, input.id)) {
    const box = item && $('.input-analysis', item);
    if (!box) return;
    box.replaceChildren(...buildAnalysis(results.get(input.id)));
    updatePlayhead($('audio', item));
  }

  /**
   * Updates the step, the progress bar and the verdict of a result being
   * analyzed, without rebuilding it.
   *
   * @param {string} id Id of the input.
   * @param {AnalysisResult} result Its result.
   * @param {string} label What is happening, for the verdict.
   * @param {number} fraction Share done, from 0 to 1.
   */
  function setResultProgress(id, result, label, fraction) {
    result.stepLabel = label;
    result.progress = fraction;
    const item = byId(inputsList, id);
    if (!item) return;
    const percent = Math.round(fraction * 100);
    const bar = $('.progress', item);
    if (bar) {
      bar.setAttribute('aria-valuenow', String(percent));
      $('.progress-bar', bar).style.width = `${percent}%`;
    }
    const verdictText = $('.verdict-text', item);
    if (verdictText) verdictText.textContent = label;
  }

  /**
   * Builds the content of a card's analysis: a note while the input has not
   * been analyzed, its verdict and a progress bar while it is queued or
   * analyzed, the error if it failed, or the verdict with the figures, the
   * timeline and the segment buttons once it is done.
   *
   * @param {AnalysisResult|undefined} result The input's result, if any.
   * @returns {HTMLElement[]} The elements, in order.
   */
  function buildAnalysis(result) {
    if (!result) {
      const note = document.createElement('p');
      note.className = 'result-note';
      note.textContent = 'Not analyzed yet.';
      return [note];
    }
    if (result.status === 'queued' || result.status === 'running') {
      return [buildVerdict(result), buildProgress(result)];
    }
    if (result.status === 'error') {
      const message = document.createElement('p');
      message.className = 'result-error';
      message.textContent = `${result.error} Press Analyze to try again.`;
      return [buildVerdict(result), message];
    }
    return [buildSummary(result), buildTimeline(result), buildSegments(result)];
  }

  /**
   * Builds the verdict of a result: its current step while queued or
   * running, voice found, no voice, or failed.
   *
   * @param {AnalysisResult} result The result.
   * @returns {HTMLSpanElement} The verdict.
   */
  function buildVerdict(result) {
    let tone;
    let text;
    let icon = '';
    if (result.status === 'queued') {
      [tone, text] = ['is-pending', result.stepLabel];
    } else if (result.status === 'running') {
      [tone, text] = ['is-running', result.stepLabel];
    } else if (result.status === 'error') {
      [tone, text, icon] = ['is-error', 'Could not analyze', ICONS.alert];
    } else if (result.segments.length) {
      [tone, text, icon] = ['is-voice', 'Human voice detected', ICONS.check];
    } else {
      [tone, text, icon] = ['is-none', 'No human voice', ICONS.noVoice];
    }
    const verdict = document.createElement('span');
    verdict.className = `verdict ${tone}`;
    verdict.innerHTML = `${icon}<span class="verdict-text"></span>`;
    $('.verdict-text', verdict).textContent = text;
    return verdict;
  }

  /**
   * Builds the progress bar of a queued or running result.
   *
   * @param {AnalysisResult} result The result.
   * @returns {HTMLDivElement} The bar.
   */
  function buildProgress(result) {
    const percent = Math.round(result.progress * 100);
    const bar = document.createElement('div');
    bar.className = 'progress';
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-label', 'Analysis progress');
    bar.setAttribute('aria-valuemin', '0');
    bar.setAttribute('aria-valuemax', '100');
    bar.setAttribute('aria-valuenow', String(percent));
    bar.innerHTML = `<div class="progress-bar" style="width: ${percent}%"></div>`;
    return bar;
  }

  /**
   * Builds the summary line of a finished result: the verdict, then the
   * seconds of speech, the share of the clip, and the model's highest
   * confidence.
   *
   * @param {AnalysisResult} result A result with status 'done'.
   * @returns {HTMLDivElement} The summary.
   */
  function buildSummary(result) {
    const share = result.duration > 0 ? Math.round((result.speechSeconds / result.duration) * 100) : 0;
    const summary = document.createElement('div');
    summary.className = 'result-stats';
    summary.innerHTML = `
      <span><strong>${formatSeconds(result.speechSeconds)}</strong> of speech in ${formatSeconds(result.duration)}</span>
      <span><strong>${share}%</strong> of the audio</span>
      <span>Peak confidence <strong>${Math.round(result.peak * 100)}%</strong></span>`;
    summary.prepend(buildVerdict(result));
    return summary;
  }

  /**
   * Builds the SVG of the speech probability curve: a filled area, its
   * outline and a dashed line at VAD_THRESHOLD. It stretches to fill the
   * timeline; the viewBox is 100 × 100, time across and probability up.
   *
   * @param {number[]} curve Probabilities from 0 to 1, evenly spread in time.
   * @returns {string} The SVG markup.
   */
  function curveSvg(curve) {
    const y = (prob) => (100 - prob * 100).toFixed(1);
    const n = Math.max(1, curve.length);
    const points = curve.map((prob, i) => `L${(((i + 0.5) / n) * 100).toFixed(2)},${y(prob)}`);
    const line = `M0,${y(curve[0] || 0)} ${points.join(' ')} L100,${y(curve[curve.length - 1] || 0)}`;
    const threshold = y(VAD_THRESHOLD);
    return `<svg class="timeline-curve" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <path class="curve-area" d="${line} L100,100 L0,100 Z"/>
      <path class="curve-line" d="${line}"/>
      <line class="curve-threshold" x1="0" y1="${threshold}" x2="100" y2="${threshold}"/>
    </svg>`;
  }

  /**
   * Builds the timeline of a finished result: the probability curve with a
   * clickable band over each speech segment, the playhead, hidden until the
   * player moves, and the start and end times under it. The timeline is for
   * the mouse; the player and the segment buttons offer the same to the
   * keyboard and screen readers.
   *
   * @param {AnalysisResult} result A result with status 'done'.
   * @returns {HTMLDivElement} The timeline.
   */
  function buildTimeline(result) {
    const wrap = document.createElement('div');
    wrap.className = 'timeline-wrap';
    const timeline = document.createElement('div');
    timeline.className = 'timeline';
    for (const segment of result.segments) {
      const band = document.createElement('button');
      band.type = 'button';
      band.className = 'segment';
      band.tabIndex = -1;
      band.setAttribute('aria-hidden', 'true');
      band.dataset.start = String(segment.start);
      band.dataset.end = String(segment.end);
      band.title = `Play ${formatTimestamp(segment.start)} – ${formatTimestamp(segment.end)}`;
      band.style.left = `${(segment.start / result.duration) * 100}%`;
      band.style.width = `${((segment.end - segment.start) / result.duration) * 100}%`;
      timeline.append(band);
    }
    timeline.insertAdjacentHTML('beforeend', `${curveSvg(result.curve)}<div class="playhead" hidden></div>`);

    const axis = document.createElement('div');
    axis.className = 'timeline-axis';
    axis.setAttribute('aria-hidden', 'true');
    axis.innerHTML = `<span>0:00</span><span>${formatDuration(result.duration)}</span>`;
    wrap.append(timeline, axis);
    return wrap;
  }

  /**
   * Builds the segments of a finished result: one button per stretch of
   * speech, showing its start and end, that plays it. Without speech it
   * says there was none instead.
   *
   * @param {AnalysisResult} result A result with status 'done'.
   * @returns {HTMLElement} The list of buttons, or the explanation.
   */
  function buildSegments(result) {
    if (!result.segments.length) {
      const message = document.createElement('p');
      message.className = 'result-note';
      message.textContent = 'No speech found. The audio may be silence, music or other sounds.';
      return message;
    }
    const list = document.createElement('ul');
    list.className = 'segments';
    list.setAttribute('aria-label', 'Speech segments');
    for (const segment of result.segments) {
      const from = formatTimestamp(segment.start);
      const to = formatTimestamp(segment.end);
      const item = document.createElement('li');
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'segment-chip';
      chip.dataset.start = String(segment.start);
      chip.dataset.end = String(segment.end);
      chip.setAttribute('aria-label', `Play from ${from} to ${to}`);
      chip.innerHTML = `${ICONS.play}<span>${from} – ${to}</span>`;
      item.append(chip);
      list.append(item);
    }
    return list;
  }

  /**
   * Attaches the event listener of the Analyze button.
   */
  function bindAnalysisEvents() {
    analyzeBtn.addEventListener('click', runAnalysis);
  }

  /*
   * Playback.
   *
   * Each card's native player plays its input, and the timeline of an
   * analyzed input follows it with a playhead. Only one input plays at a
   * time: starting a player pauses the others. Clicking a speech segment,
   * on the timeline or its button, plays just that stretch and pauses at its
   * end; clicking anywhere else on the timeline plays from that point on.
   *
   * `playback` holds the player that plays (or played last), where it
   * should stop (Infinity for nowhere) and the pending animation frame. On
   * every frame the playhead moves and the end is checked, which stops much
   * closer to it than the player's own timeupdate events. The players'
   * events do not bubble, so the list listens for them in the capture phase.
   */
  const playback = { audio: null, end: Infinity, frame: 0 };

  /**
   * Puts the playhead of an input's timeline at its player's position. It
   * is hidden while the player is paused at the very start. Does nothing
   * when the input has no timeline, that is, before it is analyzed.
   *
   * @param {HTMLAudioElement|null} audio The input's player.
   */
  function updatePlayhead(audio) {
    const item = audio && audio.closest('.input-item');
    const playhead = item && $('.playhead', item);
    const result = playhead && results.get(item.dataset.id);
    if (!result || !(result.duration > 0)) return;
    const position = Math.min(1, Math.max(0, audio.currentTime / result.duration));
    playhead.style.left = `${position * 100}%`;
    playhead.hidden = audio.paused && audio.currentTime === 0;
  }

  /**
   * One animation frame of playback: pauses the player once it reaches the
   * end it should stop at, otherwise moves its playhead and schedules the
   * next frame. Stops scheduling once the player is paused.
   */
  function tickPlayback() {
    const { audio } = playback;
    playback.frame = 0;
    if (!audio || audio.paused) return;
    if (audio.currentTime >= playback.end) {
      audio.pause();
      return;
    }
    updatePlayhead(audio);
    playback.frame = requestAnimationFrame(tickPlayback);
  }

  /**
   * Plays an input from a given point and, when end is finite, pauses it
   * there. The player's play event then pauses the other players and
   * starts the playhead.
   *
   * @param {string} id Id of the input.
   * @param {number} start Where to start, in seconds.
   * @param {number} end Where to pause, in seconds, or Infinity to play on.
   */
  function playRange(id, start, end) {
    const item = byId(inputsList, id);
    const audio = item && $('audio', item);
    if (!audio) return;
    Object.assign(playback, { audio, end });
    audio.currentTime = start;
    updatePlayhead(audio);
    audio.play().catch(() => {
      if (playback.audio === audio && audio.paused) playback.end = Infinity;
    });
  }

  /**
   * Stops a player whose card is being removed, and forgets it if it is the
   * one playing.
   *
   * @param {HTMLAudioElement|null} audio The card's player.
   */
  function releasePlayer(audio) {
    if (!audio) return;
    audio.pause();
    if (playback.audio !== audio) return;
    cancelAnimationFrame(playback.frame);
    Object.assign(playback, { audio: null, end: Infinity, frame: 0 });
  }

  /**
   * Runs when a player starts: pauses the other players, makes this one the
   * player being followed (playing on to the end unless playRange set where
   * to stop) and starts the animation frames.
   *
   * @param {Event} event The play event.
   */
  function onPlayerPlay(event) {
    const audio = event.target;
    if (!(audio instanceof HTMLAudioElement)) return;
    inputsList.querySelectorAll('audio').forEach((other) => {
      if (other !== audio) other.pause();
    });
    if (playback.audio !== audio) Object.assign(playback, { audio, end: Infinity });
    if (!playback.frame) playback.frame = requestAnimationFrame(tickPlayback);
  }

  /**
   * Runs when a player pauses or ends: leaves its playhead where it stopped
   * and, if it is the player being followed, stops the animation frames and
   * forgets the end, so resuming it plays on.
   *
   * @param {Event} event The pause or ended event.
   */
  function onPlayerStop(event) {
    const audio = event.target;
    if (!(audio instanceof HTMLAudioElement)) return;
    updatePlayhead(audio);
    if (playback.audio !== audio) return;
    cancelAnimationFrame(playback.frame);
    playback.frame = 0;
    playback.end = Infinity;
  }

  /**
   * Runs when a player has jumped to a new position: moves its playhead
   * there, which matters while it is paused.
   *
   * @param {Event} event The seeked event.
   */
  function onPlayerSeeked(event) {
    if (event.target instanceof HTMLAudioElement) updatePlayhead(event.target);
  }

  /**
   * Handles clicks on the timelines and the segment buttons: a band or a
   * button plays its stretch, any other point of a timeline plays from that
   * point on.
   *
   * @param {MouseEvent} event The click.
   */
  function onPlaybackClick(event) {
    const target = event.target.closest('.segment, .segment-chip, .timeline');
    if (!target) return;
    const { id } = target.closest('.input-item').dataset;
    if (!target.classList.contains('timeline')) {
      playRange(id, Number(target.dataset.start), Number(target.dataset.end));
      return;
    }
    const result = results.get(id);
    if (!result || result.status !== 'done') return;
    const box = target.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    playRange(id, fraction * result.duration, Infinity);
  }

  /**
   * Attaches the event listeners of the players, the timelines and the
   * segment buttons.
   */
  function bindPlaybackEvents() {
    inputsList.addEventListener('click', onPlaybackClick);
    inputsList.addEventListener('play', onPlayerPlay, true);
    inputsList.addEventListener('pause', onPlayerStop, true);
    inputsList.addEventListener('ended', onPlayerStop, true);
    inputsList.addEventListener('seeked', onPlayerSeeked, true);
  }

  /*
   * Start-up.
   *
   * init() runs once, when the script loads, after every section above has
   * set up its constants and state.
   */

  /**
   * Runs when the user leaves the page: releases the microphone if it is
   * recording.
   */
  function onPageHide() {
    if (rec.stream) rec.stream.getTracks().forEach((track) => track.stop());
  }

  /**
   * Starts the page: attaches every event listener and draws the initial
   * state of the inputs list and the level meter.
   */
  function init() {
    bindInputEvents();
    bindUploadEvents();
    bindRecordingEvents();
    bindLevelMeterEvents();
    bindAnalysisEvents();
    bindPlaybackEvents();
    window.addEventListener('pagehide', onPageHide);

    updateInputsState();
    sizeWave();
    drawWave(null);
  }

  init();
})();
