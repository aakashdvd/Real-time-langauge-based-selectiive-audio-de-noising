# Real_time_language_based_selective_audio_de_noising


## 1. Project Overview
This project implements a real-time audio processing pipeline that selectively filters audio streams based on the spoken language. It captures microphone input, identifies the language using a quantized Whisper model, and dynamically mutes or unmutes the audio output.

The system is designed for low-latency performance on consumer hardware (CPU-based) by decoupling the heavy model inference from the real-time audio I/O using asynchronous threading.
<br>

## 2. Key Features
- **Real-Time I/O:** Uses non-blocking audio callbacks to ensure no audio dropouts or stuttering.

- **CPU Optimized:** Runs faster-whisper (tiny model) with int8 quantization for efficient inference on standard CPUs.

- **Smooth Transitions:** Implements exponential volume fading to prevent clicking or "choppy" audio when switching languages.

- **Thread-Safe Architecture:** Uses distinct workers for detection and audio routing to prevent race conditions.
<br>

  ## 3. Installation
  Create a `requirements.txt` file with the following content:
```
  sounddevice
  numpy
  faster-whisper
  scipy
  ```
and run : 
```
pip install -r requirements.txt
```
or use git clone:
```
git clone https://github.ecodesamsung.com/SRIB-PRISM/ITER_24SE10ITER_Real_time_language_based_selective_audio_de_noising
cd ITER_24SE10ITER_Real_time_language_based_selective_audio_de_noising
```
and you can proceed with :
```
pip install -r requirements.txt
```
*Note: On Linux, you may also need to install PortAudio development headers:*
```
sudo apt-get install libportaudio2
```
<br>

## 4. How to Execute
Running the Script
Run the Python script directly from your terminal:
```
python ASR_plus_denoising_test.py
```
### ⚠️ Important: Startup Initialization
Do not speak immediately after running the command.

The system requires a few seconds to load the Whisper model into memory. Watch the console logs for the initialization messages.

You will see: `INFO:root:Loading faster-whisper model (tiny-int8)...`

Wait until you see: `INFO:root:Model loaded.`

Once the log appears, the audio stream starts, and you can begin speaking.
You can adjust the behavior by modifying the configuration constants at the top of <br>
``ASR_plus_denoising_test.py:``<br>
<pre>
TARGET_LANGUAGE = "en"        # The language to let through
CONFIDENCE_THRESHOLD = 0.3    # Minimum confidence to accept a detection
HISTORY_WINDOW = 66           # Approx 2 seconds of history for voting
</pre>
One can select the choice of language by changing `TARGET_LANGUAGE` to `"hi"`:for hindi,`"es"` for spanish, `"it"` for italian, `"fr"` for french, etc. <br>
*Note: The model works the best for english as targe language `en` (default)* <br>

## 6. Technical Architecture & Code Explanation
The system uses a Producer-Consumer architecture with three main components running in parallel. 

### A. The Non-Blocking Audio Callback
The `audio_callback` function handles the raw audio stream. It must be extremely fast to avoid glitches. Instead of processing audio here, it simply pushes frames into queues for the background workers.
<pre>
  # From ASR_plus_denoising_test.py
def audio_callback(indata, outdata, frames, time_info, status):
    # ... flattening audio ...
    try:
        audio_input_q.put_nowait(mono)  # Send to Router
    except queue.Full:
        pass
    try:
        detection_q.put_nowait(mono)    # Send to Detector
    except queue.Full:
        pass
</pre>
### B. The Detection Worker (Async Inference)
This thread accumulates small audio frames until it has enough data (1.0 second) to run the heavy Whisper inference. It updates the global current_language variable safely.

Python
<pre>
# From ASR_plus_denoising_test.py
def detection_worker():
    # ... buffering audio ...
    if len(buffer) >= BUFFER_FRAMES:
        # Run inference on the accumulated chunk
        _, info = model.transcribe(
            audio_f32, language=None, beam_size=1, ...
        )
        # Update shared state
        with state_lock:
            current_language = lang_vote
</pre>
### C. The Routing Worker (Volume Control)
This thread runs continuously to pass audio from input to output. It checks the detected language and applies Volume Smoothing to ensure pleasant listening.

Python
<pre>
# From ASR_plus_denoising_test.py
def routing_worker():
    # ...
    # Check if we should play audio
    with state_lock:
        ok = (current_language == TARGET_LANGUAGE)
    target_vol = 1.0 if ok else 0.0
    
    # Smooth fade logic to avoid abrupt cuts
    current_vol += (target_vol - current_vol) * fade_rate
    out_frame = frame * current_vol
</pre>
## 7. Troubleshooting
**"Input Overflow" warnings**: Your CPU might be too slow to process the audio callback. Try increasing `BLOCK_DURATION_MS` slightly (e.g., to 50ms), though this increases latency.

Audio is choppy: Ensure no other heavy applications are running. The `detection_worker` might be starving the `routing_worker`.

Wrong Language Detected: Adjust the`CONFIDENCE_THRESHOLD` or ensure the microphone input volume is sufficient.
