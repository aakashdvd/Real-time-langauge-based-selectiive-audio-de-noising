# continuous_filter.py
# This is a new, robust approach using a continuous, overlapping analysis window.
# It avoids VAD and uses a faster, distilled Whisper model for better real-time performance.

import sounddevice as sd
import numpy as np
import threading
import queue
import time
import logging
from transformers import pipeline

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
TARGET_LANGUAGE = "en"
SAMPLE_RATE = 16000
CONFIDENCE_THRESHOLD = 0.7  # Higher confidence needed for this robust approach

# Audio buffer settings
BLOCK_DURATION_MS = 50      # How often the audio callback runs
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_DURATION_MS / 1000)
ANALYSIS_INTERVAL_S = 0.5   # How often the AI model analyzes the audio
BUFFER_DURATION_S = 2       # The length of the sliding audio window for analysis
BUFFER_SAMPLES = int(SAMPLE_RATE * BUFFER_DURATION_S)

# --- Thread-Safe State Management ---
class GateState:
    def __init__(self):
        self.is_open = False
        self.last_open_time = 0
        self.lock = threading.Lock()

    def open(self):
        with self.lock:
            self.is_open = True
            self.last_open_time = time.time()

    def close(self):
        with self.lock:
            self.is_open = False

    def should_be_open(self):
        with self.lock:
            # Hysteresis: Keep the gate open for a short duration after speech ends
            # to prevent it from closing during brief pauses.
            grace_period_s = 1.5
            gate_should_stay_open = (time.time() - self.last_open_time) < grace_period_s
            return self.is_open or gate_should_stay_open

gate = GateState()

# --- Thread-Safe Queue for Audio Data ---
# This deque will act as our sliding window buffer.
from collections import deque
audio_buffer = deque(maxlen=BUFFER_SAMPLES)
buffer_lock = threading.Lock()


def ai_analysis_thread(pipe):
    """
    This background thread periodically analyzes the content of the audio buffer.
    """
    logging.info("AI analysis thread started.")
    while True:
        time.sleep(ANALYSIS_INTERVAL_S)
        
        # Get a snapshot of the current buffer
        with buffer_lock:
            if len(audio_buffer) < SAMPLE_RATE * 0.5: # Need at least 0.5s of audio
                continue
            buffer_snapshot = np.array(audio_buffer)

        try:
            logging.info("-> Analyzing audio buffer...")
            # The pipeline expects a dictionary with raw data and sampling rate
            result = pipe({"raw": buffer_snapshot, "sampling_rate": SAMPLE_RATE})
            
            # The result is a list of chunks, we check the first one
            if result and result['chunks']:
                chunk = result['chunks'][0]
                detected_lang = chunk['language']
                # Note: distil-whisper doesn't provide a direct confidence score.
                # The presence of a detection is our primary signal.
                
                logging.info(f"--> AI Result: Lang={detected_lang}")

                # --- Update Gate State ---
                if detected_lang == TARGET_LANGUAGE:
                    logging.info("===> GATE OPENED (Language matches)")
                    gate.open()
                else:
                    logging.info("===> GATE CLOSED (Language mismatch)")
                    gate.close()
            else:
                gate.close()

        except Exception as e:
            logging.error(f"Error in AI analysis thread: {e}")
            gate.close()


def audio_callback(indata, outdata, frames, time, status):
    """
    This is the real-time audio callback. It is extremely fast.
    Its only jobs are to update the buffer and check the gate status.
    """
    if status:
        logging.warning(f"Audio stream status: {status}")

    # Add the new audio data to our sliding buffer.
    with buffer_lock:
        audio_buffer.extend(indata.flatten())

    # --- Instant Gating Decision ---
    if gate.should_be_open():
        outdata[:] = indata  # Pass audio through
    else:
        outdata.fill(0)      # Mute audio

def main():
    """
    Loads models, starts the background thread, and runs the audio stream.
    """
    print("\n" + "="*60)
    print("CONTINUOUS ANALYSIS LANGUAGE FILTER")
    print("="*60)
    
    try:
        print("Loading distil-whisper model (this may take a moment)...")
        # This model is much faster than the standard Whisper models.
        pipe = pipeline(
            "automatic-speech-recognition",
            model="distil-whisper/distil-large-v2",
            torch_dtype=torch.float16,
            device="cpu", # Use "cuda:0" if you have a compatible GPU
        )
        print("Model loaded successfully.")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        print("Please ensure you have installed 'transformers', 'torch', and 'accelerate'.")
        return

    # Initialize the buffer with silence
    with buffer_lock:
        audio_buffer.extend(np.zeros(BUFFER_SAMPLES, dtype=np.float32))

    # Start the dedicated thread for AI processing.
    processor = threading.Thread(target=ai_analysis_thread, args=(pipe,), daemon=True)
    processor.start()

    print("\nStarting audio stream...")
    print(f"🎯 Target Language: {TARGET_LANGUAGE.upper()}")
    print("🎤 Speak into your microphone. The system will analyze speech and open the gate for the target language.")
    print("\n🔴 Press Ctrl+C to stop.")
    print("="*60 + "\n")

    try:
        with sd.Stream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SAMPLES,
            channels=1,
            dtype='float32',
            callback=audio_callback
        ):
            while True:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\nFilter stopped.")
    except Exception as e:
        logging.error(f"An error occurred with the audio stream: {e}")

if __name__ == "__main__":
    # We need to import torch for the pipeline setup
    import torch
    main()
