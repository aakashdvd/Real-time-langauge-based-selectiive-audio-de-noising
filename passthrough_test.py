# passthrough_test.py
# The goal of this script is ONLY to verify that your microphone and speakers are working.
# It should take your voice from the mic and play it back to your headphones instantly.

import sounddevice as sd
import numpy as np
import logging

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
SAMPLE_RATE = 16000  # 16kHz
BLOCK_DURATION_MS = 100 # Use a small block size for low latency
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_DURATION_MS / 1000)

def audio_callback(indata, outdata, frames, time, status):
    """
    This function is called for each block of audio.
    It simply copies the input data (from mic) directly to the output data (to speaker).
    """
    if status:
        logging.warning(f"Audio stream status: {status}")
    
    # This is the core of the passthrough.
    outdata[:] = indata

def main():
    """
    Sets up and runs the audio stream.
    """
    print("\n" + "="*50)
    print("STEP 1: AUDIO PASSTHROUGH TEST")
    print("="*50)
    print("🎤 Speak into your microphone.")
    print("🎧 You should immediately hear your own voice in your headphones.")
    print("   If you hear your voice, the audio devices are working correctly.")
    print("   If you hear nothing, there is an issue with your system's audio setup.")
    print("\n🔴 Press Ctrl+C to stop the test.")
    print("="*50 + "\n")

    try:
        # Create a stream that simultaneously reads from the input and writes to the output.
        with sd.Stream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SAMPLES,
            channels=1,
            dtype='float32',
            callback=audio_callback
        ):
            # The stream runs in the background. We just wait here until the user stops it.
            while True:
                sd.sleep(1000)

    except KeyboardInterrupt:
        print("\nPassthrough test stopped.")
    except Exception as e:
        logging.error(f"An error occurred: {e}")
        print("\nCould not start the audio stream. Please check the following:")
        print("1. Are your microphone and headphones plugged in and selected as the system default?")
        print("2. Do you have another application using the microphone?")
        print("3. Try running this script with administrator/sudo privileges.")

if __name__ == "__main__":
    main()
