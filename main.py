"""
Live transcription with simple VAD (energy + ZCR) and Whisper.
Requires: pip install openai-whisper pyaudio numpy
"""

import time
import threading
from queue import Queue
from collections import deque

import numpy as np
import pyaudio
import whisper

# ----------------------------
# Audio & VAD configuration
# ----------------------------
RATE = 16_000
CHUNK = 1024  # frames per read
ENERGY_THRESHOLD = 0.001
ZCR_RANGE = (0.01, 0.30)  # min, max

# ----------------------------
# Simple Voice Activity Detector
# ----------------------------
def is_speech(x: np.ndarray) -> bool:
    """
    x: float32 audio in [-1, 1], shape (N,)
    """
    if x.size == 0:
        return False

    # Root-mean-square energy
    energy = np.sqrt(np.mean(x ** 2))

    # Zero crossing rate
    # sign(x) -> {-1, 0, +1}; diff counts sign changes
    zcr = np.sum(np.abs(np.diff(np.sign(x)))) / len(x)

    return (energy > ENERGY_THRESHOLD) and (ZCR_RANGE[0] <= zcr <= ZCR_RANGE[1])


# ----------------------------
# Load Whisper
# ----------------------------
model = whisper.load_model("small")

# ----------------------------
# PyAudio input stream
# ----------------------------
pa = pyaudio.PyAudio()
stream = pa.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK,
)

# Buffers/queues
speech_buffer: deque[np.ndarray] = deque()
audio_queue: "Queue[np.ndarray]" = Queue()


def record():
    """Continuously read audio, segment with VAD, and enqueue utterances."""
    try:
        while True:
            # Read int16 audio and convert to float32 [-1, 1]
            data = np.frombuffer(stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)
            x = data.astype(np.float32) / 32768.0

            if is_speech(x):
                speech_buffer.append(x)
            elif speech_buffer:
                # End of speech: package the utterance and push to queue
                utterance = np.concatenate(list(speech_buffer), axis=0)
                audio_queue.put(utterance)
                speech_buffer.clear()
    except Exception as e:
        print(f"[record] error: {e}")


def transcribe():
    """Consume utterances from the queue and transcribe with Whisper."""
    try:
        while True:
            if not audio_queue.empty():
                audio = audio_queue.get().astype(np.float32)
                # Whisper expects 16k float32 mono; we already match that
                result = model.transcribe(audio, language="en", fp16=False)
                text = (result.get("text") or "").strip()
                if text:
                    print(f"[{time.strftime('%H:%M:%S')}] {text}")
            else:
                time.sleep(0.01)
    except Exception as e:
        print(f"[transcribe] error: {e}")


if __name__ == "__main__":
    print("🎙️  Live transcription started (Ctrl+C to stop)…")

    t_rec = threading.Thread(target=record, daemon=True)
    t_asr = threading.Thread(target=transcribe, daemon=True)
    t_rec.start()
    t_asr.start()

    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nShutting down…")
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        try:
            pa.terminate()
        except Exception:
            pass
