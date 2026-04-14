import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import queue

samplerate = 16000
block_duration = 2

q = queue.Queue()

def callback(indata, frames, time, status):
    q.put(indata.copy())

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

def transcribe():
    print("Start Speaking....")
    transcription = []
    silent_chunks = 0
    max_silent_chunks = 1
    with sd.InputStream(samplerate=samplerate, channels=1, callback=callback):
        audio_buffer = np.zeros((0, 1), dtype=np.float32)

        while True:
            data = q.get()
            audio_buffer = np.concatenate((audio_buffer, data))

            if len(audio_buffer) > samplerate * block_duration:
                audio_chunk = audio_buffer.copy()
                audio_buffer = np.zeros((0, 1), dtype=np.float32)

                audio_chunk = audio_chunk.flatten()

                segments, _ = model.transcribe(
                    audio_chunk,
                    beam_size=1,
                    vad_filter=True
                )
                segments = list(segments)
                if segments:
                    silent_chunks = 0
                    for segment in segments:
                        transcription.append(segment.text + " ")
                else:
                    silent_chunks+=1
                    if silent_chunks >= max_silent_chunks:
                        break
    return " ".join(transcription).strip()

if __name__ == "__main__":
    transcribe()