
# import os
# import math
# import json
# import numpy as np
# import librosa
# from tqdm import tqdm


# # CONFIG — customize here
# DATASET_PATH = "dataset"
# JSON_PATH = "data.json"

# SAMPLE_RATE = 16000
# DURATION = 1.2                      # seconds — must match your actual clip length
# SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)

# N_MELS = 32                       # mel filterbank channels (replaces n_mfcc — no DCT step)
# N_FFT = 512
# HOP_LENGTH = 160                  # 10ms hop at 16kHz
# NUM_SEGMENTS = 1                  # 1 = use each clip whole (correct for single-word clips)


# def extract_mfe(signal, sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
#     """Convert one audio segment into a log-mel (MFE) feature array: (time_frames, n_mels)."""
#     mel_spec = librosa.feature.melspectrogram(
#         y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
#     )
#     log_mel = librosa.power_to_db(mel_spec, ref=np.max)
#     return log_mel.T


# def build_dataset_json(dataset_path=DATASET_PATH, json_path=JSON_PATH,
#                         n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
#                         num_segments=NUM_SEGMENTS):
#     data = {"mapping": [], "mfe": [], "labels": []}

#     samples_per_segment = int(SAMPLES_PER_TRACK / num_segments)
#     expected_frames = math.ceil(samples_per_segment / hop_length)

#     class_folders = sorted([
#         d for d in os.listdir(dataset_path)
#         if os.path.isdir(os.path.join(dataset_path, d))
#     ])
#     print("Classes found:", class_folders)

#     for label_index, class_name in enumerate(class_folders):
#         data["mapping"].append(class_name)
#         class_dir = os.path.join(dataset_path, class_name)
#         print(f"\nProcessing '{class_name}' (label {label_index})")

#         for fname in tqdm(os.listdir(class_dir), desc=f"  {class_name}", unit="file"):
#             if not fname.lower().endswith(".wav"):
#                 continue

#             filepath = os.path.join(class_dir, fname)
#             signal, sr = librosa.load(filepath, sr=SAMPLE_RATE)

#             # Force fixed length before segmenting — handles files shorter/longer than expected
#             if len(signal) < SAMPLES_PER_TRACK:
#                 signal = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)))
#             else:
#                 signal = signal[:SAMPLES_PER_TRACK]

#             for s in range(num_segments):
#                 start = samples_per_segment * s
#                 end = start + samples_per_segment

#                 mfe = extract_mfe(signal[start:end], sr, n_mels, n_fft, hop_length)

#                 # Pad/truncate to a fixed frame count (librosa's actual count can be off by 1)
#                 n_frames = mfe.shape[0]
#                 if n_frames < expected_frames:
#                     mfe = np.pad(mfe, ((0, expected_frames - n_frames), (0, 0)), mode='constant')
#                 elif n_frames > expected_frames:
#                     mfe = mfe[:expected_frames, :]

#                 data["mfe"].append(mfe.tolist())
#                 data["labels"].append(label_index)

#     with open(json_path, "w") as fp:
#         json.dump(data, fp, indent=4)

#     print(f"\nSaved {len(data['mfe'])} samples to {json_path}")
#     print(f"Label mapping: {dict(enumerate(data['mapping']))}")
#     print(f"Feature shape per sample: ({expected_frames}, {n_mels})")
#     return data


# if __name__ == "__main__":
#     build_dataset_json()

import os
import math
import json
import numpy as np
import librosa
from tqdm import tqdm


# CONFIG — customize here
DATASET_PATH = "dataset"
JSON_PATH = "data.json"

SAMPLE_RATE = 16000
DURATION = 1.2
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)

N_MELS = 32
N_FFT = 512
HOP_LENGTH = 160
NUM_SEGMENTS = 1

# NEW: hop size for chopping long files
# 50% overlap between consecutive 1.2-second segments
SEGMENT_HOP = SAMPLES_PER_TRACK // 2


def extract_mfe(signal, sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """Convert one audio segment into a log-mel (MFE) feature array: (time_frames, n_mels)."""
    mel_spec = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    return log_mel.T


def build_dataset_json(dataset_path=DATASET_PATH, json_path=JSON_PATH,
                        n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
                        num_segments=NUM_SEGMENTS):
    data = {"mapping": [], "mfe": [], "labels": []}

    samples_per_segment = int(SAMPLES_PER_TRACK / num_segments)
    expected_frames = math.ceil(samples_per_segment / hop_length)

    class_folders = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    print("Classes found:", class_folders)

    for label_index, class_name in enumerate(class_folders):
        data["mapping"].append(class_name)
        class_dir = os.path.join(dataset_path, class_name)
        print(f"\nProcessing '{class_name}' (label {label_index})")

        for fname in tqdm(os.listdir(class_dir), desc=f"  {class_name}", unit="file"):
            if not fname.lower().endswith(".wav"):
                continue

            filepath = os.path.join(class_dir, fname)
            signal, sr = librosa.load(filepath, sr=SAMPLE_RATE)

            # ============================================================
            # CHANGED: chop long files into multiple 1.2-second segments
            # ============================================================

            if len(signal) < samples_per_segment:

                # Short file -> pad to required length
                signal = np.pad(
                    signal,
                    (0, samples_per_segment - len(signal))
                )

                segments = [signal]

            else:

                # Long file -> sliding 1.2-second windows
                segments = []

                start = 0

                while start + samples_per_segment <= len(signal):

                    segment = signal[
                        start:start + samples_per_segment
                    ]

                    segments.append(segment)

                    start += SEGMENT_HOP

                # Handle remaining audio at the end
                if start < len(signal):

                    last_segment = signal[start:]

                    # Pad remaining audio to 1.2 seconds
                    last_segment = np.pad(
                        last_segment,
                        (0, samples_per_segment - len(last_segment))
                    )

                    segments.append(last_segment)

            # ============================================================
            # Extract features from every segment
            # ============================================================

            for segment in segments:

                mfe = extract_mfe(
                    segment,
                    sr,
                    n_mels,
                    n_fft,
                    hop_length
                )

                # Pad/truncate to a fixed frame count
                n_frames = mfe.shape[0]

                if n_frames < expected_frames:

                    mfe = np.pad(
                        mfe,
                        ((0, expected_frames - n_frames), (0, 0)),
                        mode='constant'
                    )

                elif n_frames > expected_frames:

                    mfe = mfe[:expected_frames, :]

                data["mfe"].append(mfe.tolist())
                data["labels"].append(label_index)

    with open(json_path, "w") as fp:
        json.dump(data, fp, indent=4)

    print(f"\nSaved {len(data['mfe'])} samples to {json_path}")
    print(f"Label mapping: {dict(enumerate(data['mapping']))}")
    print(f"Feature shape per sample: ({expected_frames}, {n_mels})")

    return data


if __name__ == "__main__":
    build_dataset_json()