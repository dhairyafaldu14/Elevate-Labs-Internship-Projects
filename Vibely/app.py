
import streamlit as st
import numpy as np
import librosa
from pathlib import Path
from tensorflow import keras

# ---------------------------------
# App configuration
# ---------------------------------

st.set_page_config(
    page_title="Vibely - Music Genre Classifier",
    page_icon="🎵",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "vibely_cnn.keras"
METADATA_PATH = BASE_DIR / "vibely_metadata.npz"

SAMPLE_RATE = 22050
DURATION = 30
N_MFCC = 13
SEGMENT_FRAMES = 129
NUM_SEGMENTS = 10

# ---------------------------------
# Load model and preprocessing data
# ---------------------------------

@st.cache_resource
def load_resources():
    model = keras.models.load_model(MODEL_PATH)

    metadata = np.load(METADATA_PATH, allow_pickle=False)

    mfcc_mean = metadata["mfcc_mean"]
    mfcc_std = metadata["mfcc_std"]
    classes = metadata["classes"]

    return model, mfcc_mean, mfcc_std, classes


# ---------------------------------
# Audio prediction
# ---------------------------------

def predict_genre(audio_file, model, mfcc_mean, mfcc_std, classes):

    audio, sr = librosa.load(
        audio_file,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION
    )

    # Ensure every audio file is exactly 30 seconds
    audio = librosa.util.fix_length(
        audio,
        size=SAMPLE_RATE * DURATION
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    if mfcc.shape != (13, 1292):
        raise ValueError(
            f"Unexpected MFCC shape: {mfcc.shape}"
        )

    # Divide the track into 10 segments
    segments = []

    for start in range(0, 1290, SEGMENT_FRAMES):
        segment = mfcc[:, start:start + SEGMENT_FRAMES]

        if segment.shape[1] == SEGMENT_FRAMES:
            segments.append(segment)

    segments = np.array(segments, dtype=np.float32)
    segments = segments[..., np.newaxis]

    # Apply training normalization
    segments = (segments - mfcc_mean) / mfcc_std

    # Predict each segment
    predictions = model.predict(segments, verbose=0)

    # Average predictions across the entire song
    average_probabilities = np.mean(predictions, axis=0)

    predicted_index = np.argmax(average_probabilities)

    predicted_genre = classes[predicted_index]
    confidence = average_probabilities[predicted_index] * 100

    return predicted_genre, confidence, average_probabilities


# ---------------------------------
# User interface
# ---------------------------------

st.title("🎵 Vibely")
st.subheader("Every track has a vibe.")

st.write(
    "Upload a music file and let Vibely discover its genre "
    "using an AI-powered CNN model."
)

uploaded_file = st.file_uploader(
    "Upload your audio file",
    type=["wav", "mp3", "ogg", "flac"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Discover the vibe 🎧", use_container_width=True):

        try:
            with st.spinner("Analyzing your track..."):

                model, mfcc_mean, mfcc_std, classes = load_resources()

                genre, confidence, probabilities = predict_genre(
                    uploaded_file,
                    model,
                    mfcc_mean,
                    mfcc_std,
                    classes
                )

            st.success("Analysis complete!")

            st.markdown("### Your track's identity")

            st.markdown(
                f"## 🎶 {genre.upper()}"
            )

            st.metric(
                "Model confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("### Genre probability scores")

            for name, score in sorted(
                zip(classes, probabilities),
                key=lambda item: item[1],
                reverse=True
            ):
                st.write(f"**{name.capitalize()}** — {score * 100:.2f}%")

                st.progress(float(score))

            st.caption(
                "Confidence scores are model outputs, not guarantees "
                "that the prediction is correct."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
