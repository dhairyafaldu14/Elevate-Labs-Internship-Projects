
# Vibely — Music Genre Classification

**Every track has a vibe.**

Vibely is a music genre classification application that uses a Convolutional Neural Network (CNN) to predict the genre of an audio file based on its Mel-Frequency Cepstral Coefficients (MFCCs).

The application allows users to upload an audio file and receive a predicted music genre along with the model's confidence score.

## Project Objective

To develop a deep learning model that can classify music into 10 different genres using audio features extracted with Librosa and a CNN built with TensorFlow/Keras.

## Technologies Used

- Python
- Librosa
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Supported Music Genres

Vibely classifies audio into the following 10 genres:

1. Blues
2. Classical
3. Country
4. Disco
5. Hip-Hop
6. Jazz
7. Metal
8. Pop
9. Reggae
10. Rock

## Dataset

This project uses the GTZAN Music Genre Dataset, which contains audio recordings belonging to 10 music genres.

After removing duplicate and corrupted audio files, 984 usable tracks were retained for model development.

**Dataset availability:**

The GTZAN dataset is not included in this GitHub repository.

- To run the Vibely application and classify audio, you do not need to download the dataset. The trained CNN model and preprocessing metadata are already included.
- To reproduce the training process or train the model again, download the GTZAN dataset separately and place its `genres_original` folder inside the `data/` directory.

Expected dataset location for training:

```text
data/
└── genres_original/
    ├── blues/
    ├── classical/
    ├── country/
    ├── disco/
    ├── hiphop/
    ├── jazz/
    ├── metal/
    ├── pop/
    ├── reggae/
    └── rock/
```

## Methodology

### 1. Audio Loading and Preprocessing
- Loaded audio files using Librosa.
- Converted audio to mono.
- Resampled audio to 22,050 Hz.
- Standardized audio duration to 30 seconds.

### 2. Feature Extraction
- Extracted 13 MFCC coefficients from each audio track.
- Divided each track into 10 non-overlapping segments.
- Each segment contains 129 MFCC time frames.

### 3. Data Preparation
- Removed duplicate and corrupted audio files.
- Encoded genre labels.
- Split the dataset at track level into training, validation, and testing sets.
- Applied feature normalization using training data statistics.

### 4. CNN Model Development
Built a Convolutional Neural Network using TensorFlow/Keras with:
- Convolutional layers
- Batch normalization
- Max pooling
- Global average pooling
- Dense layers
- Dropout
- Softmax output layer

### 5. Model Training and Evaluation
- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Early stopping and learning rate reduction were used during training.
- Predictions from the 10 segments were averaged to obtain a whole-song prediction.

## Model Performance

The final model achieved the following results on the held-out GTZAN test set:

| Evaluation Metric | Result |
|---|---:|
| Usable audio tracks | 984 |
| Training tracks | 629 |
| Validation tracks | 158 |
| Testing tracks | 197 |
| Segment-level test accuracy | 69.70% |
| Whole-song test accuracy | **77.66%** |

Whole-song accuracy was calculated by averaging the predicted class probabilities across the 10 segments of each track.

These results represent evaluation on the held-out GTZAN test split, not a guarantee of accuracy on every external music recording.

## Application Features

- Upload audio files through a Streamlit interface.
- Supports WAV, MP3, OGG, and FLAC formats.
- Predicts one of 10 music genres.
- Displays the predicted genre.
- Displays the model's confidence score.
- Shows prediction scores for all 10 genres.
- Uses the pre-trained CNN model without requiring model training.

## How to Run the Application

### 1. Clone the Repository

```bash
git clone https://github.com/dhairyafaldu14/Vibely.git
cd Vibely
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run Vibely

```bash
streamlit run app.py
```

The application will open in your default browser.

### 6. Upload an Audio File

1. Open the Vibely application.
2. Upload an audio file.
3. Wait for the model to process the audio.
4. View the predicted music genre and confidence score.

**Note:** You do not need the GTZAN dataset or training notebook to run the application. The pre-trained model and metadata are included in the repository.

## Project Structure

```text
Vibely/
│
├── notebooks/
│   └── vibely.ipynb
│
├── app.py
├── vibely_cnn.keras
├── vibely_metadata.npz
├── requirements.txt
├── README.md
└── .gitignore
```

**Important:**
- `vibely_cnn.keras` contains the trained CNN model.
- `vibely_metadata.npz` contains the preprocessing statistics and genre labels.
- `app.py` contains the Streamlit application.
- `notebooks/vibely.ipynb` contains the model development and training workflow.
- `requirements.txt` lists the required Python dependencies.
- The `.venv/` and `data/` directories are excluded from GitHub.

## Limitations

- The model is trained on the GTZAN dataset and recognizes only 10 predefined genres.
- Music that combines multiple genres may not be classified accurately.
- Predictions on commercial music or recordings outside the training dataset may vary.
- The model's confidence score is based on softmax outputs and is not a calibrated probability.
- GTZAN has known dataset limitations, including possible duplicates and mislabelled recordings.

## Future Improvements

- Improve classification performance using larger and more diverse datasets.
- Explore additional audio features and model architectures.
- Add spectrogram visualization.
- Improve support for music with multiple genre influences.

## Project Information

**Project Name:** Vibely — Music Genre Classification

**Internship:** AI & ML Internship — Elevate Labs

**Model Architecture:** Convolutional Neural Network (CNN)

**Feature Extraction:** MFCC using Librosa

**Application Framework:** Streamlit
