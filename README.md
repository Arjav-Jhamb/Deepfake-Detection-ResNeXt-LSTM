# Deepfake Detection using ResNeXt-50 and LSTM

This project implements a deepfake detection system using a hybrid spatial–temporal deep learning architecture.  
It uses ResNeXt-50 for frame-level feature extraction and an LSTM network for temporal modeling of video sequences.  
The repository includes dataset preparation utilities, training scripts, evaluation tools, and a Streamlit web application for video-based deepfake inference.

---

## Features

- Deepfake classification using ResNeXt-50 (CNN) + LSTM (temporal model)
- Uniform frame sampling from each video
- Balanced dataset creation from CelebDF v2
- Training, validation, and evaluation pipeline
- Confusion matrix, loss and accuracy plots
- Streamlit application for real-time deepfake detection
- Frame-by-frame confidence visualization and suspicious-frame extraction
- Supports CPU, CUDA, and Apple MPS (M1/M2/M3/M4)

---

## Project Structure

.
├── app.py # Streamlit deepfake detection interface
├── train_sdfvd.py # Main training script
├── prepare_celebdf_split.py # Generates balanced train/val split
├── data/
│ ├── celebdf_raw/ # Raw downloaded CelebDF v2 dataset
│ └── celebdf/ # Processed, balanced dataset
├── checkpoints/ # Saved model weights
├── results/ # Training curves and confusion matrix
├── requirements.txt
└── README.md

yaml
Copy code

---

## Installation

git clone <repository-url>
cd Deepfake-Detection-ResNeXt-LSTM

cpp
Copy code

Create and activate a virtual environment:

python3 -m venv venv
source venv/bin/activate

yaml
Copy code

Install dependencies:

pip install -r requirements.txt

yaml
Copy code

---

## Dataset (CelebDF v2)

Download CelebDF v2 using the Kaggle API:

pip install kaggle
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

mkdir -p data/celebdf_raw
kaggle datasets download -d reubensuju/celeb-df-v2 -p data/celebdf_raw --unzip

bash
Copy code

Generate a balanced split:

python prepare_celebdf_split.py

yaml
Copy code

This creates:

- Train: 300 real, 300 fake
- Validation: 80 real, 80 fake

---

## Model Architecture

1. Spatial Encoder  
   ResNeXt-50 (32x4d) is used to extract 2048-dimensional feature vectors from each frame.

2. Temporal Encoder  
   An LSTM processes sequential frame features to capture temporal patterns such as head movement, blinking, and lip synchronization.

3. Classification Layer  
   The final LSTM output is projected into two classes: Real or Fake.

---

## Training

Run the training script:

python train_sdfvd.py

yaml
Copy code

Outputs:

- Model checkpoint: `checkpoints/best_celebdf.pt`
- Loss curve: `results/loss_curve.png`
- Accuracy curve: `results/accuracy_curve.png`
- Confusion matrix: `results/confusion_matrix.png`

---

## Streamlit Web Application

Start the web app:

pip install streamlit plotly
streamlit run app.py

yaml
Copy code

Then open:

http://localhost:8501

The application allows users to:

- Upload a video for real/fake classification
- View overall model confidence
- Inspect frame-by-frame predictions
- Identify suspicious frames with the highest fake probability
- Analyze multiple videos in batch mode
- View training metrics and confusion matrix

---

## Results

Typical outputs include:

- Training and validation accuracy/loss curves
- Confusion matrix
- Frame-level temporal prediction plots

Results depend on hyperparameters, data quantity, and training duration.

---

## Future Improvements

- Integrate transformer-based temporal models
- Add audio forgery detection
- Deploy using FastAPI as a production-grade inference server
- Implement Grad-CAM heatmaps for interpretability
- Expand dataset with DFDC or FaceForensics++

---

## License

MIT License (or any license of your choice)

---

## Author

Arjav Jhamb  
Deepfake Detection System  
