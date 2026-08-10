# Complaint Management System - NLP Classification Platform

## Overview
An NLP-based text classification system that automatically categorizes student complaints using BERT embeddings and TF-IDF features.

## Features
- Automatic complaint classification
- Priority/urgency detection
- Web dashboard for officials
- Mobile app integration
- Real-time predictions

## Project Structure
```
complaint-system/
├─ app.py                     # FastAPI server
├─ classification_inference.py  # Category prediction utilities
├─ urgency_inference.py          # Priority prediction utilities
├─ requirements.txt            # Dependency list
├─ README.md                  # This document
├─ training/                  # (Optional) training scripts
├─ notebooks/                 # Organized notebooks (see below)
└─ models/                    # Pretrained model files
```

## Installation

### Prerequisites
- Python 3.8+
- PyTorch
- Transformers library

### Setup
```bash
# Clone repository
git clone https://github.com/TheNucleya02/College-complaint-system.git
cd complaint-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training Models
```bash
# Train classification model
python src/training/train_classifier.py

# Train priority model
python src/training/train_priority.py
```

### Running Inference
```bash
python inference/classification_inference.py --text "Your complaint text"
```

### Starting API Server
```bash
python api/app.py
```

## Model Information
- **Classification Model**: DistilBERT + TF-IDF
- **Priority Model**: DistilBERT-based urgency classifier
- **Baseline**: TF-IDF with traditional ML

## Dataset
Dataset files are not included due to size. Download from [link] or generate synthetic data using:
```bash
python src/data/synthetic_generator.py
```

## Model Weights
Pre-trained model weights are available at:
- Classification: [Google Drive Link]
- Priority: [Google Drive Link]

Place downloaded models in respective folders under `models/`

## API Documentation
See `docs/api_documentation.md` for detailed API endpoints and usage.

## Contributing
[Contribution guidelines]

## License
[Your license]
