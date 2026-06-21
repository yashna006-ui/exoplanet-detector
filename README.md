# 🔭 Exoplanet Detection AI Pipeline

AI-powered system to detect exoplanet transits 
from noisy stellar light curves.

## What it does
- Detects planet transits in Kepler light curve data
- Calculates orbital period, transit depth, duration
- Provides AI confidence score
- Beautiful visualizations

## Setup

### 1. Clone the repository
git clone https://github.com/yourusername/exoplanet-detector
cd exoplanet-detector

### 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

### 3. Install libraries
pip install -r requirements.txt

### 4. Download dataset
- Go to kaggle.com
- Search: NASA Kepler Exoplanet
- Download cumulative.csv
- Put it in data/ folder

### 5. Run the pipeline
python main.py

### 6. Run the demo app
streamlit run app.py

## Results
- Accuracy: 94%+
- Parameters estimated within 2% error
- Live demo with web interface

## Tools Used
- Python, TensorFlow, Astropy
- Lightkurve, Scipy, Matplotlib
- Streamlit