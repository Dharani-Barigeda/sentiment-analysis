# Sentiment Analysis Web Application

## Overview

This project is a comprehensive web-based sentiment analysis application that analyzes text to determine its emotional tone (positive, negative, or neutral). The application features advanced capabilities including sarcasm detection and uses a combination of VADER sentiment analyzer and machine learning models (SVM classifier) to provide accurate sentiment predictions.

## Key Features

- **Real-Time Sentiment Analysis**: Analyze text sentiment instantly through an intuitive web interface
- **Sarcasm Detection**: Advanced sarcasm detection algorithm that identifies sarcastic statements and adjusts sentiment accordingly
- **Dual Analysis Approach**: 
  - VADER (Valence Aware Dictionary and sEntiment Reasoner) for rule-based sentiment analysis
  - Support Vector Machine (SVM) classifier with TF-IDF vectorization for machine learning-based predictions
- **Text Preprocessing**: Comprehensive text preprocessing including:
  - Punctuation removal
  - Digit removal
  - Negation word handling
  - Intensifier word detection
- **User-Friendly Web Interface**: Clean and responsive web UI built with Flask, HTML, CSS, and JavaScript
- **Model Training & Evaluation**: Includes scripts for training and evaluating sentiment analysis models with performance metrics

## Prerequisites

Before setting up the project, ensure you have the following installed:

- **Python 3.7+**: The programming language used for development
- **pip**: Python package installer
- **Git**: Version control system (for cloning the repository)

## Installation

Follow these steps to set up the project:

### 1. Clone the Repository

```bash
git clone https://github.com/Dharani-Barigeda/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Create a Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Packages

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data

The application requires the VADER lexicon from NLTK. It will be automatically downloaded when you first run the application, but you can also download it manually:

```python
import nltk
nltk.download('vader_lexicon')
```

## Project Structure

```
sentiment-analysis/
├── app.py                      # Main Flask application file
├── sentiment.py                # Sentiment analysis logic and model training
├── requirements.txt            # Python dependencies
├── data/
│   ├── sentimentdataset.csv    # Training dataset
│   └── sentimentanalysis_results.csv  # Analysis results
├── templates/
│   └── index.html              # Web interface template
├── static/
│   ├── css/
│   │   └── styles.css          # Styling for web interface
│   └── js/
│       └── script.js           # Client-side JavaScript
└── venv/                       # Virtual environment (not committed)
```

## Usage

### Running the Web Application

1. **Start the Flask Server:**
   ```bash
   python app.py
   ```

2. **Access the Application:**
   Open your web browser and navigate to `http://localhost:5000` or `http://127.0.0.1:5000`

3. **Perform Sentiment Analysis:**
   - Enter the text you wish to analyze in the provided text area
   - Click the "Analyze Post" button
   - View the sentiment result and sarcasm detection status

### Training the Model

To train or retrain the sentiment analysis model:

1. Ensure your dataset is in `data/sentimentdataset.csv` with a 'Text' column
2. Run the sentiment analysis script:
   ```bash
   python sentiment.py
   ```
3. This will:
   - Preprocess the data
   - Train the SVM classifier
   - Evaluate model performance
   - Save the trained model and vectorizer as `.pkl` files
   - Generate results in `data/sentimentanalysis_results.csv`

## How It Works

### Sentiment Analysis Pipeline

1. **Text Preprocessing:**
   - Removes punctuation and digits
   - Handles negation words (not, no, never, etc.)
   - Detects intensifier words (very, extremely, really, etc.)

2. **Sarcasm Detection:**
   - Identifies sarcastic patterns using rule-based heuristics
   - Looks for negation-positive word combinations
   - Detects common sarcastic phrases
   - Adjusts sentiment scores when sarcasm is detected

3. **Sentiment Classification:**
   - Uses VADER analyzer for initial sentiment scoring
   - Applies SVM classifier for enhanced accuracy
   - Returns sentiment label: Positive, Negative, or Neutral

### API Endpoints

- **GET `/`**: Serves the main web interface
- **POST `/api/analyze`**: Analyzes text and returns sentiment results
  - Request body: `{"review": "your text here"}`
  - Response: `{"sentiment": "Positive/Negative/Neutral", "sarcasm": true/false}`

## Technologies Used

- **Flask**: Web framework for building the application
- **NLTK**: Natural Language Toolkit for text processing and VADER sentiment analyzer
- **scikit-learn**: Machine learning library for SVM classifier and TF-IDF vectorization
- **pandas**: Data manipulation and analysis
- **HTML/CSS/JavaScript**: Frontend development

## Result

The model evaluation metrics (accuracy, precision, recall, F1-score) are displayed when training the model. These metrics are calculated using the training dataset and provide insights into the model's performance.

<img width="489" height="131" alt="image" src="https://github.com/user-attachments/assets/d72bcce8-571f-4b1e-8076-f275499603ac" />
<img width="1001" height="791" alt="image" src="https://github.com/user-attachments/assets/e29f7d7e-329c-44f2-b1ea-1870a0c3835e" />


## Contributing

Contributions are welcome! If you'd like to contribute:

1. Fork the repository
2. Create a new branch for your feature or bug fix (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Author

**Dharani Barigeda**
- GitHub: [@Dharani-Barigeda](https://github.com/Dharani-Barigeda)

## Acknowledgments

- NLTK team for the VADER sentiment analyzer
- scikit-learn community for machine learning tools
- Flask community for the web framework

## Future Enhancements

Potential improvements for the project:
- Support for multiple languages
- Enhanced sarcasm detection using deep learning
- Batch processing capabilities
- Sentiment visualization dashboard
- Integration with social media APIs
- Real-time streaming sentiment analysis

---

For questions, issues, or suggestions, please open an issue on the GitHub repository.

