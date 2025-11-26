from flask import Flask, render_template, request, jsonify
import nltk
from sentiment import preprocess_text, analyze_sentiment, detect_sarcasm

# Initialize the Flask app
app = Flask(__name__)

# Download the VADER lexicon (if not already downloaded)
nltk.download('vader_lexicon')

# Route for serving the HTML file 
@app.route('/')
def index():
    return render_template('index.html')

# API endpoint for sentiment analysis
@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    review = data['review']

    # Process the text and detect sentiment and or sarcasm
    processed_text = preprocess_text(review)
    is_sarcastic = detect_sarcasm(processed_text) == "SARCASTIC"
    compound_score, sentiment_label = analyze_sentiment(processed_text, is_sarcastic)

    # Return the result as a JSON response
    return jsonify({
        'sentiment': sentiment_label,
        'sarcasm': is_sarcastic
    })

if __name__ == '__main__':
    app.run(debug=True)
