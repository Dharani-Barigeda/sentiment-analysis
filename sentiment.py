
import pandas as pd
import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Downloading VADER lexicon (once downloaded it ignores the command)
try:
    nltk.download('vader_lexicon')
except LookupError:
    pass

data_path = 'data/sentimentdataset.csv'
df = pd.read_csv(data_path)

# Handling sarcasm
def detect_sarcasm(text):
    # Define sarcasm indicators
    negations = ['not', 'no', 'never', 'hardly', 'barely']
    positive_words = ['great', 'wonderful', 'fantastic', 'awesome', 'love']
    sarcastic_phrases = [
        "just great",
        "oh wonderful",
        "fantastic",
        "perfect",
        "exactly what I needed",
        "what a surprise",
        "just what I wanted",
        "how lovely",
        "that's just perfect"
    ]

    # Convert text to lowercase for easier comparison
    lower_text = text.lower()

    # Check for negation and positive word combination
    if any(negation in lower_text for negation in negations) and any(word in lower_text for word in positive_words):
        return "SARCASTIC"

    # Check for specific sarcastic phrases
    for phrase in sarcastic_phrases:
        if phrase in lower_text:
            return "SARCASTIC"

    # Check for expressions that indicate frustration or irony
    if re.search(r'\b(?:great|wonderful|fantastic|awesome)\b.*\b(?:worry|problem|issue|concern|challenge)\b', lower_text):
        return "SARCASTIC"

    # Additional checks for exclamatory punctuation or rhetorical questions
    if re.search(r'[!?]+$', text) or re.search(r'\b(what|why|how)\b', lower_text):
        return "SARCASTIC"

    # If no sarcasm indicators are found, return the original text
    return text

# Preprocessing text by removing emojis, unwanted characters...
def preprocess_text(text):
    # Removing punctuations such as !,?,-..
    text = re.sub(r'[^\w\s]', '', text)
    # Removing digits i.e 0-9
    text = re.sub(r'\d+', '', text)

    # Adding context-aware features in this part...
    # Words like these add a negative context to the phrase which makes analysis easier
    negation_words = ['not', 'no', 'never', 'hardly', 'barely']
    # Words like these add an intense effect to the phrase (intensify the emotion is phrase)
    intensifier_words = ['very', 'extremely', 'really', 'quite', 'too']

    for word in negation_words:
        if word in text:
            text = text.replace(word, "NEGATION")
    for word in intensifier_words:
        if word in text:
            text = text.replace(word, "INTENSIFIER")

    return text

df['Processed_Text'] = df['Text'].apply(detect_sarcasm)
df['Processed_Text'] = df['Processed_Text'].apply(preprocess_text)

# Initializing VADER
analyzer = SentimentIntensityAnalyzer()

# Function to analyze sentiment, considering sarcasm
def analyze_sentiment(text, is_sarcastic=False):
    score = analyzer.polarity_scores(text)
    sentiment = "Neutral"  # By default, it'll be neutral

    if is_sarcastic:
        # This will invert the sentiment score, if the text is sarcastic
        score['compound'] *= -1

    if score['compound'] >= 0.05:
        sentiment = "Positive"
    elif score['compound'] <= -0.05:
        sentiment = "Negative"

    return score['compound'], sentiment

# Applying sentiment analysis (while also handling sarcasm)
df['VADER_Sentiment'], df['Sentiment_Label'] = zip(
    *df['Processed_Text'].apply(lambda text: analyze_sentiment(text, is_sarcastic=(detect_sarcasm(text) == "SARCASTIC"))))

# Training SVC model for better sentiment analysis
tfidf_vectorizer = TfidfVectorizer()
svm_classifier = SVC(kernel='linear')

pipeline = Pipeline([
    ('tfidf', tfidf_vectorizer),
    ('svm', svm_classifier)
])

# Training data part
X_train = df['Processed_Text']
y_train = df['Sentiment_Label']

# Fit the model
pipeline.fit(X_train, y_train)

# Evaluating the model's performance (using the same data)
X_test = df['Processed_Text']
y_test = df['Sentiment_Label']

y_pred = pipeline.predict(X_test)

# Calculating the required metrics here
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# Displaying the metrics
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

# Display results explicitly
df['Predicted_Sentiment'] = pipeline.predict(df['Processed_Text'])

print("Full DataFrame with Sentiment Scores:")
print(df[['Text', 'VADER_Sentiment', 'Sentiment_Label', 'Predicted_Sentiment']])  # We keep the original 'Text' column as it is

# Printing the sentiment scores for each row
for index, row in df.iterrows():
    print(f"Row {index}: Processed_Text: {row['Processed_Text']}, VADER Sentiment: {row['VADER_Sentiment']}, Predicted Sentiment: {row['Predicted_Sentiment']}")

# Saving the overall results in a "result" csv file
df[['Processed_Text', 'VADER_Sentiment', 'Sentiment_Label', 'Predicted_Sentiment']].to_csv('data/sentimentanalysis_results.csv', index=False)

