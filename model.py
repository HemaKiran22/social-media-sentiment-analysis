import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib


# -----------------------------------------------------------
# 1. Data Loading and Preprocessing
# -----------------------------------------------------------
try:
    df = pd.read_csv('sentimentdataset.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: The file 'sentimentdataset.csv' was not found.")
    print("Please make sure the dataset is in the same folder as this script.")
    exit()



print(f"\nDataset shape: {df.shape}")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")


df = df.rename(columns={'Sentiment': 'sentiment', 'Text': 'text'})
df['sentiment'] = df['sentiment'].str.strip().str.lower()

#"joy", "happiness", "love" → positive
#"anger", "fear", "sadness" → negative
#"curiosity", "reflection", "acceptance" → neutral

sentiment_mapping = {
    'positive': 'positive', 'joy': 'positive', 'excitement': 'positive', 'contentment': 'positive',
    'relief': 'positive', 'satisfaction': 'positive', 'adoration': 'positive', 'amusement': 'positive',
    'bliss': 'positive', 'enthusiasm': 'positive', 'awe': 'positive', 'vibrance': 'positive',
    'elation': 'positive', 'serenity': 'positive', 'happiness': 'positive', 'peaceful': 'positive',
    'optimism': 'positive', 'love': 'positive', 'pride': 'positive', 'hope': 'positive',
    'surprise (positive)': 'positive', 'calmness': 'positive', 'calm': 'positive',
    'interest': 'positive', 'sympathy': 'positive', 'craving': 'positive', 'lust': 'positive',
    'radiance': 'positive', 'elegance': 'positive', 'determination': 'positive', 'strength': 'positive',
    'artisticburst': 'positive', 'harmony': 'positive', 'adrenaline': 'positive', 'attraction': 'positive',
    'grateful': 'positive', 'proud': 'positive', 'hopeful': 'positive', 'empathetic': 'positive',
    'compassionate': 'positive', 'playful': 'positive', 'free-spirited': 'positive', 'inspired': 'positive',
    'confident': 'positive', 'zest': 'positive', 'thrill': 'positive', 'overjoyed': 'positive',
    'inspiration': 'positive', 'motivation': 'positive', 'joyfulreunion': 'positive', 'blessed': 'positive',
    'appreciation': 'positive', 'confidence': 'positive', 'accomplishment': 'positive', 'wonderment': 'positive',
    'enchantment': 'positive', 'intrigue': 'positive', 'playfuljoy': 'positive', 'mindfulness': 'positive',
    'dreamchaser': 'positive', 'whimsy': 'positive', 'rejuvenation': 'positive', 'wonder': 'positive',
    'coziness': 'positive', 'adventure': 'positive', 'euphoria': 'positive', 'melodic': 'positive',
    'festivejoy': 'positive', 'innerjourney': 'positive', 'freedom': 'positive', 'dazzle': 'positive',
    'artisticburst': 'positive', 'radiance': 'positive', 'culinaryodyssey': 'positive', 'resilience': 'positive',
    'immersion': 'positive', 'spark': 'positive', 'marvel': 'positive', 'heartwarming': 'positive',
    'breakthrough': 'positive', 'joy in baking': 'positive', 'envisioning history': 'positive', 'imagination': 'positive',
    'vibrancy': 'positive', 'mesmerizing': 'positive', 'culinary adventure': 'positive', 'winter magic': 'positive',
    "nature's beauty": 'positive', 'celestial wonder': 'positive', 'creative inspiration': 'positive',
    'runway creativity': 'positive', "ocean's freedom": 'positive', 'whispers of the past': 'positive',
    'positivity': 'positive', 'kindness': 'positive', 'friendship': 'positive', 'success': 'positive',
    'exploration': 'positive', 'amazement': 'positive', 'romance': 'positive', 'captivation': 'positive',
    'tranquility': 'positive', 'grandeur': 'positive', 'emotion': 'positive', 'energy': 'positive',
    'celebration': 'positive', 'charm': 'positive', 'ecstasy': 'positive', 'creativity': 'positive',
    'colorful': 'positive', 'hypnotic': 'positive', 'connection': 'positive', 'iconic': 'positive',
    'journey': 'positive', 'engagement': 'positive', 'touched': 'positive', 'suspense': 'positive',
    'triumph': 'positive', 'obstacle': 'positive', 'solace': 'positive', 'renewed effort': 'positive',
    'happy': 'positive',

    'negative': 'negative', 'disappointment': 'negative', 'anger': 'negative', 'fear': 'negative',
    'sadness': 'negative', 'boredom': 'negative', 'disgust': 'negative', 'grief': 'negative',
    'annoyance': 'negative', 'awkwardness': 'negative', 'contempt': 'negative', 'shame': 'negative',
    'loneliness': 'negative', 'distress': 'negative', 'frustration': 'negative', 'guilt': 'negative',
    'discomfort': 'negative', 'tiredness': 'negative', 'surprise (negative)': 'negative',
    'anxiety': 'negative', 'envy': 'negative', 'confusion': 'negative', 'realization': 'negative',
    'melancholy': 'negative', 'nostalgia': 'negative', 'ambivalence': 'negative', 'despair': 'negative',
    'bitterness': 'negative', 'yearning': 'negative', 'fearful': 'negative', 'apprehensive': 'negative',
    'overwhelmed': 'negative', 'jealous': 'negative', 'devastated': 'negative', 'frustrated': 'negative',
    'envious': 'negative', 'dismissive': 'negative', 'heartbreak': 'negative', 'loneliness': 'negative',
    'grief': 'negative', 'despair': 'negative', 'betrayal': 'negative', 'suffering': 'negative',
    'emotionalstorm': 'negative', 'regret': 'negative', 'isolation': 'negative', 'exhaustion': 'negative',
    'sorrow': 'negative', 'darkness': 'negative', 'desperation': 'negative', 'ruins': 'negative',
    'desolation': 'negative', 'loss': 'negative', 'heartache': 'negative', 'solitude': 'negative',
    'miscalculation': 'negative', 'sad': 'negative', 'hate': 'negative', 'bad': 'negative',
    'embarrassed': 'negative', 'mischievous': 'negative', 'bitter': 'negative',

    'neutral': 'neutral', 'concentration': 'neutral', 'surprise': 'neutral', 'acceptance': 'neutral',
    'indifference': 'neutral', 'numbness': 'neutral', 'curiosity': 'neutral', 'reflection': 'neutral',
    'contemplation': 'neutral', 'pensive': 'neutral', 'bittersweet': 'neutral', 'relief': 'neutral',
    'challenge': 'neutral', 'neutral': 'neutral',
    'kind': 'neutral', # Kind can be neutral, e.g. "She is a kind person"
    'love': 'positive' # Re-evaluate love
}

df['sentiment'] = df['sentiment'].map(sentiment_mapping)
df.dropna(subset=['sentiment'], inplace=True)

print("\n--- Simplified Sentiment Categories ---")
print(df['sentiment'].value_counts())

# Data Cleaning Function (Improved for more nuance)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+|\@\S+', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

df['cleaned_text'] = df['text'].apply(preprocess_text)
print("\n--- Text Preprocessing Complete ---")
print(df[['text', 'cleaned_text']].head())

# -----------------------------------------------------------
# 2. Machine Learning Model Training (More Advanced)
# -----------------------------------------------------------
X = df['cleaned_text']
y = df['sentiment']

if y.nunique() <= 1:
    print("\nError: After mapping, there is only one class left. Cannot train a classifier.")
    print("Please check your sentiment_mapping dictionary to ensure it covers all labels.")
    exit()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTraining on {len(X_train)} samples, testing on {len(X_test)} samples.")

# Create the pipeline with a more powerful model
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 3))), # Use up to trigrams
    ('classifier', SVC(kernel='linear', probability=True))
])

# Use GridSearchCV to find the best hyperparameters for the SVM model
# This will take a while, but it will significantly improve accuracy
param_grid = {
    'classifier__C': [0.1, 1, 10],
    'classifier__kernel': ['linear', 'rbf']
}

grid_search = GridSearchCV(pipeline, param_grid, cv=5, verbose=2, n_jobs=-1)
grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_
print(f"\n--- Best Model Parameters ---")
print(grid_search.best_params_)

predictions = best_pipeline.predict(X_test)

print(f"\n--- Model Evaluation ---")
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, predictions))

# -----------------------------------------------------------
# 3. Save the Best Trained Model
# -----------------------------------------------------------
joblib.dump(best_pipeline, 'sentiment_pipeline.joblib')
print("\nBest trained model pipeline saved to sentiment_pipeline.joblib")