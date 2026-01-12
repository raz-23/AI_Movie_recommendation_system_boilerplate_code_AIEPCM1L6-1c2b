import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from colorama import init, Fore
import time
import sys

# Initialize colorama
init(autoreset=True)

# -------------------------------
# LOAD DATA
# -------------------------------
def load_data(file_path='imdb_top_1000.csv'):
    try:
        df = pd.read_csv(file_path)
        df['combined_features'] = df['Genre'].fillna('') + ' ' + df['Overview'].fillna('')
        return df
    except FileNotFoundError:
        print(Fore.RED + f"Error: File '{file_path}' not found.")
        exit()

movies_df = load_data()

# -------------------------------
# VECTORIZE DATA
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movies_df['combined_features'])
similarity = cosine_similarity(tfidf_matrix)

# -------------------------------
# LIST GENRES
# -------------------------------
def list_genres():
    genres = set()
    for g in movies_df['Genre'].dropna():
        for genre in g.split(','):
            genres.add(genre.strip())
    return sorted(genres)

# -------------------------------
# RECOMMEND MOVIES
# -------------------------------
def recommend_movies(genre, mood, min_rating=7.0):
    recommendations = []

    for index, row in movies_df.iterrows():
        if genre.lower() in str(row['Genre']).lower() and row['IMDB_Rating'] >= min_rating:
            recommendations.append(row)

    if not recommendations:
        return []

    return recommendations[:5]

# -------------------------------
# DISPLAY MOVIES
# -------------------------------
def display_movies(movies, mood):
    if not movies:
        print(Fore.RED + "No movies found 😞")
        return

    print(Fore.GREEN + "\nRecommended Movies 🍿🎥\n")
    for movie in movies:
        print(Fore.CYAN + f"🎬 {movie['Series_Title']}")
        print(Fore.YELLOW + f"⭐ Rating: {movie['IMDB_Rating']}")
        print(Fore.WHITE + f"📖 {movie['Overview'][:100]}...\n")

# -------------------------------
# SMALL LOADING ANIMATION
# -------------------------------
def loading(text):
    print(Fore.MAGENTA + text, end="")
    for _ in range(3):
        time.sleep(0.5)
        print(".", end="")
        sys.stdout.flush()
    print()

# -------------------------------
# AI RECOMMENDATION FLOW
# -------------------------------
def ai_recommend():
    print(Fore.CYAN + "🎥 Welcome to AI Movie Recommender!\n")

    print("Available Genres:")
    print(", ".join(list_genres()))

    genre = input(Fore.YELLOW + "\nEnter a genre: ").strip()
    mood_text = input(Fore.YELLOW + "How are you feeling today? 😊😞😐 : ")

    # Mood sentiment analysis
    polarity = TextBlob(mood_text).sentiment.polarity
    mood = "happy" if polarity > 0 else "sad" if polarity < 0 else "neutral"

    loading("Analyzing your mood")
    loading("Finding best movies")

    movies = recommend_movies(genre, mood)
    display_movies(movies, mood)

# -------------------------------
# MAIN PROGRAM
# -------------------------------
if __name__ == "__main__":
    ai_recommend()
