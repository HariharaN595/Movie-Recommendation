# app.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import TruncatedSVD
from textblob import TextBlob

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("../dataset/movie_recommendation_final_realistic.csv")  # Your Excel/CSV file

print("Dataset Preview:")
print(df.head())

# -----------------------------
# 2. Preprocessing
# -----------------------------
# Fill missing numeric values
numeric_cols = ['age', 'rating', 'watch_time_minutes', 'movie_duration_minutes']
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Convert timestamp to numeric for modeling
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df['timestamp_numeric'] = df['timestamp'].astype('int64') // 10**9  # Unix time in seconds
df['timestamp_numeric'] = df['timestamp_numeric'].fillna(df['timestamp_numeric'].mean())

# -----------------------------
# 3. Standardize / Normalize numeric features
# -----------------------------
num_features = ['age', 'rating', 'watch_time_minutes', 'movie_duration_minutes', 'timestamp_numeric']
scaler = StandardScaler()
df[num_features] = scaler.fit_transform(df[num_features])

# -----------------------------
# 4. Compute SVD for latent factors
# -----------------------------
# Pivot to create user-movie matrix
user_movie_matrix = df.pivot_table(index='user_id', columns='movie', values='rating', fill_value=0)

# Apply Truncated SVD
svd = TruncatedSVD(n_components=20, random_state=42)
latent_matrix = svd.fit_transform(user_movie_matrix)

# Predicted ratings
predicted_ratings = np.dot(latent_matrix, svd.components_)
predicted_ratings_df = pd.DataFrame(predicted_ratings, index=user_movie_matrix.index, columns=user_movie_matrix.columns)

# -----------------------------
# 5. Generate top-K recommendations per user
# -----------------------------
top_k = 10
recommendations_list = []

for user in predicted_ratings_df.index:
    user_pred = predicted_ratings_df.loc[user]
    top_movies = user_pred.sort_values(ascending=False).head(top_k)
    
    for movie in top_movies.index:
        movie_row = df[df['movie'] == movie].iloc[0]
        recommendations_list.append({
            'user_id': user,
            'movie': movie,
            'predicted_rating': user_pred[movie],
            'cast': movie_row['cast'],
            'crew': movie_row['crew'],
            'user_review': movie_row.get('user_review', '')
        })

top_movie_details = pd.DataFrame(recommendations_list)

# -----------------------------
# 6. Top-K WITHOUT sentiment
# -----------------------------
top_movies_no_sentiment = top_movie_details.sort_values(
    by='predicted_rating', ascending=False
).head(top_k)

print("\nTop Recommended Movies WITHOUT Sentiment Analysis:")
for i, row in enumerate(top_movies_no_sentiment.itertuples(index=False), 1):
    print(f"{i}. {row.movie} | Cast: {row.cast} | Crew: {row.crew} | Predicted Rating: {row.predicted_rating:.2f}")

# -----------------------------
# 7. Compute sentiment score
# -----------------------------
def get_sentiment(text):
    if pd.isna(text) or text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity  # -1 to 1

top_movie_details['review_sentiment'] = top_movie_details['user_review'].apply(get_sentiment)

# -----------------------------
# 8. Top-K WITH sentiment (weighted score)
# -----------------------------
# Weighted score: 70% predicted rating + 30% sentiment
top_movie_details['combined_score'] = top_movie_details['predicted_rating'] * 0.7 + top_movie_details['review_sentiment'] * 0.3
top_movies_with_sentiment = top_movie_details.sort_values(
    by='combined_score', ascending=False
).head(top_k)

print("\nTop Recommended Movies WITH Sentiment Analysis:")
for i, row in enumerate(top_movies_with_sentiment.itertuples(index=False), 1):
    print(f"{i}. {row.movie} | Cast: {row.cast} | Crew: {row.crew} | Combined Score: {row.combined_score:.2f}")
