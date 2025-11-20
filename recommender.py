import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class MusicRecommender:
    def __init__(self, data_path):
        """
        Initialize the recommender: Load data and simulate user interactions.
        """
        # 1. Load Data
        self.df = pd.read_csv(data_path)

        # 2. Data Cleaning
        # Drop duplicates and handle missing values
        self.df = self.df.drop_duplicates(subset=['track_name', 'artists'])
        self.df = self.df.dropna().reset_index(drop=True)

        # Limit dataset size for faster processing in this demo (optional)
        # self.df = self.df.head(10000)

        # 3. Generate Simulated User Data (for Collaborative Filtering)
        # In a real app, you would load this from a database
        self.user_matrix = self._simulate_user_data()

    def _simulate_user_data(self):
        """
        Creates a fake matrix of Users vs Songs with random ratings (1-5).
        This acts as our 'Collaborative' dataset.
        """
        n_users = 100  # Simulate 100 users
        n_songs = min(len(self.df), 2000)  # Use subset of songs for speed

        # Create a random matrix (most will be 0, meaning unrated)
        # We only simulate ratings for the first n_songs
        matrix_data = np.random.choice([0, 1, 2, 3, 4, 5],
                                       size=(n_users, n_songs),
                                       p=[0.9, 0.02, 0.02, 0.02, 0.02, 0.02])

        return pd.DataFrame(matrix_data, columns=self.df['track_id'].head(n_songs))

    # ==========================================
    # 1. CONTENT-BASED FILTERING (Audio Features)
    # ==========================================
    def content_based_recommendation(self, song_name, top_n=5):
        # Check if song exists
        if song_name not in self.df['track_name'].values:
            return None

        # Get the index of the song
        song_idx = self.df[self.df['track_name'] == song_name].index[0]

        # Select audio features for comparison
        features = ['danceability', 'energy', 'valence', 'tempo', 'acousticness']

        # Calculate Cosine Similarity
        feature_matrix = self.df[features].values

        # Note: Computing similarity for the WHOLE matrix is heavy.
        # Here we just compute it between the target song and all others.
        target_song_features = feature_matrix[song_idx].reshape(1, -1)
        similarity_scores = cosine_similarity(target_song_features, feature_matrix)

        # Get top N similar songs
        # flatten() converts [[...]] to [...]
        scores = list(enumerate(similarity_scores[0]))
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

        # Get indices (skip the first one because it's the song itself)
        top_indices = [i[0] for i in sorted_scores[1:top_n + 1]]

        return self.df.iloc[top_indices][['track_name', 'artists', 'track_genre']]

    # ==========================================
    # 2. COLLABORATIVE FILTERING (User Patterns)
    # ==========================================
    def collaborative_recommendation(self, song_name, top_n=5):
        # Find song ID
        try:
            song_id = self.df[self.df['track_name'] == song_name]['track_id'].values[0]
        except IndexError:
            return None

        # Check if this song is in our simulated user matrix
        if song_id not in self.user_matrix.columns:
            return pd.DataFrame(columns=['track_name', 'artists', 'track_genre'])  # Return empty if no user data

        # Item-Item Collaborative Filtering using Correlation
        song_ratings = self.user_matrix[song_id]

        # Correlate with other songs in the matrix
        similar_songs = self.user_matrix.corrwith(song_ratings)

        # Sort by correlation score
        corr_df = pd.DataFrame(similar_songs, columns=['Correlation'])
        corr_df.dropna(inplace=True)
        corr_df = corr_df.sort_values(by='Correlation', ascending=False).head(top_n + 1)

        # Map back to song names
        # We assume the index of corr_df is the track_id
        recommended_ids = corr_df.index.tolist()

        # Filter out the original song
        if song_id in recommended_ids:
            recommended_ids.remove(song_id)

        return self.df[self.df['track_id'].isin(recommended_ids)][['track_name', 'artists', 'track_genre']]

    # ==========================================
    # 3. HYBRID ENGINE (Combining Both)
    # ==========================================
    def hybrid_recommendation(self, song_name, top_n=5):
        content_recs = self.content_based_recommendation(song_name, top_n=top_n)
        collab_recs = self.collaborative_recommendation(song_name, top_n=top_n)

        # Handle cases where one might fail
        if content_recs is None:
            return None

        if collab_recs is None or collab_recs.empty:
            return content_recs  # Fallback to content-only

        # Combine and remove duplicates
        combined = pd.concat([content_recs, collab_recs])
        return combined.drop_duplicates(subset=['track_name']).head(top_n)