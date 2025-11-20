# app.py
import streamlit as st
from recommender import MusicRecommender


# 1. Initialize the Recommender Class (Cached to avoid reloading data)
@st.cache_resource
def load_recommender():
    # Make sure the path matches where you put your CSV
    return MusicRecommender('data/dataset.csv')


recommender = load_recommender()

# 2. App Layout
st.set_page_config(page_title="Hybrid Music Recommender", layout="wide")

st.title("🎵 Melodia: Hybrid Music Recommendation System")
st.markdown(
    "Select a song you like, and we'll recommend similar tracks using **Content-Based** (audio features) and **Collaborative** (user patterns) filtering.")

# 3. Sidebar controls
st.sidebar.header("User Preferences")
rec_type = st.sidebar.radio("Recommendation Type", ["Hybrid", "Content-Based Only", "Collaborative Only"])

# 4. Song Selection
# Get a list of song names for the dropdown
song_list = recommender.df['track_name'].unique()
selected_song = st.selectbox("Type or Select a Song:", song_list)

# 5. Generate Recommendations
if st.button("Recommend"):
    with st.spinner('Analyzing audio features and user patterns...'):
        try:
            if rec_type == "Content-Based Only":
                recommendations = recommender.content_based_recommendation(selected_song)
            elif rec_type == "Collaborative Only":
                recommendations = recommender.collaborative_recommendation(selected_song)
            else:
                recommendations = recommender.hybrid_recommendation(selected_song)

            # Display
            if isinstance(recommendations, str):  # Error message
                st.error(recommendations)
            else:
                st.success(f"Because you listened to **{selected_song}**:")

                # Display as a nice table or cards
                for index, row in recommendations.iterrows():
                    st.subheader(f"{index + 1}. {row['track_name']}")
                    st.text(f"Artist: {row['artists']} | Genre: {row['track_genre']}")
                    st.markdown("---")

        except Exception as e:
            st.error(f"An error occurred: {e}")

# 6. Add some visual stats (Optional)
st.sidebar.markdown("---")
st.sidebar.write("Data Statistics:")
st.sidebar.write(f"Total Songs: {len(recommender.df)}")