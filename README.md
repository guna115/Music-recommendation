# 🎵 Hybrid Music Recommendation System

A machine learning application built with **Streamlit** and **Python** that recommends music using a Hybrid approach. It combines **Content-Based Filtering** (analyzing audio features like tempo, energy, danceability) and **Collaborative Filtering** (analyzing user listening patterns).

## 🚀 Features
* **Hybrid Engine:** Combines two powerful recommendation strategies for better accuracy.
* **Content-Based:** Recommends songs that "sound similar" using Cosine Similarity on audio features.
* **Collaborative Filtering:** Recommends songs based on simulated user interaction patterns (Item-Item filtering).
* **Interactive UI:** Clean and simple interface built with Streamlit.

## 🛠️ Tech Stack
* **Python 3.x**
* **Streamlit** (Frontend)
* **Pandas & NumPy** (Data Manipulation)
* **Scikit-Learn** (Similarity Mathematics)

## 📂 Project Structure
```text
MusicRecommender/
├── data/                  # Folder for the dataset (not included in repo)
├── app.py                 # Main Streamlit application
├── recommender.py         # Logic for Content, Collaborative, and Hybrid engines
├── requirements.txt       # List of dependencies
└── README.md              # Project documentation

# -------------------------------------------
# 1️⃣ Clone the Repository
# -------------------------------------------
git clone https://github.com/YOUR_USERNAME/music-recommender.git
cd music-recommender


# -------------------------------------------
# 2️⃣ Create Virtual Environment (Windows)
# -------------------------------------------
python -m venv .venv
.\.venv\Scripts\activate


# -------------------------------------------
# 3️⃣ Install Required Libraries
# -------------------------------------------
pip install -r requirements.txt


# -------------------------------------------
# 4️⃣ Add Dataset Manually
# -------------------------------------------
# (Dataset not included in the repository)

# Step 1: Download Spotify Tracks Dataset from Kaggle
# Step 2: Unzip the file
# Step 3: Rename the file as: dataset.csv
# Step 4: Place it inside the /data folder

# Folder structure must look like:
# MusicRecommender/
# ├── data/
# │   └── dataset.csv
# ├── app.py
# ├── recommender.py
# ├── requirements.txt
# └── README.md


# -------------------------------------------
# 5️⃣ Run the Streamlit Application
# -------------------------------------------
streamlit run app.py

# After running, open:
# http://localhost:8501

