import streamlit as st
import pickle

# Load saved model files
movies_df  = pickle.load(open('movies.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

movie_list = movies_df['title'].values

# Recommendation Logic
def recommend(movie):
    idx    = movies_df[movies_df['title'] == movie].index[0]
    scores = sorted(enumerate(similarity[idx]),
                    key=lambda x: x[1], reverse=True)[1:6]
    names = []
    for i, score in scores:
        names.append((movies_df.iloc[i].title, round(score * 100, 2)))
    return names

# Streamlit UI
st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommendation System")
st.markdown("Select a movie and get **5 similar recommendations** instantly!")

selected = st.selectbox("🔍 Choose a Movie", movie_list)

if st.button("🎯 Show Recommendations"):
    results = recommend(selected)
    st.subheader("🍿 Top 5 Recommended Movies:")
    cols = st.columns(5)
    for col, (name, score) in zip(cols, results):
        with col:
            st.markdown(f"""
            <div style='background-color:#1a1a2e; padding:20px; 
                        border-radius:10px; text-align:center;'>
                <h1 style='font-size:40px'>🎬</h1>
                <p style='color:white; font-weight:bold'>{name}</p>
                <p style='color:#00d4ff'>🎯 Match: {score}%</p>
            </div>
            """, unsafe_allow_html=True)