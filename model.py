import pandas as pd
import ast
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Step 1: Loading data...")
movies  = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')
print("CSV files loaded!")

print("Step 2: Merging...")
movies = movies.merge(credits, on='title')

print("Step 3: Selecting columns...")
movies = movies[['movie_id','title','overview',
                 'genres','keywords','cast','crew']]
movies.dropna(inplace=True)

print("Step 4: Processing features...")

def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

def convert_cast(text):
    return [i['name'] for i in ast.literal_eval(text)][:3]

def fetch_director(text):
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            return [i['name']]
    return []

movies['genres']   = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast']     = movies['cast'].apply(convert_cast)
movies['crew']     = movies['crew'].apply(fetch_director)
movies['overview'] = movies['overview'].apply(lambda x: x.split())

for col in ['genres','keywords','cast','crew']:
    movies[col] = movies[col].apply(
        lambda x: [i.replace(" ","") for i in x])

print("Step 5: Building tags...")
movies['tags'] = (movies['overview'] + movies['genres'] +
                  movies['keywords'] + movies['cast'] +
                  movies['crew'])

new_df = movies[['movie_id','title','tags']].copy()
new_df['tags'] = new_df['tags'].apply(
    lambda x: " ".join(x).lower())

print("Step 6: Vectorizing...")
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

print("Step 7: Computing similarity...")
similarity = cosine_similarity(vectors)

print("Step 8: Saving pickle files...")
pickle.dump(new_df,     open('movies.pkl','wb'))
pickle.dump(similarity, open('similarity.pkl','wb'))

print("✅ Model built and saved successfully!")