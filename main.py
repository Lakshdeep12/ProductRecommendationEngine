from pathlib import Path

from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent

# Load a pre-trained Sentence-BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')
# Load the product data and its precomputed embeddings
df = pd.read_csv(BASE_DIR / 'Model' / 'data.csv')
embeddings = np.load(BASE_DIR / 'Model' / 'product_embeddings.npy')

df['imgs'] = df['imgs'].apply(lambda x: eval(x) if isinstance(x, str) else x)

app = Flask(__name__, template_folder=str(BASE_DIR))

# Function to get recommendations
def recommend_products(query, top_k=10):
    query = query.lower()
    query_embedding = model.encode(query)
    df['similarity'] = cosine_similarity([query_embedding], embeddings).flatten()
    recommendations = df.sort_values(by='similarity', ascending=False).head(top_k)
    return recommendations[['title', 'brand', 'category', 'similarity', 'imgs']]

# Route for the homepage
@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    if request.method == 'POST':
        query = request.form['query']
        recommendations = recommend_products(query).to_dict(orient='records')
    return render_template('index.html', recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)