import streamlit as st 
import pandas as pd 
import os 

from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem.porter import PorterStemmer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import os


@st.cache_resource
def load_embedding_model():
    """Load and cache the SentenceTransformer model (heavy resource)."""
    return SentenceTransformer('all-MiniLM-L6-v2')

def load_stemmer(): 
    return PorterStemmer()

@st.cache_data
def compute_embeddings(product, _model):
    """Compute sentence embeddings and similarity matrix."""
    sentence_vectors = _model.encode(product['Product Name'].tolist())
    similarity = cosine_similarity(sentence_vectors)
    return sentence_vectors, similarity

@st.cache_data
def compute_tfidf_similarity(product):
    """Compute TF-IDF vectors and similarity."""
    tfidf = TfidfVectorizer(max_features=500, stop_words='english')
    tfidf_vectors = tfidf.fit_transform(product['Product Name']).toarray()
    tfidf_similarity = cosine_similarity(tfidf_vectors)
    return tfidf_similarity, tfidf_vectors, tfidf, []

@st.cache_data
def compute_bow_similarity(product):
    """Compute Bag-of-Words vectors and similarity."""
    product['Original Name'] = product['Product Name']
    product['Product Name'] = product['Product Name'].apply(stem)
    cv = CountVectorizer(max_features=500, stop_words='english')
    vectors = cv.fit_transform(product['Product Name']).toarray()
    similarity = cosine_similarity(vectors)
    return similarity, vectors, cv, product 

@st.cache_data
def read_sales_data():
    """Read and combine sales parquet files."""
    base_directory = 'salesPartition'
    target_dirs = ['2019', '2020', '2021', '2022', '2023'] 
    parquet_files = []
    for root, dirs, files in os.walk(base_directory):
        dirs[:] = [d for d in dirs if d in target_dirs]
        for file in files:
            if file.endswith(".parquet"):
                parquet_files.append(os.path.join(root, file))

    salesData = [pd.read_parquet(fp, engine="fastparquet") for fp in parquet_files]
    salesData_final = pd.concat(salesData, ignore_index=True)
    salesData_final.columns = salesData_final.columns.str.lower()
    return salesData_final

@st.cache_data
def get_unique_values(df):
    """Extract unique values for each string column."""
    unique_values_dict = {}
    for col in df.select_dtypes(include='object'):
        unique_values_dict[col] = {
            'count': df[col].nunique(),
            'values': df[col].unique().tolist()
        }
    return unique_values_dict

@st.cache_data
def filter_unique_products(unique_values_dict):
    """Get first 10K cleaned product names."""
    product = pd.DataFrame(unique_values_dict['productdescription']['values'], columns=['Product Name'])
    product = product.iloc[:10000]
    product['Product Name'] = product['Product Name'].str.lower()
    # Preserve original display name for all recommenders
    product['Original Name'] = product['Product Name']
    return product


# recommendation functions 
def recommend_cv(user_input, product_df, cv, vectors, similarity, num_results=5):
    stemmed_input = stem(user_input.lower())
    matching_products = product_df[product_df['Product Name'] == stemmed_input]
    
    if len(matching_products) > 0:
        product_index = matching_products.index[0]
        print(f"[CV] Found exact match: {product_df.iloc[product_index]['Original Name']}")
        # Exact match, define top similarity as 1.0
        top_sim = 1.0
    else:
        print(f"[CV] No exact match found for '{user_input}'. Searching using semantic similarity...")
        
        user_vector = cv.transform([stemmed_input]).toarray()
        input_similarities = cosine_similarity(user_vector, vectors)[0]
        
        best_similarity = max(input_similarities)
        
        if best_similarity > 0.1:
            product_list = sorted(list(enumerate(input_similarities)), reverse=True, key=lambda x: x[1])[:num_results]
            
            print(f"\n[CV] Top {num_results} recommended products based on semantic similarity:")
            recommendations = []
            for i in product_list:
                product_name = product_df.iloc[i[0]]['Original Name']
                print(f"- {product_name} (similarity: {i[1]:.3f})")
                recommendations.append(product_name)
            return recommendations, float(best_similarity)
        else:
            print(f"[CV] Low semantic similarity. Using fuzzy text matching as final fallback...")
            
            all_product_names = product_df['Product Name'].tolist()
            close_matches = get_close_matches(stemmed_input, all_product_names, n=num_results, cutoff=0.1)
            
            if close_matches:
                print(f"\n[CV] Top {len(close_matches)} products based on text similarity:")
                recommendations = []
                for match in close_matches:
                    idx = product_df[product_df['Product Name'] == match].index[0]
                    product_name = product_df.iloc[idx]['Original Name']
                    print(f"- {product_name}")
                    recommendations.append(product_name)
                return recommendations, 0.0
            else:
                print(f"[CV] No similar products found for '{user_input}'.")
                return [], 0.0
    
    distances = similarity[product_index]
    product_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:num_results+1]
    
    print(f"\n[CV] Top {num_results} recommended products:")
    recommendations = []
    for i in product_list:
        product_name = product_df.iloc[i[0]]['Original Name']
        print(f"- {product_name}")
        recommendations.append(product_name)
    
    return recommendations, float(top_sim)

def recommend_tfidf(user_input, product_df, tfidf, tfidf_vectors, tfidf_similarity, num_results=5):
    # For TF-IDF, match on lowercased tokens without stemming (to align with fitted vocabulary)
    query_input = user_input.lower()
    matching_products = product_df[product_df['Product Name'] == query_input]
    
    if len(matching_products) > 0:
        product_index = matching_products.index[0]
        print(f"[TF-IDF] Found exact match: {product_df.iloc[product_index]['Original Name']}")
        top_sim = 1.0
    else:
        print(f"[TF-IDF] No exact match found for '{user_input}'. Searching using semantic similarity...")
        
        user_vector = tfidf.transform([query_input]).toarray()
        input_similarities = cosine_similarity(user_vector, tfidf_vectors)[0]
        
        best_similarity = max(input_similarities)
        
        if best_similarity > 0.1:
            product_list = sorted(list(enumerate(input_similarities)), reverse=True, key=lambda x: x[1])[:num_results]
            
            print(f"\n[TF-IDF] Top {num_results} recommended products based on semantic similarity:")
            recommendations = []
            for i in product_list:
                product_name = product_df.iloc[i[0]]['Original Name']
                print(f"- {product_name} (similarity: {i[1]:.3f})")
                recommendations.append(product_name)
            return recommendations, float(best_similarity)
        else:
            print(f"[TF-IDF] Low semantic similarity. Using fuzzy text matching as final fallback...")
            
            all_product_names = product_df['Product Name'].tolist()
            close_matches = get_close_matches(query_input, all_product_names, n=num_results, cutoff=0.1)
            
            if close_matches:
                print(f"\n[TF-IDF] Top {len(close_matches)} products based on text similarity:")
                recommendations = []
                for match in close_matches:
                    idx = product_df[product_df['Product Name'] == match].index[0]
                    product_name = product_df.iloc[idx]['Original Name']
                    print(f"- {product_name}")
                    recommendations.append(product_name)
                return recommendations, 0.0
            else:
                print(f"[TF-IDF] No similar products found for '{user_input}'.")
                return [], 0.0
    
    distances = tfidf_similarity[product_index]
    product_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:num_results+1]
    
    print(f"\n[TF-IDF] Top {num_results} recommended products:")
    recommendations = []
    for i in product_list:
        product_name = product_df.iloc[i[0]]['Original Name']
        print(f"- {product_name}")
        recommendations.append(product_name)
    
    return recommendations, float(top_sim)

def recommend_embeddings(user_input, product_df, embedding_model, sentence_vectors, sentence_similarity, num_results=5):
    # For embeddings, also use lowercased input without stemming to keep original tokens
    query_input = user_input.lower()
    matching_products = product_df[product_df['Product Name'] == query_input]
    
    if len(matching_products) > 0:
        product_index = matching_products.index[0]
        print(f"[Embeddings] Found exact match: {product_df.iloc[product_index]['Original Name']}")
        top_sim = 1.0
    else:
        print(f"[Embeddings] No exact match found for '{user_input}'. Searching using semantic similarity...")
        
        user_vector = embedding_model.encode([query_input])
        input_similarities = cosine_similarity(user_vector, sentence_vectors)[0]
        
        best_similarity = max(input_similarities)
        
        if best_similarity > 0.2:
            product_list = sorted(list(enumerate(input_similarities)), reverse=True, key=lambda x: x[1])[:num_results]
            
            print(f"\n[Embeddings] Top {num_results} recommended products based on semantic similarity:")
            recommendations = []
            for i in product_list:
                product_name = product_df.iloc[i[0]]['Original Name']
                print(f"- {product_name} (similarity: {i[1]:.3f})")
                recommendations.append(product_name)
            return recommendations, float(best_similarity)
        else:
            # Final fallback: Use difflib for fuzzy matching
            print(f"[Embeddings] Low semantic similarity. Using fuzzy text matching as final fallback...")
            
            all_product_names = product_df['Product Name'].tolist()
            close_matches = get_close_matches(query_input, all_product_names, n=num_results, cutoff=0.1)
            
            if close_matches:
                print(f"\n[Embeddings] Top {len(close_matches)} products based on text similarity:")
                recommendations = []
                for match in close_matches:
                    idx = product_df[product_df['Product Name'] == match].index[0]
                    product_name = product_df.iloc[idx]['Original Name']
                    print(f"- {product_name}")
                    recommendations.append(product_name)
                return recommendations, 0.0
            else:
                print(f"[Embeddings] No similar products found for '{user_input}'.")
                return [], 0.0
    
    distances = sentence_similarity[product_index]
    product_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:num_results+1]
    
    print(f"\n[Embeddings] Top {num_results} recommended products:")
    recommendations = []
    for i in product_list:
        product_name = product_df.iloc[i[0]]['Original Name']
        print(f"- {product_name}")
        recommendations.append(product_name)
    
    return recommendations, float(top_sim)

def stem(text):
    ps = load_stemmer()
    y = []
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)


# ---- Streamlit App ----
st.set_page_config(page_title="Product Recommender", layout="wide")

st.title("🔍 Product Recommendation System")

# Sidebar Inputs
st.sidebar.header("User Input")
user_input = st.sidebar.text_input("Search for a product:", "heat pump")
num_results = st.sidebar.slider("Number of Recommendations", 1, 20, 10)
recommender_type = st.sidebar.selectbox(
    "Select Recommender Type",
    ["CountVectorizer", "TF-IDF", "Embeddings", "All"]
)

# Cache data loading and model initialization
@st.cache_data
def load_data():
    salesData_final = read_sales_data()
    unique_values_dict = get_unique_values(salesData_final)
    product = filter_unique_products(unique_values_dict)
    return product

@st.cache_resource
def load_models_and_features(product):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    sentence_vectors, sentence_similarity = compute_embeddings(product, model)
    cv_similarity, cv_vectors, cv, product_cv = compute_bow_similarity(product)
    tf_similarity, tf_vectors, tfidf, product_tf = compute_tfidf_similarity(product)
    return {
        "model": model,
        "sentence_vectors": sentence_vectors,
        "sentence_similarity": sentence_similarity,
        "cv": cv,
        "cv_vectors": cv_vectors,
        "cv_similarity": cv_similarity,
        "product_cv": product_cv,
        "tfidf": tfidf,
        "tf_vectors": tf_vectors,
        "tf_similarity": tf_similarity,
        "product_tf": product_tf,
    }

# Load data and models
with st.spinner("Loading data and models..."):
    product = load_data()
    models = load_models_and_features(product)

st.success("Models and data loaded successfully!")

# Run recommender
if st.sidebar.button("Get Recommendations"):
    st.subheader(f"Recommendations for: **{user_input}**")
    if recommender_type == "All":
        col1, col2, col3 = st.columns(3)
        table_height = 320

        with col1:
            cv_recs, cv_top = recommend_cv(
                user_input,
                models["product_cv"],
                models["cv"],
                models["cv_vectors"],
                models["cv_similarity"],
                num_results=num_results
            )
            st.write("### 🧮 CountVectorizer")
            st.metric("Top similarity", f"{cv_top:.3f}")
            st.dataframe(pd.DataFrame(cv_recs, columns=["Recommendation"]), height=table_height)

        with col2:
            tf_recs, tf_top = recommend_tfidf(
                user_input,
                product,
                models["tfidf"],
                models["tf_vectors"],
                models["tf_similarity"],
                num_results=num_results
            )
            st.write("### 📊 TF-IDF")
            st.metric("Top similarity", f"{tf_top:.3f}")
            st.dataframe(pd.DataFrame(tf_recs, columns=["Recommendation"]), height=table_height)

        with col3:
            em_recs, em_top = recommend_embeddings(
                user_input,
                product,
                models["model"],
                models["sentence_vectors"],
                models["sentence_similarity"],
                num_results=num_results
            )
            st.write("### 🤖 Embeddings")
            st.metric("Top similarity", f"{em_top:.3f}")
            st.dataframe(pd.DataFrame(em_recs, columns=["Recommendation"]), height=table_height)
    else:
        if recommender_type == "CountVectorizer":
            cv_recs, cv_top = recommend_cv(
                user_input,
                models["product_cv"],
                models["cv"],
                models["cv_vectors"],
                models["cv_similarity"],
                num_results=num_results
            )
            st.write("### 🧮 CountVectorizer Recommendations")
            st.metric("Top similarity", f"{cv_top:.3f}")
            st.dataframe(pd.DataFrame(cv_recs, columns=["Recommendation"]))

        if recommender_type == "TF-IDF":
            tf_recs, tf_top = recommend_tfidf(
                user_input,
                product,
                models["tfidf"],
                models["tf_vectors"],
                models["tf_similarity"],
                num_results=num_results
            )
            st.write("### 📊 TF-IDF Recommendations")
            st.metric("Top similarity", f"{tf_top:.3f}")
            st.dataframe(pd.DataFrame(tf_recs, columns=["Recommendation"]))

        if recommender_type == "Embeddings":
            em_recs, em_top = recommend_embeddings(
                user_input,
                product,
                models["model"],
                models["sentence_vectors"],
                models["sentence_similarity"],
                num_results=num_results
            )
            st.write("### 🤖 Embedding-based Recommendations")
            st.metric("Top similarity", f"{em_top:.3f}")
            st.dataframe(pd.DataFrame(em_recs, columns=["Recommendation"]))
