# -*- coding: utf-8 -*-
"""
Created on Fri Jun 20 15:34:27 2025

@author: divyakatta
"""

import os
import re
import unicodedata
import PyPDF2
from langdetect import detect
from nltk.tokenize import word_tokenize, sent_tokenize
from indicnlp.tokenize import indic_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.validation import check_array
import umap
import warnings
import pandas as pd


warnings.simplefilter("default")

# ------------------ Initialization ------------------
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
folder_path = 'E:\\New folder'

# Load stopwords & lemmatizer
stop_words_en = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

with open("hindi_stopwords.txt", encoding='utf-8') as f:
    stop_words_hi = set(f.read().splitlines())
with open("telugu_stopwords.txt", encoding='utf-8') as f:
    stop_words_te = set(f.read().splitlines())

# Unicode filters
def is_devanagari(word): return all('\u0900' <= char <= '\u097F' for char in word)
def is_telugu(word): return all('\u0C00' <= char <= '\u0C7F' for char in word)

# ------------------ Preprocessing ------------------
def preprocess_text_advanced(text):
    lang = detect(text)
    text = unicodedata.normalize("NFKC", text)

    # Sentence tokenization
    if lang == 'en':
        sentences = sent_tokenize(text)
    else:
        sentences = re.split(r'[।।.?!\n]', text)
        sentences = [s.strip() for s in sentences if s.strip()]

    cleaned_sentences = []
    for sentence in sentences:
        sentence = re.sub(r'[^\w\s]', '', sentence)
        sentence = re.sub(r'\s+', ' ', sentence).strip().lower()

        if lang == 'en':
            words = word_tokenize(sentence)
            words = [lemmatizer.lemmatize(w) for w in words if w.isalpha() and w not in stop_words_en]

        elif lang == 'hi':
            words = indic_tokenize.trivial_tokenize(sentence)
            words = [w for w in words if w.isalpha() and w not in stop_words_hi]

        elif lang == 'te':
            words = indic_tokenize.trivial_tokenize(sentence)
            words = [w for w in words if w.isalpha() and w not in stop_words_te]

        cleaned_sentences.append(' '.join(words))

    return sentences, cleaned_sentences, lang

# ------------------ Document Reading and Preprocessing ------------------
language_groups = {'en': [], 'hi': [], 'te': []}
cleaned_texts_by_file = {}  # <-- global dict for inspection
detected_languages = {}

for filename in os.listdir(folder_path):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(folder_path, filename)
        with open(pdf_path, "rb") as pdf:
            pdf_reader = PyPDF2.PdfReader(pdf)
            full_text = ""
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    full_text += text.replace("\n", " ").strip() + "\n"

        # ------------------ Call advanced preprocesser ------------------
        sentences, cleaned_sentences, lang = preprocess_text_advanced(full_text)

        # Save cleaned vs original into the global dict for Spyder
        cleaned_texts_by_file[filename] = {
            "original_sentences": sentences,
            "cleaned_sentences": cleaned_sentences
        }
        
        # ✅ Normalize filename for consistent matching
        normalized_name = filename.strip().lower()
        detected_languages[normalized_name] = lang


        print(f"Detected language for '{filename}': {lang.upper()}")
        
        # Save cleaned text to file as before
        preprocessed_folder = os.path.join(folder_path, "preprocessed_only")
        os.makedirs(preprocessed_folder, exist_ok=True)
        output_filename = os.path.splitext(filename)[0] + "_preprocessed.txt"
        output_path = os.path.join(preprocessed_folder, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(" ".join(cleaned_sentences))

        if lang in language_groups:
            language_groups[lang].append((filename, " ".join(cleaned_sentences)))
        else:
            language_groups['en'].append((filename, " ".join(cleaned_sentences)))



# ------------------ Ground Truth for Evaluation ------------------

# IMPORTANT: Use lowercase + stripped filenames to ensure matching
ground_truth = {
             'BE (4).pdf': 'hi',
             'c++ (2).pdf': 'te',
             'c++ (3).pdf': 'te',
             'C++ (4).pdf': 'hi',
             'C++ (5).pdf': 'hi',
             'C++.pdf': 'hi',
             'DAA.pdf': 'te',
             'DAA1.pdf': 'te',
             'op  (2).pdf': 'te',
             'op (2).pdf': 'en',
             'op.pdf': 'en',
             'pdsap.pdf': 'en',
             'pdsap2.pdf': 'en',
             'pdsap3.pdf': 'en',
             'pdsap4.pdf': 'hi'
}
# Print total documents processed
total_docs = sum(len(docs) for docs in language_groups.values())
print(f"\n📄 Total number of documents processed: {total_docs}")

# Print detected languages with counts
print("\n📊 Detected Language Counts:")
for lang, docs in language_groups.items():
    print(f"- {lang.upper()}: {len(docs)} documents")

# ------------------ Language Detection Evaluation Summary ------------------
print("\n--- Evaluating Language Detection ---")

# Ground truth already defined earlier

# Normalize detected filenames for comparison
normalized_detected_languages = {
    fname.strip().lower(): lang for fname, lang in detected_languages.items()
}

y_true = []
y_pred = []
missing = []

for fname, true_lang in ground_truth.items():
    normalized_fname = fname.strip().lower()
    predicted = normalized_detected_languages.get(normalized_fname)
    if predicted:
        y_true.append(true_lang)
        y_pred.append(predicted)
    else:
        missing.append(fname)

total = len(y_true)
correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)

if total > 0:
    accuracy = (correct / total) * 100
    print(f"\n✅ Language Detection Accuracy: {correct}/{total} = {accuracy:.2f}%")
else:
    print("\n⚠️ No matching files found between ground truth and detected results.")

# Print missing matches (if any)
if missing:
    print("\n⚠️ Missing files in detected output (check names):")
    for m in missing:
        print(f"- {m}")

# Print Confusion Matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

if total > 0:
    labels = ['en', 'hi', 'te']
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    plt.figure(figsize=(8, 6))
    disp.plot(cmap='Blues', values_format='d')
    plt.title("Confusion Matrix: Language Detection")
    plt.tight_layout()
    plt.show()

# Print Classification Report
from sklearn.metrics import classification_report

print("\n--- Classification Report: Language Detection ---")
print(classification_report(y_true, y_pred, target_names=['English', 'Hindi', 'Telugu']))



# ------------------ Clustering ------------------
def cluster_documents_hierarchical(documents, num_clusters=3):
    embeddings = model.encode(documents)
    embeddings = check_array(embeddings, force_all_finite=True)
    clustering = AgglomerativeClustering(n_clusters=num_clusters, metric='cosine', linkage='average')
    cluster_labels = clustering.fit_predict(embeddings)
    silhouette_avg = silhouette_score(embeddings, cluster_labels, metric='cosine')
    print(f"Silhouette Score for {num_clusters} clusters: {silhouette_avg}")
    return cluster_labels, embeddings



def perform_clustering(language_groups, num_clusters=3):
    for lang, docs in language_groups.items():
        print(f"\nClustering documents in {lang.upper()}...")
        if not docs:
            continue
        doc_texts = [doc[1] for doc in docs]
        filenames = [doc[0] for doc in docs]
        cluster_labels, embeddings = cluster_documents_hierarchical(doc_texts, num_clusters)
        clustered_docs = {i: [] for i in range(num_clusters)}
        for idx, label in enumerate(cluster_labels):
            clustered_docs[label].append(filenames[idx])
        for cluster_num, files in clustered_docs.items():
            print(f"\nCluster {cluster_num}:")
            for f in files:
                print(f"- {f}")
        visualize_combined_umap_heatmap(embeddings, cluster_labels, filenames)


def visualize_combined_umap_heatmap(embeddings, cluster_labels, filenames):
    n_neighbors_value = min(15, len(embeddings)-1)
    umap_model = umap.UMAP(n_neighbors=n_neighbors_value, n_components=2)
    umap_components = umap_model.fit_transform(embeddings)

    # Create UMAP DataFrame
    umap_df = pd.DataFrame(umap_components, columns=["UMAP_1", "UMAP_2"], index=filenames)
    umap_df["Cluster"] = cluster_labels

    # Print UMAP coordinates with cluster labels
    print("\n--- UMAP Coordinates with Clusters ---")
    for filename, row in umap_df.iterrows():
        print(f"{filename}: UMAP_1 = {row['UMAP_1']:.4f}, UMAP_2 = {row['UMAP_2']:.4f}, Cluster = {row['Cluster']}")

    # Save to CSV (optional)
    #umap_df.to_csv("umap_coordinates.csv", encoding="utf-8")

    # Cosine similarity matrix
    sim_df = pd.DataFrame(cosine_similarity(embeddings), index=filenames, columns=filenames)

    # Print cosine similarity matrix
    print("\n--- Cosine Similarity Matrix ---")
    print(sim_df.round(4))

    # Save to CSV (optional)
    #sim_df.to_csv("cosine_similarity_matrix.csv", encoding="utf-8")

    # Plotting
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    axs[0].scatter(umap_components[:, 0], umap_components[:, 1], c=cluster_labels, cmap='viridis')
    for i, filename in enumerate(filenames):
        axs[0].text(umap_components[i, 0], umap_components[i, 1], filename, fontsize=8)
    axs[0].set_title("UMAP Clustering")

    sns.heatmap(sim_df, cmap='coolwarm', xticklabels=True, yticklabels=True, ax=axs[1], annot=True, fmt=".2f")
    axs[1].set_title("Cosine Similarity Heatmap")

    plt.tight_layout()
    plt.show()

    
    
  # ------------------ Semantic Search Input ------------------  

def search_documents_semantic(
    query: str,
    language: str,
    language_groups: dict,
    model: SentenceTransformer,
    top_n: int = 5
):

    # Encode the query into a dense vector
    query_embedding = model.encode([query])[0]

    # Determine which language groups to search
    languages_to_search = (
        [language] if language != 'all' and language in language_groups
        else language_groups.keys()
    )

    results = []
    # Iterate over the selected language groups
    for lang in languages_to_search:
        if not language_groups[lang]:
            continue

        # Get filenames and texts
        filenames = [doc[0] for doc in language_groups[lang]]
        docs = [doc[1] for doc in language_groups[lang]]

        # Encode the document texts into vectors
        doc_embeddings = model.encode(docs)

        # Compute cosine similarity between query and all docs
        scores = cosine_similarity([query_embedding], doc_embeddings)[0]

        # Get the top indices
        top_indices = scores.argsort()[-top_n:][::-1]

        # Append results
        for i in top_indices:
            results.append((filenames[i], lang, scores[i]))

    # Sort results across all languages
    results.sort(key=lambda x: x[2], reverse=True)

    return results[:top_n]


# ------------------ Run Pipeline ------------------

# Run clustering
perform_clustering(language_groups, num_clusters=3)

# Get the search query and language
query = input("\nEnter your search query: ").strip()
selected_language = input("Enter the language (en/hi/te or 'all'): ").strip().lower()

# Use semantic search

top_docs = search_documents_semantic(
    query=query,
    language=selected_language,
    language_groups=language_groups,
    model=model,
    top_n=3
)

# Set a threshold for relevance (tune this)
similarity_threshold = 0.3

# Filter out documents below threshold
filtered_docs = [doc for doc in top_docs if doc[2] >= similarity_threshold]

# Display the results
print(f"\nTop {len(filtered_docs)} documents for '{query}' in '{selected_language.upper()}':")
if filtered_docs:
    for doc, lang, score in filtered_docs:
        print(f"- {doc} (Language: {lang.upper()}, Similarity: {score:.4f})")
else:
    print("No relevant documents found.")






