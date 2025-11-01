# Multilingual_Text_Documents
This Python project implements an advanced pipeline for processing and analyzing documents across multiple languages (English, Hindi, and Telugu). It performs comprehensive preprocessing, language detection evaluation, hierarchical clustering, and semantic search on PDF documents.
Key Features
Multilingual Preprocessing: Handles English (en), Hindi (hi), and Telugu (te) using NLTK and indic-nlp for tokenization, stop word removal, and lemmatization (English only).
PDF Extraction: Reads and extracts text content from PDF files within a specified directory.
Language Detection & Evaluation: Uses langdetect to identify the language of each document and evaluates its accuracy against a defined ground truth.
Sentence Embeddings: Utilizes the paraphrase-multilingual-MiniLM-L12-v2 model from sentence-transformers to create dense, multilingual vector representations.
Hierarchical Clustering: Groups similar documents using Agglomerative Clustering based on cosine similarity, with results visualized using UMAP for dimensionality reduction and a Similarity Heatmap.
Semantic Search: Allows users to query the document collection in any supported language and retrieves the most semantically relevant documents using cosine similarity.
