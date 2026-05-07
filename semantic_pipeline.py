"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy
from sklearn.metrics.pairwise import cosine_similarity


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text', plus any
        preprocessing columns you add (e.g., cleaned text).
    """
    #  Load the CSV, handle missing values, ensure text column is clean
    df =pd.read_csv(filepath).copy()
    df = df.dropna(subset=['text'])
    df = df[ df["language"] == "en" ]
    
    return df
    


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    #  Load a spaCy model, process each text, extract entities,
    #       and collect into a DataFrame
    nlp= spacy.load("en_core_web_sm")
    entities=[]
    for doc, text_index in nlp.pipe(((t, i) for i, t in enumerate(texts)), as_tuples=True):
        for ent in doc.ents:
            entities.append({
                'text_index': text_index,
                'entity_text': ent.text,
                'entity_label': ent.label_ 
            })
            
    return pd.DataFrame(entities)


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch
    #  Iterate over texts, tokenize with padding/truncation,
    #       run model forward pass (with torch.no_grad()), mean-pool hidden states
    
    embeddings=[]
    for text in texts:
        inputs = tokenizer(text, padding=True, truncation=True,return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        emb = torch.mean(outputs.last_hidden_state, dim=1)
        
        embeddings.append(emb.squeeze().cpu().numpy())
        
    return np.array(embeddings)
        
        
  

def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    #  Compute cosine similarity between query and all corpus embeddings,
    #       sort by similarity, return top-k results
    
    #Reshape query from (768,) to (1, 768) to match the expected input for sklearn
    query_vec = query.reshape(1, -1)
    
    #Compute cosine similarity between the query and all documents in the corpus
    #Use .flatten() to convert the resulting 2D array into a simple 1D list of scores
    similarities = cosine_similarity(query_vec, corpus_embeddings).flatten()


    #Get the indices of the top_k results
    #argsort() sorts ascending; [::-1] reverses it to descending (highest similarity first)
    top_indices = similarities.argsort()[::-1][:top_k]
    
    #Build a list of tuples containing the original text and its corresponding score
    results =[]
    for idx in top_indices:
        results.append((corpus_texts[idx],similarities[idx]))
    
    return results
    

def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    #  For each (text, score) in search_results, find the text's
    #       position in corpus_texts (this is the text_index).
    #  Filter entity_df to rows where text_index matches, then build
    #       a list of {'text': entity_text, 'label': entity_label} dicts.
    #  Return one dict per search result with keys text, similarity,
    #       entities.
    enriched_results = []
    
    #Iterate through each result from the semantic search
    for text, score in search_results:     
        #Find the original index of the text in the corpus
        # This is the "bridge" that connects the text to its pre-extracted entities
        try:
            text_index= corpus_texts.index(text)
        except ValueError:
            continue
        
        #Filter the entity DataFrame to get entities belonging only to this text
        relevant_entities = entity_df[entity_df['text_index'] == text_index]
    
        #Convert the filtered rows into a list of entity dictionaries
        entity_list = []
        for _, row in relevant_entities.iterrows():
            entity_list.append({
                'text': row['entity_text'],
                'label': row['entity_label']
            })
         #Pack everything into a dictionary for this specific search result
        enriched_results.append({
            'text': text,
            'similarity': float(score),
            'entities': entity_list
            })

    return enriched_results

def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding (using the injected tokenizer and model)
    2. Perform semantic search against the corpus embeddings
    3. Enrich results with entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer (already loaded by the caller).
        model: Hugging Face model in eval mode (already loaded by the caller).

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    # For each query, compute the query embedding by calling
    #       compute_embeddings([query], tokenizer, model)[0].
    # Call semantic_search with the query embedding and the corpus.
    # Call enrich_with_entities, passing corpus_df['text'].tolist()
    #       as corpus_texts.
    # Collect into a dict keyed by the query string and return it.
    results_map = {}
    
    # Convert corpus text to a list once to use for indexing 
    corpus_texts = corpus_df['text'].tolist()
    
    for query_text in queries:
        # Compute the embedding for the current query string
        # We wrap [query_text] in a list and take the first result [0]
        query_emb = compute_embeddings([query_text], tokenizer, model)[0]
        
        #Perform semantic search against the corpus embeddings
        # This returns the top 5 most relevant articles and their scores
        
        search_results = semantic_search(query_emb, embeddings, corpus_texts, top_k=5)
        
        #Enrich these search results with NER entities
        # This links identified names/orgs back to the search results
        enriched_results = enrich_with_entities(search_results, entity_df, corpus_texts)
        
        #  Map the enriched results to the original query string
        results_map[query_text] = enriched_results
        
    return results_map


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )
            if results:
                for q, enriched in results.items():
                    print(f"\nQuery: {q}")
                    for r in enriched[:5]:
                        print(f"  Score: {r['similarity']:.4f}")
                        print(f"  Text: {r['text'][:100]}...")
                        print(f"  Entities: {r['entities'][:5]}")
