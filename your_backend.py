from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ------------------- Load Movie Data -------------------
with open("data.txt", "r", encoding="utf-8") as f:
    data = f.read().splitlines()

movies = []
contexts = []
for line in data:
    parts = line.split("|")
    if len(parts) >= 3:
        name = parts[0].strip()
        genres = [g.strip().lower() for g in parts[1].split(",")]
        desc = parts[2].strip()
        # Extra metadata: you can expand this dataset with rating, cast, year
        rating = parts[3].strip() if len(parts) > 3 else "N/A"
        cast = parts[4].strip() if len(parts) > 4 else "N/A"
        year = parts[5].strip() if len(parts) > 5 else "N/A"
        movies.append({"name": name, "genres": genres, "desc": desc, "rating": rating, "cast": cast, "year": year})
        contexts.append(line.strip())

# ------------------- Embeddings -------------------
emb_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embeddings = emb_model.encode(contexts, convert_to_numpy=True)
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# ------------------- Load FLAN-T5 -------------------
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

# ------------------- Hybrid Retrieval -------------------
def retrieve(query, k=3):
    query_lower = query.lower()
    filtered = [(idx, m) for idx, m in enumerate(movies) if query_lower in m["genres"] or query_lower in m["desc"].lower()]
    if len(filtered) < k:
        q_emb = emb_model.encode([query], convert_to_numpy=True)
        d, i = index.search(q_emb, k)
        filtered = [(idx, movies[idx]) for idx in i[0]]
    # Re-rank by cosine similarity
    q_emb = emb_model.encode([query], convert_to_numpy=True)
    q_emb_norm = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    scored = []
    for idx, m in filtered:
        m_emb = embeddings[idx].reshape(1, -1)
        m_emb_norm = m_emb / np.linalg.norm(m_emb, axis=1, keepdims=True)
        score = np.dot(q_emb_norm, m_emb_norm.T)[0][0]
        scored.append((score, m))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:k]

# ------------------- Summarize Reason -------------------
def summarize(movie, query):
    prompt = f"""
    Recommend this movie based on the user query '{query}'.
    Movie: {movie['name']}
    Description: {movie['desc']}
    Give a short reason why it fits the query.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=50)
    reason = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return reason

# ------------------- User Interaction -------------------
print("🎬 Advanced Movie RAG Recommender (Interactive)")

while True:
    q = input("\nEnter genres/moods/keywords (comma-separated) or 'exit': ").strip()
    if q.lower() == "exit":
        print("Goodbye!")
        break

    categories = [cat.strip().lower() for cat in q.split(",")]
    shown_movies = set()

    for cat in categories:
        results = retrieve(cat, k=5)
        if not results:
            continue
        print(f"\n\033[1m{cat.capitalize()} Movies:\033[0m\n")
        for idx, (score, movie) in enumerate(results, start=1):
            if movie['name'] in shown_movies:
                continue
            reason = summarize(movie, cat)
            print(f"{idx}. {movie['name']} - {reason}")
            shown_movies.add(movie['name'])

    # ------------------- Follow-up Info -------------------
    while True:
        follow = input("\nDo you want info about any movie? Enter name or 'no': ").strip()
        if follow.lower() == "no":
            break
        found = next((m for m in movies if m['name'].lower() == follow.lower()), None)
        if found:
            print(f"\n🎬 {found['name']} Info:")
            print(f"Description: {found['desc']}")
            print(f"Genres: {', '.join(found['genres'])}")
            print(f"Rating: {found['rating']}")
            print(f"Cast: {found['cast']}")
            print(f"Year: {found['year']}")
        else:
            print("Movie not found in recommendations. Please enter exactly as shown above.")