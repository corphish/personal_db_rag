import os
import uuid
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb

app = FastAPI(title="Persistent Personal RAG API")

# Load the embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB client. It will store data in the "/app/chroma_data" 
# folder inside the container (which we will map to your Windows drive).
chroma_client = chromadb.PersistentClient(path="./chroma_data")

PREDEFINED_COL = "predefined_facts"
LEARNED_COL = "learned_facts"

# We configure Chroma to use Cosine distance (0.0 is a perfect match, 1.0 is completely unrelated)
collection_metadata = {"hnsw:space": "cosine"}

# ==========================================
# STARTUP LOGIC: Database Management
# ==========================================
print("Initializing databases...")

# 1. Erase and Rebuild Predefined Facts
try:
    chroma_client.delete_collection(name=PREDEFINED_COL)
except Exception:
    pass # Fails silently if it's the very first time running

predefined_db = chroma_client.create_collection(name=PREDEFINED_COL, metadata=collection_metadata)

if os.path.exists("facts.txt"):
    with open("facts.txt", "r") as f:
        # Read lines and ignore empty ones
        predefined_facts = [line.strip() for line in f.readlines() if line.strip()]
    
    if predefined_facts:
        print(f"Loading {len(predefined_facts)} predefined facts...")
        # Generate embeddings synchronously on startup
        embeddings = model.encode(predefined_facts).tolist()
        ids = [f"predef_{i}" for i in range(len(predefined_facts))]
        
        predefined_db.add(documents=predefined_facts, embeddings=embeddings, ids=ids)
else:
    print("Warning: facts.txt not found. Starting with empty predefined facts.")

# 2. Load or Create Learned Facts (Never Erased)
learned_db = chroma_client.get_or_create_collection(name=LEARNED_COL, metadata=collection_metadata)


# ==========================================
# API ENDPOINTS
# ==========================================
class Fact(BaseModel):
    fact: str

@app.get("/query")
def query_fact(q: str, top_k: int = 5, threshold: float = 0.8):
    """
    Queries both databases and returns all relevant matches below a certain distance threshold.
    """
    query_embedding = model.encode([q]).tolist()
    all_relevant_results = []

    # 1. Fetch from Predefined DB
    if predefined_db.count() > 0:
        # ChromaDB throws an error if n_results is greater than the total items in DB
        fetch_count = min(predefined_db.count(), top_k) 
        pre_results = predefined_db.query(query_embeddings=query_embedding, n_results=fetch_count)
        
        # Loop through the results and only keep those below our relevance threshold
        for doc, dist in zip(pre_results["documents"][0], pre_results["distances"][0]):
            if dist <= threshold:
                all_relevant_results.append({
                    "match": doc,
                    "score_distance": float(dist),
                    "source": "predefined"
                })

    # 2. Fetch from Learned DB
    if learned_db.count() > 0:
        fetch_count = min(learned_db.count(), top_k)
        learn_results = learned_db.query(query_embeddings=query_embedding, n_results=fetch_count)
        
        for doc, dist in zip(learn_results["documents"][0], learn_results["distances"][0]):
            if dist <= threshold:
                all_relevant_results.append({
                    "match": doc,
                    "score_distance": float(dist),
                    "source": "learned"
                })

    # 3. Sort all combined results from best match (lowest score) to worst match
    all_relevant_results.sort(key=lambda x: x["score_distance"])
    
    # 4. Limit the final combined list to the requested top_k
    final_results = all_relevant_results[:top_k]

    # If nothing passed the threshold
    if not final_results:
        return {
            "query": q,
            "results": [{"match": "No relevant facts found.", "score_distance": float('inf'), "source": "none"}]
        }

    return {
        "query": q,
        "results": final_results
    }

@app.post("/learn")
async def learn_fact(item: Fact):
    """Asynchronously adds a new fact to the persistent learned database."""
    new_fact = item.fact.strip()
    if not new_fact:
        raise HTTPException(status_code=400, detail="Fact cannot be empty.")
    
    # Generate embedding safely in background thread
    new_embedding_matrix = await asyncio.to_thread(model.encode, [new_fact])
    new_embedding = new_embedding_matrix[0].tolist()
    
    # Create unique ID to prevent database collisions
    fact_id = f"learned_{uuid.uuid4().hex[:8]}"
    
    # Save to persistent database
    learned_db.add(
        documents=[new_fact],
        embeddings=[new_embedding],
        ids=[fact_id]
    )
    
    return {"message": "Fact learned and saved to disk!", "fact": new_fact, "source": "learned"}

import json
from datetime import datetime

# ==========================================
# LEETCODE TRACKING LOGIC
# ==========================================

# We will store the exact-match data inside the persistent mapped folder
LEETCODE_DB_PATH = "./chroma_data/leetcode_progress.json"

def load_leetcode_db():
    if os.path.exists(LEETCODE_DB_PATH):
        with open(LEETCODE_DB_PATH, "r") as f:
            return json.load(f)
    return {}

def save_leetcode_db(data):
    with open(LEETCODE_DB_PATH, "w") as f:
        json.dump(data, f, indent=4)

class LeetCodeUpdate(BaseModel):
    date_str: str  # Format: YYYY-MM-DD
    solved: bool

@app.get("/leetcode/status")
def get_leetcode_status(date_str: str = None):
    """
    Checks if the LeetCode problem for a specific date is solved.
    If no date is provided, it defaults to today's date.
    """
    # Default to today if no date is provided
    if not date_str:
        date_str = datetime.today().strftime('%Y-%m-%d')
        
    db = load_leetcode_db()
    
    # Check if the date exists and is true
    is_solved = db.get(date_str, False)
    
    if is_solved:
        return {"date": date_str, "status": "solved", "solved": True}
    else:
        return {"date": date_str, "status": "not solved yet", "solved": False}

@app.post("/leetcode/update")
def update_leetcode_status(item: LeetCodeUpdate):
    """
    Marks a specific date's LeetCode problem as solved (True) or not solved (False).
    """
    db = load_leetcode_db()
    
    # Update the dictionary
    db[item.date_str] = item.solved
    
    # Save back to the persistent disk
    save_leetcode_db(db)
    
    state = "solved" if item.solved else "unsolved"
    return {"message": f"Successfully marked {item.date_str} as {state}.", "date": item.date_str, "solved": item.solved}