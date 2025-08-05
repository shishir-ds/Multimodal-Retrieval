
# from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks, Request
# from fastapi.staticfiles import StaticFiles
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
# import torch
# import os
# import uuid
# import shutil
# from typing import List
# import psutil

# # from models.retriever import PersistentBLIP2Retrieval
# from models.reranked_retrieval import RerankedBLIP2Retrieval

# # Prometheus imports
# from prometheus_fastapi_instrumentator import Instrumentator,metrics
# from prometheus_client import Summary, Counter, Histogram, make_asgi_app

# # Metrics definitions
# inference_latency = Histogram("inference_latency_seconds", "Latency for inference endpoints")
# similarity_score = Summary("similarity_score", "Similarity score returned by OpenCLIP reranker")
# search_count = Counter("search_requests_total", "Total number of search requests")

# # Initialize FastAPI app
# app = FastAPI(title="BLIP-2 Persistent Retrieval", version="2.0.0")
# app.mount("/static", StaticFiles(directory="static"), name="static")
# app.mount("/images", StaticFiles(directory="/Volumes/SSD Shishir/ML/Retrieval Fashion/fashion-dataset-3/fashion-dataset/fashion-dataset/images"), name="images")

# templates = Jinja2Templates(directory="templates")

# # Expose metrics at /metrics for Prometheus scraping
# metrics_app = make_asgi_app()
# app.mount("/metrics", metrics_app)

# # Prometheus instrumentation
# instrumentator = Instrumentator(
#     excluded_handlers=["/metrics"]  # Exclude metrics endpoint from instrumentation
# )
# instrumentator.instrument(app).expose(app)


# # Ensure necessary directories exist
# os.makedirs("static/images", exist_ok=True)
# os.makedirs("static/uploads", exist_ok=True)
# os.makedirs("templates", exist_ok=True)
# os.makedirs("database", exist_ok=True)
# os.makedirs("embeddings", exist_ok=True)

# # Decorated inference functions
# @inference_latency.time()
# def infer_text_to_image(query_text: str):
#     return retrieval_system.text_to_image_retrieval(query_text, top_k=6)

# @inference_latency.time()
# def infer_image_to_image(image_path: str):
#     return retrieval_system.image_to_image_retrieval(image_path, top_k=6)

# @inference_latency.time()
# def infer_text_to_image_reranked(query_text: str):
#     return retrieval_system.text_to_image_retrieval_with_reranking(query_text, top_k=6, candidate_k=20)

# @inference_latency.time()
# def infer_image_to_image_reranked(image_path: str):
#     return retrieval_system.image_to_image_retrieval_with_reranking(image_path, top_k=6, candidate_k=20)

# # Global retrieval system
# retrieval_system = None

# def initialize_retrieval_system():
#     global retrieval_system
#     if retrieval_system is None:
#         print("🚀 Initializing BLIP-2 Retrieval System...")
#         retrieval_system = RerankedBLIP2Retrieval()
#         try:
#             retrieval_system.load_image_index()
#             stats = retrieval_system.get_database_stats()
#             print(f"✅ Successfully loaded database with {stats['total_images']} images")
#             print(f"📊 Total storage: {stats['total_size_mb']:.1f} MB")
#             print(f"🧠 Memory usage: {stats['memory_usage_mb']:.1f} MB")
#         except FileNotFoundError as e:
#             print(f"⚠️ Database files not found: {e}")
#         except Exception as e:
#             print(f"❌ Error loading database: {e}")

# @app.on_event("startup")
# async def startup_event():

#     initialize_retrieval_system()

# @app.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     stats = retrieval_system.get_database_stats() if retrieval_system else {}
#     return templates.TemplateResponse("index.html", {"request": request, "stats": stats})

# @app.get("/stats")
# async def get_stats():
#     if not retrieval_system:
#         raise HTTPException(status_code=400, detail="System not initialized")
#     return retrieval_system.get_database_stats()

# @app.post("/build-database")
# async def build_database(background_tasks: BackgroundTasks):
#     if not retrieval_system:
#         raise HTTPException(status_code=400, detail="System not initialized")
#     image_dir = "static/images"
#     image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
#                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp"))]
#     if not image_paths:
#         raise HTTPException(status_code=400, detail="No images found")
#     background_tasks.add_task(retrieval_system.build_image_database_persistent, image_paths)
#     return {"message": f"Started building database with {len(image_paths)} images"}

# @app.post("/text-to-image")
# async def text_to_image(query_text: str = Form(...)):
#     if not retrieval_system:
#         raise HTTPException(status_code=400, detail="System not initialized")
#     try:
#         if retrieval_system.image_index is None:
#             retrieval_system.load_image_index()
#         results = retrieval_system.text_to_image_retrieval(query_text, top_k=6)
#         search_count.inc()
#         formatted_results = []
#         for img_path, score in results:
#             if os.path.exists(img_path):
#                 similarity_score.observe(score)
#                 formatted_results.append({
#                     "image_url": img_path.replace("static/", "/static/"),
#                     "similarity": round(score, 4)
#                 })
#         return {"query": query_text, "results": formatted_results}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

# @app.post("/image-to-image")
# async def image_to_image(file: UploadFile = File(...)):
#     if not retrieval_system:
#         raise HTTPException(status_code=400, detail="System not initialized")
#     temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
#     try:
#         with open(temp_file_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)
#         if retrieval_system.image_index is None:
#             retrieval_system.load_image_index()
#         results = retrieval_system.image_to_image_retrieval(temp_file_path, top_k=6)
#         search_count.inc()
#         formatted_results = []
#         for img_path, score in results:
#             if os.path.exists(img_path):
#                 similarity_score.observe(score)
#                 formatted_results.append({
#                     "image_url": img_path.replace("static/", "/static/"),
#                     "similarity": round(score, 4)
#                 })
#         return {"results": formatted_results}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
#     finally:
#         if os.path.exists(temp_file_path):
#             os.remove(temp_file_path)

# @app.post("/text-to-image-reranked")
# async def text_to_image_reranked(query_text: str = Form(...)):
#     try:
#         results = infer_text_to_image_reranked(query_text)
#         search_count.inc()
#         formatted_results = []
#         for img_path, score in results:
#             if os.path.exists(img_path):
#                 similarity_score.observe(score)
#                 formatted_results.append({
#                     "image_url": img_path.replace("static/", "/static/"),
#                     "similarity": round(score, 4)
#                 })
#         return {"query": query_text, "results": formatted_results, "reranked": True}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/image-to-image-reranked")
# async def image_to_image_reranked(file: UploadFile = File(...)):
#     temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
#     try:
#         with open(temp_file_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)
#         results = infer_image_to_image_reranked(temp_file_path)
#         search_count.inc()
#         formatted_results = []
#         for img_path, score in results:
#             if os.path.exists(img_path):
#                 similarity_score.observe(score)
#                 formatted_results.append({
#                     "image_url": img_path.replace("static/", "/static/"),
#                     "similarity": round(score, 4)
#                 })
#         return {"results": formatted_results, "reranked": True}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
#     finally:
#         if os.path.exists(temp_file_path):
#             os.remove(temp_file_path)

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8011)


from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import torch
import os
import uuid
import shutil
from typing import List, Optional
import psutil

from models.reranked_retrieval import RerankedBLIP2Retrieval

# Prometheus imports
from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_client import Summary, Counter, Histogram, make_asgi_app

# Metrics definitions
inference_latency = Histogram("inference_latency_seconds", "Latency for inference endpoints")
similarity_score = Summary("similarity_score", "Similarity score returned by OpenCLIP reranker")
search_count = Counter("search_requests_total", "Total number of search requests")
multimodal_search_count = Counter("multimodal_search_requests_total", "Total number of multimodal search requests")


# Initialize FastAPI app
app = FastAPI(title="BLIP-2 Persistent Retrieval", version="2.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/images", StaticFiles(directory="/Volumes/SSD Shishir/ML/Retrieval Fashion/fashion-dataset-3/fashion-dataset/fashion-dataset/images"), name="images")

templates = Jinja2Templates(directory="templates")

# Expose metrics at /metrics for Prometheus scraping
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Prometheus instrumentation
instrumentator = Instrumentator(
    excluded_handlers=["/metrics"]
)
instrumentator.instrument(app).expose(app)

# Ensure necessary directories exist
os.makedirs("static/images", exist_ok=True)
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs("database", exist_ok=True)
os.makedirs("embeddings", exist_ok=True)

# Global retrieval system
retrieval_system = None

def initialize_retrieval_system():
    global retrieval_system
    if retrieval_system is None:
        print("🚀 Initializing BLIP-2 Retrieval System...")
        retrieval_system = RerankedBLIP2Retrieval()
        try:
            retrieval_system.load_image_index()
            stats = retrieval_system.get_database_stats()
            print(f"✅ Successfully loaded database with {stats['total_images']} images")
            print(f"📊 Total storage: {stats['total_size_mb']:.1f} MB")
            print(f"🧠 Memory usage: {stats['memory_usage_mb']:.1f} MB")
        except FileNotFoundError as e:
            print(f"⚠️ Database files not found: {e}")
        except Exception as e:
            print(f"❌ Error loading database: {e}")

@app.on_event("startup")
async def startup_event():
    initialize_retrieval_system()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    stats = retrieval_system.get_database_stats() if retrieval_system else {}
    return templates.TemplateResponse("index.html", {"request": request, "stats": stats})

@app.get("/stats")
async def get_stats():
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    return retrieval_system.get_database_stats()

@app.post("/build-database")
async def build_database(background_tasks: BackgroundTasks):
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    image_dir = "static/images"
    image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp"))]
    if not image_paths:
        raise HTTPException(status_code=400, detail="No images found")
    background_tasks.add_task(retrieval_system.build_image_database_persistent, image_paths)
    return {"message": f"Started building database with {len(image_paths)} images"}

# --- ✅ Path to URL converter ---
def path_to_url(img_path: str) -> str:
    if "static/images" in img_path:
        return img_path.replace("static/", "/static/")
    elif "/fashion-dataset/fashion-dataset/images/" in img_path:
        return "/images/" + os.path.basename(img_path)
    return img_path

# --- Inference decorated functions ---
@inference_latency.time()
def infer_text_to_image(query_text: str):
    return retrieval_system.text_to_image_retrieval(query_text, top_k=6)

@inference_latency.time()
def infer_image_to_image(image_path: str):
    return retrieval_system.image_to_image_retrieval(image_path, top_k=6)

@inference_latency.time()
def infer_text_to_image_reranked(query_text: str):
    return retrieval_system.text_to_image_retrieval_with_reranking(query_text, top_k=6, candidate_k=20)

@inference_latency.time()
def infer_image_to_image_reranked(image_path: str):
    return retrieval_system.image_to_image_retrieval_with_reranking(image_path, top_k=6, candidate_k=20)

@inference_latency.time()
def infer_multimodal_search(query_image_path: Optional[str], query_text: Optional[str], 
                           text_weight: float = 0.5, fusion_strategy: str = "late"):
    return retrieval_system.multimodal_retrieval(
        query_image_path=query_image_path,
        query_text=query_text,
        top_k=6,
        candidate_k=50,
        text_weight=text_weight,
        fusion_strategy=fusion_strategy
    )


# --- Endpoints ---
@app.post("/text-to-image")
async def text_to_image(query_text: str = Form(...)):
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    try:
        if retrieval_system.image_index is None:
            retrieval_system.load_image_index()
        results = retrieval_system.text_to_image_retrieval(query_text, top_k=6)
        search_count.inc()
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        return {"query": query_text, "results": formatted_results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/image-to-image")
async def image_to_image(file: UploadFile = File(...)):
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        if retrieval_system.image_index is None:
            retrieval_system.load_image_index()
        results = retrieval_system.image_to_image_retrieval(temp_file_path, top_k=6)
        search_count.inc()
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        return {"results": formatted_results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/text-to-image-reranked")
async def text_to_image_reranked(query_text: str = Form(...)):
    try:
        results = infer_text_to_image_reranked(query_text)
        search_count.inc()
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        return {"query": query_text, "results": formatted_results, "reranked": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/image-to-image-reranked")
async def image_to_image_reranked(file: UploadFile = File(...)):
    temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        results = infer_image_to_image_reranked(temp_file_path)
        search_count.inc()
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        return {"results": formatted_results, "reranked": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@app.post("/multimodal-search")
async def multimodal_search(
    file: UploadFile = File(None),
    query_text: str = Form(None),
    text_weight: float = Form(0.5),
    fusion_strategy: str = Form("late")
):
    """
    NEW: Multimodal search endpoint combining image and text queries
    
    Args:
        file: Optional uploaded image file
        query_text: Optional text query
        text_weight: Weight for text vs image (0.0-1.0, default 0.5)
        fusion_strategy: 'early' or 'late' fusion (default 'late')
    """
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if not file and not query_text:
        raise HTTPException(status_code=400, detail="Must provide either image file or text query (or both)")
    
    # Validate parameters
    if not 0.0 <= text_weight <= 1.0:
        raise HTTPException(status_code=400, detail="text_weight must be between 0.0 and 1.0")
    
    if fusion_strategy not in ["early", "late"]:
        raise HTTPException(status_code=400, detail="fusion_strategy must be 'early' or 'late'")
    
    temp_file_path = None
    try:
        # Handle uploaded image
        if file:
            temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        
        # Ensure index is loaded
        if retrieval_system.image_index is None:
            retrieval_system.load_image_index()
        
        # Perform multimodal search
        results = infer_multimodal_search(
            query_image_path=temp_file_path,
            query_text=query_text,
            text_weight=text_weight,
            fusion_strategy=fusion_strategy
        )
        
        # Update metrics
        multimodal_search_count.inc()
        search_count.inc()
        
        # Format results
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        
        return {
            "query_text": query_text,
            "has_query_image": file is not None,
            "query_image_name": file.filename if file else None,
            "text_weight": text_weight,
            "fusion_strategy": fusion_strategy,
            "results": formatted_results,
            "search_type": "multimodal",
            "total_results": len(formatted_results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multimodal search failed: {str(e)}")
    finally:
        # Cleanup temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/multimodal-search-advanced")
async def multimodal_search_advanced(
    file: UploadFile = File(None),
    query_text: str = Form(None),
    text_weight: float = Form(0.5),
    fusion_strategy: str = Form("late"),
    candidate_k: int = Form(50),
    top_k: int = Form(6)
):
    """
    Advanced multimodal search with more configuration options
    """
    if not retrieval_system:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if not file and not query_text:
        raise HTTPException(status_code=400, detail="Must provide either image file or text query (or both)")
    
    # Validate parameters
    if not 0.0 <= text_weight <= 1.0:
        raise HTTPException(status_code=400, detail="text_weight must be between 0.0 and 1.0")
    
    if fusion_strategy not in ["early", "late"]:
        raise HTTPException(status_code=400, detail="fusion_strategy must be 'early' or 'late'")
    
    if candidate_k < top_k:
        raise HTTPException(status_code=400, detail="candidate_k must be >= top_k")
    
    if top_k < 1 or top_k > 50:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 50")
    
    temp_file_path = None
    try:
        # Handle uploaded image
        if file:
            temp_file_path = f"static/uploads/{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        
        # Ensure index is loaded
        if retrieval_system.image_index is None:
            retrieval_system.load_image_index()
        
        # Perform advanced multimodal search
        results = retrieval_system.multimodal_retrieval(
            query_image_path=temp_file_path,
            query_text=query_text,
            top_k=top_k,
            candidate_k=candidate_k,
            text_weight=text_weight,
            fusion_strategy=fusion_strategy
        )
        
        # Update metrics
        multimodal_search_count.inc()
        search_count.inc()
        
        # Format results
        formatted_results = []
        for img_path, score in results:
            if os.path.exists(img_path):
                similarity_score.observe(score)
                formatted_results.append({
                    "image_url": path_to_url(img_path),
                    "similarity": round(score, 4)
                })
        
        return {
            "query_text": query_text,
            "has_query_image": file is not None,
            "query_image_name": file.filename if file else None,
            "text_weight": text_weight,
            "fusion_strategy": fusion_strategy,
            "candidate_k": candidate_k,
            "top_k": top_k,
            "results": formatted_results,
            "search_type": "multimodal_advanced",
            "total_results": len(formatted_results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Advanced multimodal search failed: {str(e)}")
    finally:
        # Cleanup temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.get("/search-capabilities")
async def get_search_capabilities():
    """
    Get information about available search capabilities
    """
    return {
        "search_types": {
            "text_to_image": {
                "description": "Search images using text descriptions",
                "endpoint": "/text-to-image",
                "reranked_endpoint": "/text-to-image-reranked",
                "parameters": ["query_text"]
            },
            "image_to_image": {
                "description": "Search similar images using an image query",
                "endpoint": "/image-to-image", 
                "reranked_endpoint": "/image-to-image-reranked",
                "parameters": ["file"]
            },
            "multimodal": {
                "description": "Search using both image and text queries simultaneously",
                "endpoint": "/multimodal-search",
                "advanced_endpoint": "/multimodal-search-advanced",
                "parameters": ["file", "query_text", "text_weight", "fusion_strategy"],
                "fusion_strategies": ["early", "late"],
                "text_weight_range": [0.0, 1.0]
            }
        },
        "models": {
            "primary": "BLIP-2 (Salesforce/blip2-opt-2.7b)",
            "reranker": "OpenCLIP (ViT-B-32)",
            "embedding_dimension": "BLIP-2 vision encoder output dimension"
        },
        "metrics": {
            "prometheus_endpoint": "/metrics",
            "tracked_metrics": [
                "inference_latency_seconds",
                "similarity_score", 
                "search_requests_total",
                "multimodal_search_requests_total"
            ]
        }
    }

# --- Launch ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8011)
