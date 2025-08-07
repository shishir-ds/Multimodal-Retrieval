# BLIP-2 Image-Text Retrieval System

A memory-efficient, scalable image-text retrieval system built with BLIP-2 (Bootstrap Language-Image Pre-training) and FastAPI. This system enables cross-modal search capabilities, allowing users to find images using text descriptions or find similar images using image queries.

## 🎯 Features

- **Text-to-Image Search**: Find images using natural language descriptions
- **Image-to-Image Search**: Find visually similar images by uploading a query image
- **Memory Efficient**: Processes thousands of images without memory overflow
- **Persistent Storage**: Database and embeddings saved to disk for fast restart
- **Scalable Architecture**: Handles 10K+ images with chunked processing
- **Real-time Stats**: Monitor memory usage and database status
- **Web Interface**: Clean, responsive UI for easy interaction

## 🏗️ Architecture Overview

### Core Components

1. **BLIP-2 Model**: Vision-language foundation model for encoding
2. **FAISS Index**: Fast similarity search over embeddings
3. **SQLite Database**: Metadata storage and image path management
4. **Embedding Chunks**: Disk-stored tensor files for memory efficiency
5. **FastAPI Backend**: RESTful API with async processing
6. **Web Interface**: Interactive frontend for search operations

### System Flow

```
Images → BLIP-2 Encoder → Embeddings → FAISS Index → Search Results
    ↓                           ↓
SQLite DB ←→ Metadata      Disk Storage
```

## 📁 Directory Structure

```
retrieval/
├── database/
│   ├── image_metadata.db      # SQLite database with image metadata
│   └── image_index.faiss      # FAISS search index
├── embeddings/
│   ├── image_embeddings_chunk_0.pt  # First 1000 image embeddings
│   ├── image_embeddings_chunk_1.pt  # Next 1000 image embeddings
│   └── image_embeddings_chunk_N.pt  # Additional chunks
├── static/
│   ├── images/               # Source images for retrieval
│   └── uploads/              # Temporary upload storage
├── templates/
│   └── index.html           # Web interface template
├── Image_Text_Retrieval.py  # Main FastAPI application
├── transfer_images.py       # Image transfer utility
├── database_validator.py    # Database validation script
└── database_rebuilder.py    # Database recovery tool
```

## 🚀 Installation & Setup

### Prerequisites

```bash
pip install torch transformers pillow faiss-cpu numpy requests
pip install fastapi uvicorn jinja2 python-multipart sqlite3
pip install psutil  # For memory monitoring
```

### Setup Steps

1. **Prepare Images**:
   ```bash
   # Transfer images from your data directory
   python transfer_images.py
   ```

2. **Start the Application**:
   ```bash
   python Image_Text_Retrieval.py
   ```

3. **Build Database**:
   - Open `http://localhost:8011`
   - Click "Build Database" button
   - Wait for processing to complete

4. **Start Searching**:
   - Use text queries: "black shoe", "sunset landscape"
   - Upload images for similarity search

## 🔧 Core Components

### 1. BLIP-2 Integration

**Model Loading**:
```python
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2Model.from_pretrained("Salesforce/blip2-opt-2.7b")
```

**Image Encoding**:
- Uses BLIP-2's vision encoder
- Produces 1408-dimensional embeddings
- Normalized for cosine similarity

**Text-to-Image Strategy**:
- Creates text-overlay images
- Encodes using same vision pipeline
- Ensures dimensional consistency

### 2. Memory Management

**Chunked Processing**:
- Processes images in batches of 16
- Saves embeddings in chunks of 1000
- Immediate disk storage after processing

**Memory Optimization**:
```python
# GPU memory clearing
if self.device == "cuda":
    torch.cuda.empty_cache()

# Force garbage collection
gc.collect()
```

**Typical Memory Usage**:
- **3000 images**: ~2-4GB peak, ~1-2GB steady
- **Without chunking**: 20GB+ (crashes)

### 3. Database Schema

**Images Table**:
```sql
CREATE TABLE images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    embedding_chunk INTEGER,
    embedding_index INTEGER,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    processed_at TIMESTAMP,
    embedding_norm REAL
);
```

**Processing Status**:
```sql
CREATE TABLE processing_status (
    id INTEGER PRIMARY KEY,
    total_images INTEGER,
    processed_images INTEGER,
    last_updated TIMESTAMP
);
```

### 4. FAISS Integration

**Index Creation**:
```python
embedding_dim = embeddings.shape[1]  # 1408 for BLIP-2
index = faiss.IndexFlatIP(embedding_dim)  # Inner Product for cosine similarity
index.add(normalized_embeddings.numpy())
```

**Search Process**:
```python
similarities, indices = index.search(query_embedding, top_k)
```

## 🔍 Search Algorithms

### Text-to-Image Retrieval

1. **Text Processing**:
   - Create text-overlay image
   - Encode using BLIP-2 vision model
   - Normalize to unit vector

2. **Similarity Search**:
   - FAISS cosine similarity search
   - Return top-k most similar images
   - Filter by minimum similarity threshold

3. **Result Assembly**:
   - Database lookup for image paths
   - File existence verification
   - URL path conversion for web display

### Image-to-Image Retrieval

1. **Query Processing**:
   - Temporary file storage
   - BLIP-2 vision encoding
   - Embedding normalization

2. **Self-Exclusion**:
   - Remove exact matches (same file)
   - Prevent query image in results

3. **Similar Image Ranking**:
   - Cosine similarity scoring
   - Top-k selection
   - Cleanup temporary files

## 📊 Performance Characteristics

### Processing Speed

| Operation | Time (3000 images) | Memory Peak |
|-----------|-------------------|-------------|
| Initial Encoding | 20-30 minutes | 3-4GB |
| Database Build | 2-5 minutes | 1-2GB |
| Text Search | 100-500ms | 1-2GB |
| Image Search | 200-800ms | 1-2GB |

### Scalability Limits

| Dataset Size | Processing Time | Storage | Memory |
|-------------|----------------|---------|---------|
| 1K images | 5-10 minutes | 100MB | 1-2GB |
| 10K images | 1-2 hours | 1GB | 2-4GB |
| 100K images | 10-20 hours | 10GB | 4-8GB |

## 🛠️ API Reference

### Endpoints

#### `GET /`
- **Description**: Main web interface
- **Returns**: HTML page with search functionality

#### `GET /stats`
- **Description**: Database statistics
- **Returns**:
  ```json
  {
    "total_images": 2906,
    "total_texts": 0,
    "total_size_mb": 151.1,
    "memory_usage_mb": 582.7
  }
  ```

#### `POST /text-to-image`
- **Description**: Text-to-image search
- **Parameters**: 
  - `query_text` (form): Search query string
- **Returns**:
  ```json
  {
    "query": "black shoe",
    "results": [
      {
        "image_url": "/static/images/shoe_001.jpg",
        "similarity": 0.8534
      }
    ]
  }
  ```

#### `POST /image-to-image`
- **Description**: Image-to-image search
- **Parameters**:
  - `file` (multipart): Query image file
- **Returns**:
  ```json
  {
    "results": [
      {
        "image_url": "/static/images/similar_001.jpg", 
        "similarity": 0.9123
      }
    ]
  }
  ```

#### `POST /build-database`
- **Description**: Build/rebuild image database
- **Returns**:
  ```json
  {
    "message": "Started building database with 2906 images",
    "total_images": 2906
  }
  ```

## 🔧 Configuration

### Model Variants

```python
# Faster, good quality
model_name = "Salesforce/blip2-opt-2.7b"

# Better quality, slower
model_name = "Salesforce/blip2-opt-6.7b"

# Alternative backbone
model_name = "Salesforce/blip2-flan-t5-xl"
```

### Batch Processing

```python
# Memory vs Speed tradeoff
batch_size = 16        # Images per batch
chunk_size = 1000      # Embeddings per chunk

# For more memory
batch_size = 32
chunk_size = 2000

# For less memory  
batch_size = 8
chunk_size = 500
```

### Search Parameters

```python
# Search behavior
top_k = 6              # Results returned
min_similarity = 0.1   # Similarity threshold
max_results = 50       # Hard limit
```

## 🐛 Troubleshooting

### Common Issues

**1. "Database not found" Error**
```bash
# Check files exist
ls -la database/
ls -la embeddings/

# Validate database
python database_validator.py

# Rebuild if corrupted
python database_rebuilder.py
```

**2. Dimension Mismatch**
```
AssertionError: assert d == self.d
```
- **Cause**: Query embedding dimension ≠ Index dimension
- **Fix**: Ensure same BLIP-2 model for encoding and search

**3. Memory Issues**
```python
# Reduce batch size
retrieval_system.batch_size = 8

# Reduce chunk size  
retrieval_system.chunk_size = 500

# Use CPU instead of GPU
device = "cpu"
```

**4. Search Returns No Results** 
- Check image files exist in `static/images/`
- Verify database has entries: `SELECT COUNT(*) FROM images`
- Try different search terms
- Check similarity thresholds

### Debug Tools

**Database Validation**:
```bash
python database_validator.py
```

**Manual Database Check**:
```bash
sqlite3 database/image_metadata.db "SELECT COUNT(*) FROM images;"
```

**FAISS Index Verification**:
```python
import faiss
index = faiss.read_index("database/image_index.faiss")
print(f"Index size: {index.ntotal}, Dimension: {index.d}")
```

## 🔄 Maintenance

### Regular Tasks

**1. Database Cleanup**:
```python
# Remove orphaned entries
conn = sqlite3.connect("database/image_metadata.db")
cursor = conn.cursor()
cursor.execute("DELETE FROM images WHERE path NOT IN (SELECT path FROM images WHERE EXISTS(SELECT 1 FROM images))")
```

**2. Embedding Verification**:
```bash
# Check embedding files
python -c "
import torch
for i in range(10):
    try:
        emb = torch.load(f'embeddings/image_embeddings_chunk_{i}.pt')
        print(f'Chunk {i}: {emb.shape}')
    except:
        break
"
```

**3. Performance Monitoring**:
- Monitor memory usage via `/stats` endpoint
- Check search response times
- Validate result quality periodically

### Backup Strategy

**Essential Files**:
```bash
# Create backup
tar -czf backup_$(date +%Y%m%d).tar.gz database/ embeddings/

# Restore backup  
tar -xzf backup_20231201.tar.gz
```

## 🚀 Advanced Usage

### Custom Text Processing

```python
def custom_text_to_image(query_text, style="default"):
    """Custom text processing with style hints"""
    if style == "artistic":
        query_text = f"artistic style {query_text}"
    elif style == "photographic":
        query_text = f"realistic photo of {query_text}"
    
    return retrieval_system.text_to_image_retrieval(query_text)
```

### Batch Image Processing

```python
def process_image_batch(image_paths):
    """Process multiple images efficiently"""
    results = {}
    for img_path in image_paths:
        results[img_path] = retrieval_system.image_to_image_retrieval(img_path)
    return results
```

### Integration Examples

**Flask Integration**:
```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/search', methods=['POST'])
def search():
    query = request.json['query']
    results = retrieval_system.text_to_image_retrieval(query)
    return jsonify(results)
```

**Streamlit Interface**:
```python
import streamlit as st

st.title("Image Search")
query = st.text_input("Search query:")
if query:
    results = retrieval_system.text_to_image_retrieval(query)
    for img_path, score in results:
        st.image(img_path, caption=f"Score: {score:.3f}")
```

## 📈 Future Enhancements

### Planned Features

1. **Multi-modal Search**: Combined text + image queries
2. **Fine-tuning**: Domain-specific model adaptation
3. **Vector Quantization**: Reduced storage requirements
4. **Distributed Processing**: Multi-GPU support
5. **Real-time Updates**: Live database updates
6. **Advanced Filtering**: Date, size, color filters
7. **Similarity Clustering**: Group similar images
8. **Export Functionality**: Search result exports

### Performance Optimizations

1. **Approximate Search**: Use FAISS IVF indices
2. **Embedding Compression**: PCA dimensionality reduction
3. **Caching Layer**: Redis for frequent queries
4. **Async Processing**: Background database updates
5. **Load Balancing**: Multiple worker processes

## 📝 License & Credits

This system is built using:
- **BLIP-2**: Salesforce Research
- **FAISS**: Facebook AI Research  
- **FastAPI**: Sebastian Ramirez
- **Transformers**: Hugging Face

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request with description

For issues or questions, please create a GitHub issue with:
- System configuration
- Error messages
- Steps to reproduce
- Expected vs actual behavior
