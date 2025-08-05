from transformers import Blip2Processor, Blip2Model
import sqlite3
import torch
import torch.nn.functional as F
from PIL import Image
import faiss
import os
import gc
from typing import List, Optional
import psutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

class PersistentBLIP2Retrieval:
    def __init__(self, model_name="Salesforce/blip2-opt-2.7b", device=None, storage_dir="database"):
        """Initialize BLIP-2 retrieval system with persistent storage"""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dir = storage_dir
        self.embeddings_dir = "embeddings"
        
        print(f"Loading BLIP-2 model on {self.device}...")
        
        # Load model
        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2Model.from_pretrained(
            model_name, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        self.model.eval()
        
        # Initialize SQLite database for metadata
        self.db_path = os.path.join(storage_dir, "image_metadata.db")
        self.init_database()
        
        # FAISS indices (loaded on demand)
        self.image_index = None
        self.text_index = None
        
        # Batch processing settings
        self.batch_size = 16  # Process images in batches
        self.chunk_size = 1000  # Save embeddings in chunks
        
    def init_database(self):
        """Initialize SQLite database for metadata"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Images table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS images (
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
            )
        ''')
        
        # Texts table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS texts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                embedding_chunk INTEGER,
                embedding_index INTEGER,
                processed_at TIMESTAMP,
                embedding_norm REAL
            )
        ''')
        
        # Processing status table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS processing_status (
                id INTEGER PRIMARY KEY,
                total_images INTEGER,
                processed_images INTEGER,
                total_texts INTEGER,
                processed_texts INTEGER,
                last_updated TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        
    def get_memory_usage(self):
        """Get current memory usage"""
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        return memory_mb
    
    def encode_images_batch(self, image_paths: List[str], start_idx: int = 0) -> torch.Tensor:
        """Encode images in batches using parallel preprocessing"""
        from PIL import Image
        import torch

        print(f"🔄 Processing batch of {len(image_paths)} images (starting from {start_idx})")
        
        def load_and_process(path):
            try:
                img = Image.open(path).convert("RGB")
                return path, img
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                return path, None

        # Parallel image loading
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(load_and_process, image_paths))
        
        embeddings = []
        for i in range(0, len(results), self.batch_size):
            batch = results[i:i + self.batch_size]
            batch_images = []
            valid_paths = []

            for path, img in batch:
                if img is not None:
                    batch_images.append(img)
                    valid_paths.append(path)

            if not batch_images:
                continue

            try:
                inputs = self.processor(images=batch_images, return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    vision_outputs = self.model.vision_model(**inputs)
                    batch_embeddings = vision_outputs.pooler_output.cpu()
            except Exception as e:
                print(f"❌ Encoding batch failed: {e}")
                continue

            embeddings.append(batch_embeddings)

            if self.device == "cuda":
                torch.cuda.empty_cache()
            elif self.device == "mps":
                torch.mps.empty_cache()

            print(f"   📊 Batch {i // self.batch_size + 1}, Memory: {self.get_memory_usage():.1f} MB")

        if embeddings:
            return torch.cat(embeddings, dim=0)
        else:
            return torch.empty(0, self.model.config.vision_config.hidden_size)
    
    # def encode_images_batch(self, image_paths: List[str], start_idx: int = 0) -> torch.Tensor:
    #     """Encode images in batches to manage memory"""
    #     embeddings = []
    #     failed_images = []
        
    #     print(f"🔄 Processing batch of {len(image_paths)} images (starting from {start_idx})")
        
    #     for i in range(0, len(image_paths), self.batch_size):
    #         batch_paths = image_paths[i:i + self.batch_size]
    #         batch_embeddings = []
            
    #         for img_path in batch_paths:
    #             try:
    #                 image = Image.open(img_path).convert('RGB')
    #                 inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                    
    #                 with torch.no_grad():
    #                     vision_outputs = self.model.vision_model(**inputs)
    #                     img_embedding = vision_outputs.pooler_output.cpu()
    #                     batch_embeddings.append(img_embedding)
                        
    #             except Exception as e:
    #                 print(f"❌ Failed to process {img_path}: {e}")
    #                 failed_images.append(img_path)
    #                 # Add zero embedding as placeholder
    #                 batch_embeddings.append(torch.zeros(1, self.model.config.vision_config.hidden_size))
            
    #         if batch_embeddings:
    #             batch_tensor = torch.cat(batch_embeddings, dim=0)
    #             embeddings.append(batch_tensor)
                
    #             # Clear GPU memory
    #             if self.device == "cuda":
    #                 torch.cuda.empty_cache()
                
    #             # Force garbage collection
    #             gc.collect()
                
    #             print(f"   📊 Processed batch {i//self.batch_size + 1}, Memory: {self.get_memory_usage():.1f} MB")
        
    #     if embeddings:
    #         return torch.cat(embeddings, dim=0)
    #     else:
    #         return torch.empty(0, self.model.config.vision_config.hidden_size)
    
    def save_embeddings_chunk(self, embeddings: torch.Tensor, chunk_id: int, embedding_type: str = "image"):
        """Save embeddings chunk to disk"""
        chunk_path = os.path.join(self.embeddings_dir, f"{embedding_type}_embeddings_chunk_{chunk_id}.pt")
        torch.save(embeddings, chunk_path)
        print(f"💾 Saved {embedding_type} embeddings chunk {chunk_id} to {chunk_path}")
        
    def load_embeddings_chunk(self, chunk_id: int, embedding_type: str = "image") -> torch.Tensor:
        """Load embeddings chunk from disk"""
        chunk_path = os.path.join(self.embeddings_dir, f"{embedding_type}_embeddings_chunk_{chunk_id}.pt")
        if os.path.exists(chunk_path):
            return torch.load(chunk_path, map_location='cpu')
        else:
            raise FileNotFoundError(f"Embeddings chunk {chunk_id} not found")
    
    def build_image_database_persistent(self, image_paths: List[str]):
        """Build image database with persistent storage"""
        print(f"🚀 Building persistent image database with {len(image_paths)} images")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Clear existing data
        cursor.execute("DELETE FROM images")
        conn.commit()
        
        # Process images in chunks
        all_embeddings = []
        chunk_id = 0
        
        for start_idx in range(0, len(image_paths), self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, len(image_paths))
            chunk_paths = image_paths[start_idx:end_idx]
            
            print(f"📦 Processing chunk {chunk_id} ({start_idx}-{end_idx})")
            
            # Encode this chunk
            chunk_embeddings = self.encode_images_batch(chunk_paths, start_idx)
            
            if chunk_embeddings.size(0) > 0:
                # Normalize embeddings
                chunk_embeddings = F.normalize(chunk_embeddings, p=2, dim=1)
                
                # Save chunk to disk
                self.save_embeddings_chunk(chunk_embeddings, chunk_id, "image")
                all_embeddings.append(chunk_embeddings)
                
                # Save metadata to database
                for idx, img_path in enumerate(chunk_paths):
                    try:
                        with Image.open(img_path) as img:
                            width, height = img.size
                        file_size = os.path.getsize(img_path)
                        embedding_norm = float(torch.norm(chunk_embeddings[idx]).item())
                        
                        cursor.execute('''
                            INSERT INTO images 
                            (path, filename, embedding_chunk, embedding_index, width, height, file_size, processed_at, embedding_norm)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            img_path, 
                            os.path.basename(img_path),
                            chunk_id,
                            idx,
                            width,
                            height,
                            file_size,
                            datetime.now(),
                            embedding_norm
                        ))
                    except Exception as e:
                        print(f"❌ Failed to save metadata for {img_path}: {e}")
                
                conn.commit()
                chunk_id += 1
                
                # Clear memory
                del chunk_embeddings
                gc.collect()
                
                print(f"   💾 Chunk {chunk_id-1} saved, Memory: {self.get_memory_usage():.1f} MB")
        
        # Build FAISS index from all chunks
        if all_embeddings:
            print("🔧 Building FAISS index...")
            all_embeddings_tensor = torch.cat(all_embeddings, dim=0)
            
            embedding_dim = all_embeddings_tensor.shape[1]
            self.image_index = faiss.IndexFlatIP(embedding_dim)
            self.image_index.add(all_embeddings_tensor.numpy())
            
            # Save FAISS index
            faiss.write_index(self.image_index, os.path.join(self.storage_dir, "image_index.faiss"))
            
            # Clear memory
            del all_embeddings_tensor, all_embeddings
            gc.collect()
            
            print(f"✅ Image database built and saved with {len(image_paths)} images")
            print(f"📊 Final memory usage: {self.get_memory_usage():.1f} MB")
        
        # Update processing status
        cursor.execute('''
            INSERT OR REPLACE INTO processing_status 
            (id, processed_images, last_updated) 
            VALUES (1, ?, ?)
        ''', (len(image_paths), datetime.now()))
        
        conn.commit()
        conn.close()
    
    def load_image_index(self):
        """Load FAISS index from disk"""
        index_path = os.path.join(self.storage_dir, "image_index.faiss")
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Image index not found at {index_path}")
        
        try:
            self.image_index = faiss.read_index(index_path)
            print(f"📂 Loaded image index with {self.image_index.ntotal} embeddings from {index_path}")
            
            # Verify we can query the database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM images")
            db_count = cursor.fetchone()[0]
            conn.close()
            
            if db_count != self.image_index.ntotal:
                print(f"⚠️  Warning: Database has {db_count} images but index has {self.image_index.ntotal} vectors")
            else:
                print(f"✅ Database and index are synchronized ({db_count} images)")
                
        except Exception as e:
            raise Exception(f"Failed to load image index: {e}")
    
    def text_to_image_retrieval(self, query_text: str, top_k: int = 6) -> List[tuple]:
        """Retrieve most similar images for a text query"""
        # Ensure index is loaded
        if self.image_index is None:
            print("🔄 Loading image index for search...")
            self.load_image_index()
        
        if self.image_index.ntotal == 0:
            raise ValueError("Image index is empty. No images to search.")
        
        print(f"🔍 Searching for '{query_text}' in {self.image_index.ntotal} images...")
        print(f"📐 FAISS index dimension: {self.image_index.d}")
        
        # SIMPLE APPROACH: Create a text-conditioned image embedding
        # We'll create a composite image with text and encode it
        from PIL import Image as PILImage, ImageDraw, ImageFont
        import torch
        
        try:
            # Create an image with text overlay (simple but effective)
            img_size = 224
            text_image = PILImage.new('RGB', (img_size, img_size), color='white')
            
            # Try to add text to image (fallback if font issues)
            try:
                draw = ImageDraw.Draw(text_image)
                # Use default font
                font_size = 20
                try:
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
                except:
                    font = ImageFont.load_default()
                
                # Add text to image
                text_lines = query_text.split()[:4]  # Max 4 words
                y_offset = 50
                for line in text_lines:
                    draw.text((10, y_offset), line, fill='black', font=font)
                    y_offset += 30
                    
            except Exception as e:
                print(f"⚠️ Could not add text overlay: {e}")
                # Use plain white image as fallback
                pass
            
            # Encode this text-image using the same method as training
            inputs = self.processor(images=text_image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                vision_outputs = self.model.vision_model(**inputs)
                query_embedding = vision_outputs.pooler_output.cpu()
                
            print(f"📐 Query embedding dimension: {query_embedding.shape[1]}")
            
            # Check dimension match
            if query_embedding.shape[1] != self.image_index.d:
                raise ValueError(f"Dimension mismatch: query {query_embedding.shape[1]} vs index {self.image_index.d}")
            
        except Exception as e:
            print(f"❌ Text encoding failed: {e}")
            # FALLBACK: Use a random image from database as query base
            print("🔄 Using fallback method...")
            
            # Get a random image path from database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT path FROM images ORDER BY RANDOM() LIMIT 1")
            result = cursor.fetchone()
            conn.close()
            
            if result:
                try:
                    sample_image = PILImage.open(result[0]).convert('RGB')
                    inputs = self.processor(images=sample_image, return_tensors="pt").to(self.device)
                    
                    with torch.no_grad():
                        vision_outputs = self.model.vision_model(**inputs)
                        query_embedding = vision_outputs.pooler_output.cpu()
                        
                    print(f"📐 Fallback embedding dimension: {query_embedding.shape[1]}")
                except Exception as fallback_error:
                    print(f"❌ Fallback also failed: {fallback_error}")
                    raise ValueError("Could not create query embedding")
            else:
                raise ValueError("No images found in database for fallback")
        
        # Normalize the query embedding
        query_embedding = F.normalize(query_embedding, p=2, dim=1)
        
        # Search in FAISS index
        similarities, indices = self.image_index.search(query_embedding.numpy(), top_k)
        
        # Get image paths from database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if sim > 0:  # Only include positive similarities
                cursor.execute("SELECT path FROM images WHERE rowid = ?", (int(idx) + 1,))
                result = cursor.fetchone()
                if result:
                    results.append((result[0], float(sim)))
        
        conn.close()
        print(f"📊 Found {len(results)} similar images")
        return results
    
    def image_to_image_retrieval(self, query_image_path: str, top_k: int = 6) -> List[tuple]:
        """Retrieve most similar images for an image query"""
        if self.image_index is None:
            print("🔄 Loading image index for search...")
            self.load_image_index()
        
        if self.image_index.ntotal == 0:
            raise ValueError("Image index is empty. No images to search.")
        
        print(f"🖼️ Searching for similar images to: {os.path.basename(query_image_path)}")
        print(f"📐 FAISS index dimension: {self.image_index.d}")
        
        # Encode query image
        try:
            image = Image.open(query_image_path).convert('RGB')
            print(f"✅ Successfully loaded query image: {image.size}")
            
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                vision_outputs = self.model.vision_model(**inputs)
                query_embedding = vision_outputs.pooler_output.cpu()
                
            print(f"📐 Query embedding dimension: {query_embedding.shape[1]}")
            
            # Check dimension match
            if query_embedding.shape[1] != self.image_index.d:
                raise ValueError(f"Dimension mismatch: query {query_embedding.shape[1]} vs index {self.image_index.d}")
                
        except Exception as e:
            print(f"❌ Failed to process query image: {e}")
            raise ValueError(f"Failed to process query image: {e}")
        
        # Normalize query embedding
        query_embedding = F.normalize(query_embedding, p=2, dim=1)
        
        # Search in FAISS index - get extra results to account for self-exclusion
        similarities, indices = self.image_index.search(query_embedding.numpy(), top_k + 5)
        
        print(f"🔍 FAISS search completed, found {len(indices[0])} candidates")
        
        # Get image paths from database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        results = []
        query_image_abs_path = os.path.abspath(query_image_path)
        
        for idx, sim in zip(indices[0], similarities[0]):
            if sim <= 0:  # Skip non-positive similarities
                continue
                
            cursor.execute("SELECT path FROM images WHERE rowid = ?", (int(idx) + 1,))
            result = cursor.fetchone()
            
            if result:
                result_abs_path = os.path.abspath(result[0])
                
                # Skip if it's the same image as query (self-exclusion)
                if result_abs_path == query_image_abs_path:
                    print(f"⏭️ Skipping self-match: {os.path.basename(result[0])}")
                    continue
                
                # Check if image file actually exists
                if not os.path.exists(result[0]):
                    print(f"⚠️ Image file not found: {result[0]}")
                    continue
                
                results.append((result[0], float(sim)))
                print(f"   📷 {os.path.basename(result[0])}: {sim:.4f}")
                
                # Stop when we have enough results
                if len(results) >= top_k:
                    break
        
        conn.close()
        print(f"📊 Found {len(results)} similar images after filtering")
        return results
    
    def get_database_stats(self) -> dict:
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM images")
        total_images = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM texts")
        total_texts = cursor.fetchone()[0]
        
        cursor.execute("SELECT SUM(file_size) FROM images")
        total_size = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return {
            "total_images": total_images,
            "total_texts": total_texts,
            "total_size_mb": total_size / (1024 * 1024),
            "memory_usage_mb": self.get_memory_usage()
        }
    
    def cleanup_old_embeddings(self):
        """Clean up old embedding files"""
        for file in os.listdir(self.embeddings_dir):
            if file.endswith('.pt'):
                os.remove(os.path.join(self.embeddings_dir, file))
        print("🧹 Cleaned up old embedding files")