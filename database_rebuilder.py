#!/usr/bin/env python3
"""
Rebuild SQLite database from existing embeddings and image files
This preserves your embeddings but rebuilds the metadata database
"""

import os
import sqlite3
from datetime import datetime
from PIL import Image
import torch
import faiss

def build_faiss_index_from_embeddings(embeddings_dir, index_path):
    print("🔍 Building FAISS index from saved embedding chunks...")

    all_embeddings = []
    chunk_id = 0

    while True:
        chunk_file = os.path.join(embeddings_dir, f"image_embeddings_chunk_{chunk_id}.pt")
        if not os.path.exists(chunk_file):
            break

        print(f"📂 Loading {chunk_file}")
        embeddings = torch.load(chunk_file, map_location="cpu")
        all_embeddings.append(embeddings)
        chunk_id += 1

    if not all_embeddings:
        print("❌ No embedding chunks found. Cannot build FAISS index.")
        return False

    all_tensor = torch.cat(all_embeddings, dim=0)
    all_tensor = torch.nn.functional.normalize(all_tensor, p=2, dim=1)  # Make sure normalized

    print(f"📊 Total embeddings: {all_tensor.shape[0]} | Dim: {all_tensor.shape[1]}")

    index = faiss.IndexFlatIP(all_tensor.shape[1])
    index.add(all_tensor.numpy())

    faiss.write_index(index, index_path)
    print(f"✅ FAISS index saved to {index_path}")
    return True


def rebuild_database():
    """Rebuild the SQLite database from existing files"""
    print("🔧 Rebuilding SQLite database...")
    
    # Database setup
    db_path = "database/image_metadata.db"
    
    # Backup old database
    if os.path.exists(db_path):
        backup_path = f"{db_path}.backup"
        os.rename(db_path, backup_path)
        print(f"📦 Backed up old database to {backup_path}")
    
    # Create new database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create images table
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
    
    # Create other tables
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
    
    print("✅ Created database tables")
    
    # Find all images in static/images
    image_dir = "/Volumes/SSD Shishir/ML/Retrieval Fashion/fashion-dataset-3/fashion-dataset/fashion-dataset/images"
    if not os.path.exists(image_dir):
        print(f"❌ Image directory not found: {image_dir}")
        return False
    
    image_files = []
    for filename in os.listdir(image_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')) and  not filename.startswith("._"):
            image_files.append(os.path.join(image_dir, filename))

    
    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return False
    
    print(f"📸 Found {len(image_files)} images to process")
    
    # Process images in chunks (matching embedding structure)
    chunk_size = 1000
    total_added = 0
    
    for chunk_id in range(12):  # We know you have 3 chunks
        start_idx = chunk_id * chunk_size
        end_idx = min(start_idx + chunk_size, len(image_files))
        
        if start_idx >= len(image_files):
            break
            
        chunk_files = image_files[start_idx:end_idx]
        print(f"📦 Processing chunk {chunk_id}: {len(chunk_files)} images")
        
        for idx, img_path in enumerate(chunk_files):
            try:
                # Get image metadata
                with Image.open(img_path) as img:
                    width, height = img.size
                file_size = os.path.getsize(img_path)
                filename = os.path.basename(img_path)
                
                # Insert into database
                cursor.execute('''
                    INSERT OR REPLACE INTO images 
                    (path, filename, embedding_chunk, embedding_index, width, height, file_size, processed_at, embedding_norm)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    img_path,
                    filename,
                    chunk_id,
                    idx,
                    width,
                    height,
                    file_size,
                    datetime.now(),
                    1.0  # Placeholder norm
                ))
                
                total_added += 1
                
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")
        
        conn.commit()
        print(f"✅ Chunk {chunk_id} completed")
    
    # Update processing status
    cursor.execute('''
        INSERT OR REPLACE INTO processing_status 
        (id, processed_images, last_updated) 
        VALUES (1, ?, ?)
    ''', (total_added, datetime.now()))
    
    conn.commit()
    conn.close()
    
    print(f"🎉 Database rebuild complete!")
    print(f"📊 Added {total_added} images to database")
    
    # Verify the rebuild
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM images")
    count = cursor.fetchone()[0]
    conn.close()

    build_faiss_index_from_embeddings("/Users/shishir/ML/retrieval/embeddings", "/Users/shishir/ML/retrieval/database/image_index.faiss")

    
    print(f"✅ Verification: Database now has {count} images")
    
    return count > 0

if __name__ == "__main__":
    print("🚀 Starting database rebuild...")
    
    if rebuild_database():
        print("\n🎉 Success! Your database is now fixed.")
        print("💡 Restart your FastAPI app and try searching again!")
    else:
        print("\n❌ Rebuild failed. Check the error messages above.")