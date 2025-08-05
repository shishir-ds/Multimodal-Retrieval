#!/usr/bin/env python3
"""
Database validation script for BLIP-2 Retrieval System
Run this to check if your database files are valid
"""

import os
import sqlite3
import faiss
import torch

def validate_database():
    """Validate all database components"""
    print("🔍 BLIP-2 Database Validation")
    print("=" * 40)
    
    # Check SQLite database
    print("\n📊 Checking SQLite database...")
    db_path = "database/image_metadata.db"
    
    if not os.path.exists(db_path):
        print(f"❌ Database file not found: {db_path}")
        return False
        
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if images table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='images';")
        if not cursor.fetchone():
            print("❌ Images table not found in database")
            return False
        
        # Count images
        cursor.execute("SELECT COUNT(*) FROM images")
        image_count = cursor.fetchone()[0]
        print(f"✅ Found {image_count} images in database")
        
        # Show sample data
        cursor.execute("SELECT path, filename, embedding_chunk, embedding_index FROM images LIMIT 3")
        rows = cursor.fetchall()
        print("📋 Sample entries:")
        for row in rows:
            print(f"   📷 {row[1]} (chunk: {row[2]}, index: {row[3]})")
        
        conn.close()
        
    except Exception as e:
        print(f"❌ Error reading database: {e}")
        return False
    
    # Check FAISS index
    print(f"\n🔍 Checking FAISS index...")
    index_path = "database/image_index.faiss"
    
    if not os.path.exists(index_path):
        print(f"❌ FAISS index not found: {index_path}")
        return False
        
    try:
        index = faiss.read_index(index_path)
        print(f"✅ FAISS index loaded with {index.ntotal} vectors")
        print(f"   Dimension: {index.d}")
        
        if index.ntotal != image_count:
            print(f"⚠️  Mismatch: Database has {image_count} images but index has {index.ntotal} vectors")
            
    except Exception as e:
        print(f"❌ Error loading FAISS index: {e}")
        return False
    
    # Check embedding chunks
    print(f"\n🧠 Checking embedding chunks...")
    embedding_dir = "embeddings"
    
    if not os.path.exists(embedding_dir):
        print(f"❌ Embeddings directory not found: {embedding_dir}")
        return False
    
    chunk_files = [f for f in os.listdir(embedding_dir) if f.endswith('.pt')]
    chunk_files.sort()
    
    total_embeddings = 0
    for chunk_file in chunk_files:
        chunk_path = os.path.join(embedding_dir, chunk_file)
        try:
            embeddings = torch.load(chunk_path, map_location='cpu')
            chunk_size = embeddings.shape[0]
            embedding_dim = embeddings.shape[1]
            total_embeddings += chunk_size
            print(f"✅ {chunk_file}: {chunk_size} embeddings x {embedding_dim} dims")
        except Exception as e:
            print(f"❌ Error loading {chunk_file}: {e}")
            return False
    
    print(f"\n📊 Summary:")
    print(f"   Database entries: {image_count}")
    print(f"   FAISS index size: {index.ntotal}")
    print(f"   Embedding chunks: {total_embeddings}")
    
    if image_count == index.ntotal == total_embeddings:
        print("✅ All components are consistent!")
        return True
    else:
        print("⚠️  Components have mismatched sizes - database may need rebuilding")
        return False

def test_search():
    """Test a simple search to see if everything works"""
    print(f"\n🧪 Testing search functionality...")
    
    try:
        # This mimics what the FastAPI app does
        import sys
        sys.path.append('.')
        
        # You'll need to import your retrieval class
        # Replace this with the actual import from your script
        print("💡 To test search, run your FastAPI app and try a search query")
        print("   If validation passed above, the search should work")
        
    except Exception as e:
        print(f"❌ Search test failed: {e}")

def fix_permissions():
    """Fix file permissions if needed"""
    print(f"\n🔧 Checking file permissions...")
    
    files_to_check = [
        "database/image_metadata.db",
        "database/image_index.faiss"
    ] + [f"embeddings/{f}" for f in os.listdir("embeddings") if f.endswith('.pt')]
    
    for file_path in files_to_check:
        if os.path.exists(file_path):
            # Check if file is readable
            if os.access(file_path, os.R_OK):
                print(f"✅ {file_path} - readable")
            else:
                print(f"❌ {file_path} - not readable, fixing...")
                os.chmod(file_path, 0o644)
        else:
            print(f"❌ {file_path} - not found")

if __name__ == "__main__":
    print("🚀 Starting database validation...")
    
    fix_permissions()
    
    if validate_database():
        print(f"\n🎉 Database validation successful!")
        print(f"💡 Your database should work with the FastAPI app")
        print(f"   If you're still getting errors, check the app startup logs")
    else:
        print(f"\n❌ Database validation failed")
        print(f"💡 You may need to rebuild the database")
        
    test_search()