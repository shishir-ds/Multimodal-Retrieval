# import os
# from tqdm import tqdm
# from datetime import datetime
# from models.retriever import PersistentBLIP2Retrieval

# # -------- CONFIGURATION --------
# IMAGE_DIR = "/Volumes/SSD Shishir/ML/Retrieval Fashion/fashion-dataset-3/fashion-dataset/fashion-dataset/images"
# DB_DIR = "/Users/shishir/ML/retrieval/database"
# EMBEDDING_DIR = "/Users/shishir/ML/retrieval/embeddings"
# SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
# # -------------------------------

# def find_all_images(root_dir):
#     image_paths = []
#     for root, _, files in os.walk(root_dir):
#         for file in files:
#             if (
#                 file.lower().endswith(SUPPORTED_FORMATS)
#                 and not file.startswith("._")  # <- Skip AppleDouble files
#             ):
#                 image_paths.append(os.path.join(root, file))
#     return image_paths

# def main():
#     os.makedirs(DB_DIR, exist_ok=True)
#     os.makedirs(EMBEDDING_DIR, exist_ok=True)

#     print("🚀 Initializing PersistentBLIP2Retrieval...")
#     retrieval = PersistentBLIP2Retrieval(
#         model_name="Salesforce/blip2-opt-2.7b",
#         device=None,
#         storage_dir=DB_DIR
#     )
#     retrieval.embeddings_dir = EMBEDDING_DIR  # Override if needed

#     image_paths = find_all_images(IMAGE_DIR)
#     if not image_paths:
#         print(f"❌ No images found in {IMAGE_DIR}")
#         return

#     print(f"🔍 Found {len(image_paths)} images. Starting persistent embedding and indexing...")

#     # This will encode, save, and persist all image embeddings with metadata
#     retrieval.build_image_database_persistent(image_paths)

#     print("🎉 All images embedded, indexed, and stored in the database.")

# if __name__ == "__main__":
#     main()



import os
from tqdm import tqdm
from models.retriever import PersistentBLIP2Retrieval
from datetime import datetime

# -------- CONFIGURATION --------
IMAGE_DIR = "/Volumes/SSD Shishir/ML/Retrieval Fashion/fashion-dataset-3/fashion-dataset/fashion-dataset/images"
DB_DIR = "/Users/shishir/ML/retrieval/database"
EMBEDDING_DIR = "/Users/shishir/ML/retrieval/embeddings"
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
# -------------------------------

def find_all_images(root_dir):
    image_paths = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            if (
                file.lower().endswith(SUPPORTED_FORMATS)
                and not file.startswith("._")  # <- Skip AppleDouble files
            ):
                image_paths.append(os.path.join(root, file))
    return image_paths

def main():
    os.makedirs(DB_DIR, exist_ok=True)
    os.makedirs(EMBEDDING_DIR, exist_ok=True)

    print("🚀 Initializing PersistentBLIP2Retrieval...")
    retrieval = PersistentBLIP2Retrieval(
        model_name="Salesforce/blip2-opt-2.7b",
        device="mps",
        storage_dir=DB_DIR
    )
    print("Model initialized successfully.")

    retrieval.embeddings_dir = EMBEDDING_DIR
    retrieval.batch_size = 64  # Increase batch size to leverage M4 GPU
    retrieval.chunk_size = 1000  # Optional: control how many embeddings per file

    image_paths = find_all_images(IMAGE_DIR)
    if not image_paths:
        print(f"❌ No images found in {IMAGE_DIR}")
        return

    print(f"🔍 Found {len(image_paths)} images. Starting persistent embedding and indexing...")

    retrieval.build_image_database_persistent(image_paths)

    print("🎉 All images embedded, indexed, and stored in the database.")

if __name__ == "__main__":
    main()
