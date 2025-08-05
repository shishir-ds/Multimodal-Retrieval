import os
import shutil
import uuid
from pathlib import Path
from PIL import Image
from typing import List, Set

def find_and_transfer_images(
    source_dir: str = "/Users/shishir/ML/retrieval/data",
    destination_dir: str = "/Users/shishir/ML/retrieval/static/images",
    preserve_structure: bool = False,
    convert_to_jpg: bool = True,
    max_size: tuple = (1024, 1024)
) -> List[str]:
    """
    Recursively find all images in source directory and transfer to destination.
    
    Args:
        source_dir: Source directory to search for images
        destination_dir: Destination directory for images
        preserve_structure: Whether to maintain folder structure
        convert_to_jpg: Convert all images to JPG format
        max_size: Maximum image size (width, height) for optimization
    
    Returns:
        List of transferred image paths
    """
    
    # Supported image extensions
    image_extensions: Set[str] = {
        '.jpg', '.jpeg', '.png', '.gif', '.bmp', 
        '.tiff', '.tif', '.webp', '.ico', '.svg'
    }
    
    # Create destination directory if it doesn't exist
    Path(destination_dir).mkdir(parents=True, exist_ok=True)
    
    transferred_files = []
    failed_transfers = []
    
    print(f"🔍 Scanning for images in: {source_dir}")
    print(f"📁 Destination: {destination_dir}")
    print(f"🏗️  Preserve structure: {preserve_structure}")
    print(f"🔄 Convert to JPG: {convert_to_jpg}")
    print(f"📏 Max size: {max_size}")
    print("-" * 60)
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            file_path = os.path.join(root, file)
            file_extension = Path(file).suffix.lower()
            
            # Check if file is an image
            if file_extension in image_extensions:
                try:
                    # Generate destination path
                    if preserve_structure:
                        # Maintain folder structure
                        relative_path = os.path.relpath(root, source_dir)
                        dest_subdir = os.path.join(destination_dir, relative_path)
                        Path(dest_subdir).mkdir(parents=True, exist_ok=True)
                        
                        if convert_to_jpg and file_extension != '.jpg':
                            dest_filename = f"{Path(file).stem}.jpg"
                        else:
                            dest_filename = file
                            
                        dest_path = os.path.join(dest_subdir, dest_filename)
                    else:
                        # Flatten structure with unique names
                        unique_id = str(uuid.uuid4())[:8]
                        original_stem = Path(file).stem
                        
                        if convert_to_jpg:
                            dest_filename = f"{original_stem}_{unique_id}.jpg"
                        else:
                            dest_filename = f"{original_stem}_{unique_id}{file_extension}"
                            
                        dest_path = os.path.join(destination_dir, dest_filename)
                    
                    # Process and copy the image
                    if convert_to_jpg or max_size:
                        # Open image with PIL for processing
                        with Image.open(file_path) as img:
                            # Convert to RGB if necessary
                            if img.mode in ('RGBA', 'LA', 'P'):
                                # Create white background for transparency
                                background = Image.new('RGB', img.size, (255, 255, 255))
                                if img.mode == 'P':
                                    img = img.convert('RGBA')
                                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                                img = background
                            elif img.mode != 'RGB':
                                img = img.convert('RGB')
                            
                            # Resize if image is too large
                            if max_size and (img.width > max_size[0] or img.height > max_size[1]):
                                img.thumbnail(max_size, Image.Resampling.LANCZOS)
                            
                            # Save processed image
                            if convert_to_jpg:
                                img.save(dest_path, 'JPEG', quality=90, optimize=True)
                            else:
                                img.save(dest_path, quality=90, optimize=True)
                    else:
                        # Simple copy without processing
                        shutil.copy2(file_path, dest_path)
                    
                    transferred_files.append(dest_path)
                    
                    # Show progress
                    relative_source = os.path.relpath(file_path, source_dir)
                    relative_dest = os.path.relpath(dest_path, destination_dir)
                    print(f"✅ {relative_source} → {relative_dest}")
                    
                except Exception as e:
                    failed_transfers.append((file_path, str(e)))
                    print(f"❌ Failed to process {file_path}: {e}")
    
    # Summary
    print("-" * 60)
    print(f"📊 Transfer Summary:")
    print(f"   ✅ Successfully transferred: {len(transferred_files)} images")
    print(f"   ❌ Failed transfers: {len(failed_transfers)}")
    print(f"   📁 Total size: {get_directory_size(destination_dir):.2f} MB")
    
    if failed_transfers:
        print(f"\n❌ Failed files:")
        for failed_file, error in failed_transfers[:10]:  # Show first 10 failures
            print(f"   {failed_file}: {error}")
        if len(failed_transfers) > 10:
            print(f"   ... and {len(failed_transfers) - 10} more")
    
    return transferred_files

def get_directory_size(directory: str) -> float:
    """Get total size of directory in MB"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(directory):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)  # Convert to MB

def create_image_metadata(image_paths: List[str], output_file: str = None) -> List[dict]:
    """
    Create metadata for transferred images (useful for BLIP-2 database)
    
    Args:
        image_paths: List of image file paths
        output_file: Optional file to save metadata as JSON
    
    Returns:
        List of image metadata dictionaries
    """
    import json
    from datetime import datetime
    
    metadata = []
    
    for img_path in image_paths:
        try:
            with Image.open(img_path) as img:
                metadata.append({
                    "path": img_path,
                    "filename": os.path.basename(img_path),
                    "size": img.size,
                    "mode": img.mode,
                    "format": img.format,
                    "file_size": os.path.getsize(img_path),
                    "processed_at": datetime.now().isoformat()
                })
        except Exception as e:
            print(f"Warning: Could not read metadata for {img_path}: {e}")
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"📄 Metadata saved to: {output_file}")
    
    return metadata

def main():
    """Main function to run the image transfer"""
    
    # Configuration
    SOURCE_DIR = "/Users/shishir/ML/retrieval/data"
    DEST_DIR = "/Users/shishir/ML/retrieval/static/images"
    
    # Check if source directory exists
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ Source directory does not exist: {SOURCE_DIR}")
        return
    
    print("🚀 Starting image transfer process...")
    print("=" * 60)
    
    # Transfer images
    transferred_images = find_and_transfer_images(
        source_dir=SOURCE_DIR,
        destination_dir=DEST_DIR,
        preserve_structure=False,  # Flatten structure for easier retrieval
        convert_to_jpg=True,       # Convert all to JPG for consistency
        max_size=(1024, 1024)      # Resize large images for faster processing
    )
    
    # Create metadata file
    if transferred_images:
        metadata_file = os.path.join(DEST_DIR, "image_metadata.json")
        create_image_metadata(transferred_images, metadata_file)
        
        print(f"\n🎉 Image transfer completed!")
        print(f"📁 Images available at: {DEST_DIR}")
        print(f"📄 Metadata file: {metadata_file}")
        print(f"\n💡 You can now run your BLIP-2 FastAPI app and it will automatically")
        print(f"   detect and index these images for retrieval!")
    else:
        print("⚠️  No images were transferred. Check your source directory.")

# Additional utility functions
def clean_destination(dest_dir: str):
    """Clean destination directory before transfer"""
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    print(f"🧹 Cleaned destination directory: {dest_dir}")

def preview_images(source_dir: str, limit: int = 10):
    """Preview images that will be transferred"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
    
    found_images = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                found_images.append(os.path.join(root, file))
                if len(found_images) >= limit:
                    break
        if len(found_images) >= limit:
            break
    
    print(f"🔍 Preview of images to be transferred (showing first {min(limit, len(found_images))}):")
    for img in found_images[:limit]:
        relative_path = os.path.relpath(img, source_dir)
        print(f"   📸 {relative_path}")
    
    return found_images

if __name__ == "__main__":
    # Uncomment these lines for additional functionality:
    
    # Preview images before transfer
    preview_images("/Users/shishir/ML/retrieval/data", limit=20)
    
    # Optionally clean destination first
    # clean_destination("/Users/shishir/ML/retrieval/static/images")
    
    # Run the main transfer
    main()