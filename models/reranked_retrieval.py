
# import torch
# import open_clip
# from PIL import Image
# import numpy as np
# from typing import List, Tuple, Optional
# import os
# from .retriever import PersistentBLIP2Retrieval

# class OpenCLIPReranker:
#     def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None):
#         """
#         Initialize OpenCLIP reranker
        
#         Args:
#             model_name: OpenCLIP model variant
#                 - "ViT-B-32": Fast, good quality
#                 - "ViT-L-14": Better quality, slower
#                 - "ViT-H-14": Best quality, slowest
#             pretrained: Pretrained weights
#                 - "openai": Original OpenAI weights
#                 - "laion2b_s34b_b79k": LAION trained weights
#         """
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         print(f"Loading OpenCLIP reranker ({model_name}-{pretrained}) on {self.device}...")
        
#         self.model, _, self.preprocess = open_clip.create_model_and_transforms(
#             model_name, 
#             pretrained=pretrained,
#             device=self.device
#         )
#         self.tokenizer = open_clip.get_tokenizer(model_name)
#         self.model.eval()
        
#     def rerank_text_to_image(self, query_text: str, candidate_results: List[Tuple[str, float]], top_k: int = 6) -> List[Tuple[str, float]]:
#         """
#         Rerank text-to-image results using OpenCLIP
        
#         Args:
#             query_text: Original text query
#             candidate_results: [(image_path, blip2_score), ...] from BLIP-2
#             top_k: Number of final results
            
#         Returns:
#             Reranked results with CLIP scores
#         """
#         if not candidate_results:
#             return []
        
#         print(f"🔄 OpenCLIP reranking {len(candidate_results)} candidates for: '{query_text}'")
        
#         # Encode text query
#         text_tokens = self.tokenizer([query_text]).to(self.device)
        
#         with torch.no_grad():
#             text_features = self.model.encode_text(text_tokens)
#             text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
#         # Process candidate images
#         reranked_results = []
        
#         for img_path, blip2_score in candidate_results:
#             try:
#                 # Load and preprocess image
#                 image = Image.open(img_path).convert('RGB')
#                 image_input = self.preprocess(image).unsqueeze(0).to(self.device)
                
#                 # Encode image with CLIP
#                 with torch.no_grad():
#                     image_features = self.model.encode_image(image_input)
#                     image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
#                 # Calculate CLIP similarity
#                 clip_similarity = (text_features @ image_features.T).item()
                
#                 # Combine BLIP-2 and CLIP scores
#                 combined_score = 0.6 * clip_similarity + 0.4 * blip2_score
                
#                 reranked_results.append((img_path, combined_score, clip_similarity, blip2_score))
                
#             except Exception as e:
#                 print(f"⚠️ Error processing {img_path}: {e}")
#                 continue
        
#         # Sort by combined score
#         reranked_results.sort(key=lambda x: x[1], reverse=True)
        
#         # Return top-k with detailed scores
#         final_results = []
#         for i, (img_path, combined_score, clip_score, blip2_score) in enumerate(reranked_results[:top_k]):
#             final_results.append((img_path, combined_score))
#             print(f"   {i+1}. {os.path.basename(img_path)}: Combined={combined_score:.4f} (CLIP={clip_score:.4f}, BLIP-2={blip2_score:.4f})")
        
#         return final_results
    
#     def rerank_image_to_image(self, query_image_path: str, candidate_results: List[Tuple[str, float]], top_k: int = 6) -> List[Tuple[str, float]]:
#         """
#         Rerank image-to-image results using OpenCLIP
#         """
#         if not candidate_results:
#             return []
        
#         print(f"🔄 OpenCLIP reranking {len(candidate_results)} candidates for image: {os.path.basename(query_image_path)}")
        
#         # Encode query image
#         try:
#             query_image = Image.open(query_image_path).convert('RGB')
#             query_input = self.preprocess(query_image).unsqueeze(0).to(self.device)
            
#             with torch.no_grad():
#                 query_features = self.model.encode_image(query_input)
#                 query_features = query_features / query_features.norm(dim=-1, keepdim=True)
                
#         except Exception as e:
#             print(f"❌ Error processing query image: {e}")
#             return [(path, score) for path, score in candidate_results[:top_k]]
        
#         # Process candidate images
#         reranked_results = []
        
#         for img_path, blip2_score in candidate_results:
#             try:
#                 # Load candidate image
#                 candidate_image = Image.open(img_path).convert('RGB')
#                 candidate_input = self.preprocess(candidate_image).unsqueeze(0).to(self.device)
                
#                 # Encode with CLIP
#                 with torch.no_grad():
#                     candidate_features = self.model.encode_image(candidate_input)
#                     candidate_features = candidate_features / candidate_features.norm(dim=-1, keepdim=True)
                
#                 # Calculate CLIP similarity
#                 clip_similarity = (query_features @ candidate_features.T).item()
                
#                 # Combine scores
#                 combined_score = 0.7 * clip_similarity + 0.3 * blip2_score
                
#                 reranked_results.append((img_path, combined_score, clip_similarity, blip2_score))
                
#             except Exception as e:
#                 print(f"⚠️ Error processing {img_path}: {e}")
#                 continue
        
#         # Sort and return top-k
#         reranked_results.sort(key=lambda x: x[1], reverse=True)
        
#         final_results = []
#         for i, (img_path, combined_score, clip_score, blip2_score) in enumerate(reranked_results[:top_k]):
#             final_results.append((img_path, combined_score))
#             print(f"   {i+1}. {os.path.basename(img_path)}: Combined={combined_score:.4f} (CLIP={clip_score:.4f}, BLIP-2={blip2_score:.4f})")
        
#         return final_results

#     def rerank_multimodal(self, query_image_path: Optional[str], query_text: Optional[str], 
#                          candidate_results: List[Tuple[str, float]], top_k: int = 6,
#                          text_weight: float = 0.5) -> List[Tuple[str, float]]:
#         """
#         NEW: Rerank using both image and text queries simultaneously
        
#         Args:
#             query_image_path: Optional path to query image
#             query_text: Optional text query
#             candidate_results: [(image_path, score), ...] from initial retrieval
#             top_k: Number of final results
#             text_weight: Weight for text similarity (0.0 = image only, 1.0 = text only)
#         """
#         if not candidate_results:
#             return []
        
#         if not query_image_path and not query_text:
#             raise ValueError("Must provide either image or text query")
        
#         print(f"🔄 Multimodal OpenCLIP reranking {len(candidate_results)} candidates")
#         print(f"   📝 Text query: {query_text if query_text else 'None'}")
#         print(f"   🖼️ Image query: {os.path.basename(query_image_path) if query_image_path else 'None'}")
#         print(f"   ⚖️ Text weight: {text_weight:.2f}")
        
#         # Encode query image if provided
#         query_image_features = None
#         if query_image_path:
#             try:
#                 query_image = Image.open(query_image_path).convert('RGB')
#                 query_input = self.preprocess(query_image).unsqueeze(0).to(self.device)
                
#                 with torch.no_grad():
#                     query_image_features = self.model.encode_image(query_input)
#                     query_image_features = query_image_features / query_image_features.norm(dim=-1, keepdim=True)
                    
#             except Exception as e:
#                 print(f"❌ Error encoding query image: {e}")
#                 query_image_features = None
        
#         # Encode query text if provided
#         query_text_features = None
#         if query_text:
#             try:
#                 text_tokens = self.tokenizer([query_text]).to(self.device)
                
#                 with torch.no_grad():
#                     query_text_features = self.model.encode_text(text_tokens)
#                     query_text_features = query_text_features / query_text_features.norm(dim=-1, keepdim=True)
                    
#             except Exception as e:
#                 print(f"❌ Error encoding query text: {e}")
#                 query_text_features = None
        
#         # Process candidate images
#         reranked_results = []
        
#         for img_path, original_score in candidate_results:
#             try:
#                 # Load and encode candidate image
#                 candidate_image = Image.open(img_path).convert('RGB')
#                 candidate_input = self.preprocess(candidate_image).unsqueeze(0).to(self.device)
                
#                 with torch.no_grad():
#                     candidate_features = self.model.encode_image(candidate_input)
#                     candidate_features = candidate_features / candidate_features.norm(dim=-1, keepdim=True)
                
#                 # Calculate similarities
#                 image_similarity = 0.0
#                 text_similarity = 0.0
                
#                 if query_image_features is not None:
#                     image_similarity = (query_image_features @ candidate_features.T).item()
                
#                 if query_text_features is not None:
#                     text_similarity = (query_text_features @ candidate_features.T).item()
                
#                 # Combine similarities based on available queries
#                 if query_image_features is not None and query_text_features is not None:
#                     # Both image and text queries available
#                     multimodal_similarity = (1 - text_weight) * image_similarity + text_weight * text_similarity
#                 elif query_text_features is not None:
#                     # Text query only
#                     multimodal_similarity = text_similarity
#                 else:
#                     # Image query only
#                     multimodal_similarity = image_similarity
                
#                 # Final combined score (multimodal CLIP + original BLIP-2)
#                 final_score = 0.8 * multimodal_similarity + 0.2 * original_score
                
#                 reranked_results.append((
#                     img_path, 
#                     final_score, 
#                     multimodal_similarity, 
#                     image_similarity, 
#                     text_similarity, 
#                     original_score
#                 ))
                
#             except Exception as e:
#                 print(f"⚠️ Error processing {img_path}: {e}")
#                 continue
        
#         # Sort by final score
#         reranked_results.sort(key=lambda x: x[1], reverse=True)
        
#         # Return top-k with detailed logging
#         final_results = []
#         for i, (img_path, final_score, multimodal_sim, img_sim, text_sim, orig_score) in enumerate(reranked_results[:top_k]):
#             final_results.append((img_path, final_score))
#             print(f"   {i+1}. {os.path.basename(img_path)}: Final={final_score:.4f}")
#             print(f"      Multimodal={multimodal_sim:.4f}, Image={img_sim:.4f}, Text={text_sim:.4f}, Original={orig_score:.4f}")
        
#         return final_results


# class RerankedBLIP2Retrieval(PersistentBLIP2Retrieval):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)
        
#         # Initialize OpenCLIP reranker
#         self.reranker = OpenCLIPReranker(model_name="ViT-B-32", device=self.device)
        
#     def text_to_image_retrieval_with_reranking(self, query_text: str, top_k: int = 6, candidate_k: int = 20) -> List[tuple]:
#         """
#         Text-to-image search with OpenCLIP reranking
#         """
#         # Get more candidates from BLIP-2
#         blip2_results = self.text_to_image_retrieval(query_text, top_k=candidate_k)
        
#         if not blip2_results:
#             return []
        
#         # Rerank using OpenCLIP
#         reranked_results = self.reranker.rerank_text_to_image(query_text, blip2_results, top_k)
        
#         return reranked_results
    
#     def image_to_image_retrieval_with_reranking(self, query_image_path: str, top_k: int = 6, candidate_k: int = 20) -> List[tuple]:
#         """
#         Image-to-image search with OpenCLIP reranking
#         """
#         # Get candidates from BLIP-2
#         blip2_results = self.image_to_image_retrieval(query_image_path, top_k=candidate_k)
        
#         if not blip2_results:
#             return []
        
#         # Rerank using OpenCLIP
#         reranked_results = self.reranker.rerank_image_to_image(query_image_path, blip2_results, top_k)
        
#         return reranked_results
    
#     def multimodal_retrieval(self, query_image_path: Optional[str] = None, query_text: Optional[str] = None,
#                            top_k: int = 6, candidate_k: int = 50, text_weight: float = 0.5,
#                            fusion_strategy: str = "late") -> List[Tuple[str, float]]:
#         """
#         NEW: Multimodal retrieval combining image and text queries
        
#         Args:
#             query_image_path: Optional path to query image
#             query_text: Optional text query
#             top_k: Number of final results
#             candidate_k: Number of candidates to retrieve before reranking
#             text_weight: Weight for text vs image (0.0 = image only, 1.0 = text only)
#             fusion_strategy: 'early' (combine at embedding level) or 'late' (combine at score level)
            
#         Returns:
#             List of (image_path, combined_score) tuples
#         """
#         if not query_image_path and not query_text:
#             raise ValueError("Must provide either query_image_path or query_text (or both)")
        
#         print(f"🔍 Starting multimodal retrieval:")
#         print(f"   📝 Text: '{query_text}'" if query_text else "   📝 Text: None")
#         print(f"   🖼️ Image: {os.path.basename(query_image_path)}" if query_image_path else "   🖼️ Image: None")
#         print(f"   ⚖️ Text weight: {text_weight}")
#         print(f"   🔧 Fusion strategy: {fusion_strategy}")
        
#         if fusion_strategy == "early":
#             return self._early_fusion_retrieval(query_image_path, query_text, top_k, text_weight)
#         else:
#             return self._late_fusion_retrieval(query_image_path, query_text, top_k, candidate_k, text_weight)
    
#     def _early_fusion_retrieval(self, query_image_path: Optional[str], query_text: Optional[str],
#                               top_k: int, text_weight: float) -> List[Tuple[str, float]]:
#         """
#         Early fusion: Combine embeddings before search
#         """
#         print("🔧 Using early fusion strategy")
        
#         # Ensure index is loaded
#         if self.image_index is None:
#             self.load_image_index()
        
#         # Get embeddings for each modality
#         image_embedding = None
#         text_embedding = None
        
#         if query_image_path:
#             print("📸 Encoding query image...")
#             try:
#                 image = Image.open(query_image_path).convert('RGB')
#                 inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                
#                 with torch.no_grad():
#                     vision_outputs = self.model.vision_model(**inputs)
#                     image_embedding = vision_outputs.pooler_output.cpu()
#                     image_embedding = torch.nn.functional.normalize(image_embedding, p=2, dim=1)
                    
#             except Exception as e:
#                 print(f"❌ Error encoding image: {e}")
#                 image_embedding = None
        
#         if query_text:
#             print("📝 Encoding query text...")
#             try:
#                 # Create text-conditioned image embedding (similar to your existing approach)
#                 from PIL import Image as PILImage, ImageDraw, ImageFont
                
#                 # Create text overlay image
#                 img_size = 224
#                 text_image = PILImage.new('RGB', (img_size, img_size), color='white')
                
#                 try:
#                     draw = ImageDraw.Draw(text_image)
#                     font_size = 20
#                     try:
#                         font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
#                     except:
#                         font = ImageFont.load_default()
                    
#                     # Add text to image
#                     text_lines = query_text.split()[:4]
#                     y_offset = 50
#                     for line in text_lines:
#                         draw.text((10, y_offset), line, fill='black', font=font)
#                         y_offset += 30
                        
#                 except Exception as e:
#                     print(f"⚠️ Could not add text overlay: {e}")
                
#                 # Encode text image
#                 inputs = self.processor(images=text_image, return_tensors="pt").to(self.device)
                
#                 with torch.no_grad():
#                     vision_outputs = self.model.vision_model(**inputs)
#                     text_embedding = vision_outputs.pooler_output.cpu()
#                     text_embedding = torch.nn.functional.normalize(text_embedding, p=2, dim=1)
                    
#             except Exception as e:
#                 print(f"❌ Error encoding text: {e}")
#                 text_embedding = None
        
#         # Combine embeddings
#         if image_embedding is not None and text_embedding is not None:
#             print("🔀 Combining image and text embeddings...")
#             combined_embedding = (1 - text_weight) * image_embedding + text_weight * text_embedding
#             combined_embedding = torch.nn.functional.normalize(combined_embedding, p=2, dim=1)
#         elif image_embedding is not None:
#             print("🖼️ Using image embedding only...")
#             combined_embedding = image_embedding
#         elif text_embedding is not None:
#             print("📝 Using text embedding only...")
#             combined_embedding = text_embedding
#         else:
#             raise ValueError("Failed to create any query embedding")
        
#         # Search using combined embedding
#         print(f"🔍 Searching in {self.image_index.ntotal} images...")
#         similarities, indices = self.image_index.search(combined_embedding.numpy(), top_k)
        
#         # Format results
#         return self._format_search_results(similarities, indices)
    
#     def _late_fusion_retrieval(self, query_image_path: Optional[str], query_text: Optional[str],
#                              top_k: int, candidate_k: int, text_weight: float) -> List[Tuple[str, float]]:
#         """
#         Late fusion: Get candidates from each modality and combine at score level
#         """
#         print("🔧 Using late fusion strategy")
        
#         all_candidates = {}  # path -> best_score
        
#         # Get candidates from image query
#         if query_image_path:
#             print(f"🖼️ Getting {candidate_k//2} candidates from image query...")
#             image_candidates = self.image_to_image_retrieval(query_image_path, top_k=candidate_k//2)
            
#             for img_path, score in image_candidates:
#                 if img_path not in all_candidates or score > all_candidates[img_path]:
#                     all_candidates[img_path] = score
        
#         # Get candidates from text query
#         if query_text:
#             print(f"📝 Getting {candidate_k//2} candidates from text query...")
#             text_candidates = self.text_to_image_retrieval(query_text, top_k=candidate_k//2)
            
#             for img_path, score in text_candidates:
#                 if img_path not in all_candidates or score > all_candidates[img_path]:
#                     all_candidates[img_path] = score
        
#         if not all_candidates:
#             print("❌ No candidates found from either modality")
#             return []
        
#         candidates = list(all_candidates.items())
#         print(f"📊 Total unique candidates: {len(candidates)}")
        
#         # Multimodal reranking using OpenCLIP
#         print("🔄 Performing multimodal reranking...")
#         reranked_results = self.reranker.rerank_multimodal(
#             query_image_path, query_text, candidates, top_k, text_weight
#         )
        
#         return reranked_results
    
#     def _format_search_results(self, similarities, indices) -> List[Tuple[str, float]]:
#         """Format FAISS search results into (path, score) tuples"""
#         import sqlite3
        
#         conn = sqlite3.connect(self.db_path)
#         cursor = conn.cursor()
        
#         results = []
#         for idx, sim in zip(indices[0], similarities[0]):
#             if sim > 0:
#                 cursor.execute("SELECT path FROM images WHERE rowid = ?", (int(idx) + 1,))
#                 result = cursor.fetchone()
#                 if result and os.path.exists(result[0]):
#                     results.append((result[0], float(sim)))
        
#         conn.close()
#         return results


import torch
import open_clip
from PIL import Image
import numpy as np
from typing import List, Tuple, Optional
import os
from .retriever import PersistentBLIP2Retrieval

class OpenCLIPReranker:
    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None):
        """
        Initialize OpenCLIP reranker
        
        Args:
            model_name: OpenCLIP model variant
                - "ViT-B-32": Fast, good quality
                - "ViT-L-14": Better quality, slower
                - "ViT-H-14": Best quality, slowest
            pretrained: Pretrained weights
                - "openai": Original OpenAI weights
                - "laion2b_s34b_b79k": LAION trained weights
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading OpenCLIP reranker ({model_name}-{pretrained}) on {self.device}...")
        
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained,
            device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        
    def rerank_text_to_image(self, query_text: str, candidate_results: List[Tuple[str, float]], top_k: int = 6) -> List[Tuple[str, float]]:
        """
        Rerank text-to-image results using OpenCLIP
        
        Args:
            query_text: Original text query
            candidate_results: [(image_path, blip2_score), ...] from BLIP-2
            top_k: Number of final results
            
        Returns:
            Reranked results with CLIP scores
        """
        if not candidate_results:
            return []
        
        print(f"🔄 OpenCLIP reranking {len(candidate_results)} candidates for: '{query_text}'")
        
        # Encode text query
        text_tokens = self.tokenizer([query_text]).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Process candidate images
        reranked_results = []
        
        for img_path, blip2_score in candidate_results:
            try:
                # Load and preprocess image
                image = Image.open(img_path).convert('RGB')
                image_input = self.preprocess(image).unsqueeze(0).to(self.device)
                
                # Encode image with CLIP
                with torch.no_grad():
                    image_features = self.model.encode_image(image_input)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Calculate CLIP similarity
                clip_similarity = (text_features @ image_features.T).item()
                
                # Combine BLIP-2 and CLIP scores
                combined_score = 0.6 * clip_similarity + 0.4 * blip2_score
                
                reranked_results.append((img_path, combined_score, clip_similarity, blip2_score))
                
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")
                continue
        
        # Sort by combined score
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k with detailed scores
        final_results = []
        for i, (img_path, combined_score, clip_score, blip2_score) in enumerate(reranked_results[:top_k]):
            final_results.append((img_path, combined_score))
            print(f"   {i+1}. {os.path.basename(img_path)}: Combined={combined_score:.4f} (CLIP={clip_score:.4f}, BLIP-2={blip2_score:.4f})")
        
        return final_results
    
    def rerank_image_to_image(self, query_image_path: str, candidate_results: List[Tuple[str, float]], top_k: int = 6) -> List[Tuple[str, float]]:
        """
        Rerank image-to-image results using OpenCLIP
        """
        if not candidate_results:
            return []
        
        print(f"🔄 OpenCLIP reranking {len(candidate_results)} candidates for image: {os.path.basename(query_image_path)}")
        
        # Encode query image
        try:
            query_image = Image.open(query_image_path).convert('RGB')
            query_input = self.preprocess(query_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                query_features = self.model.encode_image(query_input)
                query_features = query_features / query_features.norm(dim=-1, keepdim=True)
                
        except Exception as e:
            print(f"❌ Error processing query image: {e}")
            return [(path, score) for path, score in candidate_results[:top_k]]
        
        # Process candidate images
        reranked_results = []
        
        for img_path, blip2_score in candidate_results:
            try:
                # Load candidate image
                candidate_image = Image.open(img_path).convert('RGB')
                candidate_input = self.preprocess(candidate_image).unsqueeze(0).to(self.device)
                
                # Encode with CLIP
                with torch.no_grad():
                    candidate_features = self.model.encode_image(candidate_input)
                    candidate_features = candidate_features / candidate_features.norm(dim=-1, keepdim=True)
                
                # Calculate CLIP similarity
                clip_similarity = (query_features @ candidate_features.T).item()
                
                # Combine scores
                combined_score = 0.7 * clip_similarity + 0.3 * blip2_score
                
                reranked_results.append((img_path, combined_score, clip_similarity, blip2_score))
                
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")
                continue
        
        # Sort and return top-k
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        final_results = []
        for i, (img_path, combined_score, clip_score, blip2_score) in enumerate(reranked_results[:top_k]):
            final_results.append((img_path, combined_score))
            print(f"   {i+1}. {os.path.basename(img_path)}: Combined={combined_score:.4f} (CLIP={clip_score:.4f}, BLIP-2={blip2_score:.4f})")
        
        return final_results

    def rerank_multimodal(self, query_image_path: Optional[str], query_text: Optional[str], 
                         candidate_results: List[Tuple[str, float]], top_k: int = 6,
                         text_weight: float = 0.5) -> List[Tuple[str, float]]:
        """
        NEW: Rerank using both image and text queries simultaneously
        
        Args:
            query_image_path: Optional path to query image
            query_text: Optional text query
            candidate_results: [(image_path, score), ...] from initial retrieval
            top_k: Number of final results
            text_weight: Weight for text similarity (0.0 = image only, 1.0 = text only)
        """
        if not candidate_results:
            return []
        
        if not query_image_path and not query_text:
            raise ValueError("Must provide either image or text query")
        
        print(f"🔄 Multimodal OpenCLIP reranking {len(candidate_results)} candidates")
        print(f"   📝 Text query: {query_text if query_text else 'None'}")
        print(f"   🖼️ Image query: {os.path.basename(query_image_path) if query_image_path else 'None'}")
        print(f"   ⚖️ Text weight: {text_weight:.2f}")
        
        # Encode query image if provided
        query_image_features = None
        if query_image_path:
            try:
                query_image = Image.open(query_image_path).convert('RGB')
                query_input = self.preprocess(query_image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    query_image_features = self.model.encode_image(query_input)
                    query_image_features = query_image_features / query_image_features.norm(dim=-1, keepdim=True)
                    
            except Exception as e:
                print(f"❌ Error encoding query image: {e}")
                query_image_features = None
        
        # Encode query text if provided
        query_text_features = None
        if query_text:
            try:
                text_tokens = self.tokenizer([query_text]).to(self.device)
                
                with torch.no_grad():
                    query_text_features = self.model.encode_text(text_tokens)
                    query_text_features = query_text_features / query_text_features.norm(dim=-1, keepdim=True)
                    
            except Exception as e:
                print(f"❌ Error encoding query text: {e}")
                query_text_features = None
        
        # Process candidate images
        reranked_results = []
        
        for img_path, original_score in candidate_results:
            try:
                # Load and encode candidate image
                candidate_image = Image.open(img_path).convert('RGB')
                candidate_input = self.preprocess(candidate_image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    candidate_features = self.model.encode_image(candidate_input)
                    candidate_features = candidate_features / candidate_features.norm(dim=-1, keepdim=True)
                
                # Calculate similarities
                image_similarity = 0.0
                text_similarity = 0.0
                
                if query_image_features is not None:
                    image_similarity = (query_image_features @ candidate_features.T).item()
                
                if query_text_features is not None:
                    text_similarity = (query_text_features @ candidate_features.T).item()
                
                # Combine similarities based on available queries
                if query_image_features is not None and query_text_features is not None:
                    # Both image and text queries available
                    multimodal_similarity = (1 - text_weight) * image_similarity + text_weight * text_similarity
                elif query_text_features is not None:
                    # Text query only
                    multimodal_similarity = text_similarity
                else:
                    # Image query only
                    multimodal_similarity = image_similarity
                
                # Final combined score (multimodal CLIP + original BLIP-2)
                final_score = 0.8 * multimodal_similarity + 0.2 * original_score
                
                reranked_results.append((
                    img_path, 
                    final_score, 
                    multimodal_similarity, 
                    image_similarity, 
                    text_similarity, 
                    original_score
                ))
                
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")
                continue
        
        # Sort by final score
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k with detailed logging
        final_results = []
        for i, (img_path, final_score, multimodal_sim, img_sim, text_sim, orig_score) in enumerate(reranked_results[:top_k]):
            final_results.append((img_path, final_score))
            print(f"   {i+1}. {os.path.basename(img_path)}: Final={final_score:.4f}")
            print(f"      Multimodal={multimodal_sim:.4f}, Image={img_sim:.4f}, Text={text_sim:.4f}, Original={orig_score:.4f}")
        
        return final_results


class RerankedBLIP2Retrieval(PersistentBLIP2Retrieval):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Initialize OpenCLIP reranker
        self.reranker = OpenCLIPReranker(model_name="ViT-B-32", device=self.device)
        
    def text_to_image_retrieval_with_reranking(self, query_text: str, top_k: int = 6, candidate_k: int = 20) -> List[tuple]:
        """
        Text-to-image search with OpenCLIP reranking
        """
        # Get more candidates from BLIP-2
        blip2_results = self.text_to_image_retrieval(query_text, top_k=candidate_k)
        
        if not blip2_results:
            return []
        
        # Rerank using OpenCLIP
        reranked_results = self.reranker.rerank_text_to_image(query_text, blip2_results, top_k)
        
        return reranked_results
    
    def image_to_image_retrieval_with_reranking(self, query_image_path: str, top_k: int = 6, candidate_k: int = 20) -> List[tuple]:
        """
        Image-to-image search with OpenCLIP reranking
        """
        # Get candidates from BLIP-2
        blip2_results = self.image_to_image_retrieval(query_image_path, top_k=candidate_k)
        
        if not blip2_results:
            return []
        
        # Rerank using OpenCLIP
        reranked_results = self.reranker.rerank_image_to_image(query_image_path, blip2_results, top_k)
        
        return reranked_results
    
    def multimodal_retrieval(self, query_image_path: Optional[str] = None, query_text: Optional[str] = None,
                           top_k: int = 6, candidate_k: int = 50, text_weight: float = 0.5,
                           fusion_strategy: str = "late") -> List[Tuple[str, float]]:
        """
        NEW: Multimodal retrieval combining image and text queries
        
        Args:
            query_image_path: Optional path to query image
            query_text: Optional text query
            top_k: Number of final results
            candidate_k: Number of candidates to retrieve before reranking
            text_weight: Weight for text vs image (0.0 = image only, 1.0 = text only)
            fusion_strategy: 'early' (combine at embedding level) or 'late' (combine at score level)
            
        Returns:
            List of (image_path, combined_score) tuples
        """
        if not query_image_path and not query_text:
            raise ValueError("Must provide either query_image_path or query_text (or both)")
        
        print(f"🔍 Starting multimodal retrieval:")
        print(f"   📝 Text: '{query_text}'" if query_text else "   📝 Text: None")
        print(f"   🖼️ Image: {os.path.basename(query_image_path)}" if query_image_path else "   🖼️ Image: None")
        print(f"   ⚖️ Text weight: {text_weight}")
        print(f"   🔧 Fusion strategy: {fusion_strategy}")
        
        if fusion_strategy == "early":
            return self._early_fusion_retrieval(query_image_path, query_text, top_k, text_weight)
        else:
            return self._late_fusion_retrieval(query_image_path, query_text, top_k, candidate_k, text_weight)
    
    def _early_fusion_retrieval(self, query_image_path: Optional[str], query_text: Optional[str],
                              top_k: int, text_weight: float) -> List[Tuple[str, float]]:
        """
        Early fusion: Combine embeddings before search
        """
        print("🔧 Using early fusion strategy")
        
        # Ensure index is loaded
        if self.image_index is None:
            self.load_image_index()
        
        # Get embeddings for each modality
        image_embedding = None
        text_embedding = None
        
        if query_image_path:
            print("📸 Encoding query image...")
            try:
                image = Image.open(query_image_path).convert('RGB')
                inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    vision_outputs = self.model.vision_model(**inputs)
                    image_embedding = vision_outputs.pooler_output.cpu()
                    image_embedding = torch.nn.functional.normalize(image_embedding, p=2, dim=1)
                    
            except Exception as e:
                print(f"❌ Error encoding image: {e}")
                image_embedding = None
        
        if query_text:
            print("📝 Encoding query text...")
            try:
                # Create text-conditioned image embedding (similar to your existing approach)
                from PIL import Image as PILImage, ImageDraw, ImageFont
                
                # Create text overlay image
                img_size = 224
                text_image = PILImage.new('RGB', (img_size, img_size), color='white')
                
                try:
                    draw = ImageDraw.Draw(text_image)
                    font_size = 20
                    try:
                        font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
                    except:
                        font = ImageFont.load_default()
                    
                    # Add text to image
                    text_lines = query_text.split()[:4]
                    y_offset = 50
                    for line in text_lines:
                        draw.text((10, y_offset), line, fill='black', font=font)
                        y_offset += 30
                        
                except Exception as e:
                    print(f"⚠️ Could not add text overlay: {e}")
                
                # Encode text image
                inputs = self.processor(images=text_image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    vision_outputs = self.model.vision_model(**inputs)
                    text_embedding = vision_outputs.pooler_output.cpu()
                    text_embedding = torch.nn.functional.normalize(text_embedding, p=2, dim=1)
                    
            except Exception as e:
                print(f"❌ Error encoding text: {e}")
                text_embedding = None
        
        # Combine embeddings
        if image_embedding is not None and text_embedding is not None:
            print("🔀 Combining image and text embeddings...")
            combined_embedding = (1 - text_weight) * image_embedding + text_weight * text_embedding
            combined_embedding = torch.nn.functional.normalize(combined_embedding, p=2, dim=1)
        elif image_embedding is not None:
            print("🖼️ Using image embedding only...")
            combined_embedding = image_embedding
        elif text_embedding is not None:
            print("📝 Using text embedding only...")
            combined_embedding = text_embedding
        else:
            raise ValueError("Failed to create any query embedding")
        
        # Search using combined embedding
        print(f"🔍 Searching in {self.image_index.ntotal} images...")
        similarities, indices = self.image_index.search(combined_embedding.numpy(), top_k)
        
        # Format results
        return self._format_search_results(similarities, indices)
    
    def _late_fusion_retrieval(self, query_image_path: Optional[str], query_text: Optional[str],
                             top_k: int, candidate_k: int, text_weight: float) -> List[Tuple[str, float]]:
        """
        Late fusion: Get candidates from each modality and combine at score level
        """
        print("🔧 Using late fusion strategy")
        
        all_candidates = {}  # path -> best_score
        
        # Get candidates from image query
        if query_image_path:
            print(f"🖼️ Getting {candidate_k//2} candidates from image query...")
            image_candidates = self.image_to_image_retrieval(query_image_path, top_k=candidate_k//2)
            
            for img_path, score in image_candidates:
                if img_path not in all_candidates or score > all_candidates[img_path]:
                    all_candidates[img_path] = score
        
        # Get candidates from text query
        if query_text:
            print(f"📝 Getting {candidate_k//2} candidates from text query...")
            text_candidates = self.text_to_image_retrieval(query_text, top_k=candidate_k//2)
            
            for img_path, score in text_candidates:
                if img_path not in all_candidates or score > all_candidates[img_path]:
                    all_candidates[img_path] = score
        
        if not all_candidates:
            print("❌ No candidates found from either modality")
            return []
        
        candidates = list(all_candidates.items())
        print(f"📊 Total unique candidates: {len(candidates)}")
        
        # Multimodal reranking using OpenCLIP
        print("🔄 Performing multimodal reranking...")
        reranked_results = self.reranker.rerank_multimodal(
            query_image_path, query_text, candidates, top_k, text_weight
        )
        
        return reranked_results
    
    def _format_search_results(self, similarities, indices) -> List[Tuple[str, float]]:
        """Format FAISS search results into (path, score) tuples"""
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if sim > 0:
                cursor.execute("SELECT path FROM images WHERE rowid = ?", (int(idx) + 1,))
                result = cursor.fetchone()
                if result and os.path.exists(result[0]):
                    results.append((result[0], float(sim)))
        
        conn.close()
        return results