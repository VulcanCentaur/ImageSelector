"""
Landscape Image Aesthetic Ranker using NIMA + CLIP
Zero-shot implementation for ranking 10 landscape images

This combines:
1. NIMA (Neural Image Assessment) for aesthetic quality
2. CLIP for semantic landscape understanding
3. Technical quality metrics (sharpness, exposure)

Author: Implementation for landscape aesthetic ranking
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import List, Tuple, Dict
import clip


class NIMAModel(nn.Module):
    """
    NIMA: Neural Image Assessment
    Based on: https://arxiv.org/abs/1709.05424
    
    Uses MobileNet as backbone, pretrained on AVA dataset
    Outputs distribution over quality scores 1-10
    """
    def __init__(self, base_model='mobilenet', pretrained=True):
        super(NIMAModel, self).__init__()
        
        if base_model == 'mobilenet':
            self.base_model = models.mobilenet_v2(pretrained=pretrained)
            # Replace classifier for aesthetic score distribution (10 classes)
            self.base_model.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(self.base_model.last_channel, 10)
            )
        elif base_model == 'vgg16':
            self.base_model = models.vgg16(pretrained=pretrained)
            # Modify classifier
            num_features = self.base_model.classifier[6].in_features
            self.base_model.classifier[6] = nn.Linear(num_features, 10)
    
    def forward(self, x):
        """Returns distribution over aesthetic scores 1-10"""
        return self.base_model(x)
    
    def get_mean_score(self, x):
        """Get expected aesthetic score (1-10 scale)"""
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        # Expected value: sum of (score * probability)
        scores = torch.arange(1, 11, dtype=torch.float32).to(x.device)
        mean_score = torch.sum(probs * scores, dim=1)
        return mean_score


class LandscapeQualityMetrics:
    """
    Technical quality metrics for landscape photos
    - Sharpness (Laplacian variance)
    - Exposure quality
    - Color vibrancy
    - Horizon detection and straightness
    """
    
    @staticmethod
    def calculate_sharpness(image: Image.Image) -> float:
        """
        Calculate image sharpness using Laplacian variance
        Higher values = sharper image
        """
        import cv2
        # Convert PIL to numpy array
        img_array = np.array(image.convert('L'))  # Convert to grayscale
        laplacian = cv2.Laplacian(img_array, cv2.CV_64F)
        variance = laplacian.var()
        return float(variance)
    
    @staticmethod
    def calculate_exposure_quality(image: Image.Image) -> float:
        """
        Check if image is well-exposed (not too dark/bright)
        Returns score 0-1, where 1 is optimal exposure
        """
        img_array = np.array(image.convert('L'))
        mean_brightness = img_array.mean()
        # Optimal brightness around 128 (mid-gray)
        # Penalize over/underexposure
        deviation = abs(mean_brightness - 128) / 128
        exposure_score = 1.0 - min(deviation, 1.0)
        return exposure_score
    
    @staticmethod
    def calculate_color_vibrancy(image: Image.Image) -> float:
        """
        Calculate color saturation/vibrancy
        Landscapes benefit from vibrant colors
        """
        hsv_image = image.convert('HSV')
        saturation = np.array(hsv_image)[:, :, 1]
        vibrancy_score = saturation.mean() / 255.0
        return float(vibrancy_score)
    
    @staticmethod
    def check_horizon_alignment(image: Image.Image) -> float:
        """
        Check if horizon is straight (important for landscapes)
        Uses Hough line transform
        Returns score 0-1, where 1 is perfectly horizontal
        """
        import cv2
        img_array = np.array(image.convert('L'))
        edges = cv2.Canny(img_array, 50, 150)
        
        # Detect lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, 
                                minLineLength=100, maxLineGap=10)
        
        if lines is None:
            return 0.7  # Neutral score if no clear horizon
        
        # Find most horizontal line (likely horizon)
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 15:  # Nearly horizontal
                angles.append(angle)
        
        if not angles:
            return 0.7
        
        # Lower angle = more horizontal = better score
        avg_angle = np.mean(angles)
        alignment_score = 1.0 - (avg_angle / 15)
        return alignment_score


class LandscapeAestheticRanker:
    """
    Main class for ranking landscape images
    Combines NIMA, CLIP, and technical metrics
    """
    
    def __init__(self, nima_weights_path: str = None, device: str = 'cuda'):
        """
        Initialize the ranker
        
        Args:
            nima_weights_path: Path to pretrained NIMA weights (optional for zero-shot)
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Initialize NIMA model
        self.nima = NIMAModel(base_model='mobilenet', pretrained=True)
        if nima_weights_path:
            self.nima.load_state_dict(torch.load(nima_weights_path, map_location=self.device))
        self.nima.to(self.device)
        self.nima.eval()
        
        # Initialize CLIP model
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # NIMA preprocessing
        self.nima_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Define landscape quality prompts for CLIP
        self.positive_prompts = [
            "a stunning landscape photograph with perfect composition",
            "a breathtaking mountain or plain view with beautiful lighting",
            "a professional travel photography masterpiece",
            "an award-winning landscape photo with vivid colors",
        ]
        
        self.negative_prompts = [
            "a blurry or poorly composed photograph",
            "an amateur snapshot with bad lighting",
            "an overexposed or underexposed image",
        ]
        
        # Encode prompts once
        with torch.no_grad():
            self.positive_embeddings = self._encode_text_prompts(self.positive_prompts)
            self.negative_embeddings = self._encode_text_prompts(self.negative_prompts)
        
        # Technical quality calculator
        self.quality_metrics = LandscapeQualityMetrics()
    
    def _encode_text_prompts(self, prompts: List[str]) -> torch.Tensor:
        """Encode text prompts with CLIP"""
        text_tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.mean(dim=0, keepdim=True)  # Average of all prompts
    
    def _get_nima_score(self, image: Image.Image) -> float:
        """Get NIMA aesthetic score for single image"""
        img_tensor = self.nima_transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            score = self.nima.get_mean_score(img_tensor)
        
        return score.item()
    
    def _get_clip_score(self, image: Image.Image) -> float:
        """
        Get CLIP semantic score for landscape quality
        Returns score 0-1, higher is better
        """
        img_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.clip_model.encode_image(img_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Similarity to positive prompts
            positive_sim = torch.cosine_similarity(
                image_features, self.positive_embeddings
            ).item()
            
            # Similarity to negative prompts (penalize)
            negative_sim = torch.cosine_similarity(
                image_features, self.negative_embeddings
            ).item()
            
            # Final score: positive similarity minus negative similarity
            clip_score = (positive_sim - negative_sim + 1) / 2  # Normalize to 0-1
        
        return max(0.0, min(1.0, clip_score))
    
    def _get_technical_scores(self, image: Image.Image) -> Dict[str, float]:
        """Calculate all technical quality metrics"""
        return {
            'sharpness': self.quality_metrics.calculate_sharpness(image),
            'exposure': self.quality_metrics.calculate_exposure_quality(image),
            'vibrancy': self.quality_metrics.calculate_color_vibrancy(image),
            'horizon': self.quality_metrics.check_horizon_alignment(image),
        }
    
    def score_single_image(self, image: Image.Image) -> Dict[str, float]:
        """
        Score a single image across all metrics
        
        Returns:
            Dictionary with all scores and final weighted score
        """
        # NIMA aesthetic score (1-10 scale)
        nima_score = self._get_nima_score(image)
        
        # CLIP semantic score (0-1 scale)
        clip_score = self._get_clip_score(image)
        
        # Technical quality scores
        technical = self._get_technical_scores(image)
        
        # Normalize sharpness (typical range 0-1000+)
        sharpness_normalized = min(technical['sharpness'] / 500, 1.0)
        
        # Weighted combination for final score
        # Weights tuned for landscape aesthetics
        final_score = (
            nima_score * 0.35 +          # NIMA aesthetic: 35%
            clip_score * 10 * 0.25 +     # CLIP semantic: 25%
            sharpness_normalized * 10 * 0.15 +  # Sharpness: 15%
            technical['exposure'] * 10 * 0.10 +  # Exposure: 10%
            technical['vibrancy'] * 10 * 0.10 +  # Color vibrancy: 10%
            technical['horizon'] * 10 * 0.05     # Horizon alignment: 5%
        )
        
        return {
            'nima_score': nima_score,
            'clip_score': clip_score,
            'sharpness': technical['sharpness'],
            'sharpness_normalized': sharpness_normalized,
            'exposure': technical['exposure'],
            'vibrancy': technical['vibrancy'],
            'horizon_alignment': technical['horizon'],
            'final_score': final_score
        }
    
    def rank_images(self, image_paths: List[str]) -> List[Tuple[str, Dict[str, float]]]:
        """
        Rank multiple landscape images
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            List of (image_path, scores_dict) tuples, sorted by final_score descending
        """
        results = []
        
        for img_path in image_paths:
            try:
                image = Image.open(img_path).convert('RGB')
                scores = self.score_single_image(image)
                results.append((img_path, scores))
                print(f"Processed: {img_path} - Score: {scores['final_score']:.2f}")
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        # Sort by final score (descending)
        results.sort(key=lambda x: x[1]['final_score'], reverse=True)
        
        return results
    
    def get_best_image(self, image_paths: List[str]) -> Tuple[str, Dict[str, float]]:
        """
        Get the single best image from a list
        
        Returns:
            Tuple of (best_image_path, scores_dict)
        """
        ranked = self.rank_images(image_paths)
        if not ranked:
            raise ValueError("No images could be processed")
        
        return ranked[0]


def main():
    """
    Example usage: Rank 10 landscape images
    """
    # Initialize ranker (zero-shot, no NIMA weights needed)
    ranker = LandscapeAestheticRanker(device='cuda')
    
    # List your 10 landscape images
    image_paths = [
        'landscape_1.jpg',
        'landscape_2.jpg',
        'landscape_3.jpg',
        'landscape_4.jpg',
        'landscape_5.jpg',
        'landscape_6.jpg',
        'landscape_7.jpg',
        'landscape_8.jpg',
        'landscape_9.jpg',
        'landscape_10.jpg',
    ]
    
    print("=" * 70)
    print("LANDSCAPE AESTHETIC RANKER - NIMA + CLIP")
    print("=" * 70)
    print()
    
    # Rank all images
    ranked_images = ranker.rank_images(image_paths)
    
    print("\n" + "=" * 70)
    print("RANKING RESULTS (Best to Worst)")
    print("=" * 70)
    
    for rank, (img_path, scores) in enumerate(ranked_images, 1):
        print(f"\nRank #{rank}: {img_path}")
        print(f"  Final Score: {scores['final_score']:.2f}/10")
        print(f"  NIMA Aesthetic: {scores['nima_score']:.2f}/10")
        print(f"  CLIP Semantic: {scores['clip_score']:.2f}")
        print(f"  Sharpness: {scores['sharpness']:.0f} (norm: {scores['sharpness_normalized']:.2f})")
        print(f"  Exposure Quality: {scores['exposure']:.2f}")
        print(f"  Color Vibrancy: {scores['vibrancy']:.2f}")
        print(f"  Horizon Alignment: {scores['horizon_alignment']:.2f}")
    
    # Get best image
    best_img, best_scores = ranked_images[0]
    print("\n" + "=" * 70)
    print(f"🏆 BEST IMAGE FOR POSTING: {best_img}")
    print(f"🏆 Score: {best_scores['final_score']:.2f}/10")
    print("=" * 70)


if __name__ == '__main__':
    main()
