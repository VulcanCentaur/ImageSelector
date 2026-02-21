"""
Example usage of the Landscape Aesthetic Ranker
Demonstrates different ways to use the system
"""

from landscape_ranker import LandscapeAestheticRanker
from PIL import Image
import os

def example_1_basic_usage():
    """Example 1: Basic usage - rank 10 images and get the best"""
    print("=" * 70)
    print("EXAMPLE 1: Basic Usage")
    print("=" * 70)
    
    # Initialize ranker
    ranker = LandscapeAestheticRanker(device='cpu')  # Use 'cuda' if GPU available
    
    # Your landscape images
    image_paths = [
        'mountain1.jpg',
        'mountain2.jpg',
        'plain1.jpg',
        'plain2.jpg',
        'mountain3.jpg',
        'plain3.jpg',
        'mountain4.jpg',
        'plain4.jpg',
        'mountain5.jpg',
        'plain5.jpg',
    ]
    
    # Get the best image
    best_image, scores = ranker.get_best_image(image_paths)
    
    print(f"\n🏆 Best image for posting: {best_image}")
    print(f"📊 Final Score: {scores['final_score']:.2f}/10")
    print(f"   - NIMA Aesthetic: {scores['nima_score']:.2f}/10")
    print(f"   - CLIP Semantic: {scores['clip_score']:.2f}/1.0")
    print(f"   - Sharpness: {scores['sharpness']:.0f}")
    print(f"   - Exposure: {scores['exposure']:.2f}/1.0")
    print(f"   - Vibrancy: {scores['vibrancy']:.2f}/1.0")
    print(f"   - Horizon: {scores['horizon_alignment']:.2f}/1.0")


def example_2_full_ranking():
    """Example 2: Get full ranking of all images"""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Full Ranking")
    print("=" * 70)
    
    ranker = LandscapeAestheticRanker(device='cpu')
    
    image_paths = [
        'mountain1.jpg',
        'mountain2.jpg',
        'plain1.jpg',
        'plain2.jpg',
        'mountain3.jpg',
    ]
    
    # Rank all images
    ranked = ranker.rank_images(image_paths)
    
    print("\n📋 All Images Ranked (Best to Worst):\n")
    for rank, (img_path, scores) in enumerate(ranked, 1):
        print(f"#{rank}: {img_path}")
        print(f"     Score: {scores['final_score']:.2f}/10")
        print(f"     NIMA: {scores['nima_score']:.2f} | CLIP: {scores['clip_score']:.2f}")
        print()


def example_3_batch_processing():
    """Example 3: Process multiple batches of images"""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Batch Processing")
    print("=" * 70)
    
    ranker = LandscapeAestheticRanker(device='cpu')
    
    # Simulate multiple users uploading their photos
    batches = {
        'user_trip_1': ['trip1_photo1.jpg', 'trip1_photo2.jpg', 'trip1_photo3.jpg'],
        'user_trip_2': ['trip2_photo1.jpg', 'trip2_photo2.jpg', 'trip2_photo3.jpg'],
        'user_trip_3': ['trip3_photo1.jpg', 'trip3_photo2.jpg', 'trip3_photo3.jpg'],
    }
    
    results = {}
    
    for user, image_paths in batches.items():
        try:
            best_img, scores = ranker.get_best_image(image_paths)
            results[user] = {
                'best_image': best_img,
                'score': scores['final_score']
            }
            print(f"✅ {user}: Best = {best_img} (Score: {scores['final_score']:.2f})")
        except Exception as e:
            print(f"❌ {user}: Error - {e}")
    
    return results


def example_4_custom_weights():
    """Example 4: Customize scoring weights for different use cases"""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Custom Weights")
    print("=" * 70)
    
    # For Instagram (prioritize color vibrancy)
    print("\n📱 Instagram Mode (Vibrant Colors Priority):")
    print("Weights: Vibrancy 25%, NIMA 30%, CLIP 20%, Sharpness 15%")
    
    # For Professional Portfolio (prioritize sharpness and composition)
    print("\n💼 Professional Mode (Technical Quality Priority):")
    print("Weights: Sharpness 30%, NIMA 25%, Horizon 15%, CLIP 20%")
    
    # For Travel Blog (balanced)
    print("\n✈️ Travel Blog Mode (Balanced):")
    print("Weights: NIMA 35%, CLIP 25%, Sharpness 15%, Others 25%")
    
    print("\n💡 Tip: Modify the weights in landscape_ranker.py's score_single_image() method")


def example_5_single_image_analysis():
    """Example 5: Analyze a single image in detail"""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Single Image Analysis")
    print("=" * 70)
    
    ranker = LandscapeAestheticRanker(device='cpu')
    
    # Analyze one image
    image_path = 'mountain1.jpg'
    
    try:
        image = Image.open(image_path).convert('RGB')
        scores = ranker.score_single_image(image)
        
        print(f"\n🔍 Detailed Analysis: {image_path}\n")
        print(f"{'Metric':<25} {'Score':<10} {'Weight':<10} {'Contribution'}")
        print("-" * 60)
        print(f"{'NIMA Aesthetic':<25} {scores['nima_score']:.2f}/10   35%        {scores['nima_score'] * 0.35:.2f}")
        print(f"{'CLIP Semantic':<25} {scores['clip_score']:.2f}/1.0   25%        {scores['clip_score'] * 10 * 0.25:.2f}")
        print(f"{'Sharpness':<25} {scores['sharpness_normalized']:.2f}/1.0   15%        {scores['sharpness_normalized'] * 10 * 0.15:.2f}")
        print(f"{'Exposure':<25} {scores['exposure']:.2f}/1.0   10%        {scores['exposure'] * 10 * 0.10:.2f}")
        print(f"{'Vibrancy':<25} {scores['vibrancy']:.2f}/1.0   10%        {scores['vibrancy'] * 10 * 0.10:.2f}")
        print(f"{'Horizon Alignment':<25} {scores['horizon_alignment']:.2f}/1.0   5%         {scores['horizon_alignment'] * 10 * 0.05:.2f}")
        print("-" * 60)
        print(f"{'FINAL SCORE':<25} {scores['final_score']:.2f}/10")
        
    except Exception as e:
        print(f"Error: {e}")


def example_6_api_usage():
    """Example 6: Using the FastAPI endpoint"""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: API Usage")
    print("=" * 70)
    
    print("\n1. Start the API server:")
    print("   python api.py")
    print("   Server will run on http://localhost:8000")
    
    print("\n2. Upload images and get best one:")
    print("""
    curl -X POST "http://localhost:8000/best" \\
      -F "files=@mountain1.jpg" \\
      -F "files=@mountain2.jpg" \\
      -F "files=@plain1.jpg"
    """)
    
    print("\n3. Get full ranking:")
    print("""
    curl -X POST "http://localhost:8000/rank" \\
      -F "files=@mountain1.jpg" \\
      -F "files=@mountain2.jpg" \\
      -F "files=@plain1.jpg"
    """)
    
    print("\n4. Python requests example:")
    print("""
    import requests
    
    files = [
        ('files', open('mountain1.jpg', 'rb')),
        ('files', open('mountain2.jpg', 'rb')),
        ('files', open('plain1.jpg', 'rb'))
    ]
    
    response = requests.post('http://localhost:8000/best', files=files)
    result = response.json()
    
    print(f"Best image: {result['best_image']}")
    print(f"Score: {result['score']}/10")
    """)


def main():
    """Run all examples"""
    print("\n" + "=" * 70)
    print("LANDSCAPE AESTHETIC RANKER - EXAMPLES")
    print("=" * 70)
    
    # Note: These examples assume you have actual image files
    # Replace with your own image paths
    
    print("\n⚠️  Note: Make sure you have landscape images in the current directory")
    print("⚠️  Or modify the image_paths in each example\n")
    
    print("Available examples:")
    print("1. Basic usage - get best image")
    print("2. Full ranking - rank all images")
    print("3. Batch processing - multiple users")
    print("4. Custom weights - different use cases")
    print("5. Single image analysis - detailed breakdown")
    print("6. API usage - REST endpoint")
    
    print("\n💡 Uncomment the examples you want to run:")
    print("   example_1_basic_usage()")
    print("   example_2_full_ranking()")
    print("   example_3_batch_processing()")
    print("   example_4_custom_weights()")
    print("   example_5_single_image_analysis()")
    print("   example_6_api_usage()")
    
    # Uncomment to run:
    # example_1_basic_usage()
    # example_2_full_ranking()
    # example_3_batch_processing()
    # example_4_custom_weights()
    # example_5_single_image_analysis()
    example_6_api_usage()


if __name__ == '__main__':
    main()
