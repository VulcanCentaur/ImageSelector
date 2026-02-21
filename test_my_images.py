from landscape_ranker import LandscapeAestheticRanker
import os

# Initialize ranker
ranker = LandscapeAestheticRanker(device='cpu')  # Use 'cuda' if you have GPU

# Get all images from test_images folder
image_folder = 'test_images'
image_paths = [
    os.path.join(image_folder, f) 
    for f in os.listdir(image_folder) 
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
]

print(f"Found {len(image_paths)} images")
print("Processing...\n")

# Get the best image
best_image, scores = ranker.get_best_image(image_paths)

print("=" * 70)
print(f"🏆 BEST IMAGE FOR POSTING: {best_image}")
print(f"📊 Score: {scores['final_score']:.2f}/10")
print("=" * 70)
print(f"\nDetails:")
print(f"  NIMA Aesthetic: {scores['nima_score']:.2f}/10")
print(f"  CLIP Semantic: {scores['clip_score']:.2f}/1.0")
print(f"  Sharpness: {scores['sharpness']:.0f}")
print(f"  Exposure: {scores['exposure']:.2f}/1.0")
print(f"  Vibrancy: {scores['vibrancy']:.2f}/1.0")
print(f"  Horizon: {scores['horizon_alignment']:.2f}/1.0")

# Get full ranking
print("\n" + "=" * 70)
print("FULL RANKING (Best to Worst)")
print("=" * 70)

ranked = ranker.rank_images(image_paths)
for rank, (img_path, scores) in enumerate(ranked, 1):
    filename = os.path.basename(img_path)
    print(f"\n#{rank}: {filename}")
    print(f"     Score: {scores['final_score']:.2f}/10")