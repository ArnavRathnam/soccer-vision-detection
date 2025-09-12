import cv2
import numpy as np
from inference import get_model
import os
from config import API_KEY, PLAYER_MODEL_ID, FIELD_MODEL_ID
import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image
import umap
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

class SigLIPTeamDetector:
    def __init__(self, api_key, model_id):
        self.api_key = api_key
        self.model_id = model_id
        self.football_model = get_model(model_id=model_id, api_key=api_key)
        
        # Initialize SigLIP model and processor
        print("Loading SigLIP model...")
        self.siglip_processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
        self.siglip_model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
        self.siglip_model.eval()
        print("SigLIP model loaded successfully!")
        
        # Define colors for different classes (BGR format for OpenCV)
        self.class_colors = {
            'referee': (0, 255, 255),   # Yellow for referee  
            'ball': (255, 255, 255),    # White for ball
            'goalkeeper': (0, 0, 255),  # Red for goalkeeper
        }
        
        # Team colors - will be updated dynamically
        self.team_colors = {
            'team_1': (0, 255, 0),      # Green for team 1
            'team_2': (255, 0, 0),      # Blue for team 2
        }
    
    def extract_player_crops(self, image, predictions):
        """Extract player crops from detected bounding boxes"""
        player_crops = []
        player_info = []
        
        for i, pred in enumerate(predictions):
            if pred.class_name.lower() == 'player':
                # Get bounding box coordinates
                x = int(pred.x - pred.width / 2)
                y = int(pred.y - pred.height / 2)
                w = int(pred.width)
                h = int(pred.height)
                
                # Ensure bbox is within image bounds
                x = max(0, x)
                y = max(0, y)
                w = min(w, image.shape[1] - x)
                h = min(h, image.shape[0] - y)
                
                if w > 10 and h > 10:  # Only extract if crop is reasonably sized
                    crop = image[y:y+h, x:x+w]
                    
                    # Convert to PIL Image for SigLIP
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    pil_crop = Image.fromarray(crop_rgb)
                    
                    player_crops.append(pil_crop)
                    player_info.append({
                        'index': i,
                        'bbox': (x, y, w, h),
                        'confidence': pred.confidence,
                        'position': (pred.x, pred.y)
                    })
        
        return player_crops, player_info
    
    def get_siglip_embeddings(self, player_crops):
        """Generate SigLIP embeddings for player crops"""
        if not player_crops:
            return np.array([])
        
        embeddings = []
        
        # Process crops in batches to avoid memory issues
        batch_size = 32
        for i in range(0, len(player_crops), batch_size):
            batch_crops = player_crops[i:i+batch_size]
            
            # Process batch
            inputs = self.siglip_processor(images=batch_crops, return_tensors="pt")
            
            # Generate embeddings
            with torch.no_grad():
                image_features = self.siglip_model.get_image_features(**inputs)
                # Normalize embeddings
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            embeddings.append(image_features.numpy())
        
        # Concatenate all embeddings
        all_embeddings = np.concatenate(embeddings, axis=0)
        return all_embeddings
    
    def cluster_players_umap(self, embeddings, n_clusters=2, min_players_per_team=3):
        """Cluster players using UMAP dimensionality reduction followed by KMeans"""
        if len(embeddings) < min_players_per_team * 2:
            print(f"Not enough players ({len(embeddings)}) for reliable team clustering")
            return {}
        
        print(f"Clustering {len(embeddings)} players...")
        
        # Apply UMAP for dimensionality reduction (no random_state for parallelism)
        umap_reducer = umap.UMAP(
            n_components=3,
            n_neighbors=min(15, len(embeddings) - 1),
            min_dist=0.1,
            metric='cosine'
        )
        
        umap_embeddings = umap_reducer.fit_transform(embeddings)
        
        # Apply KMeans clustering on UMAP embeddings (no random_state for parallelism)
        kmeans = KMeans(n_clusters=n_clusters, n_init=10)
        cluster_labels = kmeans.fit_predict(umap_embeddings)
        
        # Create team assignments
        team_assignments = {}
        for i, label in enumerate(cluster_labels):
            team_assignments[i] = f'team_{label + 1}'
        
        print(f"Team assignments: {team_assignments}")
        
        # Optionally save UMAP visualization
        self.save_umap_visualization(umap_embeddings, cluster_labels)
        
        return team_assignments, umap_embeddings, cluster_labels
    
    def save_umap_visualization(self, umap_embeddings, cluster_labels):
        """Save UMAP visualization showing the clustering"""
        # Create 3D visualization with multiple views
        fig = plt.figure(figsize=(15, 12))
        
        # 3D scatter plot
        ax1 = fig.add_subplot(221, projection='3d')
        scatter = ax1.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], umap_embeddings[:, 2],
                             c=cluster_labels, cmap='viridis', alpha=0.7, s=100)
        ax1.set_title('3D UMAP Visualization of Player Clustering')
        ax1.set_xlabel('UMAP Dimension 1')
        ax1.set_ylabel('UMAP Dimension 2')
        ax1.set_zlabel('UMAP Dimension 3')
        
        # 2D projections for better understanding
        ax2 = fig.add_subplot(222)
        ax2.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], 
                   c=cluster_labels, cmap='viridis', alpha=0.7, s=100)
        ax2.set_title('XY Projection (Dim 1 vs Dim 2)')
        ax2.set_xlabel('UMAP Dimension 1')
        ax2.set_ylabel('UMAP Dimension 2')
        # Add player indices as labels
        for i, (x, y, z) in enumerate(umap_embeddings):
            ax2.annotate(str(i), (x, y), xytext=(3, 3), textcoords='offset points', 
                        fontsize=6, alpha=0.8)
        
        ax3 = fig.add_subplot(223)
        ax3.scatter(umap_embeddings[:, 0], umap_embeddings[:, 2], 
                   c=cluster_labels, cmap='viridis', alpha=0.7, s=100)
        ax3.set_title('XZ Projection (Dim 1 vs Dim 3)')
        ax3.set_xlabel('UMAP Dimension 1')
        ax3.set_ylabel('UMAP Dimension 3')
        
        ax4 = fig.add_subplot(224)
        ax4.scatter(umap_embeddings[:, 1], umap_embeddings[:, 2], 
                   c=cluster_labels, cmap='viridis', alpha=0.7, s=100)
        ax4.set_title('YZ Projection (Dim 2 vs Dim 3)')
        ax4.set_xlabel('UMAP Dimension 2')
        ax4.set_ylabel('UMAP Dimension 3')
        
        # Add colorbar
        plt.colorbar(scatter, ax=[ax1, ax2, ax3, ax4], shrink=0.8)
        
        plt.tight_layout()
        plt.savefig('umap_player_clustering_3d.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("3D UMAP visualization saved as 'umap_player_clustering_3d.png'")
    
    def detect_objects(self, image_path, confidence_threshold=0.25):
        """Run football object detection"""
        try:
            results = self.football_model.infer(image_path, confidence=confidence_threshold)
            if isinstance(results, list) and len(results) > 0:
                return results[0]
            return results
        except Exception as e:
            print(f"Error during inference: {e}")
            return None
    
    def process_image_with_siglip(self, image_path, output_path=None, confidence_threshold=0.25):
        """Process image with SigLIP-based team detection"""
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return None
            
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
        
        print(f"Processing image: {image.shape}")
        
        # Run football detection
        results = self.detect_objects(image_path, confidence_threshold)
        if results is None or not hasattr(results, 'predictions'):
            print("No predictions found")
            return image, None
        
        predictions = results.predictions
        print(f"Found {len(predictions)} total objects")
        
        # Extract player crops
        player_crops, player_info = self.extract_player_crops(image, predictions)
        print(f"Extracted {len(player_crops)} player crops")
        
        if len(player_crops) == 0:
            print("No player crops found")
            return self.draw_basic_annotations(image, predictions), None
        
        # Save player crops for inspection
        self.save_player_crops(player_crops, player_info)
        
        # Generate SigLIP embeddings
        print("Generating SigLIP embeddings...")
        embeddings = self.get_siglip_embeddings(player_crops)
        print(f"Generated embeddings shape: {embeddings.shape}")
        
        # Cluster players
        team_assignments = {}
        if len(embeddings) >= 6:  # Need minimum players for clustering
            team_assignments, umap_embeddings, cluster_labels = self.cluster_players_umap(embeddings)
        else:
            print("Not enough players for clustering, showing all as team_1")
            team_assignments = {i: 'team_1' for i in range(len(player_info))}
        
        # Store team assignments for external access
        self.last_team_assignments = team_assignments
        
        # Draw annotations with team assignments
        annotated_image = self.draw_team_annotations(image, predictions, player_info, team_assignments)
        
        # Save result
        if output_path:
            success = cv2.imwrite(output_path, annotated_image)
            if success:
                print(f"Saved result to: {output_path}")
        
        return annotated_image, results
    
    def save_player_crops(self, player_crops, player_info):
        """Save individual player crops for inspection"""
        crops_dir = "player_crops"
        os.makedirs(crops_dir, exist_ok=True)
        
        for i, (crop, info) in enumerate(zip(player_crops, player_info)):
            crop_path = os.path.join(crops_dir, f"player_{i}_conf_{info['confidence']:.2f}.png")
            crop.save(crop_path)
        
        print(f"Saved {len(player_crops)} player crops to '{crops_dir}' directory")
    
    def draw_basic_annotations(self, image, predictions):
        """Draw basic annotations without team assignments"""
        annotated_image = image.copy()
        
        for pred in predictions:
            x = int(pred.x - pred.width / 2)
            y = int(pred.y - pred.height / 2)
            w = int(pred.width)
            h = int(pred.height)
            class_name = pred.class_name.lower()
            confidence = pred.confidence
            
            color = self.class_colors.get(class_name, (0, 255, 0))
            label = f"{class_name}: {confidence:.2f}"
            
            # Draw bounding box and label
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated_image, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return annotated_image
    
    def draw_team_annotations(self, image, predictions, player_info, team_assignments):
        """Draw annotations with team assignments"""
        annotated_image = image.copy()
        
        # Create mapping from original prediction index to player info index
        player_index_map = {info['index']: i for i, info in enumerate(player_info)}
        
        for i, pred in enumerate(predictions):
            x = int(pred.x - pred.width / 2)
            y = int(pred.y - pred.height / 2)
            w = int(pred.width)
            h = int(pred.height)
            class_name = pred.class_name.lower()
            confidence = pred.confidence
            
            # Determine color and label
            if class_name == 'player' and i in player_index_map:
                player_idx = player_index_map[i]
                if player_idx in team_assignments:
                    team = team_assignments[player_idx]
                    color = self.team_colors[team]
                    label = f"{team}: {confidence:.2f}"
                else:
                    color = (128, 128, 128)  # Gray for unassigned
                    label = f"player: {confidence:.2f}"
            else:
                color = self.class_colors.get(class_name, (255, 0, 0))
                label = f"{class_name}: {confidence:.2f}"
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), color, 3)
            
            # Get text size and draw background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(annotated_image, (x, y - text_height - baseline - 10), 
                         (x + text_width, y), color, -1)
            
            # Draw text
            cv2.putText(annotated_image, label, (x, y - baseline - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_image

def main():
    # Configuration
    # Configuration loaded from environment variables
    
    
    # Initialize detector
    print("Initializing SigLIP Team Detector...")
    detector = SigLIPTeamDetector(API_KEY, PLAYER_MODEL_ID)
    
    # Test on sample image
    sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
    
    print("\n" + "=" * 60)
    print("Testing SigLIP-based team detection...")
    print("=" * 60)
    
    result = detector.process_image_with_siglip(sample_image, "siglip_team_result.jpg", confidence_threshold=0.25)
    
    if result[0] is not None:
        print("\n✅ SigLIP team detection completed successfully!")
        print("\nGenerated files:")
        print("- siglip_team_result.jpg: Annotated image with team assignments")
        print("- player_crops/: Individual player crops for inspection")
        print("- umap_player_clustering.png: UMAP visualization of clustering")
        print("\nTeam colors:")
        print("- Team 1: Green boxes")
        print("- Team 2: Blue boxes")
        print("- Referee: Yellow boxes")
        print("- Ball: White boxes") 
        print("- Goalkeeper: Red boxes")

if __name__ == "__main__":
    main()