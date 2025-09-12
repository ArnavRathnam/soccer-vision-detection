#!/usr/bin/env python3

import cv2
import numpy as np
from inference import get_model
import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
import os
from config import API_KEY, PLAYER_MODEL_ID, FIELD_MODEL_ID
from ultralytics import YOLO
import supervision as sv
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import base64

class TrackedDetectionResults:
    """Wrapper for detection results with track ID mapping"""
    def __init__(self, original_results, track_id_mapping=None):
        self.original_results = original_results
        self.track_id_mapping = track_id_mapping or {}
        
    def __getattr__(self, name):
        # Delegate to original results for any attribute not found
        return getattr(self.original_results, name)

class EfficientSigLIPVideoDetector:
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
        
        # Team classifier (will be trained once)
        self.team_classifier = None
        self.is_trained = False
        
        # Track ID to team mapping for persistent team assignments
        self.track_team_assignments = {}
        
        # ByteTrack tracker for object tracking
        self.byte_tracker = sv.ByteTrack()
        
        # Try to use Ultralytics YOLO for tracking (fallback to inference model)
        self.yolo_model = None
        try:
            # Try to load a generic YOLO model for tracking
            # We'll use the inference model for detection and YOLO for tracking
            self.yolo_model = YOLO('yolo11n.pt')  # Use YOLOv11 nano as base
            print("✅ Ultralytics YOLO model loaded for tracking")
        except Exception as e:
            print(f"⚠️  Could not load Ultralytics YOLO model: {e}")
            print("   Will use inference model without tracking")
        
        # Define colors for different classes (BGR format for OpenCV)
        self.class_colors = {
            'referee': (0, 255, 255),   # Yellow for referee  
            'ball': (255, 255, 255),    # White for ball
            'goalkeeper': (0, 0, 255),  # Red for goalkeeper
        }
        
        # Team colors
        self.team_colors = {
            'team_1': (0, 255, 0),      # Green for team 1
            'team_2': (255, 0, 0),      # Blue for team 2
        }
    
    def detect_objects(self, image_path, confidence_threshold=0.25, enable_tracking=False):
        """Run football object detection with optional ByteTrack tracking"""
        try:
            # Use inference model for detection (better for custom football model)
            results = self.football_model.infer(image_path, confidence=confidence_threshold)
            if isinstance(results, list) and len(results) > 0:
                results = results[0]
            
            # If tracking is enabled and we have YOLO model, add tracking
            if enable_tracking and self.yolo_model is not None and results is not None:
                # Convert inference results to supervision format for tracking
                detections = self.convert_inference_to_supervision(results, image_path)
                if detections is not None:
                    # Update with ByteTrack tracking
                    tracked_detections = self.byte_tracker.update_with_detections(detections)
                    # Convert back to inference format with track IDs
                    results, track_id_mapping = self.add_track_ids_to_inference_results(results, tracked_detections)
                    # Create wrapper with track ID mapping
                    return TrackedDetectionResults(results, track_id_mapping)
            
            return results
        except Exception as e:
            print(f"Error during inference: {e}")
            return None
    
    def extract_player_crops(self, image, predictions, results=None):
        """Extract player crops from detected bounding boxes with track IDs"""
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
                    
                    # Get track ID from results mapping if available
                    track_id = None
                    if results and hasattr(results, 'track_id_mapping') and i in results.track_id_mapping:
                        track_id = results.track_id_mapping[i]
                    
                    player_crops.append(pil_crop)
                    player_info.append({
                        'index': i,
                        'bbox': (x, y, w, h),
                        'confidence': pred.confidence,
                        'position': (pred.x, pred.y),
                        'track_id': track_id
                    })
        
        return player_crops, player_info
    
    def convert_inference_to_supervision(self, inference_results, image_path):
        """Convert inference results to supervision detections for tracking"""
        if not hasattr(inference_results, 'predictions'):
            return None
        
        try:
            # Load image to get dimensions
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            xyxy = []
            confidence = []
            class_id = []
            
            # Class name to ID mapping (adjust based on your model)
            class_mapping = {'player': 0, 'ball': 1, 'referee': 2, 'goalkeeper': 3}
            
            for pred in inference_results.predictions:
                # Convert to xyxy format
                x1 = int(pred.x - pred.width / 2)
                y1 = int(pred.y - pred.height / 2)
                x2 = int(pred.x + pred.width / 2)
                y2 = int(pred.y + pred.height / 2)
                
                xyxy.append([x1, y1, x2, y2])
                confidence.append(pred.confidence)
                class_id.append(class_mapping.get(pred.class_name.lower(), 0))
            
            if len(xyxy) == 0:
                return None
            
            # Create supervision detections
            detections = sv.Detections(
                xyxy=np.array(xyxy),
                confidence=np.array(confidence),
                class_id=np.array(class_id)
            )
            
            return detections
            
        except Exception as e:
            print(f"Error converting to supervision format: {e}")
            return None
    
    def add_track_ids_to_inference_results(self, inference_results, tracked_detections):
        """Add track IDs from supervision detections to inference results"""
        try:
            if not hasattr(inference_results, 'predictions') or tracked_detections.tracker_id is None:
                return inference_results, {}
            
            # Create a mapping of prediction index to track ID
            track_id_mapping = {}
            for i, pred in enumerate(inference_results.predictions):
                if i < len(tracked_detections.tracker_id):
                    track_id_mapping[i] = int(tracked_detections.tracker_id[i])
                else:
                    track_id_mapping[i] = None
            
            return inference_results, track_id_mapping
            
        except Exception as e:
            print(f"Error adding track IDs: {e}")
            return inference_results, {}
    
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
    
    def train_team_classifier(self, video_path, sample_every_n_frames=5, max_training_frames=50):
        """Train team classifier using samples from multiple frames"""
        print(f"🎓 Training team classifier from video: {os.path.basename(video_path)}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Could not open video for training")
            return False
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"📹 Video has {total_frames} frames, sampling every {sample_every_n_frames} frames")
        
        all_embeddings = []
        all_player_metadata = []  # Store metadata for each player crop
        frame_count = 0
        training_frames_processed = 0
        temp_image_path = "/tmp/training_frame.jpg"
        
        # Create directory for training crops
        training_crops_dir = "training_player_crops"
        os.makedirs(training_crops_dir, exist_ok=True)
        
        while training_frames_processed < max_training_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Sample every N frames
            if frame_count % sample_every_n_frames != 0:
                continue
            
            training_frames_processed += 1
            print(f"🎯 Processing training frame {training_frames_processed}/{max_training_frames} (frame #{frame_count})")
            
            # Save frame temporarily for processing
            cv2.imwrite(temp_image_path, frame)
            
            # Run detection (no tracking needed for training)
            results = self.detect_objects(temp_image_path, confidence_threshold=0.25, enable_tracking=False)
            if results is None or not hasattr(results, 'predictions'):
                print(f"⚠️  No predictions for frame {frame_count}")
                continue
            
            # Extract player crops
            player_crops, player_info = self.extract_player_crops(frame, results.predictions, results)
            if len(player_crops) < 6:  # Need minimum players
                print(f"⚠️  Not enough players ({len(player_crops)}) in frame {frame_count}")
                continue
            
            # Generate embeddings and save crops with metadata
            embeddings = self.get_siglip_embeddings(player_crops)
            if embeddings.shape[0] > 0:
                all_embeddings.append(embeddings)
                
                # Save player crops and create metadata
                for i, (crop, info) in enumerate(zip(player_crops, player_info)):
                    crop_filename = f"frame_{frame_count}_player_{i}.png"
                    crop_path = os.path.join(training_crops_dir, crop_filename)
                    crop.save(crop_path)
                    
                    # Store metadata for this player crop
                    metadata = {
                        'frame_number': frame_count,
                        'training_frame_index': training_frames_processed,
                        'player_index': i,
                        'crop_path': crop_path,
                        'bbox': info['bbox'],
                        'confidence': info['confidence'],
                        'position': info['position']
                    }
                    all_player_metadata.append(metadata)
                
                print(f"✅ Added {embeddings.shape[0]} player embeddings from frame {frame_count}")
        
        cap.release()
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)
        
        if not all_embeddings:
            print("❌ No valid training data collected")
            return False
        
        # Combine all embeddings
        combined_embeddings = np.vstack(all_embeddings)
        print(f"🧠 Total training embeddings: {combined_embeddings.shape}")
        
        # Perform clustering using ALL combined embeddings from all 50 frames
        from siglip_team_detection import SigLIPTeamDetector
        temp_detector = SigLIPTeamDetector(self.api_key, self.model_id)
        
        # Use ALL combined embeddings for clustering instead of just first batch
        if len(combined_embeddings) >= 6:
            print(f"🎯 Performing clustering on ALL {len(combined_embeddings)} player embeddings from {len(all_embeddings)} frames...")
            team_assignments, umap_embeddings, cluster_labels = temp_detector.cluster_players_umap(combined_embeddings)
            
            # Store metadata for interactive visualization
            self.training_metadata = all_player_metadata
            self.training_umap_embeddings = umap_embeddings
            self.training_cluster_labels = cluster_labels
            self.training_team_assignments = team_assignments
            
            # Create training labels for all embeddings
            training_labels = np.array([team_assignments[i] for i in range(len(combined_embeddings))])
            
            # Map team names to numeric labels
            label_mapping = {'team_1': 0, 'team_2': 1}
            numeric_labels = np.array([label_mapping.get(label, 0) for label in training_labels])
            
            # Train KNN classifier on ALL embeddings
            print("🤖 Training KNN classifier on full dataset...")
            self.team_classifier = KNeighborsClassifier(n_neighbors=3, weights='distance')
            self.team_classifier.fit(combined_embeddings, numeric_labels)
            
            self.is_trained = True
            print("✅ Team classifier training completed using ALL 50 training frames!")
            print(f"🏆 Team distribution in training: Team 0: {np.sum(numeric_labels == 0)}, Team 1: {np.sum(numeric_labels == 1)}")
            print(f"📊 Total training samples: {len(combined_embeddings)} from {len(all_embeddings)} frames")
            return True
        else:
            print("❌ Not enough total players across all frames for clustering")
            return False
    
    def predict_teams_fast(self, player_crops, player_info):
        """Fast team prediction using trained classifier with track ID persistence"""
        if not self.is_trained or self.team_classifier is None:
            print("⚠️  Team classifier not trained!")
            return {}
        
        if not player_crops or not player_info:
            return {}
        
        team_assignments = {}
        new_players_crops = []
        new_players_indices = []
        
        # First pass: assign teams for players with existing track IDs
        for i, info in enumerate(player_info):
            track_id = info.get('track_id')
            if track_id is not None and track_id in self.track_team_assignments:
                # Use existing team assignment
                team_assignments[i] = self.track_team_assignments[track_id]
            else:
                # New player or no track ID - need to classify
                new_players_crops.append(player_crops[i])
                new_players_indices.append(i)
        
        # Second pass: classify new players
        if new_players_crops:
            # Generate embeddings for new players
            embeddings = self.get_siglip_embeddings(new_players_crops)
            if embeddings.shape[0] > 0:
                # Predict teams for new players
                team_predictions = self.team_classifier.predict(embeddings)
                
                # Assign teams and store track ID mappings
                for j, team_id in enumerate(team_predictions):
                    player_idx = new_players_indices[j]
                    team_name = f'team_{team_id + 1}'  # Convert 0,1 to team_1,team_2
                    team_assignments[player_idx] = team_name
                    
                    # Store track ID mapping for future frames
                    track_id = player_info[player_idx].get('track_id')
                    if track_id is not None:
                        self.track_team_assignments[track_id] = team_name
                        print(f"🆔 Assigned track {track_id} to {team_name}")
        
        return team_assignments
    
    def process_video_efficient(self, video_path, output_path=None, confidence_threshold=0.25):
        """Process video with efficient team detection"""
        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            return None
        
        # Step 1: Train team classifier
        if not self.train_team_classifier(video_path):
            print("❌ Failed to train team classifier")
            return None
        
        print(f"\n{'='*80}")
        print(f"🎬 Processing video efficiently: {os.path.basename(video_path)}")
        print(f"{'='*80}")
        
        # Step 2: Process video with fast inference
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Could not open video for processing")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📹 Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video
        if output_path is None:
            output_path = f"efficient_siglip_{os.path.basename(video_path)}"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        temp_image_path = "/tmp/processing_frame.jpg"
        
        print("🚀 Processing frames with fast team inference...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            try:
                # Save frame temporarily for processing
                cv2.imwrite(temp_image_path, frame)
                
                # Run detection with tracking enabled
                results = self.detect_objects(temp_image_path, confidence_threshold, enable_tracking=True)
                
                if results is not None and hasattr(results, 'predictions'):
                    # Extract player crops
                    player_crops, player_info = self.extract_player_crops(frame, results.predictions, results)
                    
                    # Fast team prediction with track ID persistence
                    team_assignments = self.predict_teams_fast(player_crops, player_info)
                    
                    # Draw annotations
                    annotated_frame = self.draw_team_annotations(frame, results.predictions, player_info, team_assignments)
                else:
                    annotated_frame = frame
                
                # Write frame
                out.write(annotated_frame)
                
                # Progress update
                if frame_count % 50 == 0:
                    progress = frame_count / total_frames * 100
                    print(f"⏳ Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
                
            except Exception as e:
                print(f"❌ Error processing frame {frame_count}: {e}")
                out.write(frame)  # Write original frame if processing fails
                continue
        
        # Clean up
        cap.release()
        out.release()
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)
        
        print(f"✅ Efficient video processing completed!")
        print(f"📁 Output: {output_path}")
        print(f"📊 Processed {frame_count} frames with trained team classifier")
        
        return output_path
    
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
                    # Get track ID for display
                    track_id = player_info[player_idx].get('track_id')
                    if track_id is not None:
                        label = f"{team}[{track_id}]: {confidence:.2f}"
                    else:
                        label = f"{team}: {confidence:.2f}"
                else:
                    color = (128, 128, 128)  # Gray for unassigned
                    track_id = player_info[player_idx].get('track_id')
                    if track_id is not None:
                        label = f"player[{track_id}]: {confidence:.2f}"
                    else:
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
    
    def create_interactive_umap_visualization(self, output_file="interactive_umap_clustering.html"):
        """Create interactive UMAP visualization with clickable points showing player images"""
        if not hasattr(self, 'training_metadata') or not hasattr(self, 'training_umap_embeddings'):
            print("❌ No training data available. Run train_team_classifier first.")
            return None
            
        print("🎨 Creating interactive UMAP visualization with embedded images...")
        
        # Prepare data for visualization
        umap_data = self.training_umap_embeddings
        cluster_labels = self.training_cluster_labels
        metadata = self.training_metadata
        team_assignments = self.training_team_assignments
        
        # Create hover text, custom data, and embed images as base64
        hover_texts = []
        custom_data = []
        colors = []
        embedded_images = []
        
        print("📸 Embedding player images as base64...")
        for i, meta in enumerate(metadata):
            team = team_assignments.get(i, 'unknown')
            hover_text = (f"Frame: {meta['frame_number']}<br>"
                         f"Team: {team}<br>"
                         f"Player: {meta['player_index']}<br>"
                         f"Confidence: {meta['confidence']:.2f}<br>"
                         f"Click to see image!")
            hover_texts.append(hover_text)
            custom_data.append(meta['crop_path'])
            
            # Color by team assignment
            colors.append(0 if team == 'team_1' else 1)
            
            # Convert image to base64 for embedding
            try:
                import base64
                with open(meta['crop_path'], 'rb') as img_file:
                    img_data = base64.b64encode(img_file.read()).decode()
                    embedded_images.append(f"data:image/png;base64,{img_data}")
            except Exception as e:
                print(f"⚠️  Could not embed image {meta['crop_path']}: {e}")
                embedded_images.append("")
        
        # Create 3D scatter plot
        fig = go.Figure()
        
        # Add scatter trace
        scatter = fig.add_trace(go.Scatter3d(
            x=umap_data[:, 0],
            y=umap_data[:, 1],
            z=umap_data[:, 2],
            mode='markers',
            marker=dict(
                size=8,
                color=colors,
                colorscale='viridis',
                opacity=0.7,
                colorbar=dict(title="Team", tickvals=[0, 1], ticktext=["Team 1", "Team 2"])
            ),
            text=hover_texts,
            hovertemplate='<b>Player Info</b><br>%{text}<extra></extra>',
            customdata=list(zip(custom_data, embedded_images, [team_assignments.get(i, 'unknown') for i in range(len(metadata))])),
            name='Players'
        ))
        
        # Update layout
        fig.update_layout(
            title={
                'text': f'Interactive UMAP Player Clustering<br><sub>({len(metadata)} players from training data)</sub>',
                'x': 0.5,
                'font': {'size': 16}
            },
            scene=dict(
                xaxis_title='UMAP Dimension 1',
                yaxis_title='UMAP Dimension 2',
                zaxis_title='UMAP Dimension 3',
                bgcolor='white'
            ),
            width=1200,
            height=800,
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        # Add JavaScript for click handling and image display
        html_template = '''
<!DOCTYPE html>
<html>
<head>
    <title>Interactive UMAP Player Clustering</title>
    <style>
        body {{ margin: 0; font-family: Arial, sans-serif; background: #f5f5f5; }}
        .container {{ display: flex; height: 100vh; }}
        .plot-container {{ flex: 1; background: white; }}
        .sidebar {{ width: 300px; background: white; border-left: 2px solid #ddd; padding: 20px; overflow-y: auto; }}
        .player-info {{ margin-bottom: 20px; }}
        .player-image {{ max-width: 100%; height: auto; border: 2px solid #ddd; border-radius: 8px; }}
        .info-text {{ margin: 10px 0; }}
        .team1 {{ color: #440154; font-weight: bold; }}
        .team2 {{ color: #fde725; font-weight: bold; }}
        #instructions {{ 
            position: absolute; 
            top: 10px; 
            left: 10px; 
            background: rgba(255,255,255,0.9); 
            padding: 10px; 
            border-radius: 5px;
            font-size: 12px;
            z-index: 1000;
        }}
    </style>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</head>
<body>
    <div id="instructions">🎯 Click on points to see player images</div>
    <div class="container">
        <div class="plot-container">
            <div id="plotDiv" style="width:100%;height:100%;"></div>
        </div>
        <div class="sidebar">
            <h3>🏃‍♂️ Player Information</h3>
            <div id="playerInfo">
                <p style="color: #666;">Click on a point to see player details</p>
            </div>
        </div>
    </div>
    
    <script>
        var plotData = {plot_json};
        
        Plotly.newPlot('plotDiv', plotData.data, plotData.layout, {{responsive: true}});
        
        var plotDiv = document.getElementById('plotDiv');
        plotDiv.on('plotly_click', function(data) {{
            if (data.points.length > 0) {{
                var point = data.points[0];
                var customData = point.customdata;
                
                if (customData && customData.length >= 3) {{
                    var imagePath = customData[0];
                    var imageData = customData[1];
                    var team = customData[2];
                    
                    var playerInfo = `
                        <div class="player-info">
                            <div class="info-text">
                                <strong>Frame:</strong> {metadata[point.pointIndex]['frame_number']}<br>
                                <strong>Team:</strong> <span class="${{team === 'team_1' ? 'team1' : 'team2'}}">${{team}}</span><br>
                                <strong>Player:</strong> {metadata[point.pointIndex]['player_index']}<br>
                                <strong>Confidence:</strong> {metadata[point.pointIndex]['confidence']:.2f}<br>
                                <strong>UMAP Position:</strong><br>
                                X: ${{point.x.toFixed(3)}}<br>
                                Y: ${{point.y.toFixed(3)}}<br>
                                Z: ${{point.z.toFixed(3)}}
                            </div>
                            ${{imageData ? `<img src="${{imageData}}" class="player-image" alt="Player Image">` : '<p>Image not available</p>'}}
                        </div>
                    `;
                    
                    document.getElementById('playerInfo').innerHTML = playerInfo;
                }}
            }}
        }});
    </script>
</body>
</html>
        '''
        
        # Create the complete HTML with embedded JavaScript
        plot_json = fig.to_json()
        
        # Create a simplified HTML template with dynamic data
        javascript_code = f'''
        var plotData = {plot_json};
        var metadata = {str(metadata).replace("'", '"')};
        
        Plotly.newPlot('plotDiv', plotData.data, plotData.layout, {{responsive: true}});
        
        var plotDiv = document.getElementById('plotDiv');
        plotDiv.on('plotly_click', function(data) {{
            if (data.points.length > 0) {{
                var point = data.points[0];
                var pointIndex = point.pointNumber;
                var customData = point.customdata;
                
                if (customData && customData.length >= 3 && pointIndex < metadata.length) {{
                    var imagePath = customData[0];
                    var imageData = customData[1];
                    var team = customData[2];
                    var meta = metadata[pointIndex];
                    
                    var playerInfo = `
                        <div class="player-info">
                            <div class="info-text">
                                <strong>Frame:</strong> ${{meta.frame_number}}<br>
                                <strong>Team:</strong> <span class="${{team === 'team_1' ? 'team1' : 'team2'}}">${{team}}</span><br>
                                <strong>Player:</strong> ${{meta.player_index}}<br>
                                <strong>Confidence:</strong> ${{meta.confidence.toFixed(2)}}<br>
                                <strong>UMAP Position:</strong><br>
                                X: ${{point.x.toFixed(3)}}<br>
                                Y: ${{point.y.toFixed(3)}}<br>
                                Z: ${{point.z.toFixed(3)}}
                            </div>
                            ${{imageData ? `<img src="${{imageData}}" class="player-image" alt="Player Image">` : '<p>Image not available</p>'}}
                        </div>
                    `;
                    
                    document.getElementById('playerInfo').innerHTML = playerInfo;
                }}
            }}
        }});
        '''
        
        # Simple HTML template without formatting issues
        final_html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Interactive UMAP Player Clustering</title>
    <style>
        body {{ margin: 0; font-family: Arial, sans-serif; background: #f5f5f5; }}
        .container {{ display: flex; height: 100vh; }}
        .plot-container {{ flex: 1; background: white; }}
        .sidebar {{ width: 300px; background: white; border-left: 2px solid #ddd; padding: 20px; overflow-y: auto; }}
        .player-info {{ margin-bottom: 20px; }}
        .player-image {{ max-width: 100%; height: auto; border: 2px solid #ddd; border-radius: 8px; }}
        .info-text {{ margin: 10px 0; }}
        .team1 {{ color: #440154; font-weight: bold; }}
        .team2 {{ color: #fde725; font-weight: bold; }}
        #instructions {{ 
            position: absolute; 
            top: 10px; 
            left: 10px; 
            background: rgba(255,255,255,0.9); 
            padding: 10px; 
            border-radius: 5px;
            font-size: 12px;
            z-index: 1000;
        }}
    </style>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</head>
<body>
    <div id="instructions">🎯 Click on points to see player images</div>
    <div class="container">
        <div class="plot-container">
            <div id="plotDiv" style="width:100%;height:100%;"></div>
        </div>
        <div class="sidebar">
            <h3>🏃‍♂️ Player Information</h3>
            <div id="playerInfo">
                <p style="color: #666;">Click on a point to see player details</p>
            </div>
        </div>
    </div>
    
    <script>
        {javascript_code}
    </script>
</body>
</html>'''
        
        # Write the HTML file
        with open(output_file, 'w') as f:
            f.write(final_html)
        
        print(f"✅ Interactive UMAP visualization with embedded images saved as '{output_file}'")
        print(f"🌐 Open the file in a web browser to interact with the plot")
        print(f"👆 Click on points to see player images in the sidebar")
        print(f"📊 File size may be larger due to embedded images")
        
        return fig
    
    def create_working_interactive_html_auto(self, output_file="interactive_umap_clustering.html"):
        """Automatically create working interactive HTML after training"""
        if not hasattr(self, 'training_metadata') or not hasattr(self, 'training_umap_embeddings'):
            print("❌ No training data available. Run train_team_classifier first.")
            return None
            
        print(f"🎨 Auto-generating interactive UMAP visualization: {output_file}")
        
        import json
        
        # Get the data
        umap_data = self.training_umap_embeddings
        metadata = self.training_metadata
        team_assignments = self.training_team_assignments
        
        # Prepare data for JavaScript (WITHOUT embedded images)
        plot_data = []
        for i, meta in enumerate(metadata):
            team = team_assignments.get(i, 'unknown')
            
            # Use relative path to image
            image_path = meta['crop_path'].replace('training_player_crops/', './training_player_crops/')
            
            plot_data.append({
                'x': float(umap_data[i, 0]),
                'y': float(umap_data[i, 1]), 
                'z': float(umap_data[i, 2]),
                'team': team,
                'frame': meta['frame_number'],
                'player': meta['player_index'],
                'confidence': float(meta['confidence']),
                'image_path': image_path
            })
        
        # Count teams
        team1_count = len([p for p in plot_data if p['team'] == 'team_1'])
        team2_count = len([p for p in plot_data if p['team'] == 'team_2'])
        
        # Create working HTML
        html_content = f'''<!DOCTYPE html>
<html>
<head>
    <title>Interactive UMAP Player Clustering - Auto Generated</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background: #f5f5f5; }}
        .header {{ background: #2c3e50; color: white; padding: 15px 20px; }}
        .container {{ display: flex; height: calc(100vh - 60px); }}
        .plot-container {{ flex: 1; padding: 10px; background: white; margin: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .sidebar {{ width: 320px; padding: 20px; background: white; margin: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); overflow-y: auto; }}
        .player-info {{ margin: 20px 0; padding: 15px; background: #f8f9fa; border-radius: 8px; border-left: 4px solid #007bff; }}
        .player-image {{ max-width: 100%; height: auto; border: 2px solid #ddd; border-radius: 4px; margin-top: 10px; }}
        .team1 {{ color: #1f77b4; font-weight: bold; }}
        .team2 {{ color: #ff7f0e; font-weight: bold; }}
        .stats {{ background: #e9ecef; padding: 10px; border-radius: 4px; margin: 10px 0; }}
        #plotly-div {{ width: 100%; height: 100%; }}
        .error {{ color: #dc3545; font-style: italic; font-size: 0.9em; }}
        .success {{ color: #28a745; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🏃‍♂️ Interactive UMAP Player Clustering</h1>
        <p>Auto-generated from training data • {len(plot_data)} players analyzed</p>
    </div>
    
    <div class="container">
        <div class="plot-container">
            <div id="plotly-div"></div>
        </div>
        <div class="sidebar">
            <div class="stats">
                <h3>📊 Training Statistics</h3>
                <p><span class="team1">Team 1:</span> {team1_count} players</p>
                <p><span class="team2">Team 2:</span> {team2_count} players</p>
                <p><strong>Total:</strong> {len(plot_data)} players</p>
                <p><strong>Frames:</strong> {len(set(p['frame'] for p in plot_data))} training frames</p>
            </div>
            
            <h3>🎯 Player Information</h3>
            <div id="player-details">
                <p>Click on a point in the 3D plot to see detailed player information.</p>
                <p class="error">💡 Start a local server to view images:<br><code>python3 -m http.server 8000</code></p>
            </div>
        </div>
    </div>
    
    <script>
        console.log('Starting auto-generated interactive UMAP visualization...');
        
        const plotData = {json.dumps(plot_data, indent=2)};
        console.log(`Loaded ${{plotData.length}} player data points`);
        
        // Separate data by team
        const team1Data = plotData.filter(p => p.team === 'team_1');
        const team2Data = plotData.filter(p => p.team === 'team_2');
        
        console.log(`Team 1: ${{team1Data.length}} players, Team 2: ${{team2Data.length}} players`);
        
        // Create traces for each team
        const trace1 = {{
            x: team1Data.map(p => p.x),
            y: team1Data.map(p => p.y),
            z: team1Data.map(p => p.z),
            mode: 'markers',
            type: 'scatter3d',
            name: 'Team 1',
            marker: {{ 
                size: 8, 
                color: '#1f77b4',
                opacity: 0.8,
                line: {{ width: 2, color: '#0d47a1' }}
            }},
            customdata: team1Data,
            hovertemplate: '<b>Team 1</b><br>' +
                          'Frame: %{{customdata.frame}}<br>' +
                          'Player: %{{customdata.player}}<br>' +
                          'Confidence: %{{customdata.confidence:.2f}}<br>' +
                          '<extra></extra>'
        }};
        
        const trace2 = {{
            x: team2Data.map(p => p.x),
            y: team2Data.map(p => p.y),
            z: team2Data.map(p => p.z),
            mode: 'markers',
            type: 'scatter3d',
            name: 'Team 2',
            marker: {{ 
                size: 8, 
                color: '#ff7f0e',
                opacity: 0.8,
                line: {{ width: 2, color: '#e65100' }}
            }},
            customdata: team2Data,
            hovertemplate: '<b>Team 2</b><br>' +
                          'Frame: %{{customdata.frame}}<br>' +
                          'Player: %{{customdata.player}}<br>' +
                          'Confidence: %{{customdata.confidence:.2f}}<br>' +
                          '<extra></extra>'
        }};
        
        const layout = {{
            title: {{
                text: '3D UMAP Embedding Space',
                font: {{ size: 16 }}
            }},
            scene: {{
                xaxis: {{ title: 'UMAP Dimension 1' }},
                yaxis: {{ title: 'UMAP Dimension 2' }},
                zaxis: {{ title: 'UMAP Dimension 3' }},
                bgcolor: '#fafafa',
                camera: {{
                    eye: {{ x: 1.5, y: 1.5, z: 1.5 }}
                }}
            }},
            margin: {{ l: 0, r: 0, t: 40, b: 0 }},
            legend: {{
                x: 0,
                y: 1,
                bgcolor: 'rgba(255,255,255,0.8)'
            }}
        }};
        
        console.log('Creating plot...');
        
        // Create the plot
        Plotly.newPlot('plotly-div', [trace1, trace2], layout)
            .then(() => {{
                console.log('Plot created successfully!');
                
                // Add click event handler
                document.getElementById('plotly-div').on('plotly_click', function(data) {{
                    console.log('Point clicked:', data);
                    
                    if (data.points.length > 0) {{
                        const point = data.points[0];
                        const playerData = point.customdata;
                        
                        console.log('Player data:', playerData);
                        
                        const detailsDiv = document.getElementById('player-details');
                        
                        const imageHtml = playerData.image_path ? 
                            `<img src="${{playerData.image_path}}" class="player-image" alt="Player Image" 
                                  onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                             <p class="error" style="display:none;">⚠️ Image failed to load. Try:<br>
                             <code>python3 -m http.server 8000</code><br>
                             Then visit: <code>http://localhost:8000/{output_file}</code></p>` :
                            '<p class="error">No image available</p>';
                        
                        detailsDiv.innerHTML = `
                            <div class="player-info">
                                <h4 class="${{playerData.team === 'team_1' ? 'team1' : 'team2'}}">${{playerData.team.replace('_', ' ').toUpperCase()}}</h4>
                                <p><strong>📹 Frame:</strong> ${{playerData.frame}}</p>
                                <p><strong>👤 Player Index:</strong> ${{playerData.player}}</p>
                                <p><strong>🎯 Confidence:</strong> ${{playerData.confidence.toFixed(2)}}</p>
                                <p><strong>📍 UMAP Position:</strong></p>
                                <ul style="margin: 5px 0; padding-left: 20px;">
                                    <li>X: ${{playerData.x.toFixed(3)}}</li>
                                    <li>Y: ${{playerData.y.toFixed(3)}}</li>
                                    <li>Z: ${{playerData.z.toFixed(3)}}</li>
                                </ul>
                                <p><strong>🖼️ Player Crop:</strong></p>
                                ${{imageHtml}}
                            </div>
                        `;
                    }}
                }});
            }})
            .catch(err => {{
                console.error('Plot creation failed:', err);
                document.getElementById('plotly-div').innerHTML = 
                    '<p style="color: red; padding: 20px; text-align: center;">❌ Failed to create plot: ' + err.message + '</p>';
            }});
        
        // Add some helpful info
        console.log('Interactive UMAP visualization ready!');
        console.log('- Click points to see player details');
        console.log('- Drag to rotate, scroll to zoom');
        console.log('- Hover for quick info');
    </script>
</body>
</html>'''
        
        # Write the file
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        print(f"✅ Auto-generated interactive HTML: {output_file}")
        print(f"📊 {len(plot_data)} players: {team1_count} Team 1, {team2_count} Team 2")
        print(f"📁 {len(set(p['frame'] for p in plot_data))} training frames used")
        print("🌐 Open in browser or serve locally with: python3 -m http.server 8000")
        
        return output_file
    
    def create_interactive_jupyter_umap(self):
        """Create interactive UMAP visualization for Jupyter environments with click functionality"""
        if not hasattr(self, 'training_metadata') or not hasattr(self, 'training_umap_embeddings'):
            print("❌ No training data available. Run train_team_classifier first.")
            return None
            
        try:
            import plotly.graph_objects as go
            from plotly.widgets import FigureWidget
            from IPython.display import display
            import ipywidgets as widgets
            
            print("🎨 Creating interactive Jupyter UMAP visualization...")
            
            # Prepare data
            umap_data = self.training_umap_embeddings
            metadata = self.training_metadata
            team_assignments = self.training_team_assignments
            
            # Create hover text and colors
            hover_texts = []
            colors = []
            
            for i, meta in enumerate(metadata):
                team = team_assignments.get(i, 'unknown')
                hover_text = (f"Frame: {meta['frame_number']}<br>"
                             f"Team: {team}<br>"
                             f"Player: {meta['player_index']}<br>"
                             f"Confidence: {meta['confidence']:.2f}<br>"
                             f"Click to see image!")
                hover_texts.append(hover_text)
                colors.append(0 if team == 'team_1' else 1)
            
            # Create FigureWidget
            fig_widget = go.FigureWidget()
            
            scatter = fig_widget.add_scatter3d(
                x=umap_data[:, 0],
                y=umap_data[:, 1],
                z=umap_data[:, 2],
                mode='markers',
                marker=dict(
                    size=8,
                    color=colors,
                    colorscale='viridis',
                    opacity=0.7
                ),
                text=hover_texts,
                hovertemplate='<b>Player Info</b><br>%{text}<extra></extra>',
                name='Players'
            )
            
            # Update layout
            fig_widget.update_layout(
                title=f'Interactive UMAP Player Clustering ({len(metadata)} players)',
                scene=dict(
                    xaxis_title='UMAP Dimension 1',
                    yaxis_title='UMAP Dimension 2',
                    zaxis_title='UMAP Dimension 3'
                ),
                width=800,
                height=600
            )
            
            # Create image display widget
            image_widget = widgets.Image(
                format='png',
                width=200,
                height=200
            )
            
            # Create click handler
            def click_handler(trace, points, selector):
                if points.point_inds:
                    point_idx = points.point_inds[0]
                    if point_idx < len(metadata):
                        meta = metadata[point_idx]
                        team = team_assignments.get(point_idx, 'unknown')
                        
                        print(f"\n📸 Clicked on player from frame {meta['frame_number']}")
                        print(f"🏆 Team: {team}")
                        print(f"📍 Player index: {meta['player_index']}")
                        print(f"🎯 Confidence: {meta['confidence']:.2f}")
                        print(f"📁 Image: {meta['crop_path']}")
                        
                        # Try to load and display image
                        try:
                            with open(meta['crop_path'], 'rb') as f:
                                image_widget.value = f.read()
                        except Exception as e:
                            print(f"⚠️  Could not load image: {e}")
            
            # Connect click handler
            scatter.on_click(click_handler)
            
            # Display widgets
            display(widgets.VBox([
                widgets.HTML("<h3>🎯 Click on points to see player images</h3>"),
                fig_widget,
                widgets.HTML("<h4>📸 Selected Player Image:</h4>"),
                image_widget
            ]))
            
            return fig_widget, image_widget
            
        except ImportError as e:
            print(f"⚠️  Jupyter environment not available: {e}")
            print("💡 Use create_interactive_umap_visualization() for HTML output instead")
            return None
    
    def display_player_image_from_path(self, image_path):
        """Helper function to display player image (for notebook environments)"""
        try:
            from IPython.display import Image as IPImage, display
            display(IPImage(image_path, width=100, height=100))
            return True
        except ImportError:
            # Not in notebook environment, just print path
            print(f"📸 Player image: {image_path}")
            return False

def main():
    # Configuration
    # Configuration loaded from environment variables
    
    
    # Initialize efficient detector
    print("🚀 Initializing Efficient SigLIP Video Detector...")
    detector = EfficientSigLIPVideoDetector(API_KEY, PLAYER_MODEL_ID)
    
    # Test video processing
    test_video = "./test_clip_3.mp4"
    
    if os.path.exists(test_video):
        result = detector.process_video_efficient(test_video, "efficient_test_clip_3.mp4")
        
        if result:
            print("\n✅ Efficient video processing successful!")
            print("\n🎯 Key Improvements:")
            print("   🎓 One-time team classifier training from multiple frames")
            print("   🚀 Fast per-frame team inference using KNN classifier")
            print("   📊 Consistent team assignments throughout video")
            print("   ⚡ Significantly faster processing")
        else:
            print("\n❌ Efficient video processing failed")
    else:
        print(f"\n❌ Test video not found: {test_video}")

if __name__ == "__main__":
    main()