#!/usr/bin/env python3

import cv2
import numpy as np
import supervision as sv
from field_keypoints import FootballFieldKeypoints
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
import os
from efficient_siglip_video import EfficientSigLIPVideoDetector

class UltimateTacticalMapping:
    def __init__(self, api_key, field_model_id, player_model_id):
        self.api_key = api_key
        self.field_detector = FootballFieldKeypoints(api_key, field_model_id)
        
        # Initialize efficient SigLIP team detector
        self.siglip_detector = EfficientSigLIPVideoDetector(api_key, player_model_id)
        
        # Use official SoccerPitchConfiguration
        self.CONFIG = SoccerPitchConfiguration()
        
        # Setup output directory
        self.output_dir = "/Users/arnavrathnam/Documents/Coding Projects/Soccer Vision Detection/outputs/tactical_mapping"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def detect_players_and_objects_efficient(self, image_path, verbose=False):
        """Detect players and objects using efficient SigLIP team detection"""
        if verbose:
            print(f"🎯 Detecting players and objects with ultimate SigLIP...")
        
        # Load image
        frame = cv2.imread(image_path)
        if frame is None:
            if verbose:
                print("❌ Could not load image")
            return None, sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty()
        
        # Run detection without tracking (to test improved training)
        results = self.siglip_detector.detect_objects(image_path, confidence_threshold=0.25, enable_tracking=False)
        if results is None or not hasattr(results, 'predictions'):
            if verbose:
                print("❌ No detection results")
            return frame, sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty()
        
        predictions = results.predictions
        if verbose:
            print(f"📊 Total detections: {len(predictions)}")
        
        if len(predictions) == 0:
            return frame, sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty(), sv.Detections.empty()
        
        # Extract player crops for efficient team prediction
        player_crops, player_info = self.siglip_detector.extract_player_crops(frame, predictions, results)
        
        # Fast team prediction using trained classifier
        team_assignments = self.siglip_detector.predict_teams_fast(player_crops, player_info)
        
        # Extract detections by class name
        player_data = {'xyxy': [], 'confidence': [], 'team_assignments': []}
        ball_data = {'xyxy': [], 'confidence': []}
        referee_data = {'xyxy': [], 'confidence': []}
        goalkeeper_data = {'xyxy': [], 'confidence': []}
        
        player_index = 0  # Track player index for team assignments
        for i, pred in enumerate(predictions):
            # Extract coordinates
            x = int(pred.x - pred.width / 2)
            y = int(pred.y - pred.height / 2)
            w = int(pred.width)
            h = int(pred.height)
            
            # Convert to xyxy format for supervision
            x1, y1, x2, y2 = x, y, x + w, y + h
            
            class_name = pred.class_name.lower()
            confidence = pred.confidence
            
            if class_name == 'player':
                player_data['xyxy'].append([x1, y1, x2, y2])
                player_data['confidence'].append(confidence)
                # Get team assignment if available
                team = team_assignments.get(player_index, 'team_1')
                player_data['team_assignments'].append(team)
                player_index += 1
            elif class_name == 'ball':
                ball_data['xyxy'].append([x1, y1, x2, y2])
                ball_data['confidence'].append(confidence)
            elif class_name == 'referee':
                referee_data['xyxy'].append([x1, y1, x2, y2])
                referee_data['confidence'].append(confidence)
            elif class_name == 'goalkeeper':
                goalkeeper_data['xyxy'].append([x1, y1, x2, y2])
                goalkeeper_data['confidence'].append(confidence)
        
        # Create supervision Detection objects
        players_detections = sv.Detections(
            xyxy=np.array(player_data['xyxy']) if player_data['xyxy'] else np.empty((0, 4)),
            confidence=np.array(player_data['confidence']) if player_data['confidence'] else np.empty(0),
            class_id=np.zeros(len(player_data['xyxy']), dtype=int) if player_data['xyxy'] else np.empty(0, dtype=int)
        )
        # Store team assignments
        players_detections.team_assignments = player_data['team_assignments']
        
        ball_detections = sv.Detections(
            xyxy=np.array(ball_data['xyxy']) if ball_data['xyxy'] else np.empty((0, 4)),
            confidence=np.array(ball_data['confidence']) if ball_data['confidence'] else np.empty(0),
            class_id=np.ones(len(ball_data['xyxy']), dtype=int) if ball_data['xyxy'] else np.empty(0, dtype=int)
        )
        
        referee_detections = sv.Detections(
            xyxy=np.array(referee_data['xyxy']) if referee_data['xyxy'] else np.empty((0, 4)),
            confidence=np.array(referee_data['confidence']) if referee_data['confidence'] else np.empty(0),
            class_id=np.full(len(referee_data['xyxy']), 2, dtype=int) if referee_data['xyxy'] else np.empty(0, dtype=int)
        )
        
        goalkeeper_detections = sv.Detections(
            xyxy=np.array(goalkeeper_data['xyxy']) if goalkeeper_data['xyxy'] else np.empty((0, 4)),
            confidence=np.array(goalkeeper_data['confidence']) if goalkeeper_data['confidence'] else np.empty(0),
            class_id=np.full(len(goalkeeper_data['xyxy']), 3, dtype=int) if goalkeeper_data['xyxy'] else np.empty(0, dtype=int)
        )
        
        if verbose:
            print(f"👥 Players: {len(players_detections)}")
            print(f"🥅 Goalkeepers: {len(goalkeeper_detections)}")
            print(f"⚽ Balls: {len(ball_detections)}")
            print(f"🟡 Referees: {len(referee_detections)}")
            
            # Show team assignments
            if hasattr(players_detections, 'team_assignments') and players_detections.team_assignments:
                team_counts = {}
                for team in players_detections.team_assignments:
                    team_counts[team] = team_counts.get(team, 0) + 1
                print(f"🏆 Team distribution: {team_counts}")
        
        return frame, players_detections, ball_detections, referee_detections, goalkeeper_detections
    
    def get_field_transformation(self, image_path, verbose=False):
        """Get field keypoints and create transformation"""
        if verbose:
            print(f"🏟️ Detecting field keypoints...")
        
        # Get field detection results
        field_results = self.field_detector.detect_field_with_keypoints(image_path, 0.3)
        
        if not field_results or not hasattr(field_results, 'predictions'):
            if verbose:
                print("❌ No field detection results")
            return None
        
        # Convert to supervision KeyPoints
        key_points = sv.KeyPoints.from_inference(field_results)
        
        if key_points.xy.shape[1] == 0:
            if verbose:
                print("❌ No keypoints detected")
            return None
        
        # Apply confidence filter
        filter_mask = key_points.confidence[0] > 0.5
        confident_count = np.sum(filter_mask)
        
        if verbose:
            print(f"🎯 Confident keypoints (>0.5): {confident_count}/{key_points.xy.shape[1]}")
        
        if confident_count < 4:
            if verbose:
                print("❌ Not enough confident keypoints for transformation")
            return None
        
        # Get reference points
        frame_reference_points = key_points.xy[0][filter_mask]
        
        # Get pitch reference points from CONFIG
        config_vertices = np.array(self.CONFIG.vertices, dtype=np.float32)
        if confident_count > len(config_vertices):
            pitch_reference_points = config_vertices[:confident_count]
            frame_reference_points = frame_reference_points[:len(pitch_reference_points)]
        else:
            pitch_reference_points = config_vertices[filter_mask]
        
        try:
            # Create transformer (frame -> pitch coordinates)
            transformer = ViewTransformer(
                source=frame_reference_points,
                target=pitch_reference_points
            )
            
            if verbose:
                print(f"✅ ViewTransformer created with {len(pitch_reference_points)} point pairs")
            return transformer
            
        except Exception as e:
            if verbose:
                print(f"❌ Failed to create ViewTransformer: {e}")
            return None
    
    def create_tactical_view(self, transformer, players_detections, ball_detections, referee_detections, goalkeeper_detections, verbose=False):
        """Create 2D tactical view"""
        if verbose:
            print("🗺️ Creating tactical 2D view...")
        
        # Create base pitch
        annotated_frame = draw_pitch(self.CONFIG)
        
        # Transform and draw ball
        if len(ball_detections) > 0:
            frame_ball_xy = ball_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_ball_xy = transformer.transform_points(points=frame_ball_xy)
            
            annotated_frame = draw_points_on_pitch(
                config=self.CONFIG,
                xy=pitch_ball_xy,
                face_color=sv.Color.WHITE,
                edge_color=sv.Color.BLACK,
                radius=10,
                pitch=annotated_frame
            )
            if verbose:
                print(f"⚽ Drew {len(pitch_ball_xy)} ball(s)")
        
        # Transform and draw players by team (Ultimate SigLIP clustered)
        if len(players_detections) > 0:
            players_xy = players_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_players_xy = transformer.transform_points(points=players_xy)
            
            # Use team assignments from ultimate SigLIP if available
            if hasattr(players_detections, 'team_assignments') and players_detections.team_assignments:
                # Convert team assignments to masks
                team_assignments = players_detections.team_assignments
                team_0_indices = [i for i, team in enumerate(team_assignments) if team == 'team_1']
                team_1_indices = [i for i, team in enumerate(team_assignments) if team == 'team_2']
                
                # Create masks
                team_0_mask = np.array([i in team_0_indices for i in range(len(players_detections))])
                team_1_mask = np.array([i in team_1_indices for i in range(len(players_detections))])
            else:
                # Fallback to class_id based separation
                team_0_mask = players_detections.class_id == 0
                team_1_mask = players_detections.class_id == 1
            
            # Team 0 (blue)
            if np.any(team_0_mask):
                annotated_frame = draw_points_on_pitch(
                    config=self.CONFIG,
                    xy=pitch_players_xy[team_0_mask],
                    face_color=sv.Color.from_hex('00BFFF'),
                    edge_color=sv.Color.BLACK,
                    radius=16,
                    pitch=annotated_frame
                )
                if verbose:
                    print(f"🔵 Drew {np.sum(team_0_mask)} Team 0 players")
            
            # Team 1 (magenta)
            if np.any(team_1_mask):
                annotated_frame = draw_points_on_pitch(
                    config=self.CONFIG,
                    xy=pitch_players_xy[team_1_mask],
                    face_color=sv.Color.from_hex('FF1493'),
                    edge_color=sv.Color.BLACK,
                    radius=16,
                    pitch=annotated_frame
                )
                if verbose:
                    print(f"🔴 Drew {np.sum(team_1_mask)} Team 1 players")
        
        # Transform and draw goalkeepers (separate from players)
        if len(goalkeeper_detections) > 0:
            goalkeepers_xy = goalkeeper_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_goalkeepers_xy = transformer.transform_points(points=goalkeepers_xy)
            
            annotated_frame = draw_points_on_pitch(
                config=self.CONFIG,
                xy=pitch_goalkeepers_xy,
                face_color=sv.Color.from_hex('00FF00'),  # Green for goalkeepers
                edge_color=sv.Color.BLACK,
                radius=18,
                pitch=annotated_frame
            )
            if verbose:
                print(f"🥅 Drew {len(pitch_goalkeepers_xy)} goalkeeper(s)")
        
        # Transform and draw referees
        if len(referee_detections) > 0:
            referees_xy = referee_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_referees_xy = transformer.transform_points(points=referees_xy)
            
            annotated_frame = draw_points_on_pitch(
                config=self.CONFIG,
                xy=pitch_referees_xy,
                face_color=sv.Color.from_hex('FFD700'),
                edge_color=sv.Color.BLACK,
                radius=16,
                pitch=annotated_frame
            )
            if verbose:
                print(f"🟡 Drew {len(pitch_referees_xy)} referee(s)")
        
        return annotated_frame
    
    def create_annotated_original_frame(self, frame, players_detections, ball_detections, referee_detections, goalkeeper_detections):
        """Create annotated original frame with team colors"""
        annotated_frame = frame.copy()
        
        # Annotate players by team (Ultimate SigLIP clustered)
        if len(players_detections) > 0:
            # Use team assignments from ultimate SigLIP if available
            if hasattr(players_detections, 'team_assignments') and players_detections.team_assignments:
                # Convert team assignments to masks
                team_assignments = players_detections.team_assignments
                team_0_indices = [i for i, team in enumerate(team_assignments) if team == 'team_1']
                team_1_indices = [i for i, team in enumerate(team_assignments) if team == 'team_2']
                
                # Create masks
                team_0_mask = np.array([i in team_0_indices for i in range(len(players_detections))])
                team_1_mask = np.array([i in team_1_indices for i in range(len(players_detections))])
            else:
                # Fallback to class_id based separation
                team_0_mask = players_detections.class_id == 0
                team_1_mask = players_detections.class_id == 1
            
            # Team 0 (blue)
            if np.any(team_0_mask):
                team_0_detections = players_detections[team_0_mask]
                team_0_annotator = sv.BoxAnnotator(color=sv.Color.from_hex('00BFFF'), thickness=2)
                team_0_labels = ["Team 0"] * len(team_0_detections)
                
                annotated_frame = team_0_annotator.annotate(scene=annotated_frame, detections=team_0_detections)
                annotated_frame = sv.LabelAnnotator(text_thickness=1, text_scale=0.5).annotate(
                    scene=annotated_frame, detections=team_0_detections, labels=team_0_labels
                )
            
            # Team 1 (magenta)
            if np.any(team_1_mask):
                team_1_detections = players_detections[team_1_mask]
                team_1_annotator = sv.BoxAnnotator(color=sv.Color.from_hex('FF1493'), thickness=2)
                team_1_labels = ["Team 1"] * len(team_1_detections)
                
                annotated_frame = team_1_annotator.annotate(scene=annotated_frame, detections=team_1_detections)
                annotated_frame = sv.LabelAnnotator(text_thickness=1, text_scale=0.5).annotate(
                    scene=annotated_frame, detections=team_1_detections, labels=team_1_labels
                )
        
        # Annotate goalkeepers, ball, and referees
        if len(goalkeeper_detections) > 0:
            goalkeeper_annotator = sv.BoxAnnotator(color=sv.Color.from_hex('00FF00'), thickness=2)
            goalkeeper_labels = ["Goalkeeper"] * len(goalkeeper_detections)
            annotated_frame = goalkeeper_annotator.annotate(scene=annotated_frame, detections=goalkeeper_detections)
            annotated_frame = sv.LabelAnnotator(text_thickness=1, text_scale=0.5).annotate(
                scene=annotated_frame, detections=goalkeeper_detections, labels=goalkeeper_labels
            )
        
        if len(ball_detections) > 0:
            ball_annotator = sv.BoxAnnotator(color=sv.Color.WHITE, thickness=2)
            ball_labels = ["Ball"] * len(ball_detections)
            annotated_frame = ball_annotator.annotate(scene=annotated_frame, detections=ball_detections)
            annotated_frame = sv.LabelAnnotator(text_thickness=1, text_scale=0.5).annotate(
                scene=annotated_frame, detections=ball_detections, labels=ball_labels
            )
        
        if len(referee_detections) > 0:
            referee_annotator = sv.BoxAnnotator(color=sv.Color.from_hex('FFD700'), thickness=2)
            referee_labels = ["Referee"] * len(referee_detections)
            annotated_frame = referee_annotator.annotate(scene=annotated_frame, detections=referee_detections)
            annotated_frame = sv.LabelAnnotator(text_thickness=1, text_scale=0.5).annotate(
                scene=annotated_frame, detections=referee_detections, labels=referee_labels
            )
        
        return annotated_frame
    
    def display_umap_visualization(self):
        """Display the UMAP player clustering visualization"""
        umap_file = "umap_player_clustering_3d.png"
        if os.path.exists(umap_file):
            print(f"\n🎨 UMAP Player Clustering Visualization:")
            print(f"📊 Opening visualization: {umap_file}")
            
            # Read and display basic info about the UMAP visualization
            try:
                umap_image = cv2.imread(umap_file)
                if umap_image is not None:
                    height, width, channels = umap_image.shape
                    print(f"📏 Visualization size: {width}x{height} pixels")
                    print(f"🎯 Shows 3D UMAP clustering of all training player embeddings")
                    print(f"🔵🔴 Different colors represent the two teams identified")
                    print(f"💡 Each point represents a player from the training frames")
                    
                    # Display the file location
                    full_path = os.path.abspath(umap_file)
                    print(f"📁 Full path: {full_path}")
                else:
                    print(f"⚠️ Could not load UMAP visualization image")
            except Exception as e:
                print(f"⚠️ Error reading UMAP visualization: {e}")
        else:
            print(f"⚠️ UMAP visualization file not found: {umap_file}")
    
    def process_video_ultimate_tactical(self, video_path):
        """Process video with ultimate tactical mapping using 50 training frames"""
        print(f"\n{'='*80}")
        print(f"🎬 Processing ULTIMATE Tactical Mapping Video (50 Training Frames): {os.path.basename(video_path)}")
        print(f"{'='*80}")
        
        # Step 1: Train ultimate SigLIP team classifier with 50 frames
        print("🎓 Training ultimate SigLIP team classifier with 50 sample frames...")
        if not self.siglip_detector.train_team_classifier(video_path, sample_every_n_frames=5, max_training_frames=50):
            print("❌ Failed to train team classifier")
            return None
        
        # Step 1.5: Display UMAP visualization
        print("\n🎨 Displaying UMAP Player Clustering Visualization...")
        self.display_umap_visualization()
        
        # Step 2: Process video with tactical mapping
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Could not open video")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📹 Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video
        output_filename = f"ULTIMATE_TACTICAL_50frames_video_{os.path.basename(video_path)}"
        output_path = os.path.join(self.output_dir, output_filename)
        
        # Video writer will be initialized after first frame
        out = None
        
        frame_count = 0
        processed_frames = 0
        
        print("🚀 Processing frames with ultimate tactical mapping (50 training frames)...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            processed_frames += 1
            
            try:
                # Save frame temporarily for processing
                temp_frame_path = f"/tmp/ultimate_tactical_frame_{processed_frames}.jpg"
                cv2.imwrite(temp_frame_path, frame)
                
                # Step 1: Detect players and objects efficiently
                frame_img, players_detections, ball_detections, referee_detections, goalkeeper_detections = self.detect_players_and_objects_efficient(temp_frame_path)
                if frame_img is None:
                    continue
                
                # Step 2: Get field transformation
                transformer = self.get_field_transformation(temp_frame_path)
                if transformer is None:
                    # Fallback: create basic side-by-side with original frame
                    if out is None:
                        tactical_view = draw_pitch(self.CONFIG)
                        tactical_height, tactical_width = tactical_view.shape[:2]
                        aspect_ratio = tactical_width / tactical_height
                        new_width = int(height * aspect_ratio)
                        tactical_resized = cv2.resize(tactical_view, (new_width, height))
                        side_by_side = np.hstack([frame, tactical_resized])
                        title_height = 40
                        title_image = np.zeros((title_height, side_by_side.shape[1], 3), dtype=np.uint8)
                        cv2.putText(title_image, "ULTIMATE TACTICAL MAPPING (50 Frames) - Live Video", (20, 25), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        final_frame = np.vstack([title_image, side_by_side])
                        frame_h, frame_w = final_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
                        print(f"📹 Output video: {frame_w}x{frame_h} at {fps} FPS")
                    if out is not None:
                        out.write(final_frame)
                    continue
                
                # Step 3: Create tactical 2D view
                tactical_view = self.create_tactical_view(transformer, players_detections, ball_detections, referee_detections, goalkeeper_detections)
                
                # Step 4: Create annotated original frame
                annotated_original = self.create_annotated_original_frame(frame, players_detections, ball_detections, referee_detections, goalkeeper_detections)
                
                # Step 5: Create side-by-side visualization
                # Resize tactical view to match original frame height
                original_height, original_width = annotated_original.shape[:2]
                tactical_height, tactical_width = tactical_view.shape[:2]
                
                # Calculate aspect ratio to maintain pitch proportions
                aspect_ratio = tactical_width / tactical_height
                new_width = int(original_height * aspect_ratio)
                
                tactical_resized = cv2.resize(tactical_view, (new_width, original_height))
                
                # Create side-by-side image
                side_by_side = np.hstack([annotated_original, tactical_resized])
                
                # Add title
                title_height = 40
                title_image = np.zeros((title_height, side_by_side.shape[1], 3), dtype=np.uint8)
                
                # Title text
                title_text = "ULTIMATE TACTICAL MAPPING (50 Training Frames) - Live Video"
                cv2.putText(title_image, title_text, (20, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                final_frame = np.vstack([title_image, side_by_side])
                
                # Initialize video writer with first frame
                if out is None:
                    frame_h, frame_w = final_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
                    print(f"📹 Output video: {frame_w}x{frame_h} at {fps} FPS")
                
                # Write frame
                out.write(final_frame)
                
                # Clean up temp file
                if os.path.exists(temp_frame_path):
                    os.remove(temp_frame_path)
                
                # Progress update
                if processed_frames % 50 == 0:
                    progress = processed_frames / total_frames * 100
                    print(f"⏳ Progress: {progress:.1f}% ({processed_frames}/{total_frames} frames)")
                
            except Exception as e:
                print(f"❌ Error processing frame {frame_count}: {e}")
                continue
        
        # Clean up
        cap.release()
        if out:
            out.release()
        
        print(f"✅ Ultimate tactical video processing finished!")
        print(f"📁 Output: {output_path}")
        print(f"📊 Processed {processed_frames} frames with ultimate team classifier (50 training frames)")
        
        # Display UMAP visualization again at the end
        print("\n🎨 Final UMAP Visualization Summary:")
        self.display_umap_visualization()
        
        # Create interactive UMAP visualization (auto-generated)
        print("\n🎨 Auto-Generating Interactive UMAP Visualization...")
        try:
            html_file = self.siglip_detector.create_working_interactive_html_auto("interactive_umap_tactical.html")
            if html_file:
                print("✅ Interactive UMAP visualization auto-generated successfully!")
                print(f"🌐 Open '{html_file}' in your web browser")
                print("👆 Click on points to see player images and information")
                print("💡 For images to load: python3 -m http.server 8000")
        except Exception as e:
            print(f"⚠️  Could not auto-generate interactive visualization: {e}")
        
        return output_path

def main():
    # Configuration
    API_KEY = "7BPIJt0gGiptQJperCQI"
    FIELD_MODEL_ID = "football-field-detection-f07vi/15"
    PLAYER_MODEL_ID = "football-players-detection-3zvbc/11"
    
    # Initialize ultimate tactical mapping
    print("🚀 Initializing ULTIMATE Tactical Mapping System (50 Training Frames)...")
    tactical_mapper = UltimateTacticalMapping(API_KEY, FIELD_MODEL_ID, PLAYER_MODEL_ID)
    
    # Test video processing
    test_video = "./test_clip_3.mp4"
    
    if os.path.exists(test_video):
        result = tactical_mapper.process_video_ultimate_tactical(test_video)
        
        if result:
            print("\n✅ Ultimate tactical video processing successful!")
            print("\n🎯 Ultimate Features:")
            print("   🎓 Ultimate SigLIP training with 50 sample frames (maximum accuracy)")
            print("   🎨 UMAP visualization display showing team clustering")
            print("   🎯 Best team classification accuracy possible")
            print("   🚀 Fast per-frame team inference using optimized KNN")
            print("   🏟️ Dynamic field transformation per frame")
            print("   📊 Side-by-side video: Original + Live Tactical View")
            print("   ⚡ Still significantly faster than per-frame clustering")
        else:
            print("\n❌ Ultimate tactical video processing failed")
    else:
        print(f"\n❌ Test video not found: {test_video}")

if __name__ == "__main__":
    main()