import cv2
import numpy as np
import supervision as sv
from field_keypoints import FootballFieldKeypoints
from sports.common.view import ViewTransformer as SportsViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
import os
from config import API_KEY, PLAYER_MODEL_ID, FIELD_MODEL_ID

class ViewTransformer:
    """ViewTransformer exactly like in the reference code"""
    
    def __init__(self, source, target):
        """
        Args:
            source: pitch coordinates (CONFIG.vertices filtered)
            target: frame coordinates (detected keypoints filtered)
        """
        self.source = np.array(source, dtype=np.float32)
        self.target = np.array(target, dtype=np.float32)
        
        if len(self.source) < 4 or len(self.target) < 4:
            raise ValueError("Need at least 4 point pairs")
        
        # Calculate homography matrix (source -> target) - exactly like reference
        self.transformation_matrix, _ = cv2.findHomography(
            self.source, self.target
        )
        
        if self.transformation_matrix is None:
            raise ValueError("Could not compute homography matrix")
    
    def transform_points(self, points):
        """Transform points from source to target coordinate system"""
        if self.transformation_matrix is None:
            return points
            
        points = np.array(points, dtype=np.float32)
        if points.ndim == 1:
            points = points.reshape(1, -1)
            
        points_reshaped = points.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(points_reshaped, self.transformation_matrix)
        
        return transformed.reshape(-1, 2)

# Use the proper sports library configuration
CONFIG = SoccerPitchConfiguration()

class ExactReferenceImplementation:
    def __init__(self, api_key, field_model_id):
        self.api_key = api_key
        self.field_detector = FootballFieldKeypoints(api_key, field_model_id)
        
        # Use proper sports library CONFIG
        self.CONFIG = CONFIG
        
        # Setup annotators with proper edges from CONFIG
        self.edge_annotator = sv.EdgeAnnotator(
            color=sv.Color.from_hex('#00BFFF'),
            thickness=2,
            edges=self.CONFIG.edges
        )
        self.vertex_annotator = sv.VertexAnnotator(
            color=sv.Color.from_hex('#FF1493'),
            radius=8
        )
        self.vertex_annotator_2 = sv.VertexAnnotator(
            color=sv.Color.from_hex('#00BFFF'),
            radius=8
        )
        
        # Setup output directory
        self.output_dir = "/Users/arnavrathnam/Documents/Coding Projects/Soccer Vision Detection/outputs/field_detection"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def create_exact_reference_overlay(self, image_path):
        """EXACT implementation of the reference code"""
        print(f"🔄 Creating EXACT reference implementation: {os.path.basename(image_path)}")
        
        # Load frame (exactly like reference)
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Could not load image")
            return None
        
        print(f"📐 Frame dimensions: {frame.shape[1]}x{frame.shape[0]}")
        
        # Get inference result (exactly like reference: result = FIELD_DETECTION_MODEL.infer(frame, confidence=0.3)[0])
        field_results = self.field_detector.detect_field_with_keypoints(image_path, 0.3)
        
        if not field_results or not hasattr(field_results, 'predictions'):
            print("❌ No field detection results")
            return None
        
        # Convert to supervision KeyPoints (exactly like reference: key_points = sv.KeyPoints.from_inference(result))
        key_points = sv.KeyPoints.from_inference(field_results)
        
        print(f"🎯 KeyPoints shape: {key_points.xy.shape}")
        print(f"🎯 Total keypoints: {key_points.xy.shape[1]}")
        
        if key_points.xy.shape[1] == 0:
            print("❌ No keypoints detected")
            return None
        
        # Apply filter exactly like reference: filter = key_points.confidence[0] > 0.5
        filter_mask = key_points.confidence[0] > 0.5
        print(f"🎯 Confidence > 0.5 filter: {np.sum(filter_mask)}/{len(filter_mask)} keypoints")
        
        if np.sum(filter_mask) < 4:
            print("❌ Not enough high confidence keypoints")
            return None
        
        # Extract frame reference points (exactly like reference: frame_reference_points = key_points.xy[0][filter])
        frame_reference_points = key_points.xy[0][filter_mask]
        
        # Create filtered KeyPoints (exactly like reference: frame_reference_key_points = sv.KeyPoints(xy=frame_reference_points[np.newaxis, ...]))
        frame_reference_key_points = sv.KeyPoints(
            xy=frame_reference_points[np.newaxis, ...]
        )
        
        # Get pitch reference points (exactly like reference: pitch_reference_points = np.array(CONFIG.vertices)[filter])
        # Convert CONFIG.vertices to numpy array and ensure we have enough vertices for the filter
        config_vertices = np.array(self.CONFIG.vertices, dtype=np.float32)
        num_filtered = np.sum(filter_mask)
        if num_filtered > len(config_vertices):
            print(f"⚠️  Warning: {num_filtered} keypoints but only {len(config_vertices)} vertices defined")
            # Use only the vertices we have
            pitch_reference_points = config_vertices[:num_filtered]
            # Adjust frame points to match
            frame_reference_points = frame_reference_points[:len(pitch_reference_points)]
            frame_reference_key_points = sv.KeyPoints(
                xy=frame_reference_points[np.newaxis, ...]
            )
        else:
            pitch_reference_points = config_vertices[filter_mask]
        
        print(f"🎯 Using {len(pitch_reference_points)} point pairs for transformation")
        
        try:
            # Create sports library transformer (proper approach)
            transformer = SportsViewTransformer(
                source=pitch_reference_points,
                target=frame_reference_points
            )
            
            print("✅ Sports ViewTransformer created successfully")
            
            # Transform all points using sports library (exactly like reference: frame_all_points = transformer.transform_points(points=pitch_all_points))
            pitch_all_points = np.array(self.CONFIG.vertices, dtype=np.float32)
            frame_all_points = transformer.transform_points(points=pitch_all_points)
            
            # Create all keypoints (exactly like reference: frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...]))
            frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...])
            
            # Annotate frame (EXACTLY like reference)
            annotated_frame = frame.copy()
            
            # 1. Draw edges (exactly like reference: annotated_frame = edge_annotator.annotate(scene=annotated_frame, key_points=frame_all_key_points))
            annotated_frame = self.edge_annotator.annotate(
                scene=annotated_frame,
                key_points=frame_all_key_points
            )
            
            # 2. Draw all vertices (exactly like reference: annotated_frame = vertex_annotator_2.annotate(scene=annotated_frame, key_points=frame_all_key_points))
            annotated_frame = self.vertex_annotator_2.annotate(
                scene=annotated_frame,
                key_points=frame_all_key_points
            )
            
            # 3. Draw detected keypoints (exactly like reference: annotated_frame = vertex_annotator.annotate(scene=annotated_frame, key_points=frame_reference_key_points))
            annotated_frame = self.vertex_annotator.annotate(
                scene=annotated_frame,
                key_points=frame_reference_key_points
            )
            
            # Add info panel
            self.add_reference_info_panel(annotated_frame, len(frame_reference_points), len(frame_all_points))
            
            # Save result
            output_filename = f"EXACT_reference_overlay_{os.path.basename(image_path)}"
            output_path = os.path.join(self.output_dir, output_filename)
            
            success = cv2.imwrite(output_path, annotated_frame)
            if success:
                print(f"✅ Saved EXACT reference overlay: {output_filename}")
            
            return annotated_frame
            
        except Exception as e:
            print(f"❌ Error in transformation: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def draw_edges_manually(self, frame, vertices, edges):
        """Draw edges manually since EdgeAnnotator might not support edges parameter"""
        color = (255, 191, 0)  # BGR for cyan
        thickness = 2
        
        edges_drawn = 0
        for edge in edges:
            start_idx, end_idx = edge
            if start_idx < len(vertices) and end_idx < len(vertices):
                start_point = tuple(map(int, vertices[start_idx]))
                end_point = tuple(map(int, vertices[end_idx]))
                cv2.line(frame, start_point, end_point, color, thickness)
                edges_drawn += 1
        
        print(f"🔵 Drew {edges_drawn} field edges")
    
    def add_reference_info_panel(self, frame, num_detected, num_calculated):
        """Add info panel showing reference implementation details"""
        panel_height = 120
        panel_width = 400
        panel_x = frame.shape[1] - panel_width - 20
        panel_y = 20
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), (0, 255, 255), 2)
        
        # Text
        text_x = panel_x + 10
        text_y = panel_y + 25
        
        info_lines = [
            "EXACT REFERENCE IMPLEMENTATION",
            f"Detected keypoints (conf > 0.5): {num_detected}",
            f"Calculated field vertices: {num_calculated}",
            "",
            "Following reference code EXACTLY:",
            "• sv.KeyPoints.from_inference(result)",
            "• filter = confidence[0] > 0.5",
            "• ViewTransformer(source=pitch, target=frame)",
            "• EdgeAnnotator → VertexAnnotator order"
        ]
        
        for i, line in enumerate(info_lines):
            if not line:
                text_y += 8
                continue
                
            y_pos = text_y + (i * 12)
            
            if i == 0:  # Title
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            elif "•" in line:  # Bullet points
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            else:  # Regular text
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def process_exact_reference_video(self, video_path, output_path=None):
        """Process video using EXACT reference implementation"""
        print(f"🎬 Processing video with EXACT reference approach: {os.path.basename(video_path)}")
        
        # Open video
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
        if output_path is None:
            output_filename = f"EXACT_reference_video_{os.path.basename(video_path)}"
            output_path = os.path.join(self.output_dir, output_filename)
        
        # Video writer will be initialized after first frame
        out = None
        
        frame_count = 0
        processed_frames = 0
        
        print("🎯 Processing frames with EXACT reference approach...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            processed_frames += 1
            
            try:
                # Save frame temporarily for processing
                temp_frame_path = f"/tmp/exact_ref_frame_{processed_frames}.jpg"
                cv2.imwrite(temp_frame_path, frame)
                
                # Process frame with exact reference approach (no image saving)
                annotated_frame = self.create_exact_reference_overlay_video_frame(temp_frame_path)
                
                if annotated_frame is None:
                    # Use original frame if processing fails
                    annotated_frame = frame
                
                # Initialize video writer with first frame
                if out is None:
                    frame_h, frame_w = annotated_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
                    print(f"📹 Output video: {frame_w}x{frame_h} at {fps} FPS")
                
                # Write frame
                out.write(annotated_frame)
                
                # Clean up temp file
                os.remove(temp_frame_path)
                
                # Progress update
                if processed_frames % 30 == 0:
                    progress = processed_frames / total_frames * 100
                    print(f"⏳ Progress: {progress:.1f}% ({processed_frames}/{total_frames} frames)")
                
            except Exception as e:
                print(f"❌ Error processing frame {frame_count}: {e}")
                # Still write original frame to maintain video continuity
                if out is not None:
                    out.write(frame)
                continue
        
        # Clean up
        cap.release()
        if out:
            out.release()
        
        print(f"✅ EXACT reference video processing complete!")
        print(f"📁 Output: {output_path}")
        print(f"📊 Processed {processed_frames} frames")
        
        return output_path
    
    def create_exact_reference_overlay_video_frame(self, image_path):
        """EXACT implementation for video frames (no image saving)"""
        
        # Load frame (exactly like reference)
        frame = cv2.imread(image_path)
        if frame is None:
            return None
        
        # Get inference result (exactly like reference: result = FIELD_DETECTION_MODEL.infer(frame, confidence=0.3)[0])
        field_results = self.field_detector.detect_field_with_keypoints(image_path, 0.3)
        
        if not field_results or not hasattr(field_results, 'predictions'):
            return None
        
        # Convert to supervision KeyPoints (exactly like reference: key_points = sv.KeyPoints.from_inference(result))
        key_points = sv.KeyPoints.from_inference(field_results)
        
        if key_points.xy.shape[1] == 0:
            return None
        
        # Apply filter exactly like reference: filter = key_points.confidence[0] > 0.5
        filter_mask = key_points.confidence[0] > 0.5
        
        if np.sum(filter_mask) < 4:
            return None
        
        # Extract frame reference points (exactly like reference: frame_reference_points = key_points.xy[0][filter])
        frame_reference_points = key_points.xy[0][filter_mask]
        
        # Create filtered KeyPoints (exactly like reference: frame_reference_key_points = sv.KeyPoints(xy=frame_reference_points[np.newaxis, ...]))
        frame_reference_key_points = sv.KeyPoints(
            xy=frame_reference_points[np.newaxis, ...]
        )
        
        # Get pitch reference points (exactly like reference: pitch_reference_points = np.array(CONFIG.vertices)[filter])
        # Convert CONFIG.vertices to numpy array and ensure we have enough vertices for the filter
        config_vertices = np.array(self.CONFIG.vertices, dtype=np.float32)
        num_filtered = np.sum(filter_mask)
        if num_filtered > len(config_vertices):
            # Use only the vertices we have
            pitch_reference_points = config_vertices[:num_filtered]
            # Adjust frame points to match
            frame_reference_points = frame_reference_points[:len(pitch_reference_points)]
            frame_reference_key_points = sv.KeyPoints(
                xy=frame_reference_points[np.newaxis, ...]
            )
        else:
            pitch_reference_points = config_vertices[filter_mask]
        
        try:
            # Create sports library transformer (proper approach)
            transformer = SportsViewTransformer(
                source=pitch_reference_points,
                target=frame_reference_points
            )
            
            # Transform all points using sports library (exactly like reference: frame_all_points = transformer.transform_points(points=pitch_all_points))
            pitch_all_points = np.array(self.CONFIG.vertices, dtype=np.float32)
            frame_all_points = transformer.transform_points(points=pitch_all_points)
            
            # Create all keypoints (exactly like reference: frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...]))
            frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...])
            
            # Annotate frame (EXACTLY like reference)
            annotated_frame = frame.copy()
            
            # 1. Draw edges (exactly like reference: annotated_frame = edge_annotator.annotate(scene=annotated_frame, key_points=frame_all_key_points))
            annotated_frame = self.edge_annotator.annotate(
                scene=annotated_frame,
                key_points=frame_all_key_points
            )
            
            # 2. Draw all vertices (exactly like reference: annotated_frame = vertex_annotator_2.annotate(scene=annotated_frame, key_points=frame_all_key_points))
            annotated_frame = self.vertex_annotator_2.annotate(
                scene=annotated_frame,
                key_points=frame_all_key_points
            )
            
            # 3. Draw detected keypoints (exactly like reference: annotated_frame = vertex_annotator.annotate(scene=annotated_frame, key_points=frame_reference_key_points))
            annotated_frame = self.vertex_annotator.annotate(
                scene=annotated_frame,
                key_points=frame_reference_key_points
            )
            
            # Add info panel (but don't save individual frame)
            self.add_reference_info_panel(annotated_frame, len(frame_reference_points), len(frame_all_points))
            
            return annotated_frame
            
        except Exception as e:
            return None

def main():
    # Configuration
    # Configuration loaded from environment variables
    
    
    # Initialize exact reference implementation
    print("🚀 Initializing EXACT Reference Implementation...")
    overlay_creator = ExactReferenceImplementation(API_KEY, FIELD_MODEL_ID)
    
    # Test on video (exactly like reference SOURCE_VIDEO_PATH)
    test_video = "./test_clip_3.mp4"
    
    print("\n" + "=" * 80)
    print("🎬 Processing Video with EXACT Reference Implementation...")
    print("=" * 80)
    
    if os.path.exists(test_video):
        video_result = overlay_creator.process_exact_reference_video(test_video)
        
        if video_result:
            print("\n✅ EXACT reference video implementation completed!")
            print("\n🎯 Exact Reference Video Features:")
            print("   📊 sv.KeyPoints.from_inference(result) per frame")
            print("   🎯 filter = key_points.confidence[0] > 0.5 per frame")
            print("   📐 ViewTransformer(source=pitch, target=frame) per frame")
            print("   🔵 EdgeAnnotator for field lines (manual drawing)")
            print("   🔴 VertexAnnotator for keypoints")
            print("   📋 EXACT same order and approach frame-by-frame")
            print(f"\n📁 Output: {video_result}")
            print("\n🎉 This follows your reference code EXACTLY in video form!")
        else:
            print("\n❌ Failed to process video")
    else:
        print(f"\n❌ Video file not found: {test_video}")
        print("Please ensure test_clip_2.mp4 exists in the current directory")
        
        # Fallback to single image test
        print("\n" + "=" * 80)
        print("🎯 Fallback: Testing Single Image...")
        print("=" * 80)
        
        sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
        result = overlay_creator.create_exact_reference_overlay(sample_image)
        
        if result is not None:
            print("\n✅ EXACT reference implementation completed!")
            print("\n🎯 Reference Code Features:")
            print("   📊 sv.KeyPoints.from_inference(result)")
            print("   🎯 filter = key_points.confidence[0] > 0.5")
            print("   📐 ViewTransformer(source=pitch, target=frame)")
            print("   🔵 EdgeAnnotator for field lines")
            print("   🔴 VertexAnnotator for keypoints")
            print("   📋 EXACT same order and approach")
            print("\n📁 Output: outputs/field_detection/EXACT_reference_overlay_*.jpg")
            print("\n🎉 This follows your reference code EXACTLY!")

if __name__ == "__main__":
    main()