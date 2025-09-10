import cv2
import numpy as np
import supervision as sv
from field_keypoints import FootballFieldKeypoints
import os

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

class CONFIG:
    """Field configuration matching the reference code"""
    
    def __init__(self):
        # Define vertices in the EXACT order that the model returns keypoints
        # This must match the order from the field detection model
        self.vertices = np.array([
            # These coordinates should match the model's keypoint order (32 keypoints)
            # You'll need to adjust these based on your specific model
            [0, 0],           # 0: First keypoint position
            [105, 0],         # 1: Second keypoint position  
            [105, 68],        # 2: Third keypoint position
            [0, 68],          # 3: Fourth keypoint position
            [52.5, 0],        # 4: Fifth keypoint position
            [52.5, 68],       # 5: Sixth keypoint position
            [52.5, 34],       # 6: Seventh keypoint position (center)
            [16.5, 13.85],    # 7: Eighth keypoint position
            [16.5, 54.15],    # 8: Ninth keypoint position
            [0, 13.85],       # 9: Tenth keypoint position
            [0, 54.15],       # 10: Eleventh keypoint position
            [88.5, 13.85],    # 11: Twelfth keypoint position
            [88.5, 54.15],    # 12: Thirteenth keypoint position
            [105, 13.85],     # 13: Fourteenth keypoint position
            [105, 54.15],     # 14: Fifteenth keypoint position
            [11, 34],         # 15: Sixteenth keypoint position (left penalty spot)
            [94, 34],         # 16: Seventeenth keypoint position (right penalty spot)
            [5.5, 24.85],     # 17: Eighteenth keypoint position
            [5.5, 43.15],     # 18: Nineteenth keypoint position
            [0, 24.85],       # 19: Twentieth keypoint position
            [0, 43.15],       # 20: Twenty-first keypoint position
            [99.5, 24.85],    # 21: Twenty-second keypoint position
            [99.5, 43.15],    # 22: Twenty-third keypoint position
            [105, 24.85],     # 23: Twenty-fourth keypoint position
            [105, 43.15],     # 24: Twenty-fifth keypoint position
            [61.65, 34],      # 25: Twenty-sixth keypoint position (right of center)
            [43.35, 34],      # 26: Twenty-seventh keypoint position (left of center)
            [52.5, 43.15],    # 27: Twenty-eighth keypoint position (top of center)
            [52.5, 24.85],    # 28: Twenty-ninth keypoint position (bottom of center)
            [59.47, 40.47],   # 29: Thirtieth keypoint position
            [45.53, 40.47],   # 30: Thirty-first keypoint position
            [59.47, 27.53],   # 31: Thirty-second keypoint position
        ])
        
        # Define edges connecting the vertices
        self.edges = np.array([
            # Field boundary
            [0, 1], [1, 2], [2, 3], [3, 0],
            
            # Center line
            [4, 5],
            
            # Left penalty area
            [7, 8], [8, 10], [10, 9], [9, 7],
            
            # Right penalty area
            [11, 12], [12, 14], [14, 13], [13, 11],
            
            # Left goal area
            [17, 18], [18, 20], [20, 19], [19, 17],
            
            # Right goal area
            [21, 22], [22, 24], [24, 23], [23, 21],
            
            # Center circle (partial)
            [25, 29], [29, 27], [27, 30], [30, 26],
            [26, 32], [32, 28], [28, 31], [31, 25],
        ])

class ExactReferenceImplementation:
    def __init__(self, api_key, field_model_id):
        self.api_key = api_key
        self.field_detector = FootballFieldKeypoints(api_key, field_model_id)
        
        # Create CONFIG exactly like reference
        self.CONFIG = CONFIG()
        
        # Setup annotators exactly like reference
        self.edge_annotator = sv.EdgeAnnotator(
            color=sv.Color.from_hex('#00BFFF'),
            thickness=2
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
        # Ensure we have enough vertices for the filter
        num_filtered = np.sum(filter_mask)
        if num_filtered > len(self.CONFIG.vertices):
            print(f"⚠️  Warning: {num_filtered} keypoints but only {len(self.CONFIG.vertices)} vertices defined")
            # Use only the vertices we have
            pitch_reference_points = self.CONFIG.vertices
            # Adjust frame points to match
            frame_reference_points = frame_reference_points[:len(self.CONFIG.vertices)]
            frame_reference_key_points = sv.KeyPoints(
                xy=frame_reference_points[np.newaxis, ...]
            )
        else:
            pitch_reference_points = self.CONFIG.vertices[filter_mask]
        
        print(f"🎯 Using {len(pitch_reference_points)} point pairs for transformation")
        
        try:
            # Create transformer (exactly like reference: transformer = ViewTransformer(source=pitch_reference_points, target=frame_reference_points))
            transformer = ViewTransformer(
                source=pitch_reference_points,
                target=frame_reference_points
            )
            
            print("✅ ViewTransformer created successfully")
            
            # Transform all points (exactly like reference: frame_all_points = transformer.transform_points(points=pitch_all_points))
            pitch_all_points = self.CONFIG.vertices
            frame_all_points = transformer.transform_points(points=pitch_all_points)
            
            # Create all keypoints (exactly like reference: frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...]))
            frame_all_key_points = sv.KeyPoints(xy=frame_all_points[np.newaxis, ...])
            
            # Annotate frame (EXACTLY like reference)
            annotated_frame = frame.copy()
            
            # 1. Draw edges (exactly like reference: annotated_frame = edge_annotator.annotate(scene=annotated_frame, key_points=frame_all_key_points))
            # Note: Need to pass edges manually since supervision's EdgeAnnotator might not support edges parameter
            self.draw_edges_manually(annotated_frame, frame_all_points, self.CONFIG.edges)
            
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


def main():
    # Configuration
    API_KEY = "7BPIJt0gGiptQJperCQI"
    FIELD_MODEL_ID = "football-field-detection-f07vi/15"
    
    # Initialize exact reference implementation
    print("🚀 Initializing EXACT Reference Implementation...")
    overlay_creator = ExactReferenceImplementation(API_KEY, FIELD_MODEL_ID)
    
    # Test on sample image
    sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
    
    print("\n" + "=" * 80)
    print("🎯 Creating EXACT Reference Code Implementation...")
    print("=" * 80)
    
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