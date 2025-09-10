import cv2
import numpy as np
import supervision as sv
from sports.annotators.soccer import draw_pitch
from sports.configs.soccer import SoccerPitchConfiguration
from sports.common.view import ViewTransformer
from field_keypoints import FootballFieldKeypoints
import os

class RoboflowReferenceImplementation:
    def __init__(self, api_key, field_model_id):
        self.api_key = api_key
        self.field_detector = FootballFieldKeypoints(api_key, field_model_id)
        
        # Use official Roboflow SoccerPitchConfiguration - exactly like reference
        self.CONFIG = SoccerPitchConfiguration()
        
        # Setup annotators exactly like reference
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
    
    def create_official_roboflow_overlay(self, image_path):
        """OFFICIAL Roboflow implementation using your exact reference code"""
        print(f"🚀 Creating OFFICIAL Roboflow implementation: {os.path.basename(image_path)}")
        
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
        pitch_reference_points = np.array(self.CONFIG.vertices)[filter_mask]
        
        print(f"🎯 Using {len(pitch_reference_points)} point pairs for transformation")
        print(f"🎯 Official CONFIG vertices: {len(self.CONFIG.vertices)}")
        print(f"🎯 Official CONFIG edges: {len(self.CONFIG.edges)}")
        
        try:
            # Create transformer (exactly like reference: transformer = ViewTransformer(source=pitch_reference_points, target=frame_reference_points))
            transformer = ViewTransformer(
                source=pitch_reference_points,
                target=frame_reference_points
            )
            
            print("✅ Official ViewTransformer created successfully")
            
            # Transform all points (exactly like reference: frame_all_points = transformer.transform_points(points=pitch_all_points))
            pitch_all_points = np.array(self.CONFIG.vertices)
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
            self.add_roboflow_info_panel(annotated_frame, len(frame_reference_points), len(frame_all_points))
            
            # Save result
            output_filename = f"ROBOFLOW_official_overlay_{os.path.basename(image_path)}"
            output_path = os.path.join(self.output_dir, output_filename)
            
            success = cv2.imwrite(output_path, annotated_frame)
            if success:
                print(f"✅ Saved OFFICIAL Roboflow overlay: {output_filename}")
            
            return annotated_frame
            
        except Exception as e:
            print(f"❌ Error in transformation: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def add_roboflow_info_panel(self, frame, num_detected, num_calculated):
        """Add info panel showing official Roboflow implementation details"""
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
                     (panel_x + panel_width, panel_y + panel_height), (0, 255, 0), 2)
        
        # Text
        text_x = panel_x + 10
        text_y = panel_y + 25
        
        info_lines = [
            "OFFICIAL ROBOFLOW IMPLEMENTATION",
            f"Detected keypoints (conf > 0.5): {num_detected}",
            f"Calculated field vertices: {num_calculated}",
            "",
            "Using OFFICIAL Roboflow sports library:",
            "• sports.configs.soccer.SoccerPitchConfiguration",
            "• sports.common.view.ViewTransformer",
            "• sports.annotators.soccer EdgeAnnotator",
            "• Exact reference code pattern"
        ]
        
        for i, line in enumerate(info_lines):
            if not line:
                text_y += 8
                continue
                
            y_pos = text_y + (i * 12)
            
            if i == 0:  # Title
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            elif "•" in line:  # Bullet points
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            else:  # Regular text
                cv2.putText(frame, line, (text_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def create_official_pitch_visualization(self):
        """Create 2D pitch visualization using official draw_pitch function"""
        print("🎯 Creating official 2D pitch using draw_pitch...")
        
        # Create pitch exactly like your reference: annotated_frame = draw_pitch(CONFIG)
        pitch_image = draw_pitch(self.CONFIG)
        
        # Save pitch visualization
        output_filename = "ROBOFLOW_official_pitch_2D.jpg"
        output_path = os.path.join(self.output_dir, output_filename)
        
        success = cv2.imwrite(output_path, pitch_image)
        if success:
            print(f"✅ Saved official 2D pitch: {output_filename}")
        
        return pitch_image


def main():
    # Configuration
    API_KEY = "7BPIJt0gGiptQJperCQI"
    FIELD_MODEL_ID = "football-field-detection-f07vi/15"
    
    # Initialize official Roboflow implementation
    print("🚀 Initializing OFFICIAL Roboflow Implementation...")
    overlay_creator = RoboflowReferenceImplementation(API_KEY, FIELD_MODEL_ID)
    
    # Create 2D pitch visualization first
    print("\n" + "=" * 80)
    print("🎯 Creating Official 2D Pitch Visualization...")
    print("=" * 80)
    
    pitch_result = overlay_creator.create_official_pitch_visualization()
    
    # Test on sample image
    sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
    
    print("\n" + "=" * 80)
    print("🎯 Creating Official Roboflow Field Overlay...")
    print("=" * 80)
    
    result = overlay_creator.create_official_roboflow_overlay(sample_image)
    
    if result is not None:
        print("\n✅ OFFICIAL Roboflow implementation completed!")
        print("\n🎯 Official Roboflow Features:")
        print("   📊 sports.configs.soccer.SoccerPitchConfiguration")
        print("   🔄 sports.common.view.ViewTransformer")
        print("   🎨 sports.annotators.soccer.draw_pitch")
        print("   🔵 EdgeAnnotator with CONFIG.edges")
        print("   🔴 VertexAnnotator for keypoints")
        print("   📋 EXACT reference code implementation")
        print("\n📁 Output: outputs/field_detection/ROBOFLOW_official_*.jpg")
        print("\n🎉 This uses the OFFICIAL Roboflow sports library!")

if __name__ == "__main__":
    main()