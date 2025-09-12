import cv2
import numpy as np
from inference import get_model
import os
from config import API_KEY, PLAYER_MODEL_ID, FIELD_MODEL_ID

class FootballFieldKeypoints:
    def __init__(self, api_key, field_model_id):
        self.api_key = api_key
        self.field_model_id = field_model_id
        self.field_model = get_model(model_id=field_model_id, api_key=api_key)
        
        # Define single black color for all keypoints (BGR format)
        self.keypoint_color = (0, 0, 0)  # Black for all keypoints
        
        # Setup output directory
        self.output_dir = "/Users/arnavrathnam/Documents/Coding Projects/Soccer Vision Detection/outputs/field_detection"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def detect_field_with_keypoints(self, image_path, confidence_threshold=0.3):
        """Run field detection to get keypoints"""
        try:
            results = self.field_model.infer(image_path, confidence=confidence_threshold)
            if isinstance(results, list) and len(results) > 0:
                return results[0]
            return results
        except Exception as e:
            print(f"Error during field detection: {e}")
            return None
    
    def extract_keypoints(self, predictions):
        """Extract keypoints from pitch predictions"""
        all_keypoints = []
        
        for pred in predictions:
            if hasattr(pred, 'keypoints') and pred.keypoints:
                print(f"Found {len(pred.keypoints)} keypoints in pitch detection")
                
                for keypoint in pred.keypoints:
                    # Extract keypoint information
                    kp_info = {
                        'x': keypoint.x,
                        'y': keypoint.y,
                        'confidence': keypoint.confidence,
                        'class_id': keypoint.class_id,
                        'class_name': keypoint.class_name if hasattr(keypoint, 'class_name') else getattr(keypoint, 'class', str(keypoint.class_id))
                    }
                    all_keypoints.append(kp_info)
                    
        return all_keypoints
    
    def filter_confident_keypoints(self, keypoints, min_confidence=0.1):
        """Filter keypoints by confidence threshold"""
        confident_keypoints = []
        
        for kp in keypoints:
            if kp['confidence'] >= min_confidence:
                confident_keypoints.append(kp)
        
        print(f"Filtered {len(confident_keypoints)} confident keypoints from {len(keypoints)} total")
        return confident_keypoints
    
    def draw_keypoints(self, image, keypoints):
        """Draw keypoints on the image"""
        if not keypoints:
            print("No keypoints to draw")
            return image
            
        annotated_image = image.copy()
        # Only print detailed info for image processing, not video
        is_video_frame = hasattr(self, '_processing_video') and self._processing_video
        if not is_video_frame:
            print(f"Drawing {len(keypoints)} keypoints")
        
        for i, kp in enumerate(keypoints):
            x = int(kp['x'])
            y = int(kp['y'])
            confidence = kp['confidence']
            class_name = str(kp['class_name'])
            
            # Skip keypoints at (0,0) or outside image bounds
            if x == 0 and y == 0:
                continue
            if x < 0 or y < 0 or x >= image.shape[1] or y >= image.shape[0]:
                continue
            
            # Use single black color for all keypoints
            color = self.keypoint_color
            
            if not is_video_frame:
                print(f"Keypoint {i}: {class_name} at ({x}, {y}) confidence: {confidence:.3f}")
            
            # Draw keypoint
            self.draw_keypoint_marker(annotated_image, x, y, color, confidence)
            
            # Add label
            label = f"{class_name}: {confidence:.2f}"
            self.draw_keypoint_label(annotated_image, label, x, y, color)
        
        return annotated_image
    
    def draw_keypoint_marker(self, image, x, y, color, confidence):
        """Draw a keypoint marker"""
        # Size based on confidence
        radius = max(4, int(8 * confidence))
        
        # Draw filled circle
        cv2.circle(image, (x, y), radius, color, -1)
        
        # Draw border circle
        cv2.circle(image, (x, y), radius + 2, color, 2)
        
        # Draw crosshair for precise location
        cv2.line(image, (x-10, y), (x+10, y), color, 2)
        cv2.line(image, (x, y-10), (x, y+10), color, 2)
    
    def draw_keypoint_label(self, image, label, x, y, color):
        """Draw label for keypoint"""
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        
        # Position label offset from keypoint
        label_x = x + 15
        label_y = y - 15
        
        # Ensure label stays within image bounds
        if label_x + text_width > image.shape[1]:
            label_x = x - text_width - 15
        if label_y - text_height < 0:
            label_y = y + text_height + 15
        
        # Draw label background
        cv2.rectangle(image, 
                     (label_x - 2, label_y - text_height - baseline - 2),
                     (label_x + text_width + 2, label_y + 2), 
                     color, -1)
        
        # Draw label text
        cv2.putText(image, label, (label_x, label_y - baseline),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    def process_image_keypoints(self, image_path, confidence_threshold=0.3, keypoint_confidence=0.1):
        """Process image to extract and visualize field keypoints"""
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return None
            
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
        
        print(f"Processing field keypoints on image: {image.shape}")
        print(f"Detection confidence threshold: {confidence_threshold}")
        print(f"Keypoint confidence threshold: {keypoint_confidence}")
        
        # Run field detection
        results = self.detect_field_with_keypoints(image_path, confidence_threshold)
        
        if results is None or not hasattr(results, 'predictions'):
            print("No field detection results")
            return image, None
            
        # Extract keypoints from predictions
        all_keypoints = self.extract_keypoints(results.predictions)
        
        if not all_keypoints:
            print("No keypoints found in predictions")
            return image, None
        
        # Filter confident keypoints
        confident_keypoints = self.filter_confident_keypoints(all_keypoints, keypoint_confidence)
        
        # Draw keypoints
        annotated_image = self.draw_keypoints(image, confident_keypoints)
        
        # Save result
        output_filename = f"keypoints_{os.path.basename(image_path)}"
        output_path = os.path.join(self.output_dir, output_filename)
        
        success = cv2.imwrite(output_path, annotated_image)
        if success:
            print(f"Saved keypoint detection result to: {output_path}")
        
        return annotated_image, all_keypoints
    
    def process_video_keypoints(self, video_path, confidence_threshold=0.3, keypoint_confidence=0.1):
        """Process video with field keypoint detection"""
        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            return
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            return
            
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing field keypoints on video: {video_path}")
        print(f"Properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video
        output_filename = f"keypoints_{os.path.basename(video_path)}"
        output_path = os.path.join(self.output_dir, output_filename)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        temp_image_path = "temp_keypoint_frame.jpg"
        
        # Set flag for video processing to reduce verbose output
        self._processing_video = True
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every frame for consistent keypoint visibility
                cv2.imwrite(temp_image_path, frame)
                
                # Run detection
                results = self.detect_field_with_keypoints(temp_image_path, confidence_threshold)
                
                if results and hasattr(results, 'predictions'):
                    all_keypoints = self.extract_keypoints(results.predictions)
                    confident_keypoints = self.filter_confident_keypoints(all_keypoints, keypoint_confidence)
                    annotated_frame = self.draw_keypoints(frame, confident_keypoints)
                else:
                    annotated_frame = frame
                
                writer.write(annotated_frame)
                
                if frame_count % 50 == 0:
                    print(f"Processed frame {frame_count}/{total_frames}")
                    
        finally:
            cap.release()
            writer.release()
            
            # Reset flag
            self._processing_video = False
            
            # Cleanup
            if os.path.exists(temp_image_path):
                os.remove(temp_image_path)
        
        print(f"✅ Keypoint detection video saved to: {output_path}")

def main():
    # Configuration
    # Configuration loaded from environment variables
    
    
    # Initialize keypoint detector
    print("Initializing Football Field Keypoint Detector...")
    detector = FootballFieldKeypoints(API_KEY, FIELD_MODEL_ID)
    
    # Test image
    sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
    
    print("\n" + "=" * 70)
    print("Processing field keypoints on sample image...")
    print("=" * 70)
    
    result = detector.process_image_keypoints(sample_image, confidence_threshold=0.3, keypoint_confidence=0.05)
    
    if result[0] is not None:
        print("✅ Sample image keypoint detection completed!")
    
    # Process test video
    print("\n" + "=" * 70)
    print("Processing test video with field keypoints...")
    print("=" * 70)
    
    detector.process_video_keypoints("./test_clip_3.mp4", confidence_threshold=0.3, keypoint_confidence=0.05)
    
    print("\n✅ Field keypoint detection complete!")
    print("\nKeypoint visualization:")
    print("🎯 Each keypoint shows:")
    print("  - Colored circle with crosshair for precise location")
    print("  - Size indicates confidence level")
    print("  - Label shows class ID and confidence score")
    print("  - Different colors for different keypoint classes")

if __name__ == "__main__":
    main()