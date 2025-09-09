import cv2
import numpy as np
from inference import get_model
import supervision as sv
import os

class FinalFootballDetector:
    def __init__(self, api_key, model_id):
        self.api_key = api_key
        self.model_id = model_id
        self.model = get_model(model_id=model_id, api_key=api_key)
        
        # Define colors for different classes (BGR format for OpenCV)
        self.class_colors = {
            'player': (0, 255, 0),      # Green for players
            'referee': (0, 255, 255),   # Yellow for referee  
            'ball': (255, 255, 255),    # White for ball
            'goalkeeper': (0, 0, 255),  # Red for goalkeeper
        }
    
    def detect_objects(self, image_path, confidence_threshold=0.25):
        """Run inference on a single image with adjustable confidence threshold"""
        try:
            # Run inference
            results = self.model.infer(image_path, confidence=confidence_threshold)
            
            print(f"Raw results type: {type(results)}")
            print(f"Results length: {len(results) if isinstance(results, list) else 'N/A'}")
            
            # Handle different result formats
            if isinstance(results, list) and len(results) > 0:
                # Results is a list, get the first item
                result = results[0]
                print(f"First result type: {type(result)}")
                print(f"First result attributes: {[attr for attr in dir(result) if not attr.startswith('_')]}")
                return result
            else:
                print("Results is empty or not in expected format")
                return results
                
        except Exception as e:
            print(f"Error during inference: {e}")
            return None
    
    def draw_annotations(self, image, results):
        """Draw bounding boxes with labels and confidence scores"""
        if results is None:
            print("No results to draw")
            return image
            
        # Handle different result formats
        predictions = []
        
        if hasattr(results, 'predictions'):
            predictions = results.predictions
        elif isinstance(results, dict) and 'predictions' in results:
            predictions = results['predictions']
        elif isinstance(results, list):
            predictions = results
        
        print(f"Found {len(predictions)} predictions to draw")
        
        for i, prediction in enumerate(predictions):
            try:
                # Handle different prediction formats
                if hasattr(prediction, 'x'):
                    # Standard format
                    x = int(prediction.x - prediction.width / 2)
                    y = int(prediction.y - prediction.height / 2)
                    w = int(prediction.width)
                    h = int(prediction.height)
                    class_name = prediction.class_name.lower()
                    confidence = prediction.confidence
                elif isinstance(prediction, dict):
                    # Dictionary format
                    x = int(prediction['x'] - prediction['width'] / 2)
                    y = int(prediction['y'] - prediction['height'] / 2)
                    w = int(prediction['width'])
                    h = int(prediction['height'])
                    class_name = prediction['class'].lower()
                    confidence = prediction['confidence']
                else:
                    print(f"Unknown prediction format: {type(prediction)}")
                    continue
                
                print(f"Drawing prediction {i}: {class_name} at ({x}, {y}, {w}, {h}) with confidence {confidence:.3f}")
                
                # Get color for this class (default to blue if class not found)
                color = self.class_colors.get(class_name, (255, 0, 0))
                
                # Draw bounding box
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
                
                # Draw label with confidence
                label = f"{class_name}: {confidence:.2f}"
                
                # Get text size for background
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                
                # Draw background rectangle for text
                cv2.rectangle(image, (x, y - text_height - baseline - 10), 
                             (x + text_width, y), color, -1)
                
                # Draw text
                cv2.putText(image, label, (x, y - baseline - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                           
            except Exception as e:
                print(f"Error drawing prediction {i}: {e}")
                print(f"Prediction attributes: {dir(prediction) if hasattr(prediction, '__dict__') else prediction}")
        
        return image
    
    def process_image(self, image_path, output_path=None, confidence_threshold=0.25):
        """Process a single image and save result"""
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return None
            
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
            
        print(f"Image loaded successfully: {image.shape}")
        
        # Run detection
        print(f"Running detection on {image_path}...")
        results = self.detect_objects(image_path, confidence_threshold)
        
        if results is None:
            print("No results from detection")
            return image, None
            
        # Draw annotations
        annotated_image = self.draw_annotations(image.copy(), results)
        
        # Save result if output path provided
        if output_path:
            success = cv2.imwrite(output_path, annotated_image)
            if success:
                print(f"Saved annotated image to: {output_path}")
            else:
                print(f"Failed to save image to: {output_path}")
            
        return annotated_image, results
    
    def process_video(self, video_path, output_path=None, confidence_threshold=0.25):
        """Process a video file and save result"""
        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            return
            
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            return
            
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path}")
        print(f"Properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        temp_image_path = "temp_frame.jpg"
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                if frame_count % 10 == 0:  # Print progress every 10 frames
                    print(f"Processing frame {frame_count}/{total_frames}")
                
                # Save frame temporarily for inference
                cv2.imwrite(temp_image_path, frame)
                
                # Run detection
                results = self.detect_objects(temp_image_path, confidence_threshold)
                
                # Draw annotations
                annotated_frame = self.draw_annotations(frame.copy(), results)
                
                # Write frame if writer available
                if writer:
                    writer.write(annotated_frame)
                    
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            # Remove temporary file
            if os.path.exists(temp_image_path):
                os.remove(temp_image_path)
                
        if output_path:
            print(f"Saved processed video to: {output_path}")

def main():
    # Configuration
    API_KEY = "7BPIJt0gGiptQJperCQI"
    #MODEL_ID = "football-players-detection-3zvbc-hkxcb/1"
    MODEL_ID = "football-players-detection-3zvbc/11"
    
    # Initialize detector
    detector = FinalFootballDetector(API_KEY, MODEL_ID)
    
    # Test on a sample image from dataset
    sample_image = "./football-players-detection.v1-soccer-player-dataset.yolov8/valid/images/08fd33_3_3_png.rf.61fcf6a6456fb8ed41e925e04d14faa4.jpg"
    
    print("Testing detection on sample image...")
    print("=" * 50)
    result = detector.process_image(sample_image, "final_sample_detection_result.jpg", confidence_threshold=0.25)
    
    if result[0] is not None:
        print("Sample image detection completed successfully!")
        
    print("\n" + "=" * 50)    
    print("Processing test clip...")
    detector.process_video("./test_clip_2.mp4", "final_test_clip_annotated.mp4", confidence_threshold=0.25)
    
    print("\nDetection complete!")
    print("\nColor Legend:")
    print("- Players: Green boxes")
    print("- Referee: Yellow boxes") 
    print("- Ball: White boxes")
    print("- Goalkeeper: Red boxes")

if __name__ == "__main__":
    main()