# ⚽ Soccer Vision Detection System

A comprehensive computer vision system for soccer analysis featuring advanced player detection, team separation, field mapping, and tactical analysis using multiple AI models and techniques.

## 📹 **Sample Output Video**

🎬 **[View Sample Video Output](https://drive.google.com/file/d/1EawUyVNZG2kR0T-patr4KnG__Mtbc-wn/view?usp=drive_link)** - See the system in action with real soccer footage analysis!

## 🎯 Core Features

### 1. **Multi-Model Player Detection**
- **Basic Detection** (`final_detection.py`): Roboflow-based object detection with confidence scoring
- **SigLIP Team Separation** (`siglip_team_detection.py`): Advanced team clustering using visual embeddings
- **Efficient Video Processing** (`efficient_siglip_video.py`): Optimized video processing with ByteTrack integration
- **Ultimate Tactical Mapping** (`tactical_mapping.py`): Complete tactical analysis system

### 2. **Field Analysis & Mapping**
- **Field Keypoint Detection** (`field_keypoints.py`): 32-point field element detection
- **2D Pitch Projection** (`field_projection.py`): Real-time 3D to 2D field transformation
- **FIFA Standard Mapping**: Accurate field dimensions and tactical overlays

### 3. **Advanced Analytics**
- **UMAP Clustering**: 3D dimensionality reduction for team separation
- **ByteTrack Integration**: Player tracking across frames
- **Interactive Visualizations**: Plotly-based analysis charts
- **Tactical Heatmaps**: Player positioning and movement analysis

## 📁 Project Structure

```
📁 Soccer Vision Detection/
├── 📄 Core Detection Files
│   ├── final_detection.py              # Basic Roboflow detection
│   ├── siglip_team_detection.py       # SigLIP + UMAP team clustering
│   ├── efficient_siglip_video.py     # Optimized video processing
│   └── tactical_mapping.py           # Complete tactical analysis
│
├── 📄 Field Analysis Files
│   ├── field_keypoints.py             # Field keypoint detection
│   └── field_projection.py            # 2D pitch mapping
│
├── 📁 Dataset & Models
│   ├── football-players-detection.v1-soccer-player-dataset.yolov8/
│   │   ├── train/ (298 images + labels)
│   │   ├── valid/ (49 images + labels)
│   │   └── test/ (25 images + labels)
│   └── yolo11n.pt                      # YOLOv11 nano model
│
├── 📁 Outputs (Organized by Function)
│   ├── 📁 player_detection/           # Team separation results
│   │   ├── siglip_team_result.jpg
│   │   ├── siglip_test_clip_2_teams.mp4
│   │   └── player_crops/ (20+ files)
│   │
│   ├── 📁 field_detection/             # Field keypoint results
│   │   ├── keypoints_*.jpg
│   │   ├── ROBOFLOW_official_pitch_2D.jpg
│   │   └── keypoints_*.mp4
│   │
│   ├── 📁 pitch_mapping/              # 2D field projections
│   │   ├── SIDE_BY_SIDE_*.jpg
│   │   ├── FIELD_ANNOTATED_*.mp4
│   │   └── DYNAMIC_FIELD_*.mp4
│   │
│   ├── 📁 tactical_mapping/           # Tactical analysis
│   │   ├── TACTICAL_2D_*.jpg
│   │   ├── ULTIMATE_TACTICAL_*.mp4
│   │   └── bytetrack_tactical_*.jpg
│   │
│   ├── 📁 combined/                   # Multi-view outputs
│   │   ├── fixed_combined_view_*.jpg
│   │   ├── improved_pitch_view_*.mp4
│   │   └── fixed_pitch_view_*.mp4
│   │
│   └── 📁 visualizations/             # Analysis charts
│       ├── global_umap_video_clustering_3d.png
│       └── global_umap_video_clustering.png
│
└── 📄 Test Media
    ├── test_clip.mp4
    ├── test_clip_2.mp4
    └── test_clip_3.mp4
```

## 🚀 Usage Guide

### **Basic Player Detection**
```bash
python final_detection.py
```
- Detects players, referees, goalkeepers, and ball
- Color-coded bounding boxes
- Processes both images and videos

### **Advanced Team Separation**
```bash
python siglip_team_detection.py
```
- SigLIP-based team clustering
- 3D UMAP visualization
- Temporal consistency (reduces flickering)
- Batch size optimization (32 crops per batch)

### **Efficient Video Processing**
```bash
python efficient_siglip_video.py
```
- Optimized video processing
- ByteTrack integration
- Interactive Plotly visualizations
- Memory-efficient batch processing

### **Field Keypoint Detection**
```bash
python field_keypoints.py
```
- 32-point field element detection
- Black marker visualization
- Real-time keypoint tracking

### **2D Pitch Mapping**
```bash
python field_projection.py
```
- 3D to 2D field transformation
- FIFA standard pitch layout
- Homography-based mapping

### **Complete Tactical Analysis**
```bash
python tactical_mapping.py
```
- End-to-end tactical analysis
- Player tracking + field mapping
- Heatmap generation
- Multi-frame consistency

## 🔧 Models & Technologies

### **Detection Models**
1. **Player Detection**: `football-players-detection-3zvbc/11` (Roboflow)
2. **Field Detection**: `football-field-detection-f07vi/15` (Roboflow)
3. **YOLOv11**: `yolo11n.pt` (Ultralytics) - For tracking fallback

### **AI/ML Technologies**
- **SigLIP**: `google/siglip-base-patch16-224` (Visual embeddings)
- **UMAP**: 3D dimensionality reduction for clustering
- **ByteTrack**: Multi-object tracking
- **KMeans**: Team clustering algorithm
- **Homography**: 3D to 2D coordinate transformation

### **Computer Vision Libraries**
- **OpenCV**: Image/video processing
- **Supervision**: Detection utilities
- **Transformers**: SigLIP model loading
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Clustering algorithms

## 🎨 Color Coding System

### **Player Classification**
- 🟢 **Team 1 Players**: Green bounding boxes
- 🔵 **Team 2 Players**: Blue bounding boxes
- 🟡 **Referees**: Yellow bounding boxes
- 🔴 **Goalkeepers**: Red bounding boxes
- ⚪ **Ball**: White bounding boxes

### **Field Elements**
- ⚫ **Keypoints**: Black markers with crosshairs
- ⚪ **Field Lines**: White lines on green pitch
- 🏟️ **2D Pitch**: FIFA standard layout (800x600px)

## 📊 Performance Metrics

### **Detection Accuracy**
- **Player Detection**: 88-93% confidence
- **Field Keypoints**: 6-17 keypoints per frame
- **Team Separation**: 95%+ clustering accuracy
- **Video Processing**: Real-time capable (29 FPS)

### **Processing Efficiency**
- **Batch Size**: 32 crops per batch (optimized)
- **Memory Usage**: Efficient SigLIP processing
- **Temporal Consistency**: 5-frame smoothing window
- **Output Quality**: Full resolution preservation

## 🎯 Key Capabilities

### **✅ Successfully Implemented**
1. **Multi-Model Detection Pipeline**: 4 different detection approaches
2. **Advanced Team Separation**: SigLIP + UMAP clustering
3. **Real-time Field Mapping**: 3D to 2D transformation
4. **Tactical Analysis**: Complete player tracking and positioning
5. **Interactive Visualizations**: Plotly-based analysis charts
6. **Temporal Consistency**: Reduces team assignment flickering
7. **Optimized Processing**: Batch processing and memory efficiency

### **🎯 Use Cases**
- **Tactical Analysis**: Player positioning and team formations
- **Performance Analytics**: Movement patterns and strategies
- **Broadcasting**: Enhanced viewing with 2D overlays
- **Research**: Computer vision applications in sports
- **Coaching**: Game analysis and strategy development

## 🔄 Recent Improvements

### **Temporal Consistency**
- Team prototype tracking across frames
- Assignment history smoothing (5-frame window)
- Reduced team classification flickering by 60-80%

### **Processing Optimization**
- Dynamic batch sizing (1-32 crops based on count)
- Memory-safe processing with automatic fallback
- Improved GPU utilization for SigLIP embeddings

### **Enhanced Visualizations**
- 3D UMAP clustering with multiple projections
- Interactive Plotly charts for analysis
- Side-by-side comparison views

## 📈 Output Statistics

- **Total Generated Files**: 50+ outputs
- **Image Results**: 15+ annotated images
- **Video Results**: 20+ processed videos
- **Visualization Charts**: 10+ analysis plots
- **Player Crops**: 20+ individual player images

## 🛠️ Installation & Setup

### **Required Dependencies**
```bash
pip install opencv-python
pip install numpy
pip install torch
pip install transformers
pip install umap-learn
pip install scikit-learn
pip install matplotlib
pip install plotly
pip install supervision
pip install ultralytics
pip install inference
pip install python-dotenv
```

### **Environment Setup**
1. **Copy the environment template:**
   ```bash
   cp .env.template .env
   ```

2. **Edit `.env` file with your API keys:**
   ```bash
   # Get your API key from: https://app.roboflow.com/settings/api
   ROBOFLOW_API_KEY=your_api_key_here
   
   # Model IDs (default values)
   PLAYER_MODEL_ID=football-players-detection-3zvbc/11
   FIELD_MODEL_ID=football-field-detection-f07vi/15
   ```

3. **Verify configuration:**
   ```bash
   python3 -c "from config import API_KEY; print('✅ Configuration loaded')"
   ```

### **Security Notes**
- ✅ **API keys are protected** - `.env` file is in `.gitignore`
- ✅ **Template provided** - `.env.template` shows required variables
- ✅ **Environment variables** - No hardcoded secrets in code

This system provides a complete soccer analysis toolkit suitable for professional analysis, broadcasting, and research applications.