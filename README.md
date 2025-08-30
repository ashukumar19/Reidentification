# Person Re-Identification System

## How the Code Works

This system performs person re-identification using two main components:

1. **YOLOv8**: Detects people in video frames and extracts bounding boxes
2. **ReIdentificationNet**: Converts person images into feature vectors (embeddings)

The workflow is:
- Extract person crops from video frames using YOLOv8
- Convert each crop to a feature vector using the ONNX model
- Compare new features with stored features using cosine similarity
- Assign persistent IDs to people across frames
- Store reference embeddings for known individuals

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Update Paths in Code
Edit the `main()` function in `reid_demo2.py`:
```python
yolo_model_path = "yolov8s.pt"
reid_onnx_path = "path/to/your/reidentificationnet.onnx"
database_folder = "path/to/save/database"
main_video_path = "path/to/your/video.mp4"
people_root = "path/to/people/folder"
```

### 3. Prepare Reference Data
Create a folder structure like:
```
people_root/
├── person1_name/
│   ├── image1.jpg
│   ├── video1.mp4
├── person2_name/
│   ├── image2.jpg
```

### 4. Run the System
```bash
python reid_demo2.py
```

The system will:
- Build reference embeddings from the people folder
- Process the main video and track people
- Display results with bounding boxes and names
- Save all data to the database folder

## Possible Issues

- **ONNX model path or shape mismatch**: Ensure `reid_onnx_path` points to a valid ONNX file. The model should accept input shaped like `[1, 3, H, W]` (commonly `[1, 3, 256, 128]`). If you see inference errors, verify input size and normalization.
- **CPU vs GPU runtime**: If using GPU, install `onnxruntime-gpu`; otherwise stick to `onnxruntime`. Mixing them can cause initialization errors.
- **Ultralytics API changes**: The call `model.predict(...)` should match your installed Ultralytics version. If you get signature errors, upgrade/downgrade `ultralytics` accordingly.
- **Bad matches (similarity too high/low)**: Adjust `similarity_threshold` in the tracker. Consider adding more varied reference samples per person.
- **OpenCV video cannot open/read**: Check codec support and file path (avoid typos/spaces without quotes in terminals). Install FFmpeg if needed; try different video formats.
- **GUI/display issues (headless/remote)**: `cv2.imshow` requires a display. On headless servers, skip display or write to a video file instead.
- **Database write/read problems**: Ensure `database_folder` exists and is writable. Corrupted `.pkl` files can break loading; delete problematic files and rebuild.
- **Performance too slow**: Use smaller YOLO models (e.g., `yolov8s.pt`), reduce input resolution, and prefer GPU acceleration when available.
