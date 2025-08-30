import onnxruntime
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
import os
import pickle
import json
from collections import defaultdict
import time

class PersonReIdentificationTrackerONNX:
    def __init__(self, yolo_model_path="yolov8s.pt", reid_onnx_path="reidentificationnet.onnx", database_folder="person_db"):
        self.yolo_model = YOLO(yolo_model_path)
        self.session = onnxruntime.InferenceSession(reid_onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = input_shape[2] if len(input_shape) > 2 else 256
        self.input_width = input_shape[3] if len(input_shape) > 3 else 128
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_height, self.input_width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        self.person_database = {}
        self.person_embeddings_list = {}
        self.active_tracks = {}
        self.next_id = 1
        self.similarity_threshold = 0.8
        self.max_disappeared = 30
        self.disappeared_tracks = defaultdict(int)
        self.max_embeddings_per_person = 10
        self.reference_persons = {}
        self.reference_names = {}
        self.reference_best_similarities = {}
        self.reference_best_snapshots = {}
        self.database_folder = database_folder
        if not os.path.exists(self.database_folder):
            os.makedirs(self.database_folder)
        self.load_database()
    
    def _accumulate_embeddings_from_frame(self, frame, embeddings_accumulator):
        person_crops, _ = self.extract_person_crops(frame)
        if not person_crops:
            return False
        features = self.extract_reid_features(person_crops[0])
        if features is None:
            return False
        embeddings_accumulator.append(features)
        return True
    
    def create_base_embedding_from_video(self, video_path, person_name, max_frames=50, confidence_threshold=0.5):
        print(f"Creating base embedding for {person_name} from video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return False
        embeddings = []
        frame_count = 0
        processed_frames = 0
        try:
            while processed_frames < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                if frame_count % 3 != 0:
                    continue
                if self._accumulate_embeddings_from_frame(frame, embeddings):
                    processed_frames += 1
                    if processed_frames % 5 == 0:
                        print(f"Collected {processed_frames}/{max_frames} embeddings for {person_name}")
        finally:
            cap.release()
        if len(embeddings) == 0:
            print(f"No valid embeddings extracted for {person_name}")
            return False
        embeddings_array = np.array(embeddings)
        mean_embedding = np.mean(embeddings_array, axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        person_id = f"ref_{person_name}"
        self.reference_persons[person_id] = mean_embedding
        self.reference_names[person_id] = person_name
        self.save_reference_person(person_id, person_name, mean_embedding, embeddings)
        print(f"Successfully created base embedding for {person_name} from {len(embeddings)} frames")
        return True
    
    def create_base_embedding_from_folder(self, folder_path, max_frames_per_video=50):
        if not os.path.isdir(folder_path):
            print(f"Error: '{folder_path}' is not a directory")
            return False
        person_name = os.path.basename(os.path.normpath(folder_path))
        print(f"Building reference embedding for '{person_name}' from folder: {folder_path}")
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.m4v'}
        embeddings = []
        entries = sorted(os.listdir(folder_path))
        for entry in entries:
            path = os.path.join(folder_path, entry)
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(entry)[1].lower()
            if ext in image_exts:
                img = cv2.imread(path)
                if img is None:
                    continue
                self._accumulate_embeddings_from_frame(img, embeddings)
            elif ext in video_exts:
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    print(f"Warning: Could not open video {path}")
                    continue
                frame_count = 0
                processed_frames = 0
                try:
                    while processed_frames < max_frames_per_video:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_count += 1
                        if frame_count % 3 != 0:
                            continue
                        if self._accumulate_embeddings_from_frame(frame, embeddings):
                            processed_frames += 1
                finally:
                    cap.release()
            if len(embeddings) >= 5 * self.max_embeddings_per_person:
                break
        if len(embeddings) == 0:
            print(f"No valid embeddings extracted for {person_name} in folder {folder_path}")
            return False
        embeddings_array = np.array(embeddings)
        mean_embedding = np.mean(embeddings_array, axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        person_id = f"ref_{person_name}"
        self.reference_persons[person_id] = mean_embedding
        self.reference_names[person_id] = person_name
        self.save_reference_person(person_id, person_name, mean_embedding, embeddings)
        print(f"✓ Created reference for '{person_name}' using {len(embeddings)} samples")
        return True
    
    def create_references_from_people_root(self, root_dir):
        if not os.path.isdir(root_dir):
            print(f"Error: '{root_dir}' is not a directory")
            return 0
        subdirs = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
        built = 0
        for sub in subdirs:
            folder = os.path.join(root_dir, sub)
            if self.create_base_embedding_from_folder(folder):
                built += 1
        print(f"Built {built} reference person(s) from '{root_dir}'")
        return built
    
    def save_reference_person(self, person_id, person_name, mean_embedding, embeddings_list):
        ref_folder = os.path.join(self.database_folder, "reference_persons")
        if not os.path.exists(ref_folder):
            os.makedirs(ref_folder)
        filepath = os.path.join(ref_folder, f"{person_id}.pkl")
        data = {
            'name': person_name,
            'mean_embedding': mean_embedding,
            'embeddings_list': embeddings_list,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved reference person {person_name} to {filepath}")
    
    def load_reference_persons(self):
        ref_folder = os.path.join(self.database_folder, "reference_persons")
        if not os.path.exists(ref_folder):
            return
        files = [f for f in os.listdir(ref_folder) if f.endswith('.pkl')]
        for file in files:
            try:
                filepath = os.path.join(ref_folder, file)
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                person_id = file.split('.')[0]
                self.reference_persons[person_id] = data['mean_embedding']
                self.reference_names[person_id] = data['name']
            except Exception as e:
                print(f"Error loading reference person {file}: {e}")
        print(f"Loaded {len(self.reference_persons)} reference persons")
    
    def find_reference_person(self, query_features):
        if not self.reference_persons or query_features is None:
            return None, 0.0, None
        best_match_id = None
        best_similarity = 0.0
        best_name = None
        for person_id, stored_features in self.reference_persons.items():
            similarity = cosine_similarity(
                query_features.reshape(1, -1), 
                stored_features.reshape(1, -1)
            )[0][0]
            if similarity > best_similarity and similarity > self.similarity_threshold:
                best_similarity = similarity
                best_match_id = person_id
                best_name = self.reference_names.get(person_id, "Unknown")
        return best_match_id, best_similarity, best_name
    
    def extract_person_crops(self, frame):
        results = self.yolo_model.predict(frame, classes=[0], conf=0.5, verbose=False)
        person_crops = []
        boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = box.conf[0].cpu().numpy()
                person_crop = frame[y1:y2, x1:x2]
                if person_crop.size > 0:
                    person_crops.append(person_crop)
                    boxes.append((x1, y1, x2, y2, confidence))
        return person_crops, boxes
    
    def extract_reid_features(self, person_crop):
        if person_crop is None or person_crop.size == 0:
            return None
        input_tensor = self.transform(person_crop).unsqueeze(0).numpy()
        input_tensor = input_tensor.astype(np.float32)
        try:
            features = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
            norm_features = features / np.linalg.norm(features, axis=1, keepdims=True)
            return norm_features.flatten()
        except Exception as e:
            print(f"Error in ONNX inference: {e}")
            return None
    
    def find_matching_person(self, query_features):
        if not self.person_database or query_features is None:
            return None, 0.0
        best_match_id = None
        best_similarity = 0.0
        for person_id, stored_features in self.person_database.items():
            similarity = cosine_similarity(
                query_features.reshape(1, -1), 
                stored_features.reshape(1, -1)
            )[0][0]
            if similarity > best_similarity and similarity > self.similarity_threshold:
                best_similarity = similarity
                best_match_id = person_id
        return best_match_id, best_similarity
    
    def update_person_database(self, person_id, features):
        if person_id not in self.person_embeddings_list:
            self.person_embeddings_list[person_id] = []
        self.person_embeddings_list[person_id].append(features)
        if len(self.person_embeddings_list[person_id]) > self.max_embeddings_per_person:
            self.person_embeddings_list[person_id] = self.person_embeddings_list[person_id][-self.max_embeddings_per_person:]
        embeddings_array = np.array(self.person_embeddings_list[person_id])
        mean_embedding = np.mean(embeddings_array, axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        self.person_database[person_id] = mean_embedding
        self.save_embedding(person_id)
    
    def save_embedding(self, person_id):
        filepath = os.path.join(self.database_folder, f"person_{person_id}.pkl")
        with open(filepath, 'wb') as f:
            pickle.dump({
                'mean_embedding': self.person_database[person_id],
                'embeddings_list': self.person_embeddings_list.get(person_id, [])
            }, f)
    
    def load_database(self):
        if not os.path.exists(self.database_folder):
            return
        files = [f for f in os.listdir(self.database_folder) if f.endswith('.pkl')]
        max_id = 0
        for file in files:
            try:
                person_id = int(file.split('_')[1].split('.')[0])
                filepath = os.path.join(self.database_folder, file)
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    if isinstance(data, dict):
                        self.person_database[person_id] = data['mean_embedding']
                        self.person_embeddings_list[person_id] = data['embeddings_list']
                    else:
                        self.person_database[person_id] = data
                        self.person_embeddings_list[person_id] = [data]
                if person_id > max_id:
                    max_id = person_id
            except (ValueError, IndexError) as e:
                print(f"Error loading {file}: {e}")
        self.next_id = max_id + 1 if max_id > 0 else 1
        print(f"Loaded {len(self.person_database)} person embeddings from database")
        self.load_reference_persons()
    
    def save_database_summary(self):
        summary = {
            'total_persons': len(self.person_database),
            'person_ids': list(self.person_database.keys()),
            'next_id': self.next_id,
            'embeddings_per_person': {str(k): len(v) for k, v in self.person_embeddings_list.items()},
            'reference_persons': {k: v for k, v in self.reference_names.items()},
            'last_updated': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        summary_path = os.path.join(self.database_folder, 'database_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

    def _save_reference_snapshot(self, ref_id, frame, similarity, bbox, timestamp, required_similarity=None):
        """
        Save a snapshot image for the best similarity for a reference person.
        Only saves the snapshot if the similarity matches the required_similarity (if provided).
        The similarity value is included in the filename for easier tracking.
        Additionally, write the timestamp over the cropped image using OpenCV.
        Only the best snapshot is kept for each reference person.
        """
        # Only save if required_similarity is None or matches the current similarity
        if required_similarity is not None and not np.isclose(similarity, required_similarity, atol=1e-6):
            return

        snapshot_folder = os.path.join(self.database_folder, "reference_snapshots")
        if not os.path.exists(snapshot_folder):
            os.makedirs(snapshot_folder)
        x1, y1, x2, y2, conf = bbox
        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            crop = frame
        timestamp_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(timestamp))
        filename = f"{ref_id}_{timestamp_str}_sim{similarity:.3f}.png"
        filepath = os.path.join(snapshot_folder, filename)
        cv2.imwrite(filepath, crop)
        print(f"Snapshot saved for {ref_id} (similarity={similarity:.3f}): {filepath}")

    def track_persons_with_reference(self, frame):
        person_crops, boxes = self.extract_person_crops(frame)
        current_detections = []
        now = time.time()
        for crop, box in zip(person_crops, boxes):
            features = self.extract_reid_features(crop)
            if features is not None:
                ref_match_id, ref_similarity, ref_name = self.find_reference_person(features)
                if ref_match_id is not None:
                    person_id = ref_match_id
                    person_name = ref_name
                    similarity = ref_similarity
                    is_reference = True
                    prev_best = self.reference_best_similarities.get(ref_match_id, 0.0)
                    if similarity > prev_best:
                        self.reference_best_similarities[ref_match_id] = similarity
                        self.reference_best_snapshots[ref_match_id] = {
                            "frame": frame.copy(),
                            "similarity": similarity,
                            "timestamp": now,
                            "bbox": box
                        }
                        # Save only the best snapshot 
                        self._save_reference_snapshot(ref_match_id, frame, similarity, box, now)
                else:
                    matched_id, similarity = self.find_matching_person(features)
                    if matched_id is not None:
                        person_id = matched_id
                        person_name = f"Person_{matched_id}"
                        self.update_person_database(person_id, features)
                        if person_id in self.disappeared_tracks:
                            del self.disappeared_tracks[person_id]
                    else:
                        person_id = self.next_id
                        person_name = f"Person_{person_id}"
                        self.next_id += 1
                        self.person_database[person_id] = features
                        self.person_embeddings_list[person_id] = [features]
                        self.save_embedding(person_id)
                    is_reference = False
                self.active_tracks[person_id] = {
                    'bbox': box,
                    'features': features,
                    'last_seen': now,
                    'name': person_name,
                    'is_reference': is_reference
                }
                current_detections.append((person_id, box, similarity, person_name, is_reference))
        self._handle_disappeared_tracks(current_detections)
        return current_detections
    
    def track_persons(self, frame):
        person_crops, boxes = self.extract_person_crops(frame)
        current_detections = []
        for crop, box in zip(person_crops, boxes):
            features = self.extract_reid_features(crop)
            if features is not None:
                matched_id, similarity = self.find_matching_person(features)
                if matched_id is not None:
                    person_id = matched_id
                    self.update_person_database(person_id, features)
                    if person_id in self.disappeared_tracks:
                        del self.disappeared_tracks[person_id]
                else:
                    person_id = self.next_id
                    self.next_id += 1
                    self.person_database[person_id] = features
                    self.person_embeddings_list[person_id] = [features]
                    self.save_embedding(person_id)
                self.active_tracks[person_id] = {
                    'bbox': box,
                    'features': features,
                    'last_seen': time.time()
                }
                current_detections.append((person_id, box, similarity if matched_id else 1.0))
        self._handle_disappeared_tracks(current_detections)
        return current_detections
    
    def _handle_disappeared_tracks(self, current_detections):
        current_ids = [det[0] for det in current_detections]
        for track_id in list(self.active_tracks.keys()):
            if track_id not in current_ids:
                self.disappeared_tracks[track_id] += 1
                if self.disappeared_tracks[track_id] > self.max_disappeared:
                    del self.active_tracks[track_id]
                    del self.disappeared_tracks[track_id]
    
    def draw_tracking_results(self, frame, detections):
        for detection in detections:
            if len(detection) == 3:
                person_id, box, similarity = detection
                person_name = f"Person_{person_id}"
                is_reference = False
            else:
                person_id, box, similarity, person_name, is_reference = detection
            x1, y1, x2, y2, conf = box
            if is_reference:
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{person_name} ({similarity:.2f})"
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
    
    def get_database_stats(self):
        total_embeddings = sum(len(embeddings) for embeddings in self.person_embeddings_list.values())
        avg_embeddings_per_person = total_embeddings / len(self.person_embeddings_list) if self.person_embeddings_list else 0
        return {
            'total_persons': len(self.person_database),
            'active_tracks': len(self.active_tracks),
            'disappeared_tracks': len(self.disappeared_tracks),
            'next_id': self.next_id,
            'total_embeddings': total_embeddings,
            'avg_embeddings_per_person': round(avg_embeddings_per_person, 2),
            'reference_persons': len(self.reference_persons)
        }

def create_reference_embedding(video_path, person_name, yolo_model_path="yolov8s.pt", 
                             reid_onnx_path="reidentificationnet.onnx", database_folder="person_db"):
    tracker = PersonReIdentificationTrackerONNX(
        yolo_model_path=yolo_model_path,
        reid_onnx_path=reid_onnx_path,
        database_folder=database_folder
    )
    success = tracker.create_base_embedding_from_video(video_path, person_name)
    if success:
        print(f"Successfully created reference embedding for {person_name}")
    else:
        print(f"Failed to create reference embedding for {person_name}")
    return success

def track_reference_person_in_video(reference_person_name, main_video_path, yolo_model_path="yolov8s.pt",
                                  reid_onnx_path="reidentificationnet.onnx", database_folder="person_db"):
    tracker = PersonReIdentificationTrackerONNX(
        yolo_model_path=yolo_model_path,
        reid_onnx_path=reid_onnx_path,
        database_folder=database_folder
    )
    ref_id = f"ref_{reference_person_name}"
    if ref_id not in tracker.reference_persons:
        print(f"Reference person '{reference_person_name}' not found in database")
        return
    print(f"Tracking reference person '{reference_person_name}' in video: {main_video_path}")
    cap = cv2.VideoCapture(main_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {main_video_path}")
        return
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = tracker.track_persons_with_reference(frame)
            result_frame = tracker.draw_tracking_results(frame, detections)
            if frame_count % 30 == 0:
                stats = tracker.get_database_stats()
                print(f"Frame {frame_count}: {stats}")
            cv2.imshow(f'Tracking {reference_person_name}', result_frame)
            frame_count += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("Stopping tracker...")
    finally:
        tracker.save_database_summary()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Final database stats: {tracker.get_database_stats()}")

def main():
    yolo_model_path = "/Users/ashu/Documents/ML Projects/Reidentification/models/yolov8s.pt"
    reid_onnx_path = "/Users/ashu/Documents/ML Projects/Reidentification/models/resnet50_market1501_aicity156.onnx"
    database_folder = "/Users/ashu/Documents/ML Projects/Reidentification/database"
    main_video_path = "/Users/ashu/Documents/ML Projects/Reidentification/video1.mp4"
    people_root = "/Users/ashu/Documents/ML Projects/Reidentification/persons"
    print("=== Multi-person Re-Identification System ===")
    if not os.path.isdir(people_root):
        print(f"Error: '{people_root}' is not a directory")
        return
    tracker = PersonReIdentificationTrackerONNX(
        yolo_model_path=yolo_model_path,
        reid_onnx_path=reid_onnx_path,
        database_folder=database_folder
    )
    built = tracker.create_references_from_people_root(people_root)
    if built == 0:
        print("No reference persons were created. Exiting.")
        return
    print(f"Reference persons ready: {list(tracker.reference_names.values())}")
    print(f"Starting tracking on main video: {main_video_path}")
    cap = cv2.VideoCapture(main_video_path)
    if not cap.isOpened():
        print("Error: Could not open main video!")
        return
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = tracker.track_persons_with_reference(frame)
            result_frame = tracker.draw_tracking_results(frame, detections)
            y_offset = 25
            cv2.putText(result_frame, f"Refs: {', '.join(tracker.reference_names.values())}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if frame_count % 30 == 0:
                stats = tracker.get_database_stats()
                print(f"Frame {frame_count}: {stats}")
            cv2.imshow('Multi-person ReID (Reference-aware)', result_frame)
            frame_count += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("Stopping tracker...")
    finally:
        tracker.save_database_summary()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Final database stats: {tracker.get_database_stats()}")

if __name__ == "__main__":
    main()
