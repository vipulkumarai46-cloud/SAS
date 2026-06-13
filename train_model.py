import os
import sys
import pickle
import argparse
import face_recognition

def train_model(dataset_path="dataset/student_images", model_path="models/face_model.pkl", progress_callback=None):
    """
    Scans the dataset folder, detects faces, extracts 128D face encodings,
    and pickles them to model_path.
    
    progress_callback: A function that accepts (current_index, total_images, current_file, success_boolean)
    """
    print("[INFO] Initializing model training...")
    
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset path {dataset_path} does not exist.")
        return {"success": False, "message": "Dataset directory not found."}
        
    # Get all student folders
    student_dirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    
    if not student_dirs:
        print("[WARNING] No student dataset folders found.")
        return {"success": False, "message": "No registered student face datasets found."}
        
    known_encodings = []
    known_names = []
    known_ids = []
    
    # Collect all image files
    all_images = []
    for s_dir in student_dirs:
        # Expected format: studentid_studentname
        parts = s_dir.split("_", 1)
        if len(parts) < 2:
            print(f"[WARNING] Skipping directory {s_dir} as it doesn't follow 'ID_Name' convention.")
            continue
            
        student_id, student_name = parts
        dir_path = os.path.join(dataset_path, s_dir)
        for img_name in os.listdir(dir_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append({
                    "path": os.path.join(dir_path, img_name),
                    "id": student_id,
                    "name": student_name,
                    "file_name": img_name
                })
                
    total_images = len(all_images)
    if total_images == 0:
        print("[WARNING] No face images found in the dataset folder.")
        return {"success": False, "message": "No images found for training."}
        
    print(f"[INFO] Found {total_images} images to train from {len(student_dirs)} students.")
    
    success_count = 0
    failure_count = 0
    
    for i, img_info in enumerate(all_images):
        img_path = img_info["path"]
        student_id = img_info["id"]
        student_name = img_info["name"]
        
        try:
            # Load the image using face_recognition
            image = face_recognition.load_image_file(img_path)
            
            # Find face locations and get encodings
            # Use 'hog' model which is fast and accurate on CPU.
            face_locations = face_recognition.face_locations(image, model="hog")
            
            if len(face_locations) == 0:
                print(f"[WARNING] No face detected in: {img_path}. Skipping.")
                if progress_callback:
                    progress_callback(i + 1, total_images, img_info["file_name"], False)
                failure_count += 1
                continue
                
            # Get 128D encodings for the first face found in the image
            encodings = face_recognition.face_encodings(image, face_locations)
            
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(student_name)
                known_ids.append(student_id)
                success_count += 1
                
                if progress_callback:
                    progress_callback(i + 1, total_images, img_info["file_name"], True)
            else:
                if progress_callback:
                    progress_callback(i + 1, total_images, img_info["file_name"], False)
                failure_count += 1
                
        except Exception as e:
            print(f"[ERROR] Error processing {img_path}: {str(e)}")
            if progress_callback:
                progress_callback(i + 1, total_images, img_info["file_name"], False)
            failure_count += 1
            
    # Save encodings to disk
    if success_count > 0:
        # Ensure target folder exists
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        data = {
            "encodings": known_encodings,
            "names": known_names,
            "ids": known_ids
        }
        
        with open(model_path, "wb") as f:
            pickle.dump(data, f)
            
        print(f"[SUCCESS] Model training complete. Encodings saved to {model_path}.")
        print(f"[SUCCESS] Trained: {success_count} faces. Skipped: {failure_count} frames.")
        return {
            "success": True, 
            "message": f"Successfully trained {success_count} face images.",
            "total_trained": success_count,
            "total_skipped": failure_count
        }
    else:
        print("[ERROR] No face encodings could be extracted. Model training failed.")
        return {"success": False, "message": "No faces could be recognized/encoded in the provided dataset."}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train face recognition model from dataset.")
    parser.add_argument("--dataset", default="dataset/student_images", help="Path to student images dataset.")
    parser.add_argument("--model", default="models/face_model.pkl", help="Path to save the trained model pickle.")
    
    args = parser.parse_args()
    
    def simple_progress(curr, total, name, success):
        status = "SUCCESS" if success else "FAILED"
        sys.stdout.write(f"\r[PROGRESS] {curr}/{total} - {name} ({status})")
        sys.stdout.flush()
        if curr == total:
            sys.stdout.write("\n")
            
    result = train_model(args.dataset, args.model, simple_progress)
    print(result["message"])
