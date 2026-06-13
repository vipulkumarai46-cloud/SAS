import os
import sys
import time
import cv2
import argparse

# Create directory structure if it doesn't exist
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def capture_faces_cli(student_id, student_name, max_images=30, duration=5):
    """
    Standalone CLI method to capture student faces.
    Opens a window, displays a countdown, and captures images over 5 seconds.
    """
    dataset_dir = os.path.join("dataset", "student_images", f"{student_id}_{student_name}")
    ensure_dir(dataset_dir)
    
    print(f"[INFO] Starting face capture for {student_name} (ID: {student_id})")
    print(f"[INFO] Saving images to: {dataset_dir}")
    
    # Load Haar Cascade for face detection to ensure we only save frames containing a face
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY)
    if not cam.isOpened():
        print("[ERROR] Could not open webcam. Make sure your camera is connected.")
        return False
        
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    count = 0
    start_time = None
    countdown_start = time.time()
    countdown_duration = 3  # 3 seconds countdown
    
    print("[INFO] Camera initialized. Get ready!")
    
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("[ERROR] Failed to grab frame.")
                break
                
            display_frame = frame.copy()
            h, w, _ = frame.shape
            
            # 1. Countdown Phase
            elapsed_countdown = time.time() - countdown_start
            if elapsed_countdown < countdown_duration:
                remaining = int(countdown_duration - elapsed_countdown) + 1
                overlay_text = f"Starting in {remaining}..."
                cv2.putText(display_frame, overlay_text, (50, h // 2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
            else:
                # 2. Capture Phase
                if start_time is None:
                    start_time = time.time()
                    print("[INFO] Capture started! Please look at the camera and smile / rotate head slightly.")
                
                elapsed_capture = time.time() - start_time
                remaining_capture = max(0.0, duration - elapsed_capture)
                
                # Detect faces in grayscale
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100))
                
                # Capture an image if a face is detected
                if len(faces) > 0 and count < max_images and elapsed_capture <= duration:
                    # Draw a rectangle around the detected face
                    for (x, y, fw, fh) in faces:
                        cv2.rectangle(display_frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
                    
                    # Capture every ~150ms to distribute images across the 5 seconds
                    # Save frame
                    img_name = os.path.join(dataset_dir, f"{student_id}_{student_name}_{count}.jpg")
                    cv2.imwrite(img_name, frame)
                    count += 1
                    time.sleep(0.15)  # Throttle slightly
                
                # Check if capture finished
                if elapsed_capture >= duration or count >= max_images:
                    cv2.putText(display_frame, "Success! Capture complete.", (50, h // 2), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.imshow("Registering Face", display_frame)
                    cv2.waitKey(1500)  # Show success message for 1.5 seconds
                    break
                    
                # Overlay status
                status_text = f"Capturing: {count}/{max_images} | Time Left: {remaining_capture:.1f}s"
                cv2.putText(display_frame, status_text, (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
            cv2.imshow("Registering Face", display_frame)
            
            # Press 'q' to quit early
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Capture cancelled by user.")
                break
                
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print(f"[INFO] Captured {count} images for {student_name}.")
        return count > 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture student face dataset using webcam.")
    parser.add_argument("--id", required=True, help="Student unique identification number.")
    parser.add_argument("--name", required=True, help="Student name.")
    parser.add_argument("--images", type=int, default=30, help="Maximum number of images to capture.")
    parser.add_argument("--duration", type=int, default=5, help="Capture duration in seconds.")
    
    args = parser.parse_args()
    capture_faces_cli(args.id, args.name, args.images, args.duration)
