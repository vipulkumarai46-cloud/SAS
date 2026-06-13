import os
import sys
import time
import pickle
import sqlite3
from datetime import datetime
import cv2
import face_recognition

DB_PATH = os.path.join("database", "attendance.db")
MODEL_PATH = os.path.join("models", "face_model.pkl")

def get_db_connection():
    ensure_db_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def ensure_db_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def init_attendance_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            student_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            day TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)
    conn.commit()
    conn.close()

def mark_student_attendance(student_id, student_name):
    """
    Log attendance in the database.
    Ensures that attendance is marked once per day (prevent duplicate entries).
    """
    init_attendance_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get current day, date, time
    now = datetime.now()
    day = now.strftime("%A")
    date = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    try:
        cursor.execute(
            "INSERT INTO attendance (student_id, student_name, day, date, time) VALUES (?, ?, ?, ?, ?)",
            (student_id, student_name, day, date, time_str)
        )
        conn.commit()
        print(f"[SUCCESS] Marked Attendance: {student_name} ({student_id}) at {time_str}")
        conn.close()
        return {"success": True, "message": f"Attendance marked for {student_name}!", "time": time_str}
    except sqlite3.IntegrityError:
        # Already logged for today due to UNIQUE(student_id, date)
        conn.close()
        return {"success": False, "message": f"Attendance already marked for {student_name} today.", "already_marked": True}
    except Exception as e:
        conn.close()
        return {"success": False, "message": f"Database error: {str(e)}"}

def run_mark_attendance_cli():
    """
    Runs real-time face recognition and attendance marking via an OpenCV window.
    """
    print("[INFO] Initializing Real-time Attendance Monitor...")
    
    # Ensure database is set up
    init_attendance_db()
    
    # Load face recognition model
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Trained model file not found at {MODEL_PATH}. Please register and train first.")
        return False
        
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
        
    known_encodings = data["encodings"]
    known_names = data["names"]
    known_ids = data["ids"]
    
    print(f"[INFO] Loaded model with {len(known_ids)} registered face patterns.")
    
    # Start video capture
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY)
    if not cam.isOpened():
        print("[ERROR] Could not open webcam.")
        return False
        
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # To throttle recognition overhead, process every alternate frame
    process_this_frame = True
    
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break
                
            # Resize frame to 1/4 size for faster face recognition processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            # Convert the image from BGR color (OpenCV) to RGB color (face_recognition)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            face_locations = []
            face_names = []
            face_ids = []
            
            if process_this_frame:
                # Find all the faces and face encodings in the current frame of video
                face_locations = face_recognition.face_locations(rgb_small_frame)
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                
                for face_encoding in face_encodings:
                    # See if the face is a match for the known face(s)
                    matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
                    name = "Unknown"
                    student_id = None
                    
                    # Or use the known face with the smallest distance to the new face
                    face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                    if len(face_distances) > 0:
                        import numpy as np
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_names[best_match_index]
                            student_id = known_ids[best_match_index]
                            
                            # Mark attendance instantly on match!
                            mark_student_attendance(student_id, name)
                            
                    face_names.append(name)
                    face_ids.append(student_id)
            
            process_this_frame = not process_this_frame
            
            # Display the results
            for (top, right, bottom, left), name, s_id in zip(face_locations, face_names, face_ids):
                # Scale back up face locations since the frame we processed was scaled to 1/4 size
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # Draw box around face
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Draw label below the face
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                font = cv2.FONT_HERSHEY_SIMPLEX
                display_text = f"{name} ({s_id})" if s_id else name
                cv2.putText(frame, display_text, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
                
            # Add instruction overlay
            cv2.putText(frame, "Press 'q' to close", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            
            cv2.imshow("Mark Attendance (Live)", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("[INFO] Real-time Attendance Monitor closed.")

if __name__ == "__main__":
    run_mark_attendance_cli()
