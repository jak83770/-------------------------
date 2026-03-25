"""
מערכת זיהוי אנשים בסרטוני אבטחה
משתמש ב-YOLOv8 לזיהוי דמויות אנושיות
"""

from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import json

class PersonDetector:
    def __init__(self):
        """Initialize the system with YOLO model"""
        print("Loading detection model...")
        # Load YOLOv8 model (downloads automatically on first run)
        # Options: yolov8s.pt (small), yolov8m.pt (medium), yolov8l.pt (large)
        self.model = YOLO('yolov8m.pt')  # 'm' = medium (more accurate)
        self.person_class_id = 0  # In YOLO, ID 0 = person
        
    def analyze_video(self, video_path, confidence_threshold=0.5, save_detections=True):
        """
        Analyze video and detect people
        
        Args:
            video_path: Path to video file
            confidence_threshold: Minimum confidence level (0-1)
            save_detections: Whether to save video with detection markers
        """
        if not os.path.exists(video_path):
            print(f"❌ File not found: {video_path}")
            return
        
        print(f"\n🎥 Starting analysis: {video_path}")
        
        # פתיחת הסרטון
        cap = cv2.VideoCapture(video_path)
        
        # Get video information
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Prepare output file if needed
        output_writer = None
        if save_detections:
            output_path = self._get_output_path(video_path)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Tracking variables
        detections_log = []
        frame_number = 0
        frames_with_people = 0
        
        print("🔍 Starting detection...\n")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_number += 1
            
            # Run detection on the frame
            results = self.model(frame, verbose=False)
            
            # Check if people were found
            people_detected = False
            people_count = 0
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Check if it's a person with sufficient confidence
                    if int(box.cls[0]) == self.person_class_id and float(box.conf[0]) >= confidence_threshold:
                        people_detected = True
                        people_count += 1
                        
                        # Draw rectangle around the person
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        confidence = float(box.conf[0])
                        
                        # Draw the rectangle and text
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"Person {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Save detection information
            if people_detected:
                frames_with_people += 1
                timestamp = frame_number / fps
                minutes = int(timestamp // 60)
                seconds = int(timestamp % 60)
                detections_log.append({
                    'frame': frame_number,
                    'time': f"{minutes:02d}:{seconds:02d}",
                    'people_count': people_count
                })
                
                # Print every time a person is found
                print(f"✅ [{os.path.basename(video_path)}] Frame {frame_number}/{total_frames} at {minutes:02d}:{seconds:02d} - Found {people_count} people")
            
            # כתיבת הפריים לקובץ הפלט
            if output_writer:
                cv2.putText(frame, f"Frame: {frame_number} | People: {people_count}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                output_writer.write(frame)
            
            # שמירת פריים לדוגמה כל 30 פריימים (לבדיקה)
            if frame_number % 30 == 0:
                debug_folder = os.path.join(os.path.dirname(video_path), "debug_frames")
                os.makedirs(debug_folder, exist_ok=True)
                debug_path = os.path.join(debug_folder, f"frame_{frame_number}.jpg")
                cv2.imwrite(debug_path, frame)
            
            # Display progress
            if frame_number % (fps * 5) == 0:  # Every 5 seconds
                progress = (frame_number / total_frames) * 100
                print(f"⏳ [{os.path.basename(video_path)}] Progress: {progress:.1f}%")
        
        # Close files
        cap.release()
        if output_writer:
            output_writer.release()
        
        # Print summary
        self._print_summary(video_path, total_frames, frames_with_people, 
                           detections_log, output_writer, output_path if save_detections else None)
        
        return detections_log
    
    def _get_output_path(self, input_path):
        """Create path for output file"""
        directory = os.path.dirname(input_path)
        filename = os.path.basename(input_path)
        name, ext = os.path.splitext(filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{name}_detected_{timestamp}.mp4"
        return os.path.join(directory, output_filename)
    
    def _print_summary(self, video_path, total_frames, frames_with_people, 
                      detections_log, output_writer, output_path):
        """Print analysis summary"""
        print("\n" + "="*60)
        print("📋 ANALYSIS SUMMARY")
        print("="*60)
        print(f"📁 File: {os.path.basename(video_path)}")
        print(f"🎬 Total frames: {total_frames}")
        print(f"👥 Frames with people: {frames_with_people}")
        print(f"📊 Detection rate: {(frames_with_people/total_frames*100):.2f}%")
        
        if detections_log:
            print(f"\n🕐 Times when people were detected:")
            # Show first 10 detections
            for detection in detections_log[:10]:
                print(f"   ⏱️  {detection['time']} - {detection['people_count']} people")
            if len(detections_log) > 10:
                print(f"   ... and {len(detections_log)-10} more detections")
        else:
            print("\n❌ No people detected in video")
        
        if output_writer and output_path:
            print(f"\n💾 Video with detection markers saved at:")
            print(f"   {output_path}")
        
        print("="*60 + "\n")
    
    def batch_analyze(self, folder_path, file_extension='.mp4', confidence_threshold=0.5):
        """
        Analyze all videos in a folder
        
        Args:
            folder_path: Path to folder
            file_extension: File extension to search for
            confidence_threshold: Minimum confidence level (0-1)
        """
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return
        
        # Find all videos
        video_files = [f for f in os.listdir(folder_path) 
                      if f.lower().endswith(file_extension.lower())]
        
        if not video_files:
            print(f"❌ No {file_extension} files found in folder")
            return
        
        print(f"\n🎬 Found {len(video_files)} videos to analyze\n")
        
        all_results = {}
        videos_with_people = []
        videos_without_people = []
        
        for i, video_file in enumerate(video_files, 1):
            print(f"\n{'='*60}")
            print(f"Processing video {i}/{len(video_files)}: {video_file}")
            print(f"{'='*60}")
            
            video_path = os.path.join(folder_path, video_file)
            detections = self.analyze_video(video_path, confidence_threshold=confidence_threshold)
            all_results[video_file] = detections
            
            # Track which videos have people
            if detections:
                videos_with_people.append(video_file)
            else:
                videos_without_people.append(video_file)
        
        # Print final summary for all videos
        print("\n" + "="*60)
        print("📊 BATCH ANALYSIS SUMMARY")
        print("="*60)
        print(f"Total videos processed: {len(video_files)}")
        print(f"Videos with people detected: {len(videos_with_people)}")
        print(f"Videos without people: {len(videos_without_people)}")
        
        if videos_with_people:
            print(f"\n✅ Videos with people:")
            for video in videos_with_people:
                detections = all_results[video]
                print(f"   📹 {video} - {len(detections)} detections")
        
        if videos_without_people:
            print(f"\n❌ Videos without people:")
            for video in videos_without_people:
                print(f"   📹 {video}")
        
        print("="*60)
        
        # Save summary report
        report_path = os.path.join(folder_path, f"detection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Summary report saved at: {report_path}")


# Usage examples
if __name__ == "__main__":
    # Create detection object
    detector = PersonDetector()
    
    # Example 1: Analyze single video
    # detector.analyze_video("path/to/your/video.mp4", confidence_threshold=0.3)
    
    # Example 2: Analyze all videos in a folder
    # detector.batch_analyze("path/to/your/videos/folder")
    
    print("""
    🚀 HOW TO USE THE SYSTEM:
    
    1. Install required libraries:
       pip install ultralytics opencv-python
    
    2. To analyze a single video:
       detector = PersonDetector()
       detector.analyze_video("path_to_video.mp4")
    
    3. To analyze an entire folder:
       detector.batch_analyze("path_to_folder")
    
    4. Adjust sensitivity (default 0.5):
       detector.analyze_video("video.mp4", confidence_threshold=0.3)
    
    The system will create:
    - New video with detection markers
    - JSON report with all detections and timestamps
    - Detailed summary in console
    """)