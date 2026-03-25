from person_detector import PersonDetector

detector = PersonDetector()

# ניתוח התיקייה הנוכחית
detector.batch_analyze(".", confidence_threshold=0.3)