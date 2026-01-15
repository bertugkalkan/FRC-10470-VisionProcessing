from ultralytics import YOLO
import cv2

class VisionProcess:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
    
    def detect(self, image_path, conf=0.25):
        results = self.model(image_path, conf=conf, verbose=False)
        return results

    def save_image(self, save_path, image):
        if image is not None:
            cv2.imwrite(save_path, image)
            print(f"Image saved to {save_path}")
        else:
            print("Error: No image to save.")

    def webcam_detect_simple(self, conf=0.25):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame, conf=conf, verbose=False)
            annotated_frame = results[0].plot()
            cv2.imshow('YOLOv8 Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    
    def video_detect_simple(self, video_path='video.mp4', conf=0.25):
        cap = cv2.VideoCapture(video_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame, conf=conf, verbose=False)
            annotated_frame = results[0].plot()
            cv2.imshow('YOLOv8 Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    
    def image_detect_simple(self, image_path='image.png', conf=0.25):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image at {image_path}")
            return None
        results = self.model(image, conf=conf, verbose=False)
        annotated_frame = results[0].plot()
        return annotated_frame
