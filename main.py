import cv2
import vision_procces as vproc

if __name__ == '__main__':
    model_path = 'bestofbest.pt'
    vision = vproc.VisionProcess(model_path)

    img = vision.image_detect_simple('image.png')

    if img is not None:
        while True:
            cv2.imshow('YOLOv8 Detection', img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                save_path = 'annotated_image.png'
                vision.save_image(save_path, img)
                break
            elif key == ord('q'):
                break
        cv2.destroyAllWindows()
    else:
        print("Görüntü işlenemedi.")
