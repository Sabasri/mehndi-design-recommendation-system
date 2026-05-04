import cv2

# Open webcam (0 = default camera)
camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()
    cv2.imshow("Show your hand - Press S to save", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):   # Press 's' to save image
        cv2.imwrite("hand.jpg", frame)
        print("Image saved as hand.jpg")
        break

    elif key == ord('q'):  # Press 'q' to quit
        break

camera.release()
cv2.destroyAllWindows()
