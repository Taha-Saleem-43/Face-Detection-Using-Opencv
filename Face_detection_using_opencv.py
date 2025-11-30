import cv2

# --- 1. Load the pre-trained Haar Cascade Classifier ---
# NOTE: The path must point to the 'haarcascade_frontalface_default.xml' file 
# that comes with your OpenCV installation. 
# For common installations, it might be found in a path like:
# cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# I'll use the simplest method here, assuming it's correctly linked.
# You might need to change the path below if the script can't find the file.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# --- 2. Capture Video Stream from Webcam ---
# The argument '0' refers to the default camera
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam opened successfully. Press 'q' to exit.")

while True:
    # Read the current frame
    ret, frame = cap.read()
    
    # If frame is read correctly, ret is True
    if not ret:
        print("Error: Can't receive frame (stream end?). Exiting ...")
        break

    # --- 4. Pre-process the Frame (Convert to Grayscale) ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- 5. Detect Faces ---
    # detectMultiScale searches for faces and returns the position as a list of rectangles
    # Parameters: 
    # 1. Image (grayscale)
    # 2. scaleFactor (how much the image size is reduced at each image scale)
    # 3. minNeighbors (how many neighbors each candidate rectangle should have to retain it)
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30) # Minimum face size to be detected
    )

    # --- 6. Draw Bounding Boxes ---
    for (x, y, w, h) in faces:
        # Draw a green rectangle around the detected face
        # Parameters: 
        # 1. Image (original color frame)
        # 2. Start point (top-left corner)
        # 3. End point (bottom-right corner)
        # 4. Color (BGR format: 0, 255, 0 is green)
        # 5. Thickness
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
    # --- 7. Display the Result and Exit Condition ---
    cv2.imshow('Real-time Face Detection', frame)
    
    # Break the loop if the user presses 'q'
    if cv2.waitKey(1) == ord('q'):
        break

# --- Cleanup ---
# Release the camera and destroy all windows
cap.release()
cv2.destroyAllWindows()