
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load AI brain
model = load_model("ai_brain.h5")

# Labels (same order as dataset folders)
labels = ['mobile']

# Chatbot responses
def ai_response(label):
    responses = {
        "mobile": "Hey! Looks like you are showing me a Mobile 📱",
        "book": "Nice! That seems to be a Book 📚",
        "others": "Hmm... I'm thinking 🤔"
    }
    return responses.get(label, "Hmm... I'm thinking 🤔")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # Resize for prediction
    img = cv2.resize(frame,(64,64))
    img = img/255.0
    img = np.reshape(img,(1,64,64,3))

    # Predict
    pred = model.predict(img)
    confidence = np.max(pred)
    class_index = np.argmax(pred)
    label = labels[class_index]

    if confidence < 0.40:
        label = "rand"
    text = ai_response("label")
    

    # Convert to grayscale for object detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)

    _, thresh = cv2.threshold(blur, 60,255,cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw ONLY biggest object
    if len(contours) > 0:
        biggest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(biggest)

        if area > 8000:
            x,y,w,h = cv2.boundingRect(biggest)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            cv2.putText(frame,label,(x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    # Chatbot text
    cv2.putText(frame, text, (10,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0,255,0),2)

    cv2.imshow("AI Chatbot Vision", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()