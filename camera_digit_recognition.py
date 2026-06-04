import cv2
import numpy as np

# ==========================
# LOAD TRAINED WEIGHTS AND BIASES
# ==========================

w_i_h = np.load("w_i_h.npy")
w_h_o = np.load("w_h_o.npy")

b_i_h = np.load("b_i_h.npy")
b_h_o = np.load("b_h_o.npy")


# ==========================
# ACTIVATION FUNCTION
# ==========================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ==========================
# PREDICTION FUNCTION
# ==========================

def predict(img):

    # Input -> Hidden
    h_pre = b_i_h + w_i_h @ img
    h = sigmoid(h_pre)

    # Hidden -> Output
    o_pre = b_h_o + w_h_o @ h
    o = sigmoid(o_pre)

    prediction = np.argmax(o)
    confidence = float(np.max(o)) * 100

    return prediction, confidence


# ==========================
# DIGIT NAMES
# ==========================

digit_names = [
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine"
]


# ==========================
# MAIN CAMERA LOOP
# ==========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found.")
    exit()

print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # ==========================
    # CENTER BOX FOR DIGIT PLACEMENT 
    # ==========================

    box_size = 250

    x1 = width // 2 - box_size // 2
    y1 = height // 2 - box_size // 2

    x2 = x1 + box_size
    y2 = y1 + box_size

    roi = frame[y1:y2, x1:x2]

    # ==========================
    # IMAGE PREPROCESSING
    # ==========================

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        120,
        255,
        cv2.THRESH_BINARY_INV
    )

    digit_img = cv2.resize(
        thresh,
        (28, 28)
    )

    digit_img = digit_img.astype(
        np.float32
    ) / 255.0

    img = digit_img.reshape(
        784,
        1
    )

    # ==========================
    # PREDICT DIGIT 
    # ==========================

    prediction, confidence = predict(img)

    # ==========================
    # DRAW BOX
    # ==========================

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # ==========================
    # DISPLAY RESULTS
    # ==========================

    cv2.putText(
        frame,
        f"This is the number {digit_names[prediction]}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.1f}%",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # ==========================
    # SHOW WINDOWS
    # ==========================

    cv2.imshow(
        "Digit Recognition",
        frame
    )

    cv2.imshow(
        "Processed Digit",
        digit_img
    )

    # ==========================
    # QUIT
    # ==========================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()