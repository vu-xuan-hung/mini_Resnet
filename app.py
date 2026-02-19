import tensorflow as tf
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import cv2

# Load model vừa train
try:
    model = tf.keras.models.load_model("./softmax_model_cnn.h5")
    print("Model loaded!")
except:
    print("LỖI: khong thể tải model.")
    exit()

CANVAS_SIZE = 280
MODEL_SIZE = 20
BRUSH_SIZE = 14

def preprocess(pil_img):
    img = np.array(pil_img)
    coords = cv2.findNonZero(img)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]
        pad = int(max(w, h) * 0.2)
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)

    img = img.astype('float64') / 255.0

    return img.reshape(-1,20,20,1, order='F')

def predict():
    input_vector = preprocess(image)
    logits = model.predict(input_vector)
    probs = tf.nn.softmax(logits).numpy()
    
    confidence = np.max(probs) * 100
    max_prob = np.max(probs)
    
    pred_label= np.argmax(probs)
    if max_prob < 0.65 or pred_label==10 :
        pred_label = "khoong rõ"
        confidence=0.0 
    result_label.config(text=f"Dự đoán: {pred_label}\n({confidence:.1f}%)")

def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill="black")
    result_label.config(text="Dự đoán: ...")

def paint(event):
    x, y = event.x, event.y
    r = BRUSH_SIZE
    canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
    draw.ellipse([x-r, y-r, x+r, y+r], fill="white")

root = tk.Tk()
root.title("Nhận diện chữ số (Fixed)")

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", cursor="cross")
canvas.pack(pady=10)


image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "black")
draw = ImageDraw.Draw(image)

canvas.bind("<B1-Motion>", paint)

btn_frame = tk.Frame(root)
btn_frame.pack(pady=10)
tk.Button(btn_frame, text="DỰ ĐOÁN", command=predict, bg="green", fg="white", width=10).pack(side=tk.LEFT, padx=5)
tk.Button(btn_frame, text="XÓA", command=clear, bg="red", fg="white", width=10).pack(side=tk.LEFT, padx=5)

result_label = tk.Label(root, text="Dự đoán: ...", font=("Arial", 20, "bold"))
result_label.pack(pady=10)

root.mainloop()