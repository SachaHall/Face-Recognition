import tkinter as tk
from tkinter import filedialog, Toplevel, messagebox, simpledialog
from PIL import Image, ImageTk
import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Dense,Flatten,Dropout,AveragePooling2D, Rescaling
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
from tensorflow.keras.layers import BatchNormalization
from keras_preprocessing import image as keras_image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import os
import shutil
import csv

NUM_PICTURES_NEW_PERSON = 10
TEMP_IMAGE_PATH = "temp.jpg"
TEMP_IMAGE_DIR = "temp_images"

def find_second_element(target_value):
    with open("identities.csv", 'r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            if row and row[0] == target_value:
                return row[1]
    return target_value

class ImageUploaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition App")
        self.root.geometry("400x400")

        self.prev_label = None
        self.prev_image_frame = None

        # --- Layout ---
        self.image_frame = tk.Frame(root)
        self.image_frame.pack(fill="both", expand=True)

        self.bottom_frame = tk.Frame(root, bg="#282828")
        self.bottom_frame.pack(side="bottom", fill="x")

        row1_frame = tk.Frame(self.bottom_frame, bg="#282828")
        row1_frame.pack(pady=5)

        self.upload_btn = tk.Button(
            row1_frame,
            text="Upload Image",
            command=lambda: self.upload_image(use_camera=False),
            height=2,
            width=20,
            fg="grey",
            font=("Arial", 11, "bold")
        )
        self.upload_btn.pack(pady=(10, 0), padx = (20,10), side = "left")

        self.capture_btn = tk.Button(
            row1_frame,
            text="Add a new person",
            command=self.add_new_person,
            height=2,
            width=20,
            fg="grey",
            font=("Arial", 11, "bold")
        )
        self.capture_btn.pack(pady=(10, 0), padx = (10,20), side = "right")

        self.test_btn = tk.Button(
            self.bottom_frame,
            text="Face ID",
            command=self.face_id,
            height=2,
            width=20,
            fg="grey",
            font=("Arial", 11, "bold")
        )
        self.test_btn.pack(pady=15)
        self.embeded_model = tf.keras.models.load_model(os.path.join("saved_face_model_cosine","embedding_model.keras"))
        self.rescale_layer = Rescaling(1./255)

        self.json_path = os.path.join("saved_face_model_cosine", "trained_embeddings_dynamic.json")

        with open(self.json_path, 'r') as f:
            embeddings_db = json.load(f) 

        self._trained_names = list(embeddings_db.keys())
        self._trained_embeddings = list(embeddings_db.values())

    def add_new_person(self):
        """Prompt for name and add new person"""
        name = simpledialog.askstring(
            "Add New Person", 
            "Enter the person's name:",
            parent=self.root
        )
        
        if name and name.strip():
            self.insert_person(name.strip())
        elif name is not None:  # User clicked OK but didn't enter anything
            messagebox.showwarning("Invalid Input", "Please enter a valid name.")

    def face_id(self):
        """Use camera for face ID without needing a name"""
        self.upload_image(use_camera=True)

    def recognize_face(self, path, threshold=0.40):
        img = keras_image.load_img(path).resize((128, 128))
        img_array = keras_image.img_to_array(img)

        img_array = img_array.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        query_embedding = self.embeded_model.predict(img_batch, verbose=0)[0]
        query_embedding = query_embedding / np.linalg.norm(query_embedding)


        best_match_name = None
        best_similarity = -1.0

        if self._trained_embeddings is not None and len(self._trained_names) > 0:
            all_sims = np.dot(self._trained_embeddings, query_embedding)

            best_trained_idx = np.argmax(all_sims)
            best_trained_sim = all_sims[best_trained_idx]

            if best_trained_sim > best_similarity:
                best_similarity = best_trained_sim
                best_match_name = self._trained_names[best_trained_idx]
        else:
             print("Warning: No trained embeddings loaded to compare against.")
             return "Error: No DB", 0
        if best_similarity >= threshold:
            return best_match_name, best_similarity
        else:
            return "Unknown", best_similarity

    def upload_image(self, use_camera):
        file_path = ""
        if not use_camera:
            file_path = filedialog.askopenfilename(
                filetypes=[("Image files", "*.jpg *.jpeg *.png")]
            )
            if not file_path:
                return
        else:
            self.open_camera_popup("", num_pictures = 1, present_image = True)
            file_path = TEMP_IMAGE_PATH
        self.display_image(file_path)

    def add_person_from_directory(self, person_name, directory_path, min_images=NUM_PICTURES_NEW_PERSON):
        person_name = person_name.strip()
        if not person_name:
            print("Error: Person name cannot be empty.")
            return False

        if not os.path.isdir(directory_path):
            print(f"Error: Directory not found: {directory_path}")
            return False

        filepaths = []
        for filename in os.listdir(directory_path):
            print(filename)
            if filename.lower().endswith(("jpg","png", "jpeg")):
                filepaths.append(os.path.join(directory_path, filename))
        print(min_images)
        if len(filepaths) < min_images:
            print(f"Error: Found only {len(filepaths)} images in {directory_path}. Need at least {min_images}.")
            if len(filepaths) == 0: return False # Definitely stop if zero images

        embeddings_list = []
        print(f"Processing {len(filepaths)} images for {person_name}...")
        for path in filepaths:
            print(path)
            try:
                img = Image.open(path).convert('RGB')
                width, height = img.size
                rect_width = 650
                rect_height = 650
                left = (width - rect_width) // 2
                top = (height - rect_height) // 2
                right = left + rect_width
                bottom = top + rect_height
                img = img.crop((left, top, right, bottom))
                img_array = np.array(img.resize((128, 128)))

                img_normalized = img_array.astype(np.float32) / 255.0

                img_batch = np.expand_dims(img_normalized, axis=0)

                embedding = self.embeded_model.predict(img_batch, verbose=0)
                embeddings_list.append(embedding[0])

            except Exception as e:
                print(f"Error processing image: {os.path.basename(path)}\n{e}")
                continue 

        if not embeddings_list:
            print("Error: No valid embeddings were generated after processing images.")
            return False

        avg_embedding = np.mean(embeddings_list, axis=0)
        avg_embedding_norm = avg_embedding / np.linalg.norm(avg_embedding) # Normalize

        avg_embedding_list = avg_embedding_norm.tolist()
        self._trained_embeddings.append(avg_embedding_list)
        self._trained_names.append(person_name)

    def insert_person(self, person_name: str):
        try:
            shutil.rmtree("temp_images")
        except Exception:
            pass
        try:
            os.mkdir("temp_images")
        except Exception:
            pass
        self.open_camera_popup(person_name, num_pictures = NUM_PICTURES_NEW_PERSON, present_image = False)
    # ---------------------------
    # Open camera popup
    # ---------------------------
    def open_camera_popup(self, name, num_pictures, present_image):
        if num_pictures == 0:
            if not present_image and name:
                self.add_person_from_directory(name, TEMP_IMAGE_DIR)
                messagebox.showinfo("Success", f"Added {name} to the database!")
            return
        popup = Toplevel(self.root)
        popup.title("Capture Photo")
        popup.geometry("640x550")

        label = tk.Label(popup)
        label.pack()

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot access the camera.")
            popup.destroy()
            return

        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Warm up the camera
        for _ in range(5):
            cap.read()

        class CameraManager:
            def __init__(self):
                self.is_streaming = True
                self.after_id = None
                self.captured_frame = None
                self.popup_exists = True

        cam_mgr = CameraManager()

        # ---------------------------
        # Frame update loop
        # ---------------------------
        def update_frame():
            if not cam_mgr.popup_exists or not cam_mgr.is_streaming:
                return
            
            try:
                ret, frame = cap.read()
                if ret:
                    height, width = frame.shape[:2]
                    rect_width = 450
                    rect_height = 450
                    x1 = (width - rect_width) // 2
                    y1 = (height - rect_height) // 2
                    x2 = x1 + rect_width
                    y2 = y1 + rect_height
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 2)
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    img = img.resize((480, 480), Image.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)
                    
                    if cam_mgr.popup_exists:
                        label.imgtk = imgtk
                        label.config(image=imgtk)
                
                if cam_mgr.is_streaming and cam_mgr.popup_exists:
                    cam_mgr.after_id = popup.after(33, update_frame)
                    
            except Exception as e:
                print(f"Error in update_frame: {e}")

        # ---------------------------
        # Capture, Retake, Confirm
        # ---------------------------
        def capture_image():
            cam_mgr.is_streaming = False
            
            if cam_mgr.after_id:
                try:
                    popup.after_cancel(cam_mgr.after_id)
                except:
                    pass
                cam_mgr.after_id = None
            
            # Give time for the last frame to complete
            popup.after(50, lambda: do_capture())

        def do_capture():
            ret, frame = cap.read()
            if ret:
                cam_mgr.captured_frame = cv2.flip(frame, 1)
                show_preview()
            else:
                messagebox.showerror("Error", "Failed to capture frame.")
                cam_mgr.is_streaming = True
                update_frame()

        def show_preview():
            if cam_mgr.captured_frame is not None:
                rgb = cv2.cvtColor(cam_mgr.captured_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img = img.resize((480, 480), Image.LANCZOS)
                imgtk = ImageTk.PhotoImage(image=img)
                label.imgtk = imgtk
                label.config(image=imgtk)
            
            capture_btn.pack_forget()
            retake_btn.pack(side="left", padx=40, pady=10)
            confirm_btn.pack(side="right", padx=40, pady=10)

        def retake_image():
            if cam_mgr.after_id:
                try:
                    popup.after_cancel(cam_mgr.after_id)
                except:
                    pass
                cam_mgr.after_id = None
            
            retake_btn.pack_forget()
            confirm_btn.pack_forget()
            capture_btn.pack(pady=10)
            
            cam_mgr.captured_frame = None
            cam_mgr.is_streaming = True
            
            # Clear any buffered frames
            for _ in range(3):
                cap.read()
            
            popup.after(50, update_frame)

        def confirm_image():
            cam_mgr.is_streaming = False
            cam_mgr.popup_exists = False
            
            if cam_mgr.after_id:
                try:
                    popup.after_cancel(cam_mgr.after_id)
                except:
                    pass
                cam_mgr.after_id = None
            if cam_mgr.captured_frame is not None:
                save_path = ""
                if not present_image:
                    save_path = os.path.join(TEMP_IMAGE_DIR,f"captured_image_{name}_{num_pictures}.jpg")
                else:
                    save_path = TEMP_IMAGE_PATH
                height, width = cam_mgr.captured_frame.shape[:2]
                rect_width = 450
                rect_height = 450
                x1 = (width - rect_width) // 2
                y1 = (height - rect_height) // 2
                x2 = x1 + rect_width
                y2 = y1 + rect_height
        
                cropped_frame = cam_mgr.captured_frame[y1:y2, x1:x2]
                cv2.imwrite(save_path, cropped_frame)
                cleanup_camera()
                if present_image:
                    self.display_image(save_path)
                self.open_camera_popup(name, num_pictures= (num_pictures - 1), present_image=present_image)
            else:
                messagebox.showerror("Error", "No image captured.")

        def cleanup_camera():
            try:
                if cap.isOpened():
                    cap.release()
            except:
                pass
            
            try:
                cv2.destroyAllWindows()
            except:
                pass
            
            try:
                popup.destroy()
            except:
                pass

        def on_close():
            cam_mgr.is_streaming = False
            cam_mgr.popup_exists = False
            
            if cam_mgr.after_id:
                try:
                    popup.after_cancel(cam_mgr.after_id)
                except:
                    pass
                cam_mgr.after_id = None
            
            cleanup_camera()

        capture_btn = tk.Button(popup, text="Capture", command=capture_image, font=("Arial", 16), height=2, width = 10)
        capture_btn.pack(pady=10)

        retake_btn = tk.Button(popup, text="Retake", command=retake_image, font=("Arial", 16), height=2, width = 10)
        confirm_btn = tk.Button(popup, text="Confirm", command=confirm_image, font=("Arial", 16), height=2, width = 10)

        popup.protocol("WM_DELETE_WINDOW", on_close)
        
        popup.after(100, update_frame)
        return 

    # ---------------------------
    # Display chosen image
    # ---------------------------
    def display_image(self, file_path):
        image = Image.open(file_path).resize((128, 128))
        image.thumbnail((300, 300))
        photo = ImageTk.PhotoImage(image)

        if self.prev_image_frame is not None:
            self.prev_image_frame.destroy()
        if self.prev_label is not None:
            self.prev_label.destroy()

        image_title = os.path.basename(file_path).split('_')[0]
        label = tk.Label(
            self.image_frame,
            text=f"Predicted Name: {find_second_element(self.recognize_face(file_path)[0])}",
            font=("Arial", 16, "bold"),
            pady=10
        )
        label.pack()

        img_label = tk.Label(self.image_frame, image=photo)
        img_label.image = photo
        img_label.pack(pady=10)

        self.prev_image_frame = img_label
        self.prev_label = label


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageUploaderApp(root)
    root.mainloop()