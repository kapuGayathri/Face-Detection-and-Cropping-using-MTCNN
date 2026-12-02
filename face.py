
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import io


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="MTCNN Face Detection",
    page_icon="🙂",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------
st.title("🙂 MTCNN Face Detection and Cropping")

st.write("Upload an image to detect and crop faces.")


# -----------------------------
# Load MTCNN Model
# -----------------------------
@st.cache_resource
def load_detector():
    return MTCNN(
        keep_all=True,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7]
    )


detector = load_detector()


# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # -----------------------------
    # Read Image
    # -----------------------------
    image = Image.open(uploaded_file).convert("RGB")

    image_np = np.array(image)


    # -----------------------------
    # Display Original Image
    # -----------------------------
    st.subheader("📷 Original Image")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )


    # -----------------------------
    # Detect Faces
    # -----------------------------
    with st.spinner("Detecting faces..."):

        boxes, probabilities = detector.detect(
            image,
            landmarks=False
        )


    # -----------------------------
    # Check Detection
    # -----------------------------
    if boxes is None:

        st.warning("❌ No faces detected.")

    else:

        # Remove invalid detections
        valid_faces = []

        for box, probability in zip(boxes, probabilities):

            if probability is not None and probability >= 0.90:
                valid_faces.append((box, probability))


        if len(valid_faces) == 0:

            st.warning("❌ No faces detected with sufficient confidence.")

        else:

            st.success(
                f"✅ Detected {len(valid_faces)} face(s)."
            )


            # -----------------------------
            # Draw Bounding Boxes
            # -----------------------------
            output_image = image_np.copy()

            cropped_faces = []


            for i, (box, probability) in enumerate(valid_faces):

                # Bounding box coordinates
                x1, y1, x2, y2 = box

                # Convert to integers
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(image_np.shape[1], int(x2))
                y2 = min(image_np.shape[0], int(y2))


                # -----------------------------
                # Draw Rectangle
                # -----------------------------
                cv2.rectangle(
                    output_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )


                # -----------------------------
                # Add Face Label
                # -----------------------------
                label = f"Face {i + 1}: {probability:.2f}"

                cv2.putText(
                    output_image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


                # -----------------------------
                # Crop Face
                # -----------------------------
                cropped_face = image_np[
                    y1:y2,
                    x1:x2
                ]


                if cropped_face.size > 0:

                    cropped_faces.append(cropped_face)


            # -----------------------------
            # Display Detected Faces
            # -----------------------------
            st.subheader("🔍 Detected Faces")

            st.image(
                output_image,
                caption="Faces Detected",
                use_container_width=True
            )


            # -----------------------------
            # Display Cropped Faces
            # -----------------------------
            st.subheader("✂️ Cropped Faces")


            for i, face_image in enumerate(cropped_faces):

                st.write(f"### Face {i + 1}")


                # Display cropped face
                st.image(
                    face_image,
                    width=200
                )


                # -----------------------------
                # Convert to JPEG
                # -----------------------------
                face_pil = Image.fromarray(face_image)

                buffer = io.BytesIO()

                face_pil.save(
                    buffer,
                    format="JPEG"
                )


                # -----------------------------
                # Download Button
                # -----------------------------
                st.download_button(
                    label=f"⬇️ Download Face {i + 1}",
                    data=buffer.getvalue(),
                    file_name=f"face_{i + 1}.jpg",
                    mime="image/jpeg",
                    key=f"download_face_{i}"
                )






