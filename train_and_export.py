# # # train_and_export.py
# # # Train sugarcane disease model (5 classes) and export model + class names
# # # pip install tensorflow scikit-learn matplotlib

# # import os, json
# # from pathlib import Path
# # import tensorflow as tf
# # import matplotlib.pyplot as plt
# # import numpy as np
# # from sklearn.metrics import confusion_matrix, classification_report
# # import seaborn as sns

# # # ----------------------------
# # # Config
# # # ----------------------------
# # DATA_DIR = "archive(4)"   # folder with Healthy, RedRot, Rust, Yellow, Mosaic
# # IMG_SIZE = (224, 224)
# # BATCH_SIZE = 32
# # EPOCHS_HEAD = 10
# # EPOCHS_FINE = 5
# # UNFREEZE_LAYERS = 50   # how many top layers of ResNet to fine-tune

# # OUT_DIR = Path("artifacts")
# # OUT_DIR.mkdir(exist_ok=True, parents=True)
# # MODEL_PATH = OUT_DIR / "sugarcane_disease_model.keras"
# # CLASS_PATH = OUT_DIR / "class.json"

# # # ----------------------------
# # # Load datasets
# # # ----------------------------
# # train_ds = tf.keras.preprocessing.image_dataset_from_directory(
# #     DATA_DIR,
# #     validation_split=0.2,
# #     subset="training",
# #     seed=42,
# #     image_size=IMG_SIZE,
# #     batch_size=BATCH_SIZE
# # )
# # val_ds = tf.keras.preprocessing.image_dataset_from_directory(
# #     DATA_DIR,
# #     validation_split=0.2,
# #     subset="validation",
# #     seed=42,
# #     image_size=IMG_SIZE,
# #     batch_size=BATCH_SIZE
# # )

# # class_names = train_ds.class_names
# # print("Classes:", class_names)

# # AUTOTUNE = tf.data.AUTOTUNE
# # train_ds = train_ds.prefetch(AUTOTUNE)
# # val_ds = val_ds.prefetch(AUTOTUNE)

# # # ----------------------------
# # # Model
# # # ----------------------------
# # base_model = tf.keras.applications.ResNet152V2(
# #     include_top=False,
# #     input_shape=IMG_SIZE + (3,),
# #     weights="imagenet"
# # )
# # base_model.trainable = False

# # data_augmentation = tf.keras.Sequential([
# #     tf.keras.layers.RandomFlip("horizontal"),
# #     tf.keras.layers.RandomRotation(0.1),
# #     tf.keras.layers.RandomZoom(0.1),
# #     tf.keras.layers.RandomContrast(0.1),
# # ])

# # inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
# # x = data_augmentation(inputs)
# # x = tf.keras.applications.resnet_v2.preprocess_input(x)
# # x = base_model(x, training=False)
# # x = tf.keras.layers.GlobalAveragePooling2D()(x)
# # x = tf.keras.layers.Dense(256, activation="relu")(x)
# # x = tf.keras.layers.Dropout(0.3)(x)
# # outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
# # model = tf.keras.Model(inputs, outputs)

# # model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# # # ----------------------------
# # # Training Phase 1: train head
# # # ----------------------------
# # history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD)

# # # ----------------------------
# # # Training Phase 2: fine-tune
# # # ----------------------------
# # base_model.trainable = True
# # for layer in base_model.layers[:-UNFREEZE_LAYERS]:
# #     layer.trainable = False

# # model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
# #               loss="sparse_categorical_crossentropy",
# #               metrics=["accuracy"])

# # history_fine = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE)

# # # ----------------------------
# # # Save model & class names
# # # ----------------------------
# # model.save(MODEL_PATH)
# # with open(CLASS_PATH, "w") as f:
# #     json.dump(class_names, f)
# # print(f"✅ Saved model to {MODEL_PATH}")
# # print(f"✅ Saved classes to {CLASS_PATH}")

# # # ----------------------------
# # # Confusion Matrix & Report
# # # ----------------------------
# # y_true, y_pred = [], []
# # for images, labels in val_ds:
# #     preds = model.predict(images, verbose=0)
# #     y_true.extend(labels.numpy())
# #     y_pred.extend(np.argmax(preds, axis=1))

# # cm = confusion_matrix(y_true, y_pred)
# # plt.figure(figsize=(6,5))
# # sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
# # plt.xlabel("Predicted")
# # plt.ylabel("True")
# # plt.title("Confusion Matrix")
# # plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
# # plt.close()

# # report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
# # with open(OUT_DIR / "classification_report.txt", "w") as f:
# #     f.write(report)
# # print("✅ Reports saved")
# # # app.py
# # # Streamlit app to upload sugarcane leaf image and get disease predictions
# # # Run: streamlit run app.py

# import os
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from sklearn.metrics import confusion_matrix, classification_report
# import seaborn as sns
# import json

# # Paths (update these as per your environment)
# DATA_DIR = "archive(4)"                   # Your dataset folder containing subfolders per class
# MODEL_PATH = "artifacts/sugarcane_disease_model.keras"  # Your saved trained model
# CLASS_PATH = "artifacts/class.json"       # Your saved class names file

# # Step 1: Check dataset class distribution
# class_counts = {}
# for cls in os.listdir(DATA_DIR):
#     cls_folder = os.path.join(DATA_DIR, cls)
#     if os.path.isdir(cls_folder):
#         class_counts[cls] = len(os.listdir(cls_folder))

# print("Class distribution in your dataset:")
# for cls, count in class_counts.items():
#     print(f"{cls}: {count} images")

# # Step 2: Visualize sample images per class
# def show_samples(data_dir, classes, samples_per_class=3):
#     plt.figure(figsize=(12, 6))
#     for i, cls in enumerate(classes):
#         cls_dir = os.path.join(data_dir, cls)
#         images = os.listdir(cls_dir)[:samples_per_class]
#         for j, img_name in enumerate(images):
#             img_path = os.path.join(cls_dir, img_name)
#             img = cv2.imread(img_path)
#             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#             plt.subplot(len(classes), samples_per_class, i*samples_per_class + j + 1)
#             plt.imshow(img)
#             plt.title(cls)
#             plt.axis('off')
#     plt.tight_layout()
#     plt.show()

# show_samples(DATA_DIR, list(class_counts.keys()))

# # Step 3: Load model and classes
# model = tf.keras.models.load_model(MODEL_PATH)
# with open(CLASS_PATH, "r") as f:
#     class_names = json.load(f)

# print("Loaded classes:", class_names)

# # Step 4: Prepare validation dataset
# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     DATA_DIR,
#     validation_split=0.2,
#     subset="validation",
#     seed=42,
#     image_size=(224, 224),
#     batch_size=32,
#     shuffle=False
# )

# # Step 5: Get predictions and true labels for validation set
# y_true, y_pred = [], []
# for images, labels in val_ds:
#     preds = model.predict(images, verbose=0)
#     y_true.extend(labels.numpy())
#     y_pred.extend(np.argmax(preds, axis=1))

# # Step 6: Compute confusion matrix and classification report
# cm = confusion_matrix(y_true, y_pred)
# print("\nConfusion Matrix:")
# print(cm)

# print("\nClassification Report:")
# print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# # Step 7: Visualize confusion matrix heatmap
# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#             xticklabels=class_names, yticklabels=class_names)
# plt.xlabel("Predicted")
# plt.ylabel("True")
# plt.title("Confusion Matrix")
# plt.show()
import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import json
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

# ----------- CONFIG -----------
DATA_DIR = "archive(4)"      # Original data folder
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINE = 5
UNFREEZE_LAYERS = 50
OUT_DIR = Path("artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUT_DIR / "sugarcane_disease_model.keras"
CLASS_PATH = OUT_DIR / "class.json"

# ----------- STEP 1: DATASET INSPECTION -----------

# Check class counts before balancing
print("Class counts before balancing:")
class_counts = {}
for cls in os.listdir(DATA_DIR):
    cls_folder = os.path.join(DATA_DIR, cls)
    if os.path.isdir(cls_folder):
        class_counts[cls] = len(os.listdir(cls_folder))
        print(f"{cls}: {class_counts[cls]}")

# Visualize sample images per class
def show_samples(data_dir, classes, samples_per_class=3):
    plt.figure(figsize=(12, 6))
    for i, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        imgs = os.listdir(cls_dir)[:samples_per_class]
        for j, img_name in enumerate(imgs):
            img_path = os.path.join(cls_dir, img_name)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.subplot(len(classes), samples_per_class, i*samples_per_class+j+1)
            plt.imshow(img)
            plt.title(cls)
            plt.axis('off')
    plt.tight_layout()
    plt.show()

show_samples(DATA_DIR, list(class_counts.keys()))

# ----------- STEP 2: OPTIONAL - BALANCE DATASET -----------

def balance_dataset(data_dir, target_dir="balanced_dataset"):
    os.makedirs(target_dir, exist_ok=True)
    datagen = ImageDataGenerator(
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3]
    )
    class_counts = {cls: len(os.listdir(os.path.join(data_dir, cls))) for cls in os.listdir(data_dir)}
    print("Class counts before balancing:", class_counts)
    max_count = max(class_counts.values())
    for cls, count in class_counts.items():
        cls_dir = os.path.join(data_dir, cls)
        out_dir = os.path.join(target_dir, cls)
        os.makedirs(out_dir, exist_ok=True)
        import shutil
        for file in os.listdir(cls_dir):
            shutil.copy(os.path.join(cls_dir, file), os.path.join(out_dir, file))
        images = os.listdir(cls_dir)
        while len(os.listdir(out_dir)) < max_count:
            img_path = os.path.join(cls_dir, random.choice(images))
            img = load_img(img_path, target_size=(224,224))
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape)
            for batch in datagen.flow(x, batch_size=1, save_to_dir=out_dir, save_prefix="aug", save_format="jpg"):
                if len(os.listdir(out_dir)) >= max_count:
                    break
    new_counts = {cls: len(os.listdir(os.path.join(target_dir, cls))) for cls in os.listdir(target_dir)}
    print("✅ Class counts after balancing:", new_counts)
    return target_dir

# Uncomment and run once if unbalanced!
# DATA_DIR = balance_dataset(DATA_DIR)

# ----------- STEP 3: LOAD DATASETS -----------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
class_names = train_ds.class_names
print("Classes found by tf.data:", class_names)
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# ----------- STEP 4: MODEL BUILDING -----------
base_model = tf.keras.applications.ResNet152V2(
    include_top=False,
    input_shape=IMG_SIZE + (3,),
    weights="imagenet"
)
base_model.trainable = False
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
])
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = tf.keras.applications.resnet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# ----------- STEP 5: TRAINING HEAD -----------
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD)

# ----------- STEP 6: FINE-TUNING -----------
base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
history_fine = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE)

# ----------- STEP 7: SAVE MODEL AND CLASS NAMES -----------
model.save(MODEL_PATH)
with open(CLASS_PATH, "w") as f:
    json.dump(class_names, f)
print(f"✅ Saved model to {MODEL_PATH}")
print(f"✅ Saved classes to {CLASS_PATH}")

# ----------- STEP 8: CONFUSION MATRIX & REPORT -----------
y_true, y_pred = [], []
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
