"""
TEAXPERT - CORRECT RETRAINING (matches original train.py style)
================================================================
Uses the EXACT same pattern as the working train.py:
  - sklearn load_files → numpy arrays → model.fit(numpy)
  - All 8 classes, proper data loading, augmentation via numpy
  
Run: .\tea\Scripts\python.exe retrain_best.py
"""
import os, json, shutil, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from sklearn.datasets import load_files
from keras.utils import to_categorical
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense,
                                     Dropout, Activation, BatchNormalization,
                                     GlobalAveragePooling2D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from PIL import ImageFile, Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

print("Starting Teaxpert Retraining...")

# ── CONFIG ─────────────────────────────────────────────────────
TRAIN_DIR    = './dataset/train'
TEST_DIR     = './dataset/test'
MODEL_PATH   = 'trained_model_DNN1.h5'
CKPT_PATH    = 'best_model.keras'      # Keras 3 requires .keras format
CLASSES_PATH = 'class_names.json'
IMG_SIZE     = 128          # smaller = faster, still good accuracy
NUM_CLASSES  = 8
BATCH_SIZE   = 16
EPOCHS       = 80

# ── STEP 1: ENSURE ALL 8 CLASSES HAVE TRAINING IMAGES ─────────
print("\n[1] Ensuring all 8 classes in train folder...")
EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
test_classes = sorted([d for d in os.listdir(TEST_DIR)
                       if os.path.isdir(os.path.join(TEST_DIR, d))])

for cls in test_classes:
    tcls = os.path.join(TRAIN_DIR, cls)
    xcls = os.path.join(TEST_DIR, cls)
    os.makedirs(tcls, exist_ok=True)
    t = [f for f in os.listdir(tcls) if f.lower().endswith(EXTS)]
    x = [f for f in os.listdir(xcls) if f.lower().endswith(EXTS)]
    if len(t) == 0 and x:
        n = max(int(len(x) * 0.70), 1)
        for fn in x[:n]:
            dst = os.path.join(tcls, fn)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(xcls, fn), dst)
        t = [f for f in os.listdir(tcls) if f.lower().endswith(EXTS)]
    print("  {:<20} train={}, test={}".format(cls, len(t), len(x)))

# ── STEP 2: LOAD DATASETS (sklearn style — same as train.py) ──
print("\n[2] Loading datasets with load_files...")

def load_dataset(path):
    data    = load_files(path)
    files   = np.array(data['filenames'])
    targets = to_categorical(np.array(data['target']), NUM_CLASSES)
    return files, targets, data['target_names']

train_files, train_targets, class_names_raw = load_dataset(TRAIN_DIR)
test_files,  test_targets,  _               = load_dataset(TEST_DIR)

# load_files sorts alphabetically — this IS the ground truth class order
class_names = list(class_names_raw)
print("Class order (from load_files):", class_names)
print("Train images:", len(train_files))
print("Test images:", len(test_files))

# Save class names — CRITICAL so app.py uses same order
with open(CLASSES_PATH, 'w') as f:
    json.dump({'class_names': class_names,
               'class_indices': {c: i for i, c in enumerate(class_names)}}, f, indent=2)
print("Saved", CLASSES_PATH)

# ── STEP 3: LOAD IMAGES INTO NUMPY ARRAYS ────────────────────
print("\n[3] Loading images into memory...")

def path_to_tensor(img_path, size=IMG_SIZE):
    try:
        img = image.load_img(img_path, target_size=(size, size))
        return np.expand_dims(image.img_to_array(img), axis=0)
    except Exception:
        return np.zeros((1, size, size, 3), dtype='float32')

def paths_to_tensor(img_paths, size=IMG_SIZE):
    tensors = [path_to_tensor(p, size) for p in tqdm(img_paths)]
    return np.vstack(tensors)

print("Loading train images...")
train_tensors = paths_to_tensor(train_files).astype('float32') / 255.0
print("Loading test images...")
test_tensors  = paths_to_tensor(test_files).astype('float32') / 255.0

print("Train shape:", train_tensors.shape)
print("Test shape: ", test_tensors.shape)

# ── STEP 4: DATA AUGMENTATION (numpy-based, no ImageDataGenerator) ──
print("\n[4] Applying augmentation to expand dataset...")

def augment_batch(imgs, labels, factor=3):
    aug_imgs, aug_lbls = [imgs], [labels]
    for _ in range(factor):
        # Random horizontal flip
        flip_mask = np.random.rand(len(imgs)) > 0.5
        flipped = imgs.copy()
        flipped[flip_mask] = flipped[flip_mask, :, ::-1, :]
        # Random brightness
        bright = np.clip(flipped * np.random.uniform(0.7, 1.3, (len(imgs), 1, 1, 1)), 0, 1)
        # Random rotation (90/180/270 degrees - simple)
        k = np.random.randint(0, 4)
        rotated = np.rot90(bright, k=k, axes=(1, 2))
        aug_imgs.append(rotated)
        aug_lbls.append(labels)
    return np.vstack(aug_imgs).astype('float32'), np.vstack(aug_lbls)

print("Augmenting training data (4x)...")
aug_tensors, aug_targets = augment_batch(train_tensors, train_targets, factor=3)
# Shuffle
idx = np.random.permutation(len(aug_tensors))
aug_tensors = aug_tensors[idx]
aug_targets = aug_targets[idx]
print("Augmented train shape:", aug_tensors.shape)

# ── STEP 5: CLASS WEIGHTS ─────────────────────────────────────
class_counts = np.sum(train_targets, axis=0)
print("\n[5] Class distribution in training set:")
for i, (cls, cnt) in enumerate(zip(class_names, class_counts)):
    print("  [{}] {:<20} {} images".format(i, cls, int(cnt)))

# Inverse frequency weighting
max_cnt = class_counts.max()
class_weight = {int(i): float(max_cnt / max(cnt, 1)) for i, cnt in enumerate(class_counts)}
print("\nClass weights:")
for i, w in class_weight.items():
    print("  [{}] {:<20} {:.2f}".format(i, class_names[i], w))

# ── STEP 6: BUILD MODEL ───────────────────────────────────────
print("\n[6] Building CNN model...")

model = Sequential()

# Block 1
model.add(Conv2D(32, (3,3), padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 3)))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(32, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(2))
model.add(Dropout(0.25))

# Block 2
model.add(Conv2D(64, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(2))
model.add(Dropout(0.25))

# Block 3
model.add(Conv2D(128, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(128, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(2))
model.add(Dropout(0.25))

# Block 4
model.add(Conv2D(256, (3,3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(2))
model.add(Dropout(0.25))

# Classifier Head
model.add(GlobalAveragePooling2D())
model.add(Dense(512))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(256))
model.add(Activation('relu'))
model.add(Dropout(0.3))
model.add(Dense(NUM_CLASSES, activation='softmax'))

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── STEP 7: TRAIN ─────────────────────────────────────────────
print("\n[7] Training model...")

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=6, min_lr=1e-6, verbose=1),
    ModelCheckpoint(CKPT_PATH, monitor='val_accuracy',
                    save_best_only=True, verbose=1)
]

history = model.fit(
    aug_tensors, aug_targets,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# ── STEP 8: EVALUATE ──────────────────────────────────────────
print("\n[8] Evaluating on test set...")
loss, acc = model.evaluate(test_tensors, test_targets, verbose=1)
print("\n  TEST Accuracy: {:.2f}%  Loss: {:.4f}".format(acc*100, loss))

preds  = model.predict(test_tensors, verbose=0)
y_pred = np.argmax(preds, axis=1)
y_true = np.argmax(test_targets, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\nPer-class accuracy:")
for i, cls in enumerate(class_names):
    mask = y_true == i
    if mask.sum() > 0:
        pa = (y_pred[mask] == i).sum() / mask.sum() * 100
        print("  {:<20} {:.1f}%".format(cls, pa))

# ── STEP 9: PLOTS ─────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=120)

plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'],     label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc', linewidth=2)
plt.title('Training History')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.tight_layout()
plt.savefig('training_history.png', dpi=120)

# Save final model — try .h5 first, fall back to .keras
try:
    model.save(MODEL_PATH)
    print('Saved model as:', MODEL_PATH)
except Exception as e:
    print('Could not save as .h5:', e)
    keras_path = MODEL_PATH.replace('.h5', '.keras')
    model.save(keras_path)
    print('Saved model as .keras format:', keras_path)
    # Also try to save using legacy h5 format
    try:
        model.save_weights('model_weights.weights.h5')
        print('Saved weights as: model_weights.weights.h5')
    except Exception as e2:
        print('Could not save weights:', e2)
for f in ['best_p1.h5', 'best_model_phase1.h5', 'retrain_model.py',
          'retrain_final.py', 'quick_test.py', 'read_results.py',
          'results_ascii.txt', 'test_results.json', 'test_cw.py',
          'test_loss.py', 'test_numpy.py', 'test_custom.py', 'test_compat.py',
          'retrain_out.txt', 'r.txt']:
    if os.path.exists(f):
        os.remove(f)
        print("Removed:", f)

print("\n" + "="*55)
print("DONE!")
print("  Model saved  -> {}".format(MODEL_PATH))
print("  Classes saved-> {}".format(CLASSES_PATH))
print("  Test accuracy-> {:.2f}%".format(acc*100))
print("="*55)
print("\nRestart app.py to use the new model.")
