"""
Flower Classification with CNN
Dataset: TensorFlow Flowers (RGB: 224x224)
"""

# import libraries
from tensorflow_datasets import load
from tensorflow.data import AUTOTUNE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import tensorflow as tf
import matplotlib.pyplot as plt

# ========================================
# KONFIGURASYON
# ========================================
IMG_SIZE = (180, 180)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
MODEL_PATH = "best_model.h5"

# ========================================
# VERI YUKLEME VE HAZIRLAMA
# ========================================

def load_dataset():
    """Veri setini yukle ve hazirla"""
    (ds_train, ds_val), ds_info = load(
        "tf_flowers",
        split=["train[:80%]", "train[80%:]"],
        as_supervised=True,
        with_info=True
    )
    
    print(ds_info.features)
    print("Number of classes:", ds_info.features['label'].num_classes)
    
    return ds_train, ds_val, ds_info

def visualize_samples(dataset, num_samples=3):
    """Veri setinden ornek resimleri gorsellestir"""
    fig = plt.figure(figsize=(10, 5))
    for i, (image, label) in enumerate(dataset.take(num_samples)):
        ax = fig.add_subplot(1, num_samples, i+1)
        ax.imshow(image.numpy().astype("uint8"))
        ax.set_title(f"Etiket: {label.numpy()}")
        ax.axis("off")
    
    plt.tight_layout()
    plt.show()

# ========================================
# VERI ON ISLEME
# ========================================

def preprocess_train(image, label):
    """Egitim verisi icin on isleme ve data augmentation"""
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.2)
    image = tf.image.random_crop(image, size=(160, 160, 3))
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def preprocess_val(image, label):
    """Validasyon verisi icin on isleme"""
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def prepare_datasets(ds_train, ds_val):
    """Veri setlerini egitim icin hazirla"""
    ds_train = (ds_train
        .map(preprocess_train, num_parallel_calls=AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )
    
    ds_val = (ds_val
        .map(preprocess_val, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )
    
    return ds_train, ds_val

# ========================================
# MODEL OLUSTURMA
# ========================================

def create_model(num_classes):
    """CNN modelini olustur"""
    model = Sequential([
        # Feature extraction katmanlari
        Conv2D(32, (3, 3), activation="relu", input_shape=(*IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        
        # Classification katmanlari
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax")
    ])
    
    return model

def get_callbacks():
    """Model egitimi icin callback'leri olustur"""
    return [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, verbose=1, min_lr=1e-9),
        ModelCheckpoint(MODEL_PATH, save_best_only=True)
    ]

def compile_model(model):
    """Modeli derle"""
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(model.summary())
    return model

def train_model(model, ds_train, ds_val, callbacks):
    """Modeli egit"""
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    return history

# ========================================
# GORSELLESTIRME
# ========================================

def plot_training_history(history):
    """Egitim sonuclarini gorsellestir"""
    plt.figure(figsize=(12, 5))
    
    # Dogruluk grafigi
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Egitim Dogrulugu")
    plt.plot(history.history["val_accuracy"], label="Validasyon Dogrulugu")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy")
    plt.legend()
    
    # Loss grafigi
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Egitim Kaybi")
    plt.plot(history.history["val_loss"], label="Validasyon Kaybi")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Model Loss")
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# ========================================
# MAIN
# ========================================

if __name__ == "__main__":
    # Veri setini yukle
    ds_train, ds_val, ds_info = load_dataset()
    
    # Ornek resimleri gorsellestir
    visualize_samples(ds_train)
    
    # Veri setlerini hazirla
    ds_train, ds_val = prepare_datasets(ds_train, ds_val)
    
    # Modeli olustur ve derle
    num_classes = ds_info.features["label"].num_classes
    model = create_model(num_classes)
    model = compile_model(model)
    
    # Callback'leri olustur
    callbacks = get_callbacks()
    
    # Modeli egit
    history = train_model(model, ds_train, ds_val, callbacks)
    
    # Sonuclari gorsellestir
    plot_training_history(history)