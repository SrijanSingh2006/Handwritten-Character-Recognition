import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Reduce MKL memory usage

import tensorflow as tf
from tensorflow.keras import layers, models
import tensorflow_datasets as tfds  # noqa: F401
import numpy as np

def load_and_preprocess_data():
    print("Loading EMNIST (byclass) Dataset - 80,000 samples...")
    ds_train, ds_test = tfds.load(
        'emnist/byclass',
        split=['train[:80000]', 'test[:15000]'],
        batch_size=-1,
        data_dir=r'D:\srijan\tensorflow_datasets'
    )
    X_train = ds_train['image'].numpy()
    y_train = ds_train['label'].numpy()
    X_test  = ds_test['image'].numpy()
    y_test  = ds_test['label'].numpy()

    print("Preprocessing data...")
    X_train = X_train / 255.0
    X_test  = X_test  / 255.0
    # EMNIST needs transposing
    X_train = np.transpose(X_train, (0, 2, 1, 3))
    X_test  = np.transpose(X_test,  (0, 2, 1, 3))
    return X_train, y_train, X_test, y_test

def build_model():
    print("Building efficient CNN for 62 classes...")
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(28,28,1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.3),

        # Head
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(62, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    print("=== Task 3: Handwritten Character Recognition ===")
    X_train, y_train, X_test, y_test = load_and_preprocess_data()

    model = build_model()
    model.summary()

    # Callbacks
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_accuracy', factor=0.5, patience=2, min_lr=1e-5, verbose=1
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=4, restore_best_weights=True, verbose=1
    )

    print("\n--- Training Model ---")
    model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=12,
        validation_data=(X_test, y_test),
        callbacks=[lr_scheduler, early_stop]
    )

    print("\n--- Evaluating Model ---")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    model.save('emnist_cnn_model.keras')
    print("Model saved as 'emnist_cnn_model.keras'")
    print("\nTask 3 Execution Completed.")

if __name__ == "__main__":
    main()
