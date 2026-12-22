import tensorflow as tf
import numpy as np
# Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)
# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Images normalized successfully")
# Build CNN Model
cnn_model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
# Train CNN Model
cnn_history = cnn_model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.2,
    batch_size=64
)
# Evaluate CNN Model
cnn_loss, cnn_accuracy = cnn_model.evaluate(x_test, y_test)

print("CNN Test Accuracy:", cnn_accuracy)
# Prepare datasets for EfficientNet
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_ds = train_ds.shuffle(10000).batch(32)

train_ds = train_ds.map(
    lambda images, labels: (
        tf.image.resize(images * 255.0, (224, 224)),
        labels
    )
).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
test_ds = test_ds.batch(32)

test_ds = test_ds.map(
    lambda images, labels: (
        tf.image.resize(images * 255.0, (224, 224)),
        labels
    )
).prefetch(tf.data.AUTOTUNE)
# Load Pretrained EfficientNetB0
base_model = tf.keras.applications.EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False
# Build EfficientNet Model
inputs = tf.keras.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(10, activation='softmax')(x)

efficientnet_model = tf.keras.Model(inputs, outputs)

efficientnet_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
# Train EfficientNet Model
efficientnet_history = efficientnet_model.fit(
    train_ds,
    epochs=3,
    validation_data=test_ds
)
# Evaluate EfficientNet Model
eff_loss, eff_accuracy = efficientnet_model.evaluate(test_ds)

print("EfficientNet Test Accuracy:", eff_accuracy)
# Compare Both Models
print("\n===== Model Comparison =====")

print("CNN Accuracy:", cnn_accuracy)
print("EfficientNet Accuracy:", eff_accuracy)

if eff_accuracy > cnn_accuracy:
    print("EfficientNet performed better!")
elif cnn_accuracy > eff_accuracy:
    print("CNN performed better!")
else:
    print("Both models have the same accuracy.")