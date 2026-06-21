# ============================================
# AI MODEL
# This file builds and trains the CNN model
# ============================================

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, 
                              roc_auc_score,
                              confusion_matrix)
import os


def build_simple_model(input_shape=3):
    """
    Simple model for Kaggle tabular data
    Uses: period, depth, duration as features
    """
    model = models.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc')]
    )
    
    return model


def build_cnn_model(input_length=2001):
    """
    Advanced CNN model for raw light curve data
    Uses actual brightness time series as input
    """
    inputs = layers.Input(shape=(input_length, 1))
    
    # LOCAL VIEW — zoomed in on transit shape
    local = layers.Conv1D(16, 5, 
                          activation='relu',
                          padding='same')(inputs)
    local = layers.MaxPooling1D(2)(local)
    local = layers.Conv1D(32, 5,
                          activation='relu',
                          padding='same')(local)
    local = layers.MaxPooling1D(2)(local)
    local = layers.Conv1D(64, 5,
                          activation='relu',
                          padding='same')(local)
    local = layers.MaxPooling1D(2)(local)
    local = layers.GlobalAvgPool1D()(local)
    
    # GLOBAL VIEW — full light curve pattern
    glob = layers.Conv1D(16, 5,
                         activation='relu',
                         padding='same')(inputs)
    glob = layers.MaxPooling1D(7)(glob)
    glob = layers.Conv1D(32, 5,
                         activation='relu',
                         padding='same')(glob)
    glob = layers.MaxPooling1D(7)(glob)
    glob = layers.GlobalAvgPool1D()(glob)
    
    # COMBINE both views
    combined = layers.Concatenate()([local, glob])
    
    # Decision layers
    x = layers.Dense(256, activation='relu')(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    
    # Final output
    output = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, output)
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc')]
    )
    
    return model


def train_model(X, y, model_type='simple'):
    """
    Train the AI model
    Returns: trained model and training history
    """
    print("\n=== TRAINING AI MODEL ===")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )
    
    print(f"Training samples  : {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples      : {len(X_test)}")
    
    # Build model
    if model_type == 'simple':
        model = build_simple_model(X.shape[1])
    else:
        model = build_cnn_model()
    
    model.summary()
    
    # Callbacks
    callbacks = [
        # Stop if no improvement
        tf.keras.callbacks.EarlyStopping(
            patience=10,
            restore_best_weights=True
        ),
        # Save best model
        tf.keras.callbacks.ModelCheckpoint(
            'models/best_model.h5',
            save_best_only=True
        ),
        # Reduce learning rate if stuck
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=5,
            factor=0.5
        )
    ]
    
    # Train
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        class_weight={0: 1, 1: 5},  # planets are rare!
        verbose=1
    )
    
    # Evaluate on test set
    print("\n=== MODEL EVALUATION ===")
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    y_prob = model.predict(X_test)
    
    print(classification_report(
        y_test, y_pred,
        target_names=['No Planet', 'Planet']
    ))
    print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    
    return model, history, X_test, y_test


def get_confidence(model, features, n_iterations=100):
    """
    Get confidence score with uncertainty
    using Monte Carlo Dropout method
    Run model multiple times to get uncertainty range
    """
    predictions = []
    
    for _ in range(n_iterations):
        pred = model.predict(
                 features.reshape(1, -1),
                 verbose=0
               )[0][0]
        predictions.append(pred)
    
    mean_confidence = np.mean(predictions) * 100
    uncertainty = np.std(predictions) * 100
    
    return mean_confidence, uncertainty


def save_model(model, path='models/exoplanet_model.h5'):
    """Save the trained model"""
    os.makedirs('models', exist_ok=True)
    model.save(path)
    print(f"Model saved to {path}")


def load_model(path='models/exoplanet_model.h5'):
    """Load a saved model"""
    model = tf.keras.models.load_model(path)
    print(f"Model loaded from {path}")
    return model