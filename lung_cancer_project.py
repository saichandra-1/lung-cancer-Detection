"""
Lung Cancer Classification using EfficientNetB0 + Uncertainty-Aware Attention
Complete implementation with business & data analytics enhancements
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import cv2
import os
from pathlib import Path
import json
from datetime import datetime

CONFIG = {
    'IMG_SIZE': 224,
    'BATCH_SIZE': 32,
    'EPOCHS': 5,
    'LEARNING_RATE': 1e-4,
    'MIXUP_ALPHA': 0.2,
    'TRAIN_SPLIT': 0.70,
    'VAL_SPLIT': 0.15,
    'TEST_SPLIT': 0.15,
    'CLASSES': ['lung_aca', 'lung_scc', 'lung_n'],
    'NUM_CLASSES': 3,
    'DATASET_PATH': '/content/drive/MyDrive/LungColonDataset',
}

class MixupGenerator:
    def __init__(self, generator, alpha=0.2):
        self.generator = generator
        self.alpha = alpha

    def __call__(self):
        while True:
            x1, y1 = next(self.generator)
            x2, y2 = next(self.generator)
            lam = np.random.beta(self.alpha, self.alpha)
            x = lam * x1 + (1 - lam) * x2
            y = lam * y1 + (1 - lam) * y2
            yield x, y

class UncertaintyAttention(layers.Layer):
    def __init__(self, **kwargs):
        super(UncertaintyAttention, self).__init__(**kwargs)
        self.dense = layers.Dense(256, activation='relu')
        self.attention = layers.Dense(1, activation='softmax')

    def call(self, inputs):
        x = self.dense(inputs)
        attention_scores = self.attention(x)
        uncertainty = 1 - tf.reduce_mean(attention_scores)
        return inputs * attention_scores, uncertainty

    def get_config(self):
        return super().get_config()

def build_model(num_classes=3):
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3)
    )
    
    for layer in base_model.layers[:-10]:
        layer.trainable = False
    
    inputs = layers.Input(shape=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    attention_output, uncertainty = UncertaintyAttention()(x)
    
    x = layers.Dense(256, activation='relu')(attention_output)
    x = layers.Dropout(0.5)(x)
    classification_output = layers.Dense(num_classes, activation='softmax', name='classification')(x)
    
    model = models.Model(
        inputs=inputs,
        outputs=[classification_output, uncertainty]
    )
    
    return model

def create_data_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
        rotation_range=10,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        validation_split=0.15
    )
    
    train_gen = train_datagen.flow_from_directory(
        CONFIG['DATASET_PATH'],
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        subset='training',
        class_mode='categorical'
    )
    
    val_gen = train_datagen.flow_from_directory(
        CONFIG['DATASET_PATH'],
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        subset='validation',
        class_mode='categorical'
    )
    
    test_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
    )
    
    test_gen = test_datagen.flow_from_directory(
        CONFIG['DATASET_PATH'],
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        shuffle=False,
        class_mode='categorical'
    )
    
    return train_gen, val_gen, test_gen

def train_model(model, train_gen, val_gen):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG['LEARNING_RATE']),
        loss=['categorical_crossentropy', 'mse'],
        loss_weights=[1.0, 0.1],
        metrics=['accuracy']
    )
    
    callbacks = [
        ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-6),
        EarlyStopping(patience=3, restore_best_weights=True)
    ]
    
    mixup_gen = MixupGenerator(train_gen, alpha=CONFIG['MIXUP_ALPHA'])()
    
    history = model.fit(
        mixup_gen,
        steps_per_epoch=len(train_gen),
        validation_data=val_gen,
        epochs=CONFIG['EPOCHS'],
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def evaluate_model(model, test_gen, class_names):
    y_true = test_gen.classes
    y_pred_probs, uncertainties = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    accuracy = np.mean(y_pred == y_true)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    roc_auc_scores = {}
    for i, class_name in enumerate(class_names):
        roc_auc_scores[class_name] = roc_auc_score(y_true_bin[:, i], y_pred_probs[:, i])
    
    per_class_metrics = {}
    for i, class_name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        per_class_metrics[class_name] = {
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1': report[class_name]['f1-score']
        }
    
    uncertainty_stats = {
        'mean': float(np.mean(uncertainties)),
        'std': float(np.std(uncertainties)),
        'min': float(np.min(uncertainties)),
        'max': float(np.max(uncertainties))
    }
    
    results = {
        'accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'roc_auc_scores': roc_auc_scores,
        'per_class_metrics': per_class_metrics,
        'uncertainty_stats': uncertainty_stats,
        'y_true': y_true,
        'y_pred': y_pred,
        'y_pred_probs': y_pred_probs,
        'uncertainties': uncertainties
    }
    
    return results

def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def plot_roc_curves(y_true, y_pred_probs, class_names, save_path='roc_curves.png'):
    y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    
    plt.figure(figsize=(10, 8))
    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curves saved to {save_path}")

def plot_training_history(history, save_path='training_history.png'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid()
    
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training history saved to {save_path}")

def main():
    print("=" * 80)
    print("LUNG CANCER CLASSIFICATION - EfficientNetB0 + Uncertainty Attention")
    print("=" * 80)
    
    print("\n[1/6] Loading dataset...")
    train_gen, val_gen, test_gen = create_data_generators()
    class_names = list(train_gen.class_indices.keys())
    print(f"Classes: {class_names}")
    
    print("\n[2/6] Building model...")
    model = build_model(num_classes=CONFIG['NUM_CLASSES'])
    print(model.summary())
    
    print("\n[3/6] Training model...")
    history = train_model(model, train_gen, val_gen)
    
    print("\n[4/6] Evaluating model...")
    results = evaluate_model(model, test_gen, class_names)
    
    print(f"\nTest Accuracy: {results['accuracy']:.4f}")
    print(f"ROC-AUC Scores: {results['roc_auc_scores']}")
    
    print("\n[5/6] Generating visualizations...")
    plot_confusion_matrix(np.array(results['confusion_matrix']), class_names)
    plot_roc_curves(results['y_true'], results['y_pred_probs'], class_names)
    plot_training_history(history)
    
    print("\n[6/6] Saving results...")
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'config': CONFIG,
        'accuracy': results['accuracy'],
        'roc_auc_scores': results['roc_auc_scores']
    }
    
    with open('results_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Project completed! Results saved.")
    print("=" * 80)
    
    return model, results, history

if __name__ == "__main__":
    model, results, history = main()
