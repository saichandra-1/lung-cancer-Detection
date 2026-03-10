"""
Inference Pipeline for Lung Cancer Detection Model
Production-ready prediction and visualization
"""

import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path
import json
from typing import Tuple, Dict
import matplotlib.pyplot as plt

# ============================================================================
# INFERENCE ENGINE
# ============================================================================

class LungCancerInferenceEngine:
    """Production inference pipeline"""
    
    def __init__(self, model_path: str, class_names: list = None):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to saved model
            class_names: List of class names
        """
        self.model = tf.keras.models.load_model(model_path, custom_objects={
            'UncertaintyAttention': self._get_uncertainty_attention()
        })
        self.class_names = class_names or ['lung_aca', 'lung_scc', 'lung_n']
        self.img_size = 224
    
    @staticmethod
    def _get_uncertainty_attention():
        """Get custom layer for loading"""
        from tensorflow.keras import layers
        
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
        
        return UncertaintyAttention
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Load and preprocess image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = tf.keras.applications.efficientnet.preprocess_input(img)
        return np.expand_dims(img, axis=0)
    
    def predict(self, image_path: str) -> Dict:
        """
        Make prediction on single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with predictions and uncertainty
        """
        img_array = self.preprocess_image(image_path)
        
        # Get predictions
        predictions, uncertainty = self.model.predict(img_array, verbose=0)
        
        # Extract results
        pred_class_idx = np.argmax(predictions[0])
        pred_class = self.class_names[pred_class_idx]
        confidence = float(predictions[0][pred_class_idx])
        uncertainty_score = float(uncertainty[0][0])
        
        # All class probabilities
        class_probs = {
            self.class_names[i]: float(predictions[0][i])
            for i in range(len(self.class_names))
        }
        
        return {
            'predicted_class': pred_class,
            'confidence': confidence,
            'uncertainty': uncertainty_score,
            'class_probabilities': class_probs,
            'all_predictions': predictions[0].tolist(),
            'risk_level': self._assess_risk(confidence, uncertainty_score)
        }
    
    @staticmethod
    def _assess_risk(confidence: float, uncertainty: float) -> str:
        """
        Assess clinical risk level
        
        Args:
            confidence: Model confidence (0-1)
            uncertainty: Model uncertainty (0-1)
            
        Returns:
            Risk level: 'LOW', 'MEDIUM', 'HIGH'
        """
        if confidence > 0.95 and uncertainty < 0.05:
            return 'LOW'
        elif confidence > 0.85 and uncertainty < 0.10:
            return 'MEDIUM'
        else:
            return 'HIGH'
    
    def batch_predict(self, image_dir: str) -> list:
        """
        Predict on batch of images
        
        Args:
            image_dir: Directory containing images
            
        Returns:
            List of predictions
        """
        results = []
        image_paths = list(Path(image_dir).glob('*.jpg')) + list(Path(image_dir).glob('*.png'))
        
        for img_path in image_paths:
            try:
                pred = self.predict(str(img_path))
                pred['image_path'] = str(img_path)
                results.append(pred)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        return results

# ============================================================================
# GRAD-CAM VISUALIZATION
# ============================================================================

class GradCAMVisualizer:
    """Grad-CAM visualization for model interpretability"""
    
    def __init__(self, model: tf.keras.Model, last_conv_layer_name: str = 'block7a_project_conv'):
        """
        Initialize Grad-CAM visualizer
        
        Args:
            model: Keras model
            last_conv_layer_name: Name of last convolutional layer
        """
        self.model = model
        self.last_conv_layer_name = last_conv_layer_name
    
    def generate_heatmap(self, img_array: np.ndarray) -> np.ndarray:
        """
        Generate Grad-CAM heatmap
        
        Args:
            img_array: Input image array (1, 224, 224, 3)
            
        Returns:
            Heatmap array (224, 224)
        """
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(self.last_conv_layer_name).output, self.model.outputs[0]]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            class_channel = tf.argmax(predictions[0])
            class_channel = tf.cast(class_channel, tf.int32)
        
        grads = tape.gradient(predictions[:, class_channel], conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def visualize(self, image_path: str, output_path: str = 'gradcam_output.png'):
        """
        Generate and save Grad-CAM visualization
        
        Args:
            image_path: Path to input image
            output_path: Path to save visualization
        """
        # Load and preprocess image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_array = tf.keras.applications.efficientnet.preprocess_input(
            np.expand_dims(img_resized, axis=0)
        )
        
        # Generate heatmap
        heatmap = self.generate_heatmap(img_array)
        
        # Resize heatmap to original image size
        heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Overlay on original image
        superimposed = cv2.addWeighted(img_rgb, 0.6, 
                                       cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB), 0.4, 0)
        
        # Save
        cv2.imwrite(output_path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))
        print(f"Grad-CAM visualization saved to {output_path}")
        
        return superimposed

# ============================================================================
# REPORT GENERATION
# ============================================================================

class PredictionReportGenerator:
    """Generate clinical prediction reports"""
    
    @staticmethod
    def generate_report(prediction: Dict, image_path: str, output_path: str = 'report.json'):
        """
        Generate prediction report
        
        Args:
            prediction: Prediction dictionary from inference engine
            image_path: Path to analyzed image
            output_path: Path to save report
        """
        report = {
            'timestamp': str(pd.Timestamp.now()),
            'image_path': image_path,
            'prediction': {
                'class': prediction['predicted_class'],
                'confidence': f"{prediction['confidence']:.4f}",
                'uncertainty': f"{prediction['uncertainty']:.4f}",
                'risk_level': prediction['risk_level']
            },
            'class_probabilities': {
                k: f"{v:.4f}" for k, v in prediction['class_probabilities'].items()
            },
            'clinical_interpretation': PredictionReportGenerator._get_interpretation(prediction),
            'recommendations': PredictionReportGenerator._get_recommendations(prediction)
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report saved to {output_path}")
        return report
    
    @staticmethod
    def _get_interpretation(prediction: Dict) -> str:
        """Get clinical interpretation"""
        class_name = prediction['predicted_class']
        confidence = prediction['confidence']
        
        interpretations = {
            'lung_aca': 'Adenocarcinoma detected',
            'lung_scc': 'Squamous Cell Carcinoma detected',
            'lung_n': 'Normal tissue'
        }
        
        base = interpretations.get(class_name, 'Unknown')
        confidence_text = 'High' if confidence > 0.95 else 'Moderate' if confidence > 0.85 else 'Low'
        
        return f"{base} with {confidence_text} confidence ({confidence:.2%})"
    
    @staticmethod
    def _get_recommendations(prediction: Dict) -> list:
        """Get clinical recommendations"""
        risk_level = prediction['risk_level']
        class_name = prediction['predicted_class']
        
        recommendations = []
        
        if class_name in ['lung_aca', 'lung_scc']:
            if risk_level == 'HIGH':
                recommendations.append('Urgent pathologist review recommended')
                recommendations.append('Consider additional diagnostic imaging')
            elif risk_level == 'MEDIUM':
                recommendations.append('Pathologist review recommended')
                recommendations.append('Monitor for confirmation')
            else:
                recommendations.append('Standard review process')
        else:
            recommendations.append('Normal tissue - routine follow-up')
        
        recommendations.append('Use Grad-CAM visualization for diagnostic support')
        
        return recommendations

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def example_inference():
    """Example inference pipeline"""
    
    # Initialize engine
    engine = LungCancerInferenceEngine(
        model_path='lung_cancer_model.h5',
        class_names=['lung_aca', 'lung_scc', 'lung_n']
    )
    
    # Single image prediction
    result = engine.predict('sample_image.jpg')
    print("Prediction Result:")
    print(json.dumps(result, indent=2))
    
    # Batch prediction
    batch_results = engine.batch_predict('test_images/')
    print(f"\nProcessed {len(batch_results)} images")
    
    # Grad-CAM visualization
    visualizer = GradCAMVisualizer(engine.model)
    visualizer.visualize('sample_image.jpg', 'gradcam_output.png')
    
    # Generate report
    report = PredictionReportGenerator.generate_report(result, 'sample_image.jpg')
    print("\nGenerated Report:")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    print("Lung Cancer Detection - Inference Pipeline")
    print("=" * 60)
    print("\nUsage:")
    print("  engine = LungCancerInferenceEngine('model_path')")
    print("  result = engine.predict('image_path')")
    print("  visualizer = GradCAMVisualizer(engine.model)")
    print("  visualizer.visualize('image_path')")
