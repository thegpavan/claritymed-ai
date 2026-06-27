"""
gradcam.py
Generates a Grad-CAM heatmap for a given CNN model and image.
Returns a base64-encoded PNG overlay for the frontend.
"""

import io, base64, logging
import numpy as np

logger = logging.getLogger(__name__)


def generate_gradcam(model, img_bytes: bytes, class_idx: int) -> str | None:
    """
    Produce a Grad-CAM heatmap overlaid on the original image.
    Returns a base64-encoded PNG data URL, or None on failure.
    """
    try:
        import tensorflow as tf
        from PIL import Image

        # ── 1. Pre-process image ──
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_resized = img.resize((224, 224), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        tensor = np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)

        # ── 2. Find last conv layer ──
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer
                break

        if last_conv is None:
            logger.warning("Grad-CAM: no Conv2D layer found in model")
            return None

        # ── 3. Build gradient model ──
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[last_conv.output, model.output]
        )

        with tf.GradientTape() as tape:
            inputs = tf.cast(tensor, tf.float32)
            conv_out, predictions = grad_model(inputs)
            loss = predictions[:, class_idx]

        grads = tape.gradient(loss, conv_out)          # (1, H, W, C)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)

        # ── 4. Build heatmap ──
        conv_out_val = conv_out[0].numpy()              # (H, W, C)
        pooled_val   = pooled_grads.numpy()             # (C,)

        for i in range(pooled_val.shape[0]):
            conv_out_val[:, :, i] *= pooled_val[i]

        heatmap = np.mean(conv_out_val, axis=-1)       # (H, W)
        heatmap = np.maximum(heatmap, 0)

        # Normalize
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        # ── 5. Resize to original image size & colorize ──
        import cv2
        hm_uint8 = np.uint8(255 * heatmap)
        hm_resized = cv2.resize(hm_uint8, (img_resized.width, img_resized.height))
        hm_color = cv2.applyColorMap(hm_resized, cv2.COLORMAP_JET)  # BGR

        # Convert original to BGR for blending
        orig_bgr = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)

        # Overlay: 55% original + 45% heatmap
        overlay = cv2.addWeighted(orig_bgr, 0.55, hm_color, 0.45, 0)

        # ── 6. Encode as base64 PNG ──
        _, buf = cv2.imencode('.png', overlay)
        b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
        return f"data:image/png;base64,{b64}"

    except ImportError as e:
        logger.warning(f"Grad-CAM skipped — missing dependency: {e}")
        return None
    except Exception as e:
        logger.warning(f"Grad-CAM generation failed: {e}")
        return None


def generate_gradcam_for_module(module: str, img_bytes: bytes) -> str | None:
    """
    Convenience wrapper — loads the cached model and calls generate_gradcam.
    Returns base64 data URL or None.
    """
    try:
        from modules.cnn_predictor import _model_cache, _class_cache, _load_model, preprocess_image
        import tensorflow as tf

        model = _load_model(module)
        if model is None:
            return None

        # Get the predicted class index (top-1)
        tensor = preprocess_image(img_bytes)
        preds = model.predict(tensor, verbose=0)[0]
        class_idx = int(np.argmax(preds))

        return generate_gradcam(model, img_bytes, class_idx)

    except Exception as e:
        logger.warning(f"Grad-CAM wrapper failed: {e}")
        return None
