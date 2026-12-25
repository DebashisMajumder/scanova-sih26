"""
DS-CNN (Depthwise-Separable CNN) for Keyword Spotting — "M" (medium) preset.

Based on: Zhang, Suda, Lai, Chandra — "Hello Edge: Keyword Spotting on
Microcontrollers" (arXiv:1711.07128).

All tunable knobs are listed as constants at the top — change these directly
rather than editing the architecture code below.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


# ============================================================
# CONFIG — customize here
# ============================================================
INPUT_SHAPE = (120, 32, 1)      # (time_frames, n_mels, channels) — must match your preprocessing output
NUM_CLASSES = 3                  # e.g. [keyword, unknown, silence]

WIDTH_MULTIPLIER = 1.0           # scales filter count per layer. Lower = smaller/faster, higher = more capacity
NUM_DS_BLOCKS = 4                # number of depthwise-separable blocks (depth)

STEM_FILTERS = 12                 # filters in the first standard conv layer
STEM_KERNEL = (10, 4)            # kernel size (time, freq) for the first conv layer
STEM_STRIDES = (2, 2)            # downsampling stride for the first conv layer

DS_BLOCK_KERNEL = (2, 2)         # kernel size for each depthwise conv
DS_BLOCK_FILTERS = [24, 32, 32]  # pointwise output filters, one entry per block
                                  # (list length should be >= NUM_DS_BLOCKS; extra entries are ignored)

DROPOUT_RATE = 0.25               # regularization before the final classifier
# ============================================================


def _scale(n, width_multiplier):
    """Scale a channel count by width_multiplier, keeping it a sane minimum."""
    return max(4, int(n * width_multiplier))


def _ds_block(x, filters, kernel_size, strides, name_prefix):
    """One depthwise-separable block: depthwise conv -> pointwise (1x1) conv."""
    x = layers.DepthwiseConv2D(kernel_size=kernel_size, strides=strides, padding='same',
                                use_bias=False, name=f'{name_prefix}_dwconv')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_dwbn')(x)
    x = layers.ReLU(name=f'{name_prefix}_dwrelu')(x)

    x = layers.Conv2D(filters, kernel_size=(1, 1), padding='same',
                       use_bias=False, name=f'{name_prefix}_pwconv')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_pwbn')(x)
    x = layers.ReLU(name=f'{name_prefix}_pwrelu')(x)
    return x


def build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES,
                 width_multiplier=WIDTH_MULTIPLIER, num_ds_blocks=NUM_DS_BLOCKS):
    """Build the DS-CNN-M model. Call with defaults, or override any argument."""
    inputs = layers.Input(shape=input_shape)

    # --- Stem: one standard Conv2D (not depthwise-separable) ---
    x = layers.Conv2D(_scale(STEM_FILTERS, width_multiplier), kernel_size=STEM_KERNEL,
                       strides=STEM_STRIDES, padding='same', use_bias=False, name='conv_stem',)(inputs)
    x = layers.BatchNormalization(name='bn_stem')(x)
    x = layers.ReLU(name='relu_stem')(x)

    # --- Depthwise-separable blocks ---
    for i in range(num_ds_blocks):
        filters = _scale(DS_BLOCK_FILTERS[min(i, len(DS_BLOCK_FILTERS) - 1)], width_multiplier)
        strides = (2, 2) if i == 1 else (1, 1)   # downsample once, on the 2nd block
        x = _ds_block(x, filters, DS_BLOCK_KERNEL, strides, name_prefix=f'ds{i+1}')

    # --- Head ---
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    
    x = layers.Dense(32, activation='relu', name='dense_1', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3, name='dense_1_dropout')(x)
    
    x = layers.Dense(16, activation='relu', name='dense_2', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3, name='dense_2_dropout')(x)
    
    x = layers.Dense(8, activation='relu', name='dense_3', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3, name='dense_3_dropout')(x)
        
    outputs = layers.Dense(num_classes, activation='softmax', name='classifier')(x)

    return models.Model(inputs, outputs, name='ds_cnn_m_kws')


if __name__ == "__main__":
    model = build_model()
    model.summary()

    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Estimated float32 size: {total_params * 4 / 1024:.1f} KB")
    print(f"Estimated int8 size (post-quantization): ~{total_params * 1 / 1024:.1f} KB")