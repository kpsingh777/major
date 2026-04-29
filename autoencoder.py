import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# 1. THE ENCODER (Compresses the image)
# ==========================================
# Imagine starting with a 28x28 pixel image. 
# We use "MaxPooling" to shrink the image size step-by-step.
encoder = models.Sequential([
    layers.Input(shape=(28, 28, 1)), # Start with full size image
    
    layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2), padding='same'), # Shrinks image to 14x14
    
    layers.Conv2D(8, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2), padding='same')  # Shrinks image to 7x7
])
# The final 7x7 size is our tiny, compressed "Latent Space" or bottleneck!


# ==========================================
# 2. THE DECODER (Rebuilds the image)
# ==========================================
# We take that tiny 7x7 representation and use "UpSampling" 
# to stretch it back out to its original 28x28 size.
decoder = models.Sequential([
    layers.Input(shape=(7, 7, 8)), # Start with the tiny compressed size
    
    layers.Conv2D(8, (3, 3), activation='relu', padding='same'),
    layers.UpSampling2D((2, 2)), # Stretches image to 14x14
    
    layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
    layers.UpSampling2D((2, 2)), # Stretches image to 28x28
    
    layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same') # Final rebuilt image
])


# ==========================================
# 3. THE FULL AUTOENCODER
# ==========================================
# Now we connect the two parts together. 
# The output of the encoder goes directly into the decoder.
autoencoder_input = layers.Input(shape=(28, 28, 1))

compressed_image = encoder(autoencoder_input) # Step 1: Squash it
rebuilt_image = decoder(compressed_image)     # Step 2: Rebuild it

# This is our final, complete AI model
autoencoder = models.Model(autoencoder_input, rebuilt_image)

# We tell the model to learn by fixing its mistakes (Mean Squared Error)
autoencoder.compile(optimizer='adam', loss='mse')

if __name__ == "__main__":
    print("Autoencoder model created successfully!")
    # Show a summary of the model structure
    autoencoder.summary()
