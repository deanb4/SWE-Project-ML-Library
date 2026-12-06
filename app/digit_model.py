###
# Runs the C++ MNIST CNN from Python
# 
# cnn_api.dll (build from app/cnn_api.cpp) hold the model. This file loads it with ctypes,
# turns an uploaded image into the kind of 28x28 image the model was trained on, and return 
# the probability of each digit.
#  
# ###

import ctypes
import io
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

FLOAT_PTR = ctypes.POINTER(ctypes.c_float)

class DigitModel:
    def __init__(self, dll_path, weights_path):
        self.lib = ctypes.CDLL(str(dll_path))

        # Tell ctypes each C funtion's arg and return types. Without restype, ctypes
        # assumes the function returns a C int (32 bits) and would cut the 64-bit model
        # pointer in half, and the first predict would crash.
        self.lib.cnn_load.argtypes = [ctypes.c_char_p]
        self.lib.cnn_load.restype = ctypes.c_void_p
        self.lib.cnn_predict.argtypes = [ctypes.c_void_p, FLOAT_PTR, FLOAT_PTR]
        self.lib.cnn_predict.restype = ctypes.c_int
        self.lib.cnn_free.argtypes = [ctypes.c_void_p]
        self.lib.cnn_free.restype = None
        self.lib.cnn_last_error.argtypes = []
        self.lib.cnn_last_error.restype = ctypes.c_char_p

        self.model = self.lib.cnn_load(str(weights_path).encode())
        if not self.model:
            raise RuntimeError(self.lib.cnn_last_error().decode())

    def predict(self, pixels):
        ### 
        # pixels: 784 numbers (28x28 image), 0 = background, 1 = ink.
        # Returns a numpy array of 10 probabilities, one per digit (sums to 1)
        # ###
        
        # The C function reads 784 floats in a row
        pixels = np.ascontiguousarray(pixels, dtype=np.float32).reshape(784)
        logits = np.zeros(10, dtype=np.float32)

        status = self.lib.cnn_predict(self.model, pixels.ctypes.data_as(FLOAT_PTR),
                                        logits.ctypes.data_as(FLOAT_PTR))
        if status != 0:
            raise RuntimeError(self.lib.cnn_last_error().decode())

        # softmax
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def close(self):
    # Frees the C++ model. Only needed if loading model in a loop
        if self.model:
            self.lib.cnn_free(self.model)
            self.model = None

def image_to_pixels(data):
    """
    Turns the bytes of an uploaded image (PNG, JPEG,...) into what the model was trained on.
    MNIST digits are white on black, scaled to fit a 20x20 box, and places in a 28x28 image
    so they are localized in the center

    Returns 784 floats from 0 to 1.
    Raises ValueError if the byts are not an image, or the image has no digit in it
    """

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("the upload is not an image") from error


    # A canvas drawing is often ink on a transparent background. Transparent pixels still
    # have a color (usually black), so first lay image on white first
    image = image.convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(white, image).convert("L")

    # MNIST is white ink on black. Most of a drawing is background so if the image is mostly light
    # flip it
    if np.asarray(gray).mean() > 127:
        gray = ImageOps.invert(gray)

    box = gray.point(lambda p: 255 if p > 50 else 0).getbbox()
    if box is None:
        raise ValueError("no digit found in the image")
    digit = gray.crop(box)

    # scale to the longer side is 20 pixels, keeping the shape 
    digit = ImageOps.contain(digit, (20,20), Image.LANCZOS)
    digit = np.asarray(digit, dtype=np.float32) / 255.0

    # place it in a black 28x28 image so its center of mass lands in the middle
    rows, cols = np.indices(digit.shape)
    center_row = (rows * digit).sum() / digit.sum()
    center_col = (cols * digit).sum() / digit.sum()
    height, width = digit.shape
    top = min(max(round(14 - center_row), 0), 28 - height)
    left = min(max(round(14 - center_col), 0), 28 - width)

    pixels = np.zeros((28, 28), dtype=np.float32)
    pixels[top:top + height, left:left + width] = digit
    return pixels.reshape(784)