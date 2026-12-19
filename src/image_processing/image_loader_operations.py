
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

path = "/home/raif-dev/Desktop/NeuralVision AI — Day 1/test_images/imresizer-resize-RGB-image.jpg"

def load_image(path):
    image_object = Image.open(path)

    print("Image color mode:", image_object.mode)

    image_array = np.array(image_object)
    return image_array


def inspect_image(image):
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())
    print("Total number of values:", image.size)


def get_red_channel(image):
    return image[:, :, 0]


def get_green_channel(image):
    return image[:, :, 1]


def get_blue_channel(image):
    return image[:, :, 2]


def convert_to_grayscale(image):
    red = get_red_channel(image)
    green = get_green_channel(image)
    blue = get_blue_channel(image)

    gray = (
        0.299 * red +
        0.587 * green +
        0.114 * blue
    )

    return gray


def resize_image(image_object, w, h):
    resized_image = image_object.resize((w, h))
    resized_array = np.array(resized_image)
    return resized_array


def display_image(image, title, cmap=None):
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.show()


def main():
    image_object = Image.open(path).convert("RGB")
    image = np.array(image_object)

    inspect_image(image)

    red = get_red_channel(image)
    green = get_green_channel(image)
    blue = get_blue_channel(image)

    print("Red channel shape:", red.shape)
    print("Green channel shape:", green.shape)
    print("Blue channel shape:", blue.shape)

    gray = convert_to_grayscale(image)

    normalized = image.astype(np.float32) / 255.0

    resized_image = resize_image(image_object, 6, 6)

    display_image(image, "Original Image")
    display_image(gray, "Grayscale Image", cmap="gray")
    display_image(red, "Red Channel", cmap="Reds")
    display_image(green, "Green Channel", cmap="Greens")
    display_image(blue, "Blue Channel", cmap="Blues")
    display_image(normalized, "Normalized Image")
    display_image(resized_image, "Resized Image 6x6")

    inspect_image(gray)
    inspect_image(resized_image)

    print("Normalized dtype:", normalized.dtype)
    print("Normalized min:", normalized.min())
    print("Normalized max:", normalized.max())


if __name__ == "__main__":
    main()
