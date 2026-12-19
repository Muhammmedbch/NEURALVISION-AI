import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def load_image(path):
    image = Image.open(path)
    print("image color mode : ", image.mode)
    image_array = np.array(image)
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


path = "/home/raif-dev/Desktop/NeuralVision AI — Day 1/test_images/imresizer-resize-RGB-image.jpg"
image = load_image(path)

red = get_red_channel(image)
green = get_red_channel(image)
blue = get_red_channel(image)

gray = (
    0.299 * red +
    0.587 * green +
    0.114 * blue
    )

plt.imshow(gray, cmap = "gray")
plt.axis("off")
plt.show()

plt.imshow(image)
plt.axis("off")
plt.show()

print(image)
inspect_image(image)
print(gray)
inspect_image(gray)





