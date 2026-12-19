import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def load_image(path):
    image = Image.open(path)
    image_array = np.array(image)
    return image_array

def inspect_image(image):
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())
    print("Total number of values:", image.size)
    


path = "/home/raif-dev/Desktop/NeuralVision AI — Day 1/test_images/imresizer-resize-RGB-image.jpg"
image = load_image(path)
print(image)

gray = (
    0.299 * image[:, :, 0]+
    0.587 * image[:, :, 1]+
    0.114 * image[:, :, 2]
    )

plt.imshow(gray, cmap="gray")
plt.axis("off")
plt.show()




