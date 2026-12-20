import numpy as np

from image_loader_operations import (
    load_image,
    convert_to_grayscale,
    path,
    display_image
)

image = convert_to_grayscale(load_image(path)).astype(np.float64) / 255.0
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])
      
sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

edge_kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

def convolution(image, kernel):
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1

    output = np.zeros((output_height, output_width))

    for y in range(output_height):
        for x in range(output_width):
            region = image[
                y:y + kernel_height,
                x:x + kernel_width
            ]

            output[y, x] = np.sum(region * kernel)

    return output
    
def relu(feature_map):
    return np.maximum(0, feature_map)

feature_map = convolution(image, kernel)
feature_map1 = convolution(image, edge_kernel)
feature_map2 = convolution(image, sobel_y)

gradient_magnitude = np.sqrt(feature_map1**2 + feature_map2**2)

print(feature_map, feature_map.shape)
display_image(image, "normelized grayscale image", cmap = "gray")
display_image(feature_map, "convolution image", cmap="gray")
display_image(relu(feature_map), "convolution image", cmap="gray")
#display_image(feature_map1, "convolution image", cmap="gray")
#display_image(feature_map2, "convolution image", cmap="gray")
#display_image(gradient_magnitude, "gradient magnitude", cmap="gray")