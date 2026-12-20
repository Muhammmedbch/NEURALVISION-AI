import numpy as np
from image_loader_operations import load_image,convert_to_grayscale, path, display_image

image = convert_to_grayscale(load_image(path)).astype(np.float32) / 255.0
kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])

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

output_matrix = convolution(image, kernel)

print(output_matrix, output_matrix.shape)
display_image(image, "normelized grayscale image", cmap = "gray")
display_image(output_matrix, "convolution image", cmap="gray")