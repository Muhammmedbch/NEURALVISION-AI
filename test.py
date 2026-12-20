import numpy as np

# implement the CNN from scratch

test = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
image = np.array([[10, 20, 30, 40], [50, 60, 70, 80], [90, 100, 110, 120], [130, 140, 150, 160]])

def convolution(image, kernel):
    
    kernel_height, kernel_width = kernel.shape
    image_height, image_width = image.shape

    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1
    
    output = np.zeros((output_height, output_width))
    
    return kernel_height

print(kernel * test)
print(np.sum(kernel * test))
