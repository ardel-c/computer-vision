import cv2 as cv
import numpy as np
import random
import sys
from numpy.random import randint


def display_image(window_name, img):
    """
    Displays image with given window name.
    :param window_name: name of the window
    :param img: image object to display
    """
    cv.imshow(window_name, img)
    cv.waitKey(0)
    cv.destroyAllWindows() 


if __name__ == '__main__':

    # set image path
    img_path = 'bonn.png' 
    
    # 2a: read and display the image 
    img = cv.imread(img_path)
    display_image('2 - a - Original Image', img)

    # 2b: display the intensity image
    img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    display_image('2 - b - Intensity Image', img_gray)

    # 2c: for loop to perform the operation
    # Convert to float32 for calculations
    img_float = img.astype(np.float32) / 255.0
    img_gray = img_gray.astype(np.float32) / 255.0
    # Create a copy of the image for the result
    result = np.zeros_like(img_float)

    img_gray_cpy = img_gray.copy()
    for i in range(img_gray_cpy.shape[0]):
        for j in range(img_gray_cpy.shape[1]):
            for c in range(3):  # We have 3 channels: B, G, R
                result[i, j, c] = max(img_float[i, j, c] - 0.5 * img_gray[i, j], 0)

    img_cpy = (result * 255).astype(np.uint8)
    display_image('2 - c - Reduced Intensity Image', img_cpy)

    # 2d: one-line statement to perfom the operation above
    img_cpy = np.maximum(img_float - 0.5 * np.expand_dims(cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32) / 255.0, axis=2), 0)
    display_image('2 - d - Reduced Intensity Image One-Liner', img_cpy)    

    # 2e: Extract the center patch and place randomly in the image
    img_cpy = img.copy()
    height = int(img.shape[0])
    width = int(img.shape[1])
    # Crop 8 pixels up, down, left, and right each
    img_patch = img[int(height//2-8): int(height//2+8), int(width//2-8): int(width//2+8)]
    display_image('2 - e - Center Patch', img_patch)
    
    # Generate random numbers5
    rand_coord = (random.randint(0, width-16), random.randint(0, height-16))

    # Random location of the patch for placement
    img_cpy[rand_coord[1]:rand_coord[1]+16, rand_coord[0]:rand_coord[0]+16] = img_patch.copy()
    display_image('2 - e - Center Patch Placed Random %d, %d' % (rand_coord[0], rand_coord[1]), img_cpy)  

    # 2f: Draw random rectangles and ellipses
    
    for i in range(0,10):
        # Draw a rectangle: cv.rectangle(img, starting_position, ending_position, color, thickness)
        random_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        starting_position = (random.randint(0, width), random.randint(0, height))
        ending_position = (random.randint(0, width), random.randint(0, height))
        img_cpy = cv.rectangle(img, starting_position, ending_position, random_color, thickness=-1)
        
        # Draw an ellipse: cv.ellipse(img, center_coord, axes_length, angle, start angle, end angle, color, thickness)
        random_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        center_coord = (random.randint(25, width-25), random.randint(25, height-25))
        axes_length = (random.randint(10, 25), random.randint(10, 25))
        angle = random.randint(0, 360)
        img_cpy = cv.ellipse(img, center_coord, axes_length, angle, 0, 360, random_color, thickness=-1)
    
    display_image('2 - f - Rectangles and Ellipses', img_cpy)
       
    # destroy all windows
    cv.destroyAllWindows()
