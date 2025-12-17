import cv2
import numpy as np
import time
import random
import sys
from numpy.random import randint


def display_image(window_name, img):
    """
    Displays image with given window name.
    :param window_name: name of the window
    :param img: image object to display
    """
    cv2.imshow(window_name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows() 

def compute_integral_image(image):
    height, width = image.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            integral[y, x] = (image[y-1, x-1] + 
                              integral[y-1, x] + 
                              integral[y, x-1] - 
                              integral[y-1, x-1])
    return integral

def mean_gray_value_sum(image):
    return np.sum(image) / image.size

def mean_gray_value_integral(integral_image, x1, y1, x2, y2):
    area = (x2 - x1) * (y2 - y1)
    sum_val = (integral_image[y2, x2] - 
               integral_image[y1, x2] - 
               integral_image[y2, x1] + 
               integral_image[y1, x1])
    return sum_val / area

def custom_equalize_hist(img):
    # Compute histogram
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    
    # Compute cumulative distribution function (CDF)
    cdf = hist.cumsum()
    
    # Normalize CDF
    cdf_normalized = cdf * float(hist.max()) / cdf.max()
    
    # Create lookup table
    lut = np.interp(range(256), range(256), cdf_normalized.flatten())
    
    # Apply lookup table to image
    equalized = np.uint8(lut[img])
    
    return equalized

def hist_equalization(img):
    # Initialize cumulative histogram
    hist = np.zeros(shape = 256, dtype = int)

    # Fill histogram
    for row in img:
        for val in row:
            hist[val] += 1

    # Accumulate histogram
    for i in np.arange(1, hist.shape[0]):
        hist[i] += hist[i-1]

    # Normalize histogram
    for i in range(hist.shape[0]):
        hist[i] = 255 * hist[i] / hist[-1]

    # Remap values
    img_new = np.zeros(shape = img.shape, dtype = np.uint8)
    for x, row in enumerate(img):
        for y, val in enumerate(row):
            img_new[x, y] = hist[val]

    return img_new

def add_salt_and_pepper_noise(image, prob):
    noisy = np.copy(image)
    total_pixels = image.size
    num_salt = np.ceil(prob * total_pixels / 2) # Half for salt, half for pepper
    
    # Add salt (white) noise
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    # Set salt pixels to white
    noisy[coords[0], coords[1]] = 255

    # Add pepper (black) noise
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    # Set pepper pixels to black
    noisy[coords[0], coords[1]] = 0
    
    return noisy

def mean_gray_value_distance(image1, image2):
    return np.mean(np.abs(image1.astype(np.float32) - image2.astype(np.float32)))

def main():
    # Load image and convert to gray
    img_path = 'bonn.png'
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Task 1
    # Load and convert image to grayscale
    image = cv2.imread('bonn.png', cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image not found or could not be loaded.")

    # Compute and display integral image
    integral_custom = compute_integral_image(image)
    cv2.imshow('Custom Integral Image', integral_custom.astype(np.uint8))
    cv2.waitKey(0)

    # Compute mean gray value using different methods
    start_time = time.time()
    mean_sum = mean_gray_value_sum(image)
    time_sum = time.time() - start_time

    start_time = time.time()
    integral_cv2 = cv2.integral(image)
    mean_integral_cv2 = mean_gray_value_integral(integral_cv2, 0, 0, image.shape[1], image.shape[0])
    time_integral_cv2 = time.time() - start_time

    start_time = time.time()
    mean_integral_custom = mean_gray_value_integral(integral_custom, 0, 0, image.shape[1], image.shape[0])
    time_integral_custom = time.time() - start_time

    print(f"Mean gray value (sum): {mean_sum}")
    print(f"Mean gray value (cv2 integral): {mean_integral_cv2}")
    print(f"Mean gray value (custom integral): {mean_integral_custom}")

    # Select 7 random squares and compute mean gray values
    height, width = image.shape
    squares = [(random.randint(0, width-100), random.randint(0, height-100)) for _ in range(7)]

    start_time = time.time()
    for x, y in squares:
        mean_sum = mean_gray_value_sum(image[y:y+100, x:x+100])
    time_sum_squares = time.time() - start_time

    start_time = time.time()
    for x, y in squares:
        mean_integral_cv2 = mean_gray_value_integral(integral_cv2, x, y, x+100, y+100)
    time_integral_cv2_squares = time.time() - start_time

    start_time = time.time()
    for x, y in squares:
        mean_integral_custom = mean_gray_value_integral(integral_custom, x, y, x+100, y+100)
    time_integral_custom_squares = time.time() - start_time

    print(f"\nTime for 7 squares (sum): {time_sum_squares:.6f} seconds")
    print(f"Time for 7 squares (cv2 integral): {time_integral_cv2_squares:.6f} seconds")
    print(f"Time for 7 squares (custom integral): {time_integral_custom_squares:.6f} seconds")

    cv2.destroyAllWindows()

    # Task 2
    # Read the image and convert to grayscale
    img = cv2.imread('bonn.png', cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError("Image 'bonn.png' not found or could not be loaded.")

    # Perform histogram equalization using OpenCV
    opencv_equalized = cv2.equalizeHist(img)

    # Perform histogram equalization using custom implementation
    custom_equalized = custom_equalize_hist(img)

    # Compute absolute pixelwise difference
    diff = np.abs(opencv_equalized.astype(int) - custom_equalized.astype(int))
    max_error = np.max(diff)

    # Display results
    cv2.imshow('Original', img)
    cv2.imshow('OpenCV equalized', opencv_equalized)
    cv2.imshow('Custom equalized', custom_equalized)

    # Normalize difference image for better visualization
    diff_normalized = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    diff_color = cv2.applyColorMap(diff_normalized, cv2.COLORMAP_JET)
    cv2.imshow('Difference', diff_color)

    print(f"Maximum pixel error: {max_error}")

    # Save the results
    cv2.imwrite('opencv_equalized.png', opencv_equalized)
    cv2.imwrite('custom_equalized.png', custom_equalized)
    cv2.imwrite('difference.png', diff_color)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Task 3.2
    img_eq_cv = cv2.equalizeHist(img)
    display_image("3.2 - Histogram Equalization using OpenCV", img_eq_cv)

    img_eq_own = hist_equalization(img)
    display_image("3.2 - Histogram Equalization using own implementation", img_eq_own)
    
    # Calculate abs pixel difference
    diff = cv2.absdiff(img_eq_cv, img_eq_own)
    print(f"Maximum pixel error: {np.max(diff)}")

    # Task 4
    # Read the image
    img_cpy = cv2.imread('bonn.png')

    # Convert to grayscale
    gray = cv2.cvtColor(img_cpy, cv2.COLOR_BGR2GRAY)

    # Display grayscale image
    cv2.imshow('Grayscale Image', gray)
    cv2.waitKey(0)

    # Gaussian blur parameters
    sigma = 2 * np.sqrt(2)
    ksize = int(6 * sigma + 1)  # Kernel size (must be odd)

    # Method 1: Using GaussianBlur
    gaussian_blur = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    cv2.imshow('Gaussian Blur', gaussian_blur)
    cv2.waitKey(0)

    # Method 2: Using filter2D
    def gaussian_kernel(size, sigma):
        x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
        g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
        return g / g.sum()

    kernel = gaussian_kernel(ksize, sigma)
    filter2d_blur = cv2.filter2D(gray, -1, kernel)
    cv2.imshow('Filter2D Blur', filter2d_blur)
    cv2.waitKey(0)

    # Method 3: Using sepFilter2D
    kernelX = cv2.getGaussianKernel(ksize, sigma)
    kernelY = kernelX.T
    sepfilter2d_blur = cv2.sepFilter2D(gray, -1, kernelX, kernelY)
    cv2.imshow('SepFilter2D Blur', sepfilter2d_blur)
    cv2.waitKey(0)

    # Compute absolute pixelwise differences
    diff_gaussian_filter2d = np.abs(gaussian_blur - filter2d_blur)
    diff_gaussian_sepfilter2d = np.abs(gaussian_blur - sepfilter2d_blur)
    diff_filter2d_sepfilter2d = np.abs(filter2d_blur - sepfilter2d_blur)

    # Print maximum pixel errors
    print(f"Max error between GaussianBlur and filter2D: {np.max(diff_gaussian_filter2d)}")
    print(f"Max error between GaussianBlur and sepFilter2D: {np.max(diff_gaussian_sepfilter2d)}")
    print(f"Max error between filter2D and sepFilter2D: {np.max(diff_filter2d_sepfilter2d)}")

    cv2.destroyAllWindows()

    # Task 5.1 - Filter twice with a gaussian kernel with sigma=2
    sigma1 = 2
    img_filter_twice = cv2.GaussianBlur(img, (0, 0), sigma1)
    img_filter_twice = cv2.GaussianBlur(img_filter_twice, (0, 0), sigma1)
    display_image("Task 5.1 - Filter twice with a gaussian kernel with sigma=2", img_filter_twice)

    # Task 5.2 - Filter once with a gaussian kernel with sigma=2*sqrt(2)
    sigma2 = 2 * np.sqrt(2)
    img_filter_once = cv2.GaussianBlur(img, (0, 0), sigma2)
    display_image("Task 5.2 - Filter once with a gaussian kernel with sigma=2*sqrt(2)", img_filter_once)

    # Task 5.3 - Calculate abs pixel difference
    diff = cv2.absdiff(img_filter_twice, img_filter_once)
    print(f"Maximum pixel error: {np.max(diff)}")


    # Task 7.1 - Add 30% salt and pepper noise
    img_noisy = add_salt_and_pepper_noise(img, 0.30)
    display_image("Task 7.1 - Add 30% alt and pepper noise", img_noisy)

    filter_sizes = [1, 3, 5, 7, 9]
    # Initialize variables to store the best filter size and corresponding mean gray value distance
    best_filter_size = None
    min_distance = float('inf')

    # Apply filters and compute distances
    for size in filter_sizes:
        # Task 7.2 - Filter the image by a Gaussian Kernel
        gaussian_filtered = cv2.GaussianBlur(img_noisy, (size, size), 0)
        display_image(f"Task 7.2 - {size} - Filter by a Gaussian Kernel", gaussian_filtered)

        # Task 7.3 - Stack blur the image by stackBlur
        stack_blur = cv2.stackBlur(img_noisy, (size, size))
        display_image(f"Task 7.3 - {size} - Filter by stack blur", stack_blur)
        
        # Task 7.4 - Filter the image by Bilateral filter bilateralFilter.
        bilateral_filtered = cv2.bilateralFilter(img_noisy, size, 100, 100)
        display_image(f"Task 7.4 - {size} - Filter the image by Bilateral filter", bilateral_filtered)
        
        # Compute mean gray value distances
        distance_gaussian = mean_gray_value_distance(gaussian_filtered, img)
        distance_stack_blur = mean_gray_value_distance(stack_blur, img)
        distance_bilateral = mean_gray_value_distance(bilateral_filtered, img)
        
        # Select the best filter size that minimizes the distance
        min_dist_for_size = min(distance_gaussian, distance_stack_blur, distance_bilateral)
        if min_dist_for_size < min_distance:
            min_distance = min_dist_for_size
            best_filter_size = size
    
    # Output the best filter size
    print(f"The best filter size that minimizes the mean gray value distance is: {best_filter_size}")

    # Task 8.1
    # bonn.png already loaded

    # Define the kernels
    kernel1 = np.array([[0.0113, 0.0838, 0.0113],
                    [0.0838, 0.6193, 0.0838],
                    [0.0113, 0.0838, 0.0113]])

    kernel2 = np.array([[-1.7497, 0.5142, -0.4580, 0.1044],
                    [0.3426, 0.2211, 0.4351, -0.5312],
                    [1.1530, -0.2524, -1.0700, -0.1894],
                    [-0.5835, 0.8168, 1.0297, -0.4381]])
    
    # Filter img using kernels
    filtered_image1 = cv2.filter2D(img, -1, kernel1)
    filtered_image2 = cv2.filter2D(img, -1, kernel2)

    # Apply SVD to the first kernel
    S1, U1, Vt1 = cv2.SVDecomp(kernel1)
    # Take the highest singular value
    S1_approx = np.zeros_like(S1)
    S1_approx[0] = S1[0]
    kernel1_approx = U1 @ np.diag(S1_approx.flatten()) @ Vt1

    # Apply SVD to the second kernel
    S2, U2, Vt2 = cv2.SVDecomp(kernel2)
    # Take the first two highest singular values
    S2_approx = np.zeros_like(S2)
    S2_approx[:2] = S2[:2]
    kernel2_approx = U2 @ np.diag(S2_approx.flatten()) @ Vt2

    # Step 4: Filter the image using the approximated kernels
    filtered_image1_approx = cv2.filter2D(img, -1, kernel1_approx)
    filtered_image2_approx = cv2.filter2D(img, -1, kernel2_approx)

    # Step 5: Compute the pixel-wise absolute difference
    diff1 = np.max(cv2.absdiff(filtered_image1, filtered_image1_approx))
    diff2 = np.max(cv2.absdiff(filtered_image2, filtered_image2_approx))

    print("Diff 1:", diff1)
    print("Diff 2:", diff2)

if __name__ == "__main__":
    main()
