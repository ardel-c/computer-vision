import numpy as np
import matplotlib.pyplot as plt


def create_accumulator(image_shape, theta_res=1):
    """
    Create an accumulator array for Hough transform.

    Args:
        image_shape (tuple): Shape of the input image
        theta_res (int): Resolution of theta in degrees

    Returns:
        tuple: (accumulator array, rho values, theta values)
    """
    height, width = image_shape

    # Calculate the maximum possible rho value (diagonal length)
    max_rho = int(np.ceil(np.sqrt(height**2 + width**2)))

    # Create rho and theta ranges
    rho_range = np.linspace(-max_rho, max_rho, 2*max_rho)
    theta_range = np.deg2rad(np.arange(0, 180, theta_res))

    # Create the accumulator array
    accumulator = np.zeros((len(rho_range), len(theta_range)))

    return accumulator, rho_range, theta_range


def hough_transform(edge_image):
    """
    Perform Hough transform for line detection.

    Args:
        edge_image (np.ndarray): Binary edge image

    Returns:
        tuple: (accumulator array, rho values, theta values)
    """
    # Create accumulator array
    accumulator, rho_range, theta_range = create_accumulator(edge_image.shape)

    # Get edge pixel coordinates
    y_idxs, x_idxs = np.nonzero(edge_image)

    # For each edge pixel
    for i in range(len(y_idxs)):
        x = x_idxs[i]
        y = y_idxs[i]

        # Calculate rho for each theta
        for theta_idx, theta in enumerate(theta_range):
            rho = x * np.cos(theta) + y * np.sin(theta)

            # Find the nearest rho_idx
            rho_idx = np.argmin(np.abs(rho_range - rho))

            # Increment the accumulator
            accumulator[rho_idx, theta_idx] += 1

    return accumulator, rho_range, theta_range


def find_peaks(accumulator, n_peaks, threshold=0.5):
    """
    Find peaks in the accumulator array.

    Args:
        accumulator (np.ndarray): Hough transform accumulator array
        n_peaks (int): Number of peaks to find
        threshold (float): Detection threshold

    Returns:
        list: List of (rho_idx, theta_idx) pairs for detected lines
    """
    # Normalize accumulator
    acc_norm = accumulator / np.max(accumulator)

    # Apply threshold
    acc_thresh = acc_norm * (acc_norm >= threshold)

    peaks = []
    while len(peaks) < n_peaks:
        # Find maximum peak
        peak_idx = np.unravel_index(np.argmax(acc_thresh), acc_thresh.shape)

        if acc_thresh[peak_idx] == 0:
            break

        peaks.append(peak_idx)

        # Suppress neighborhood (5x5 window)
        rho_idx, theta_idx = peak_idx
        rho_start = max(0, rho_idx - 2)
        rho_end = min(acc_thresh.shape[0], rho_idx + 3)
        theta_start = max(0, theta_idx - 2)
        theta_end = min(acc_thresh.shape[1], theta_idx + 3)

        acc_thresh[rho_start:rho_end, theta_start:theta_end] = 0

    return peaks


def visualize_hough_results(image, accumulator, rho_range, theta_range, peaks, name):
    """
    Visualize the original image, Hough space, and detected lines.

    Args:
        image (np.ndarray): Input binary image
        accumulator (np.ndarray): Hough transform accumulator array
        rho_range (np.ndarray): Range of rho values
        theta_range (np.ndarray): Range of theta values
        peaks (list): List of peak coordinates (rho_idx, theta_idx)
        name (str): Path to save the visualization
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # Plot original image
    ax1.imshow(image, cmap='gray')
    ax1.set_title('Original Image')
    ax1.axis('off')

    # Plot Hough space
    ax2.imshow(accumulator, extent=[np.rad2deg(theta_range[0]), np.rad2deg(theta_range[-1]),
                                    rho_range[0], rho_range[-1]],
               aspect='auto', cmap='hot')
    ax2.set_title('Hough Space')
    ax2.set_xlabel('Theta (degrees)')
    ax2.set_ylabel('Rho (pixels)')

    # Plot detected lines
    ax3.imshow(image, cmap='gray')
    ax3.set_title('Detected Lines')

    height, width = image.shape
    for peak in peaks:
        rho = rho_range[peak[0]]
        theta = theta_range[peak[1]]

        # Convert from rho-theta to endpoints
        if np.sin(theta) != 0:
            # y = (-cos(theta)/sin(theta))x + rho/sin(theta)
            x0, x1 = 0, width
            y0 = int(rho/np.sin(theta) - x0*np.cos(theta)/np.sin(theta))
            y1 = int(rho/np.sin(theta) - x1*np.cos(theta)/np.sin(theta))
            ax3.plot([x0, x1], [y0, y1], 'r-')
        else:
            # Vertical line
            ax3.axvline(x=rho, color='r')

    ax3.axis('off')
    plt.tight_layout()

    plt.savefig(f"{name}.png")
    plt.close()


if __name__ == "__main__":
    n_peaks = 3  # SET PARAMETER

    for i, name in enumerate(['parallel', 'box', 'cross', 'noisy']):
        img = np.load(f"test_images/task2/{name}.npy")
        accumulator, rho_range, theta_range = hough_transform(img)
        peaks = find_peaks(accumulator, n_peaks=n_peaks, threshold=0.5)
        visualize_hough_results(
            img, accumulator, rho_range, theta_range, peaks, name)
