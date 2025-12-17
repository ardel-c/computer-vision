import numpy as np
import cv2
import maxflow
import matplotlib.pyplot as plt


def plot_result(img, denoised_img, rho, pairwise_cost_type, figsize=(15, 7)):
    fig, axes = plt.subplots(ncols=2, figsize=figsize)
    fig.suptitle(
        f"Result for rho={rho} and pairwise_cost_type={pairwise_cost_type} ", fontsize=16)
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Noisy Image")
    axes[0].tick_params(labelbottom=False, labelleft=False)

    axes[1].imshow(denoised_img, cmap='gray')
    axes[1].set_title("Denoised Image")
    axes[1].tick_params(labelbottom=False, labelleft=False)

    plt.savefig("result.png")
    plt.show()


def compute_pairwise_cost(wm, wn, cost_type, kappa1=1.0, kappa2=6.0):
    """
    Compute pairwise cost between two pixel values with more robust cost computation
    """
    if cost_type == 'quadratic':
        # Standard quadratic function with scaled cost
        return kappa1 * ((wm - wn) / 255.0)**2

    elif cost_type == 'truncated':
        # Truncated quadratic function with scaled cost
        raw_cost = kappa1 * ((wm - wn) / 255.0)**2
        return min(kappa2, raw_cost)

    elif cost_type == 'potts':
        # Potts model
        return kappa1 * (1 if wm != wn else 0)

    else:
        raise ValueError(f"Unknown pairwise cost type: {cost_type}")


def get_neighbors(img, i, j):
    """
    Get 4-connected neighbors of a pixel
    """
    height, width = img.shape
    neighbors = []

    # 4-connected neighbors
    possible_neighbors = [
        (i-1, j),  # Up
        (i+1, j),  # Down
        (i, j-1),  # Left
        (i, j+1)   # Right
    ]

    # Filter valid neighbors within image boundaries
    for ni, nj in possible_neighbors:
        if 0 <= ni < height and 0 <= nj < width:
            neighbors.append((ni, nj))

    return neighbors


def alpha_expansion(I, label, rho, pairwise_cost_type):
    """
    Perform alpha expansion for a specific label with more robust graph construction
    """
    height, width = I.shape
    graph = maxflow.Graph[float]()

    # Add nodes for each pixel
    graph.add_nodes(height * width)

    # Source and sink indices
    source = height * width
    sink = source + 1
    graph.add_nodes(2)  # Add source and sink

    # Iterate through all pixels
    for i in range(height):
        for j in range(width):
            pixel_idx = i * width + j
            current_label = I[i, j]

            # Compute data term (unary cost)
            # Use absolute difference from the current label
            data_term = abs(current_label - label)

            # Unary costs
            if current_label == label:
                # Keeping the current label
                graph.add_edge(pixel_idx, sink, 0, rho * data_term)
                graph.add_edge(source, pixel_idx, rho * data_term, 0)
            else:
                # Changing label
                graph.add_edge(pixel_idx, sink, rho * data_term, 0)
                graph.add_edge(source, pixel_idx, 0, rho * data_term)

            # Pairwise costs with neighbors
            for ni, nj in get_neighbors(I, i, j):
                neighbor_idx = ni * width + nj
                neighbor_label = I[ni, nj]

                # Pairwise cost between current pixel and its neighbor
                pairwise_cost = compute_pairwise_cost(
                    current_label, neighbor_label, pairwise_cost_type)

                # Add edges to the graph based on label changes
                if neighbor_label == label:
                    graph.add_edge(pixel_idx, neighbor_idx, pairwise_cost, 0)
                else:
                    graph.add_edge(pixel_idx, neighbor_idx, 0, pairwise_cost)

    # Compute max flow
    flow = graph.maxflow()

    # Extract updated labels
    new_labels = I.copy()
    for i in range(height):
        for j in range(width):
            pixel_idx = i * width + j
            if graph.get_segment(pixel_idx) == 1:
                new_labels[i, j] = label

    return new_labels


def denoise_grayscale_image(img, rho, pairwise_cost_type, max_iterations=5):
    """
    Denoise grayscale image using multi-label MRF Alpha Expansion
    with multiple iterations
    """
    # Define labels
    labels = [0, 128, 255]

    # Initialize labels
    current_labels = img.copy()

    # Multiple passes of alpha expansion
    for _ in range(max_iterations):
        # Perform alpha expansion for each label
        for label in labels:
            current_labels = alpha_expansion(
                current_labels, label, rho, pairwise_cost_type)

    return current_labels


if __name__ == "__main__":
    # Read the noisy grayscale image
    image = cv2.imread('./images/noisy_grayscale.png', cv2.IMREAD_GRAYSCALE)

    # Select pairwise cost type and rho value
    # Experiment with different cost types and rho values
    pairwise_cost_type_options = ['quadratic', 'truncated', 'potts']
    rho_options = [5.0, 10.0, 15.0]

    # Try different combinations
    for pairwise_cost_type in pairwise_cost_type_options:
        for rho in rho_options:
            # Denoise the image
            result = denoise_grayscale_image(
                image, rho=rho, pairwise_cost_type=pairwise_cost_type)

            # Plot results
            plot_result(image,
                        result,
                        rho=rho,
                        pairwise_cost_type=pairwise_cost_type,
                        figsize=(10, 5))
