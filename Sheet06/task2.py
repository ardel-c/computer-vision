import numpy as np
import cv2 as cv
from sklearn.cluster import KMeans


class GMM:
    def __init__(self, n_components):
        self.n_components = n_components
        self.weights = None
        self.means = None
        self.covariances = None

    def gaussian_scores(self, data, mean, covariance):
        """Compute the probability density function of a Gaussian distribution."""
        dim = data.shape[1]
        covariance_diag = covariance
        normalization = 1 / (
            (np.sqrt((2 * np.pi) ** dim * np.prod(covariance_diag)))
        )
        diff = data - mean
        exponent = -0.5 * np.sum((diff ** 2) / covariance_diag, axis=1)
        return normalization * np.exp(exponent)

    def estep(self, data):
        """E-step: Calculate responsibilities."""
        responsibilities = np.zeros((data.shape[0], self.n_components))
        for k in range(self.n_components):
            responsibilities[:, k] = self.weights[k] * \
                self.gaussian_scores(data, self.means[k], self.covariances[k])
        responsibilities /= np.sum(responsibilities, axis=1, keepdims=True)
        return responsibilities

    def mstep(self, data, responsibilities):
        """M-step: Update parameters."""
        N_k = np.sum(responsibilities, axis=0)
        self.weights = N_k / data.shape[0]
        self.means = np.dot(responsibilities.T, data) / N_k[:, np.newaxis]
        for k in range(self.n_components):
            diff = data - self.means[k]
            self.covariances[k] = np.sum(
                responsibilities[:, k][:, np.newaxis] * (diff ** 2), axis=0) / N_k[k]

    def em_algorithm(self, data, n_iterations=20):
        """Run the EM algorithm to fit the GMM."""
        for _ in range(n_iterations):
            responsibilities = self.estep(data)
            self.mstep(data, responsibilities)

    def kmeans_init(self, data):
        """Initialize GMM parameters using k-means clustering."""
        kmeans = KMeans(n_clusters=self.n_components, random_state=0).fit(data)
        labels = kmeans.labels_
        self.weights = np.array([np.sum(labels == k)
                                for k in range(self.n_components)]) / data.shape[0]
        self.means = kmeans.cluster_centers_
        self.covariances = np.array([
            np.var(data[labels == k], axis=0) + 1e-4 for k in range(self.n_components)
        ])

    def train(self, data, n_iterations=20):
        self.kmeans_init(data)
        self.em_algorithm(data, n_iterations)

    def probability(self, data):
        """Compute the total probability of the data under the model."""
        probabilities = np.zeros(data.shape[0])
        for k in range(self.n_components):
            probabilities += self.weights[k] * self.gaussian_scores(
                data, self.means[k], self.covariances[k])
        return probabilities


def read_image(filename):
    image = cv.imread(filename) / 255.0
    height, width = image.shape[:2]
    bounding_box = np.zeros(image.shape[:2], dtype=np.uint8)
    bounding_box[90:350, 110:280] = 1

    bb_width, bb_height = 170, 260
    foreground = image[bounding_box == 1].reshape((-1, 3))
    background = image[bounding_box == 0].reshape((-1, 3))
    return image, foreground, background


if __name__ == "__main__":
    # Load the image and foreground/background data
    image, foreground, background = read_image('person.jpg')

    # Train GMM for the background
    gmm_background = GMM(n_components=4)
    gmm_background.train(background)

    # Compute probabilities for each pixel belonging to the background
    height, width, _ = image.shape
    flat_image = image.reshape((-1, 3))
    background_probabilities = gmm_background.probability(flat_image)
    background_probabilities /= np.max(background_probabilities)

    # Apply thresholding to create the output image
    threshold = 0.012
    print(background_probabilities)
    mask = background_probabilities < threshold
    output_image = image.copy()
    output_image = output_image.reshape((-1, 3))
    # Set every pixel above threshold, to zero
    output_image[~mask] = 0
    output_image = output_image.reshape((height, width, 3))

    # Display the result
    cv.imshow('Result', output_image)
    cv.waitKey(0)
    cv.destroyAllWindows()
