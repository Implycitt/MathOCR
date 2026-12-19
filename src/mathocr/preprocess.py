import cv2
import numpy as np


def open_image(image_path: str) -> np.ndarray:
	image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
	assert image is not None

	return image


def image_normalize(image: np.ndarray) -> np.ndarray:
	image = image.astype(np.float32)
	image_min = np.amin(image)
	image_max = np.amax(image)
	norm = (
		(image - image_min) * (1.0 / (image_max - image_min)).astype(np.float32) * 255
	)
	return norm


def image_resolution() -> None:
	pass


def image_binarization() -> None:
	pass


def image_alignment() -> None:
	pass


def image_denoise() -> None:
	pass


def keystone_effect_correction(image: np.ndarray) -> np.ndarray:
	corrected_keystone: np.ndarray = np.array([])
	return corrected_keystone


# This guy says that sigma = 2 is a good value that will yield good results; will test to see if this is true or nah
# https://stackoverflow.com/questions/62298904/corner-detection-algorithm-gives-very-high-value-for-slanted-edges
def _shi_tomasi(image: np.ndarray, sigma=2) -> None:
	if (gradients := _sobel_gradients(image)) is None:
		return

	grad_x, grad_y = gradients
	gxx = cv2.GaussianBlur(grad_x**2, ksize=(0, 0), sigmaX=sigma)
	gyy = cv2.GaussianBlur(grad_y**2, ksize=(0, 0), sigmaX=sigma)
	gxy = cv2.GaussianBlur(grad_y * grad_x, ksize=(0, 0), sigmaX=sigma)

	for y in range(image.shape[0]):
		for x in range(image.shape[1]):
			struct_tensor = np.matrix([[gxx[y, x], gxy[y, x]], [gxy[y, x], gyy[y, x]]])
			eigenvalues = np.linalg.eigvals(struct_tensor)
			# https://en.wikipedia.org/wiki/Corner_detection#The_Harris_&_Stephens_/_Shi%E2%80%93Tomasi_corner_detection_algorithms
			image[y, x] = min(eigenvalues[0], eigenvalues[1])


def _sobel_image(image: np.ndarray) -> np.ndarray | None:
	if (gradients := _sobel_gradients(image)) is None:
		return None

	grad_x, grad_y = gradients
	return np.hypot(grad_x, grad_y)


def _sobel_gradients(image: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
	if image is None:
		return None

	Sobel_x = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
	Sobel_y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])

	rows, columns = image.shape
	grad_x = np.zeros((rows, columns), dtype=np.float64)
	grad_y = np.zeros((rows, columns), dtype=np.float64)

	for y in range(rows - 2):
		for x in range(columns - 2):
			window = image[y : y + 3, x : x + 3]
			grad_x[y + 1, x + 1] = np.sum(Sobel_x * window)
			grad_y[y + 1, x + 1] = np.sum(Sobel_y * window)

	if grad_x is None or grad_y is None:
		return None

	return (grad_x, grad_y)
