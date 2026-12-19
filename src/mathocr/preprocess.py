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


def _shi_tomasi(image: np.ndarray) -> None:
	grad_x, grad_y = _sobel_gradients(image)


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

	for x in range(rows - 2):
		for y in range(columns - 2):
			window = image[x : x + 3, y : y + 3]
			grad_x[x + 1, y + 1] = np.sum(Sobel_x * window)
			grad_y[x + 1, y + 1] = np.sum(Sobel_y * window)

	if grad_x is None or grad_y is None:
		return None

	return (grad_x, grad_y)
