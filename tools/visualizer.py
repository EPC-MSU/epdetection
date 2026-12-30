import argparse
import os
import sys
from ast import literal_eval
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
try:
    from epcore.elements.element import Element
    from epcore.elements.pin import Pin
    from detection import utils as ut
    from detection.detect import Detector
except ImportError:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from epcore.elements.element import Element
    from epcore.elements.pin import Pin
    from detection import utils as ut
    from detection.detect import Detector


def draw_bounds(i: int, detector: Detector, pins: list) -> None:
    """
    Calculate component dimensions using ut.fit_sizes and draw its bounding box over the pattern.

    Parameters
    ----------
    i : int
        Electronic component index in the detector patterns list.
    detector : Detector
        Detector object containing patterns, names, and rotation parameters.
    pins : list of Pin
        List of component pins in the Element coordinate system.
    """

    shp = detector.patterns[i].shape
    rot = detector.pat_rotations[i]

    # Формируем bounding_zone аналогично _detect_common_handle_detect
    bz = np.array([(0, 0), (shp[1], 0), (shp[1], shp[0]), (0, shp[0])], dtype=np.float32)
    elem = Element(pins=pins, set_automatically=True, name=detector.names[i], bounding_zone=bz, rotation=rot)
    # Подгоняем размеры по sizes.csv или крайним пинам
    elem = ut.fit_sizes(elem)
    # Определяем ширину и высоту с учетом поворота (логика из save_detect_img)
    if elem.rotation % 2 == 0:
        plot_w, plot_h = elem.width, elem.height
    else:
        plot_w, plot_h = elem.height, elem.width

    # Центр pattern.T находится в (shp[0] / 2, shp[1] / 2)
    center_x, center_y = shp[0] / 2.0, shp[1] / 2.0
    bottom_left_x = center_x - plot_w / 2.0
    bottom_left_y = center_y - plot_h / 2.0

    # Добавляем прямоугольник границ на текущий график
    ax = plt.gca()
    rect = patches.Rectangle((bottom_left_x, bottom_left_y), plot_w, plot_h,
                             linewidth=1.5, edgecolor="lime", facecolor="none", zorder=2)
    ax.add_patch(rect)

    # Расширяем границы графика, если корпус компонента выходит за пределы паттерна
    margin = 5
    ax.set_xlim(min(0, bottom_left_x) - margin, max(shp[0], bottom_left_x + plot_w) + margin)
    ax.set_ylim(min(0, bottom_left_y) - margin, max(shp[1], bottom_left_y + plot_h) + margin)


def draw_pins(pins: list) -> None:
    """
    Display component pins on the current matplotlib plot.

    Parameters
    ----------
    pins : list of Pin
        List of component pins in the Element coordinate system.
    """

    plot_x = [p.y for p in pins]
    plot_y = [p.x for p in pins]
    plt.scatter(plot_x, plot_y, color="red", s=10, marker="o", zorder=3)


def get_component_pins(i: int, detector: Detector) -> list:
    """
    Extract and transform component pin coordinates into the Element coordinate system.

    Parameters
    ----------
    i : int
        Electronic component index in the detector patterns list.
    detector : Detector
        Detector object containing patterns, parameters, and rotation data.

    Returns
    -------
    pins : list of Pin
        List of Pin objects with coordinates scaled to the pattern dimensions.
    """

    pins = []
    shp = detector.patterns[i].shape
    for pin_coords in literal_eval(detector.parameters[i][2]):
        row_norm, col_norm = ut.idxrot(pin_coords, 1.0, -detector.pat_rotations[i])
        row = shp[0] * row_norm
        col = shp[1] * col_norm
        pins.append(Pin(x=col, y=row))

    return pins


def visualize_pcb_components(dump_file: str, output_dir: str) -> None:
    """
    Save images of PCB components from the classifier dump with their pins and bounding boxes.

    Parameters
    ----------
    dump_file : str
        Path to the dump file where the classifier is saved.
    output_dir : str
        Directory path where the rendered component images will be saved.
    """

    detector = Detector()
    detector.load_from_file(dump_file)
    os.makedirs(output_dir, exist_ok=True)
    for i, pattern in enumerate(detector.patterns):
        if pattern is None:
            continue

        plt.imshow(pattern.T, origin="lower")
        plt.axis("off")
        name = f"{detector.names[i]} (rot={detector.pat_rotations[i]})"
        plt.title(name)

        if detector.parameters[i][2] != "multipin":
            pins = get_component_pins(i, detector)
            draw_pins(pins)
            draw_bounds(i, detector, pins)

        name = name.replace("/", "")
        file_path = os.path.join(output_dir, f"{name}.png")
        plt.savefig(file_path)
        print(f"File '{file_path}' saved")
        plt.clf()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dump_file", help="Path to dump file where the classifier is saved")
    parser.add_argument("output_dir", help="The folder in which to save component images")
    parsed_args = parser.parse_args(sys.argv[1:])

    visualize_pcb_components(parsed_args.dump_file, parsed_args.output_dir)
