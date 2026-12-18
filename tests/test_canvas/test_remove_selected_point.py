import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtCore, QtWidgets

    from anylabeling.views.labeling.shape import Shape
    from anylabeling.views.labeling.widgets.canvas import Canvas

    PYQT_AVAILABLE = True
except Exception:
    PYQT_AVAILABLE = False


@unittest.skipUnless(
    PYQT_AVAILABLE, "PyQt6 is required for canvas remove point tests"
)
class TestCanvasRemoveSelectedPoint(unittest.TestCase):

    def setUp(self):
        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication([])
        self.canvas = Canvas(parent=None)
        self.canvas.scale = 1.0
        self.moved = []
        self.canvas.shape_moved.connect(lambda: self.moved.append(True))

    def tearDown(self):
        self.canvas.close()
        self.app.processEvents()

    def make_polygon(self):
        shape = Shape(label="object", shape_type="polygon")
        shape.points = [
            QtCore.QPointF(x, y)
            for x, y in [(0, 0), (10, 0), (20, 5), (10, 10), (0, 10)]
        ]
        shape.close()
        self.canvas.shapes = [shape]
        self.canvas.store_shapes()
        return shape

    def test_remove_selected_point_reports_change(self):
        shape = self.make_polygon()
        original_points = shape.points.copy()
        self.canvas.prev_h_shape = shape
        self.canvas.prev_h_vertex = 2

        self.canvas.remove_selected_point()

        self.assertEqual(len(shape.points), 4)
        self.assertEqual(self.moved, [True])
        self.assertFalse(self.canvas.moving_shape)
        self.assertEqual(len(self.canvas.shapes_backups[-1][0].points), 4)

        self.canvas.store_moving_shape()
        self.assertEqual(self.moved, [True])

        self.canvas.restore_shape()
        self.assertEqual(self.canvas.shapes[0].points, original_points)

    def test_remove_selected_point_without_vertex_is_noop(self):
        shape = self.make_polygon()
        self.canvas.prev_h_shape = shape
        self.canvas.prev_h_vertex = None

        self.canvas.remove_selected_point()

        self.assertEqual(len(shape.points), 5)
        self.assertEqual(self.moved, [])


if __name__ == "__main__":
    unittest.main()
