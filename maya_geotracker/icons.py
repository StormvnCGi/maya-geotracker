"""Procedural HiDPI Qt vector icon library for Maya GeoTracker (PySide2 / PySide6)."""

from typing import Dict, Tuple

try:
    from PySide6 import QtCore, QtGui
except ImportError:
    from PySide2 import QtCore, QtGui


_ICON_CACHE: Dict[Tuple[str, str, int], QtGui.QIcon] = {}


def _poly(pts) -> QtGui.QPolygonF:
    return QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in pts])


def _draw_glyph(p: QtGui.QPainter, name: str, c: QtGui.QColor) -> None:
    pen = QtGui.QPen(c, 1.45, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    thin = QtGui.QPen(c, 1.15, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)

    if name == "wand":
        p.drawLine(QtCore.QPointF(2.5, 13.5), QtCore.QPointF(9.8, 6.2))
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(11.6, 4.4), 1.3, 1.3)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(thin)
        for dx, dy in ((0, -3.1), (0, 3.1), (-3.1, 0), (3.1, 0)):
            p.drawLine(QtCore.QPointF(11.6 + dx * 0.55, 4.4 + dy * 0.55), QtCore.QPointF(11.6 + dx, 4.4 + dy))

    elif name == "brush":
        p.drawLine(QtCore.QPointF(13.2, 2.8), QtCore.QPointF(7.2, 8.8))
        p.setBrush(c)
        p.drawPolygon(_poly([(6.9, 8.2), (8.2, 9.5), (5.3, 13.2), (2.8, 13.5), (3.5, 11.0)]))

    elif name == "eraser":
        p.drawPolygon(_poly([(6.2, 3.2), (12.8, 3.2), (9.2, 11.8), (2.6, 11.8)]))
        p.drawLine(QtCore.QPointF(4.4, 7.5), QtCore.QPointF(11.0, 7.5))
        p.drawLine(QtCore.QPointF(2.6, 13.4), QtCore.QPointF(13.4, 13.4))

    elif name == "undo":
        path = QtGui.QPainterPath()
        path.moveTo(4.0, 6.2)
        path.cubicTo(6.5, 3.2, 12.6, 3.8, 12.6, 8.5)
        path.cubicTo(12.6, 11.8, 9.2, 12.8, 6.2, 12.5)
        p.drawPath(path)
        p.drawPolygon(_poly([(2.5, 6.5), (5.8, 3.5), (5.8, 8.0)]))

    elif name == "redo":
        path = QtGui.QPainterPath()
        path.moveTo(12.0, 6.2)
        path.cubicTo(9.5, 3.2, 3.4, 3.8, 3.4, 8.5)
        path.cubicTo(3.4, 11.8, 6.8, 12.8, 9.8, 12.5)
        p.drawPath(path)
        p.drawPolygon(_poly([(13.5, 6.5), (10.2, 3.5), (10.2, 8.0)]))

    elif name == "reset":
        p.drawArc(QtCore.QRectF(3.0, 3.0, 10.0, 10.0), 40 * 16, 275 * 16)
        p.setBrush(c)
        p.drawPolygon(_poly([(13.2, 5.2), (10.2, 2.8), (10.0, 6.2)]))

    elif name == "add_obj":
        p.drawRoundedRect(QtCore.QRectF(2.8, 2.8, 8.0, 8.0), 1.4, 1.4)
        p.drawLine(QtCore.QPointF(11.5, 8.5), QtCore.QPointF(11.5, 14.0))
        p.drawLine(QtCore.QPointF(8.8, 11.2), QtCore.QPointF(14.2, 11.2))

    elif name == "dilate":
        p.drawRect(QtCore.QRectF(5.2, 5.2, 5.6, 5.6))
        p.setPen(thin)
        for sx, sy, ex, ey in (
            (8.0, 4.0, 8.0, 1.8),
            (8.0, 12.0, 8.0, 14.2),
            (4.0, 8.0, 1.8, 8.0),
            (12.0, 8.0, 14.2, 8.0),
        ):
            p.drawLine(QtCore.QPointF(sx, sy), QtCore.QPointF(ex, ey))

    elif name == "invert":
        p.drawEllipse(QtCore.QRectF(2.5, 2.5, 11.0, 11.0))
        p.setBrush(c)
        path = QtGui.QPainterPath()
        path.moveTo(8.0, 2.5)
        path.arcTo(QtCore.QRectF(2.5, 2.5, 11.0, 11.0), 90, 180)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "trash":
        p.drawLine(QtCore.QPointF(3.0, 4.2), QtCore.QPointF(13.0, 4.2))
        p.drawLine(QtCore.QPointF(6.2, 2.4), QtCore.QPointF(9.8, 2.4))
        p.drawPolygon(_poly([(4.2, 4.5), (11.8, 4.5), (11.0, 13.5), (5.0, 13.5)]))
        p.setPen(thin)
        p.drawLine(QtCore.QPointF(6.8, 6.8), QtCore.QPointF(6.8, 11.5))
        p.drawLine(QtCore.QPointF(9.2, 6.8), QtCore.QPointF(9.2, 11.5))

    elif name == "copy":
        p.drawRoundedRect(QtCore.QRectF(5.2, 2.4, 8.0, 9.2), 1.2, 1.2)
        p.drawRoundedRect(QtCore.QRectF(2.8, 4.8, 8.0, 9.2), 1.2, 1.2)

    elif name == "flow":
        p.drawLine(QtCore.QPointF(2.5, 8.0), QtCore.QPointF(12.5, 8.0))
        p.drawPolygon(_poly([(13.5, 8.0), (9.8, 5.2), (9.8, 10.8)]))
        p.setPen(thin)
        p.drawLine(QtCore.QPointF(2.8, 4.2), QtCore.QPointF(8.5, 4.2))
        p.drawLine(QtCore.QPointF(2.8, 11.8), QtCore.QPointF(8.5, 11.8))

    elif name == "sparkle":
        p.setBrush(c)
        p.drawPolygon(_poly([(8.0, 1.8), (9.4, 6.6), (14.2, 8.0), (9.4, 9.4), (8.0, 14.2), (6.6, 9.4), (1.8, 8.0), (6.6, 6.6)]))

    elif name == "track_back":
        p.setBrush(c)
        p.drawPolygon(_poly([(2.2, 8.0), (7.6, 4.0), (7.6, 12.0)]))
        p.drawPolygon(_poly([(7.8, 8.0), (13.4, 4.0), (13.4, 12.0)]))

    elif name == "track_fwd":
        p.setBrush(c)
        p.drawPolygon(_poly([(13.8, 8.0), (8.4, 4.0), (8.4, 12.0)]))
        p.drawPolygon(_poly([(8.2, 8.0), (2.6, 4.0), (2.6, 12.0)]))

    elif name == "track_all":
        p.setBrush(c)
        p.drawPolygon(_poly([(1.8, 8.0), (6.4, 4.5), (6.4, 11.5)]))
        p.drawPolygon(_poly([(14.2, 8.0), (9.6, 4.5), (9.6, 11.5)]))
        p.drawRect(QtCore.QRectF(7.1, 4.8, 1.8, 6.4))

    elif name == "stop":
        p.setBrush(c)
        p.drawRoundedRect(QtCore.QRectF(3.6, 3.6, 8.8, 8.8), 1.4, 1.4)

    elif name == "first":
        p.setBrush(c)
        p.drawRect(QtCore.QRectF(2.8, 3.5, 1.8, 9.0))
        p.drawPolygon(_poly([(5.4, 8.0), (12.6, 3.6), (12.6, 12.4)]))

    elif name == "prev":
        p.setBrush(c)
        p.drawPolygon(_poly([(4.2, 8.0), (11.6, 3.5), (11.6, 12.5)]))

    elif name == "play":
        p.setBrush(c)
        p.drawPolygon(_poly([(4.2, 3.0), (13.0, 8.0), (4.2, 13.0)]))

    elif name == "pause":
        p.setBrush(c)
        p.drawRoundedRect(QtCore.QRectF(3.8, 3.2, 3.0, 9.6), 0.7, 0.7)
        p.drawRoundedRect(QtCore.QRectF(9.2, 3.2, 3.0, 9.6), 0.7, 0.7)

    elif name == "next":
        p.setBrush(c)
        p.drawPolygon(_poly([(11.8, 8.0), (4.4, 3.5), (4.4, 12.5)]))

    elif name == "last":
        p.setBrush(c)
        p.drawRect(QtCore.QRectF(11.4, 3.5, 1.8, 9.0))
        p.drawPolygon(_poly([(10.6, 8.0), (3.4, 3.6), (3.4, 12.4)]))

    elif name == "fit":
        # 4 outward corner brackets around an inner frame
        for x0, y0, dx, dy in (
            (2.2, 2.2, 3.2, 3.2),
            (13.8, 2.2, -3.2, 3.2),
            (2.2, 13.8, 3.2, -3.2),
            (13.8, 13.8, -3.2, -3.2),
        ):
            p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x0 + dx, y0))
            p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x0, y0 + dy))
        p.setPen(thin)
        p.drawRect(QtCore.QRectF(5.5, 5.5, 5.0, 5.0))

    elif name == "save":
        p.drawPolygon(_poly([(2.5, 8.4), (6.2, 12.2), (13.6, 4.2)]))

    elif name == "close":
        p.drawLine(QtCore.QPointF(3.6, 3.6), QtCore.QPointF(12.4, 12.4))
        p.drawLine(QtCore.QPointF(12.4, 3.6), QtCore.QPointF(3.6, 12.4))

    elif name == "film":
        p.drawRoundedRect(QtCore.QRectF(2.2, 3.2, 11.6, 9.6), 1.2, 1.2)
        p.setPen(thin)
        p.drawLine(QtCore.QPointF(4.8, 3.2), QtCore.QPointF(4.8, 12.8))
        p.drawLine(QtCore.QPointF(11.2, 3.2), QtCore.QPointF(11.2, 12.8))
        p.setBrush(c)
        p.drawPolygon(_poly([(6.8, 5.8), (10.0, 8.0), (6.8, 10.2)]))

    elif name == "pin":
        p.drawEllipse(QtCore.QRectF(4.4, 2.2, 7.2, 7.2))
        p.drawLine(QtCore.QPointF(8.0, 9.4), QtCore.QPointF(8.0, 14.2))
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(8.0, 5.8), 1.5, 1.5)

    elif name == "camera":
        p.drawRoundedRect(QtCore.QRectF(2.0, 4.5, 9.0, 7.0), 1.4, 1.4)
        p.drawPolygon(_poly([(11.0, 6.8), (14.2, 4.6), (14.2, 11.4), (11.0, 9.2)]))

    elif name == "mesh":
        p.drawPolygon(_poly([(8.0, 2.0), (13.4, 5.0), (13.4, 11.0), (8.0, 14.0), (2.6, 11.0), (2.6, 5.0)]))
        p.setPen(thin)
        p.drawLine(QtCore.QPointF(8.0, 8.0), QtCore.QPointF(8.0, 14.0))
        p.drawLine(QtCore.QPointF(8.0, 8.0), QtCore.QPointF(2.6, 5.0))
        p.drawLine(QtCore.QPointF(8.0, 8.0), QtCore.QPointF(13.4, 5.0))

    elif name == "face":
        p.drawEllipse(QtCore.QRectF(2.8, 2.2, 10.4, 11.6))
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(5.8, 6.5), 0.9, 0.9)
        p.drawEllipse(QtCore.QPointF(10.2, 6.5), 0.9, 0.9)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(thin)
        p.drawArc(QtCore.QRectF(5.6, 8.2, 4.8, 2.8), 200 * 16, 140 * 16)

    elif name == "mask":
        p.drawRoundedRect(QtCore.QRectF(2.2, 3.0, 11.6, 10.0), 1.4, 1.4)
        p.setBrush(c)
        p.drawEllipse(QtCore.QRectF(5.2, 5.2, 5.6, 5.6))

    elif name == "optics":
        p.drawEllipse(QtCore.QRectF(2.4, 2.4, 11.2, 11.2))
        p.drawEllipse(QtCore.QRectF(5.6, 5.6, 4.8, 4.8))

    elif name == "display":
        path = QtGui.QPainterPath()
        path.moveTo(2.0, 8.0)
        path.quadTo(8.0, 2.5, 14.0, 8.0)
        path.quadTo(8.0, 13.5, 2.0, 8.0)
        p.drawPath(path)
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(8.0, 8.0), 2.0, 2.0)

    elif name == "export":
        p.drawLine(QtCore.QPointF(8.0, 10.2), QtCore.QPointF(8.0, 2.6))
        p.drawPolygon(_poly([(8.0, 2.0), (5.0, 5.4), (11.0, 5.4)]))
        p.drawPolyline(_poly([(3.0, 10.2), (3.0, 13.4), (13.0, 13.4), (13.0, 10.2)]))

    elif name == "ram":
        p.drawRoundedRect(QtCore.QRectF(3.2, 3.2, 9.6, 9.6), 1.4, 1.4)
        p.drawRect(QtCore.QRectF(5.8, 5.8, 4.4, 4.4))
        p.setPen(thin)
        for v in (5.5, 8.0, 10.5):
            p.drawLine(QtCore.QPointF(v, 1.6), QtCore.QPointF(v, 3.2))
            p.drawLine(QtCore.QPointF(v, 12.8), QtCore.QPointF(v, 14.4))

    elif name == "refine":
        p.drawLine(QtCore.QPointF(2.5, 8.0), QtCore.QPointF(5.8, 8.0))
        p.drawLine(QtCore.QPointF(10.2, 8.0), QtCore.QPointF(13.5, 8.0))
        p.drawLine(QtCore.QPointF(8.0, 2.5), QtCore.QPointF(8.0, 5.8))
        p.drawLine(QtCore.QPointF(8.0, 10.2), QtCore.QPointF(8.0, 13.5))
        p.drawEllipse(QtCore.QRectF(4.8, 4.8, 6.4, 6.4))

    elif name == "smooth":
        path = QtGui.QPainterPath()
        path.moveTo(2.0, 10.0)
        path.cubicTo(4.5, 3.0, 7.0, 3.0, 8.0, 8.0)
        path.cubicTo(9.0, 13.0, 11.5, 13.0, 14.0, 6.0)
        p.drawPath(path)

    elif name == "center":
        p.drawEllipse(QtCore.QRectF(4.2, 4.2, 7.6, 7.6))
        p.drawLine(QtCore.QPointF(8.0, 1.8), QtCore.QPointF(8.0, 4.2))
        p.drawLine(QtCore.QPointF(8.0, 11.8), QtCore.QPointF(8.0, 14.2))
        p.drawLine(QtCore.QPointF(1.8, 8.0), QtCore.QPointF(4.2, 8.0))
        p.drawLine(QtCore.QPointF(11.8, 8.0), QtCore.QPointF(14.2, 8.0))

    elif name == "warning":
        p.drawPolygon(_poly([(8.0, 2.4), (14.0, 13.2), (2.0, 13.2)]))
        p.drawLine(QtCore.QPointF(8.0, 6.2), QtCore.QPointF(8.0, 9.6))
        p.setBrush(c)
        p.drawEllipse(QtCore.QPointF(8.0, 11.4), 0.7, 0.7)


def get_icon(name: str, color: str = "#edf1f5", size: int = 16) -> QtGui.QIcon:
    """Return a crisp 2x HiDPI procedural vector QIcon cached by (name, color, size)."""
    key = (str(name), str(color), int(size))
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    dpr = 2
    pix = QtGui.QPixmap(size * dpr, size * dpr)
    pix.fill(QtCore.Qt.transparent)
    pix.setDevicePixelRatio(float(dpr))

    painter = QtGui.QPainter(pix)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.scale(float(size) / 16.0, float(size) / 16.0)
    _draw_glyph(painter, name, QtGui.QColor(color))
    painter.end()

    icon = QtGui.QIcon(pix)
    _ICON_CACHE[key] = icon
    return icon
