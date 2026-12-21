def get_coordinates(dt_box):
    """
    Trích xuất danh sách hộp bao (xmin, xmax, ymin, ymax) từ kết quả đa giác phát hiện chữ.
    """
    coordinate_list = []
    if dt_box is None:
        return coordinate_list
    if isinstance(dt_box, (list, tuple)) or hasattr(dt_box, '__iter__'):
        for item in dt_box:
            if item is None:
                continue
            xs = [int(pt[0]) for pt in item]
            ys = [int(pt[1]) for pt in item]
            if not xs or not ys:
                continue
            coordinate_list.append((min(xs), max(xs), min(ys), max(ys)))
    return coordinate_list
