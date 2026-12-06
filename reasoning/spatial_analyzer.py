
class SpatialAnalyzer:

    def __init__(self):
        print("Spatial analyzer initialized.")

    def get_horizontal_position(self, center_x, image_width):

        normalized_x = center_x / image_width

        if normalized_x < 1 / 3:
            return "left"

        elif normalized_x < 2 / 3:
            return "centre"

        return "right"

    def get_vertical_position(self, center_y, image_height):

        normalized_y = center_y / image_height

        if normalized_y < 1 / 3:
            return "upper"

        elif normalized_y < 2 / 3:
            return "middle"

        return "lower"

    def analyze(self, tracked_objects, frame_shape):

        image_height, image_width = frame_shape[:2]

        spatial_objects = []

        for obj in tracked_objects:

            x1, y1, x2, y2 = obj["bbox"]

            # Calculate the bounding-box centre.
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Determine image-relative position.
            horizontal_position = self.get_horizontal_position(
                center_x,
                image_width
            )

            vertical_position = self.get_vertical_position(
                center_y,
                image_height
            )

            # Calculate bounding-box area.
            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)

            box_area = box_width * box_height
            image_area = image_width * image_height

            relative_size = box_area / image_area

            # Preserve original tracking information.
            spatial_info = obj.copy()

            spatial_info.update({
                "center": [
                    round(center_x, 2),
                    round(center_y, 2)
                ],
                "horizontal_position": horizontal_position,
                "vertical_position": vertical_position,
                "relative_size": round(relative_size, 4)
            })

            spatial_objects.append(spatial_info)

        return spatial_objects
