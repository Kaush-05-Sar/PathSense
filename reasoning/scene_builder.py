
class SceneBuilder:

    def __init__(self):

        print("Scene builder initialized.")

    def build(
        self,
        timestamp,
        objects,
        frame_shape,
        walkable_area=None,
        walkable_area_ratio=0.0,
        corridor=None,
        surface_hazards=None,
        path_direction="unknown"
    ):

        image_height, image_width = frame_shape[:2]

        scene = {

            "timestamp": timestamp,

            "frame": {
                "height": image_height,
                "width": image_width
            },

            # Tracked objects.
            "objects": [
                obj.copy() for obj in objects
            ],

            # Semantic segmentation results.
            "walkable_area": walkable_area,

            "walkable_area_ratio": float(
                walkable_area_ratio
            ),

            # Estimated walkable corridor.
            "corridor": (
                corridor.copy()
                if corridor is not None
                else None
            ),

            # Preliminary path direction.
            "path_direction": path_direction,

            # Reserved for future surface-hazard detection.
            "surface_hazards": (
                surface_hazards
                if surface_hazards is not None
                else []
            ),

            # Prioritized hazards.
            "hazards": []

        }

        return scene
