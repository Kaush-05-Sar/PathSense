
class HazardPrioritizer:

    def __init__(
        self,
        max_track_gap=1.5,
        proximity_reference=0.04,
        movement_reference=150.0,
        persistence_reference=2.0
    ):
        self.track_history = {}

        self.max_track_gap = max_track_gap
        self.proximity_reference = proximity_reference
        self.movement_reference = movement_reference
        self.persistence_reference = persistence_reference

        print("Hazard prioritizer initialized.")

    def clamp(self, value):

        return max(0.0, min(1.0, value))

    def calculate_proximity(self, relative_size, distance_ft=None):

        size_proximity = self.clamp(
            relative_size / self.proximity_reference
        )
        if distance_ft is None:
            return size_proximity

        # Closer than ~25 ft scales proximity smoothly up to 1.0 at <= 3 ft.
        dist_proximity = self.clamp(
            (25.0 - float(distance_ft)) / 22.0
        )
        return max(size_proximity, dist_proximity)

    def calculate_corridor_relevance(self, obj, image_width):

        x1, y1, x2, y2 = obj["bbox"]

        bottom_center_x = (x1 + x2) / 2

        normalized_x = bottom_center_x / image_width

        distance_from_center = abs(normalized_x - 0.5)

        if distance_from_center <= 0.20:
            return 1.0

        score = 1.0 - (
            (distance_from_center - 0.20) / 0.25
        )

        return self.clamp(score)

    def calculate_movement(self, obj):

        if obj.get("motion_status", "unknown") != "moving":
            return 0.0

        return self.clamp(
            obj.get("image_speed_px_s", 0.0)
            / self.movement_reference
        )

    def calculate_persistence(self, track_id, timestamp):

        previous = self.track_history.get(track_id)

        if (
            previous is None
            or timestamp - previous["last_seen"]
            > self.max_track_gap
        ):
            first_seen = timestamp

        else:
            first_seen = previous["first_seen"]

        self.track_history[track_id] = {
            "first_seen": first_seen,
            "last_seen": timestamp
        }

        duration = timestamp - first_seen

        return self.clamp(
            duration / self.persistence_reference
        )

    def analyze(self, motion_objects, frame_shape, timestamp):

        image_height, image_width = frame_shape[:2]

        prioritised_objects = []

        for obj in motion_objects:

            track_id = obj["track_id"]

            proximity = self.calculate_proximity(
                obj["relative_size"],
                distance_ft=obj.get("distance_ft")
            )

            corridor = self.calculate_corridor_relevance(
                obj, image_width
            )

            movement = self.calculate_movement(obj)

            persistence = self.calculate_persistence(
                track_id, timestamp
            )

            # Original hazard-scoring formula preserved.
            hazard_score = 100 * (
                0.30 * proximity
                + 0.35 * corridor
                + 0.15 * movement
                + 0.20 * persistence
            )

            if hazard_score >= 65:
                priority = "high"

            elif hazard_score >= 35:
                priority = "medium"

            else:
                priority = "low"

            result = obj.copy()

            result.update({

                "proximity_score": round(proximity, 3),
                "corridor_score": round(corridor, 3),
                "movement_score": round(movement, 3),
                "persistence_score": round(persistence, 3),

                "hazard_score": round(hazard_score, 2),
                "priority": priority
            })

            prioritised_objects.append(result)

        # Remove expired track histories.
        expired_ids = [
            track_id
            for track_id, history in self.track_history.items()
            if timestamp - history["last_seen"]
            > self.max_track_gap
        ]

        for track_id in expired_ids:
            del self.track_history[track_id]

        # Highest hazard score first.
        prioritised_objects.sort(
            key=lambda item: item["hazard_score"],
            reverse=True
        )

        return prioritised_objects
