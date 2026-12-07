
class AlertManager:

    def __init__(self, cooldown_seconds=4.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alerts = {}

        print("Alert manager initialized.")

    def prune_missing(self, active_track_ids):
        missing = [
            tid for tid in self.last_alerts
            if tid not in active_track_ids
        ]
        for tid in missing:
            del self.last_alerts[tid]

    def should_announce(self, obj, timestamp, force=False):

        priority = obj["priority"]
        track_id = obj["track_id"]
        distance_label = obj.get("distance_label")

        # Ignore low-priority detections unless explicitly forced (e.g. nearest obstacle).
        if priority == "low" and not force:
            return False

        previous = self.last_alerts.get(track_id)

        # Announce a newly detected object immediately.
        if previous is None or force:
            self.last_alerts[track_id] = {
                "priority": priority,
                "distance_label": distance_label,
                "timestamp": timestamp
            }
            return True

        previous_priority = previous["priority"]
        previous_distance = previous.get("distance_label")
        elapsed = timestamp - previous["timestamp"]

        priority_values = {
            "low": 0,
            "medium": 1,
            "high": 2
        }

        # Announce immediately if priority increases or object got closer.
        if (
            priority_values[priority]
            > priority_values[previous_priority]
            or (distance_label and distance_label != previous_distance)
        ):
            self.last_alerts[track_id] = {
                "priority": priority,
                "distance_label": distance_label,
                "timestamp": timestamp
            }
            return True

        # Repeat only after the cooldown period.
        if elapsed >= self.cooldown_seconds:
            self.last_alerts[track_id] = {
                "priority": priority,
                "distance_label": distance_label,
                "timestamp": timestamp
            }
            return True

        return False
