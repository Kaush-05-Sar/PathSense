
class AlertManager:

    def __init__(self, cooldown_seconds=4.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alerts = {}

        print("Alert manager initialized.")

    def should_announce(self, obj, timestamp):

        priority = obj["priority"]
        track_id = obj["track_id"]

        # Ignore low-priority detections.
        if priority == "low":
            return False

        previous = self.last_alerts.get(track_id)

        # Announce a newly detected object.
        if previous is None:
            self.last_alerts[track_id] = {
                "priority": priority,
                "timestamp": timestamp
            }
            return True

        previous_priority = previous["priority"]
        elapsed = timestamp - previous["timestamp"]

        priority_values = {
            "low": 0,
            "medium": 1,
            "high": 2
        }

        # Announce immediately if priority increases.
        if (
            priority_values[priority]
            > priority_values[previous_priority]
        ):
            self.last_alerts[track_id] = {
                "priority": priority,
                "timestamp": timestamp
            }
            return True

        # Repeat only after the cooldown period.
        if elapsed >= self.cooldown_seconds:
            self.last_alerts[track_id] = {
                "priority": priority,
                "timestamp": timestamp
            }
            return True

        return False
