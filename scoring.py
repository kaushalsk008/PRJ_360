"""
Priority scoring logic for SignalSync lanes.
"""

# Default weights for priority score
# score = count * W_COUNT + waiting_time * W_WAIT
W_COUNT = 1.0
W_WAIT = 0.5


def calculate_scores(lane_counts: dict, waiting_times: dict, w_count: float = W_COUNT, w_wait: float = W_WAIT) -> dict:
    """
    Computes priority scores for each lane.
    
    Args:
        lane_counts: dict of {lane_name: count}
        waiting_times: dict of {lane_name: seconds_waiting}
        w_count: weight for vehicle volume
        w_wait: weight for cumulative waiting time
        
    Returns:
        dict of {lane_name: float_score}
    """
    scores = {}
    for lane in lane_counts:
        count = lane_counts.get(lane, 0)
        wait = waiting_times.get(lane, 0.0)
        scores[lane] = round(count * w_count + wait * w_wait, 2)
    return scores
