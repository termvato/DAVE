import numpy as np

def matching_age(samples, q, grip, joint_tolerance, grip_tolerance):
    for age, (earlier_q, earlier_grip, _) in enumerate(reversed(samples), start=1):
        if abs(grip - earlier_grip) <= grip_tolerance and np.max(np.abs(q - earlier_q)) <= joint_tolerance:
            return age
    return None
