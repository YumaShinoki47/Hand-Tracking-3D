"""spec/handframe.md の Python 実装。simulator/core/ と対になる。

片方を変えたら、他方と spec/vectors/ を同じコミットで直すこと（根の CLAUDE.md）。
両実装がテストベクタを通すことは pipeline/core/tests/run_vectors.py と
simulator/core/tests/run_vectors.mjs で確かめる。
"""
from .contamination import LID_COVER_RADIUS_MM, ContaminationCounter, inside_landmarks, lid_closed, lid_position_3d
from .geometry import (POPULATION_HAND_LENGTH_MM, SEX_HAND_LENGTH_MM, geometric_wrist_depth, hand_length_mp,
                       mean_hand_pose, palm_center_2d, palm_center_3d, positions_3d, z_pnp)
from .handframe import HandFrameError, validate_depth_estimate, validate_hand_frame
from .model_input import model_input, normalized_landmarks, undistort_point
from .sqpnp import solve_sqpnp

__all__ = [
    'LID_COVER_RADIUS_MM', 'ContaminationCounter', 'inside_landmarks', 'lid_closed', 'lid_position_3d',
    'POPULATION_HAND_LENGTH_MM', 'SEX_HAND_LENGTH_MM', 'geometric_wrist_depth', 'hand_length_mp',
    'mean_hand_pose', 'palm_center_2d', 'palm_center_3d', 'positions_3d', 'z_pnp',
    'HandFrameError', 'validate_depth_estimate', 'validate_hand_frame',
    'model_input', 'normalized_landmarks', 'undistort_point', 'solve_sqpnp',
]
