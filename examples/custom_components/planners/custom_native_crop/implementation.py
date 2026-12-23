"""Reuse existing native crop and resize planners."""
from kohakumoss_data.registry import PLANNERS

def build_planner(geometry_mode="square_crop",**native):
    return PLANNERS.get(geometry_mode)(**native)
