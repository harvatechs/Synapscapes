import pytest
import math
from agents.world_builder import Lane, Vector2D

def test_lane_distance_to_point_on_line():
    """Test point exactly on the lane center line."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 0),
                start_pos=Vector2D(0, 0), end_pos=Vector2D(10, 0))
    point = Vector2D(5, 0)
    assert lane.distance_to_point(point) == 0.0

def test_lane_distance_to_point_perpendicular():
    """Test point perpendicular to the lane center line."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 0),
                start_pos=Vector2D(0, 0), end_pos=Vector2D(10, 0))
    point = Vector2D(5, 5)
    assert lane.distance_to_point(point) == 5.0

def test_lane_distance_to_point_beyond_start():
    """Test point beyond the start of the lane."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 0),
                start_pos=Vector2D(0, 0), end_pos=Vector2D(10, 0))
    point = Vector2D(-5, 0)
    # The projection should be clamped to start_pos
    assert lane.distance_to_point(point) == 5.0

def test_lane_distance_to_point_beyond_end():
    """Test point beyond the end of the lane."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 0),
                start_pos=Vector2D(0, 0), end_pos=Vector2D(10, 0))
    point = Vector2D(15, 0)
    # The projection should be clamped to end_pos
    assert lane.distance_to_point(point) == 5.0

def test_lane_distance_to_point_zero_length():
    """Test lane with zero length (start_pos == end_pos)."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 0),
                start_pos=Vector2D(5, 5), end_pos=Vector2D(5, 5))
    point = Vector2D(5, 10)
    assert lane.distance_to_point(point) == 5.0

def test_lane_distance_to_point_diagonal():
    """Test diagonal lane distance calculation."""
    # Lane from (0,0) to (10,10)
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(1, 1).normalized(),
                start_pos=Vector2D(0, 0), end_pos=Vector2D(10, 10))

    # Point at (0, 10)
    # Projection should be (5, 5)
    # Distance from (0, 10) to (5, 5) is sqrt(5^2 + (-5)^2) = sqrt(50)
    point = Vector2D(0, 10)
    assert lane.distance_to_point(point) == pytest.approx(math.sqrt(50))

def test_lane_distance_to_point_negative_coords():
    """Test distance calculation with negative coordinates."""
    lane = Lane(id=1, road_id=1, index=0, width=3.5, direction=Vector2D(0, 1),
                start_pos=Vector2D(-10, -10), end_pos=Vector2D(-10, 0))
    point = Vector2D(-15, -5)
    # Projection should be (-10, -5)
    # Distance from (-15, -5) to (-10, -5) is 5.0
    assert lane.distance_to_point(point) == 5.0
