import cv2
import numpy as np
from .lights import XODR


class Road:
    """Town10HD 바닥을 10cm 격자로 그려 둔다. 서버 연결 없음."""
    def __init__(self):
        import carla
        town = carla.Map('Town10HD',XODR.read_text())
        self.mask = np.zeros((5000,5000),np.uint8)
        for wp in town.generate_waypoints(.8):
            self.draw(wp)
            right = wp.get_right_lane()
            if right and right.lane_type in (carla.LaneType.Shoulder,carla.LaneType.Parking):
                self.draw(right)

    def draw(self,wp):
        loc = wp.transform.location
        point = round(loc.x*10)+2500,round(-loc.y*10)+2500
        cv2.circle(self.mask,point,round(wp.lane_width*5)+10,1,-1)

    def keep(self,xy):
        ij = np.rint(xy*10).astype(np.int32)+2500
        valid = ((ij>=0)&(ij<5000)).all(axis=1)
        ij = ij[valid]
        valid[valid] = self.mask[ij[:,1],ij[:,0]]!=0
        return valid
