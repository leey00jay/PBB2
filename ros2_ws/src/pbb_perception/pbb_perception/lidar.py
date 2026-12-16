import math
from collections import deque

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .rear_boxes import RearBoxes
from .turn_velocity import TurningVehicles


BOX_ANGLES = np.arange(180)*np.pi/360
BOX_ROTATIONS = np.stack([
    np.stack([np.cos(BOX_ANGLES), -np.sin(BOX_ANGLES)], axis=1),
    np.stack([np.sin(BOX_ANGLES), np.cos(BOX_ANGLES)], axis=1)], axis=1)


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c,-s],[s,c]])


def fit_rectangle(points):
    result = cv2.minAreaRect(points)
    _, (a, b), _ = result
    if len(points)<8 or not 2.25<=max(a,b)<=7 or min(a,b)>3.5:
        return result
    # 차량 두 면의 일부만 보이면 최소 면적 상자가 빈 삼각영역을 덮는다.
    # 점들이 사각형의 면에 가까운 방향을 고르고 원본 점은 모두 감싼다.
    hull = cv2.convexHull(points).reshape(-1,2)
    # 점 방향으로 연속해서 최솟값·최댓값을 구한다.
    axes = BOX_ROTATIONS.transpose(0,2,1)
    bounds = axes @ hull.T
    low, high = bounds.min(axis=2), bounds.max(axis=2)
    sample = points[np.linspace(0,len(points)-1,min(128,len(points)),dtype=int)]
    rotated = axes @ sample.T
    edges = np.minimum(rotated-low[:,:,None],high[:,:,None]-rotated)
    distances = np.minimum(edges[:,0],edges[:,1])
    costs = np.mean(np.minimum(distances,.3)**2,axis=1)
    index = int(np.argmin(costs))
    center = ((low[index]+high[index])/2) @ BOX_ROTATIONS[index].T
    return tuple(center),tuple(high[index]-low[index]),float(BOX_ANGLES[index]*180/np.pi)


def box(points):
    low, high = float(points[:,2].min()), float(points[:,2].max())
    (x,y),(a,b),angle = fit_rectangle(points[:,:2].copy())
    if b > a:
        a,b,angle = b,a,angle+90
    yaw = math.radians(angle) % math.pi
    kind = 'UNKNOWN'
    h = high - min(.15, low)
    distance = math.hypot(x,y)
    # 32채널 원거리 반사에서는 양 끝이 한 각도 간격씩 잘릴 수 있다.
    transverse = abs(math.sin(yaw-math.atan2(y,x)))
    sparse_face = distance>25 and a>=max(.8,1.55-.019*distance) and high<1.65
    # 원거리에서 낮은 빔 한 줄만 맞을 때는 폭과 방향이 맞는 얇은 끝면만 인정한다.
    low_face = (distance>40 and len(points)>=3 and 1.<=a<=2.4 and b<.4
                and transverse>.9 and .3<high<.75 and high-low<.1)
    if low < 1.35 and (.75 <= high <= 3.4 or low_face):
        van = high>1.85 and a>=.95 and transverse>.8 and b<.8
        if (a>=1.4 or sparse_face or van) and a<=2.55 and b<1.2 and transverse>.78:
            # 상자 방향을 센서에서 멀어지는 법선에 맞춘다.
            yaw -= math.pi/2
            length = 5.6 if van else 4.3
            shift = math.copysign((length-b)/2,x*math.cos(yaw)+y*math.sin(yaw))
            x += shift*math.cos(yaw)
            y += shift*math.sin(yaw)
            a,b = length,max(1.7,a)
            kind = 'VEHICLE'
        elif (2.25 <= a <= 7 and b <= 3.2) or (a>=1.4 and a<2.25 and b>=.95):
            kind = 'VEHICLE'
        elif sparse_face and a<=2.25 and b<1.3:
            kind = 'VEHICLE'
        elif a <= 1.1 and b <= .95 and high <= 2.25:
            kind = 'PEDESTRIAN'
        elif 1.1 < a <= 2.25 and b <= .95 and high <= 2.25:
            kind = 'CYCLIST'
    # 높은 상자형 차량은 드문 옆면 점에 최소 면적 상자를 맞추면 뒤판 법선이
    # 흔들린다. 센서와 가까운 좁은 띠에 폭 전체가 관측됐을 때만 뒤판을 기준으로 한다.
    if (kind=='VEHICLE' and 1.95<high<2.65 and low<1.
            and abs(x)>3*abs(y) and len(points)>=12):
        near = np.abs(points[:,0])
        edge = near.min()
        face = points[near<=edge+.25]
        width = float(np.ptp(points[:,1]))
        upper = np.count_nonzero(face[:,2]>1.8)
        if (upper>=3 and len(face)>=10 and 1.4<=width<=2.4 and np.ptp(face[:,1])>=width-.4
                and near.max()-edge<=5.6):
            x = math.copysign(edge+2.8,x)
            y = float((points[:,1].max()+points[:,1].min())/2)
            a,b,yaw = 5.6,max(width,1.85),0.
    # 높은 차의 뒷면과 옆면 일부만 보일 때 관측된 면에서 중심을 보정한다.
    if kind=='VEHICLE' and h>1.8 and 1.5<=a<5.6 and b>=1.1 and abs(x)>3*abs(y):
        span = float(np.ptp(points[:,0]))
        x += math.copysign(max(0.,5.6-span)/2,x)
        yaw = 0.
        a,b = 5.6,max(1.85,float(np.ptp(points[:,1])))
    return dict(classification=kind, center=[x,y,high-h/2], yaw=yaw,
                size_m=[max(a,.2),max(b,.15),max(h,.15)],
                confidence=min(1.,len(points)/20))


def split_tall(group):
    # 평면에서 닿아 보이는 기둥·공중 반사만 높이까지 넣어 재검사한다.
    if len(group)<4 or group[:,2].max()<2.5 or group[:,2].min()>1.45:
        return [group]
    # 높은 차량도 지지대와 지붕 높이가 겹친다. 맨 위의 좁은 수직 반사를
    # 따라 내려가 빈 간격이 있는 경우에만 격자 팽창으로 붙은 기둥을 떼어 낸다.
    top = group[group[:,2]>=group[:,2].max()-.2,:2]
    if np.ptp(top,axis=0).max()<=.55:
        center = (top.max(axis=0)+top.min(axis=0))*.5
        dist = np.sum((group[:,:2]-center)**2,axis=1)
        post = dist<.55**2
        body = group[~post]
        if (len(body)>=8 and np.min(dist[~post])>.7**2
                and group[post,2].min()<1.45 and 1.8<body[:,2].max()<2.65
                and np.ptp(body[:,:2],axis=0).max()>=1.4
                and cKDTree(body[:,:2]).query(group[post,:2])[0].min()>.44):
            return [body,group[post]]
    # 승용차 지붕 위 높이에서 폭이 좁은 지지대가 있는지 본다.
    middle = group[(group[:,2]>1.8)&(group[:,2]<2.5)]
    # 평면 격자에서만 닿은 공중 반사를 낮은 차체로부터 분리한다.
    if not len(middle):
        body = group[group[:,2]<=1.8]
        overhead = group[group[:,2]>=2.5]
        if (len(body)>=8 and body[:,2].max()<=1.65
                and np.ptp(body[:,:2],axis=0).max()>=1.5
                and cKDTree(body[:,:2]).query(overhead[:,:2])[0].min()>.44):
            return [body,overhead]
    if len(middle)<3:
        return [group]
    # 하나의 덮개 아래 떨어진 두 지지대가 있을 때도 각각의 범위만 분리한다.
    spread = np.ptp(middle[:,:2],axis=0)
    supports = [middle]
    if spread.max()>1.:
        axis = spread.argmax()
        order = np.argsort(middle[:,axis])
        gaps = np.diff(middle[order,axis])
        if gaps.max()<=1.:
            return [group]
        supports = np.split(middle[order], [gaps.argmax()+1])
        if any(len(part)<3 or np.ptp(part[:,:2],axis=0).max()>1. for part in supports):
            return [group]
    low = group[:,2]<1.8
    pad = .22 if len(supports)>1 else .15
    masks = [np.all((group[:,:2]>=part[:,:2].min(axis=0)-pad)
                    & (group[:,:2]<=part[:,:2].max(axis=0)+pad),axis=1)
             for part in supports]
    near = np.logical_or.reduce(masks)
    car = low & ~near
    if car.sum()<3 or np.ptp(group[car,:2],axis=0).max()<1.5:
        return [group]
    for mask in masks:
        if not np.any(low & mask):
            return [group]
        # 빔이 기둥 꼭대기를 비껴도 바로 옆에 덮개가 있고 차체와 떨어졌는지 확인한다.
        if not np.any(mask & (group[:,2]>=2.5)):
            # 사람 키 범위에서 끊긴 반사만으로 기둥이라고 판단하지 않는다.
            if group[mask,2].max()<=2.25:
                return [group]
            support = cKDTree(group[mask,:2])
            if (support.query(group[group[:,2]>=2.5,:2])[0].min()>.44
                    or support.query(group[car,:2])[0].min()<=.44):
                return [group]
    # 높이 차가 작으면 높은 차의 지붕일 수 있다.
    if group[car,2].max()>1.65:
        return [group]
    return [part for part in (group[car],*(group[m] for m in masks),group[~low & ~near]) if len(part)]


def clusters(cloud, road=None, origin=None, rot=None, singles=None, tiles=None):
    p = np.asarray(cloud[:,:3],dtype=np.float32)
    x,y,z = p.T
    # 평탄한 도로, base_link 기준. 자차와 낮은 노면 반사를 제외한다.
    p = p[np.isfinite(p).all(axis=1) & (x*x+y*y <= 10000)
          & (z>.22) & (z<3.8) & ((abs(x)>2.5)|(abs(y)>1.08))]
    if road is not None:
        p = p[road.keep(p[:,:2] @ rot.T + origin)]
    if not len(p):
        return []
    ij = np.floor(p[:,:2]/.22).astype(np.int32)
    # 빈 바깥쪽은 라벨링하지 않는다.
    ij -= ij.min(axis=0)
    grid = np.zeros(tuple(ij.max(axis=0)+1),np.uint8)
    grid[ij[:,0],ij[:,1]] = 1
    _,labels = cv2.connectedComponents(cv2.dilate(grid,np.ones((3,3),np.uint8)))
    ids = labels[ij[:,0],ij[:,1]]
    order = np.argsort(ids,kind='stable')
    groups = np.split(p[order],np.flatnonzero(np.diff(ids[order]))+1)
    objects, walls, samples = [], [], []
    parts = [part for group in groups for part in split_tall(group)]
    for group in parts:
        if len(group)==1 and singles is not None:
            singles.append(group[0])
        if len(group)<2:
            continue
        high = group[:,2].max()
        if len(group)==2 and (high<=.65 or high>2.1 or (abs(group[0,2]-group[1,2])<.25 and high<1.)):
            continue
        if group[:,2].min()>1.45:
            continue
        obj = box(group)
        if high<=.65 and obj['classification']!='VEHICLE':
            continue
        if obj['size_m'][2]>2.6 and obj['size_m'][0]<.6:
            continue
        if obj['size_m'][0]<=7 and obj['size_m'][1]<=3.5:
            objects.append(obj)
            samples.append(group)
            continue
        # 벽·울타리가 꺾이는 곳에서 상자가 빈 도로를 덮지 않도록 분할
        if tiles is not None:
            # 같은 군집에서 잘린 조각들은 분할 전 지도 좌표를 공유한다.
            surface = group[:,:2] @ rot.T+origin
        tile = np.floor(group[:,:2]/2).astype(np.int32)
        key = tile[:,0]*128+tile[:,1]
        order = np.argsort(key)
        for part in np.split(group[order],np.flatnonzero(np.diff(key[order]))+1):
            if len(part)<2 or part[:,2].max()<=.5:
                continue
            low,high = part.min(axis=0),part.max(axis=0)
            walls.append(dict(classification='UNKNOWN',center=((low+high)/2).tolist(),
                                yaw=0.,size_m=np.maximum(high-low,.15).tolist(),
                                confidence=min(1.,len(part)/20)))
            if tiles is not None:
                # 출력 상자와 별도로 조각의 점과 분할 전 표면을 보관한다.
                tiles[id(walls[-1])] = part[:,:2] @ rot.T+origin,surface
    return merge_parts(objects,samples)+walls


def merge_parts(objects,samples):
    # 한 차량의 앞면과 옆면이 별도 군집으로 보이는 경우를 합친다.
    vehicles = [o for o in objects if o['classification']=='VEHICLE' and o['size_m'][0]>=3]
    # 낮고 작은 반사 조각이 연속으로 모이면 먼저 하나의 넓은 물체로 묶는다.
    removed = set()
    for i,obj in enumerate(objects):
        if i in removed or obj['size_m'][0]>2.5 or obj['size_m'][2]>1.35:
            continue
        for j,other in enumerate(objects[i+1:],i+1):
            if j in removed or other['size_m'][0]>2.5 or other['size_m'][2]>1.35:
                continue
            dx = other['center'][0]-obj['center'][0]
            dy = other['center'][1]-obj['center'][1]
            dist = math.hypot(dx,dy)
            if not .8<dist<2.9 or min(obj['size_m'][0],other['size_m'][0])>1.6:
                continue
            small,large = sorted((obj,other),key=lambda o:o['size_m'][0])
            if large['size_m'][0]<.6:
                continue
            # 넓은 차체와 작은 조각의 중심을 잇는 방향은 차의 방향과 다르다.
            # 두 조각이 모두 크면 별개 물체일 수도 있어 기존 점유 폭을 유지한다.
            if (small['size_m'][0]<.6 and large['classification']=='VEHICLE'
                    and large['confidence']>=.8 and large['size_m'][1]>=.95):
                joined = box(np.vstack((samples[i],samples[j])))
                if joined['classification']=='VEHICLE' and joined['size_m'][0]>=2.25:
                    obj.update(joined)
                    vehicles.append(obj)
                    removed.add(j)
                    break
            obj['center'][0] += dx/2
            obj['center'][1] += dy/2
            obj['yaw'] = math.atan2(dy,dx)
            obj['size_m'] = [max(2.5,dist+1),1.5,max(obj['size_m'][2],other['size_m'][2])]
            obj['classification'] = 'VEHICLE'
            vehicles.append(obj)
            removed.add(j)
            break
    keep = []
    for i,obj in enumerate(objects):
        if i in removed:
            continue
        if obj['size_m'][0]>=2.5 or obj['size_m'][2]>2.6:
            keep.append(obj)
            continue
        for car in vehicles:
            if car is obj:
                continue
            dx = obj['center'][0]-car['center'][0]
            dy = obj['center'][1]-car['center'][1]
            if abs(dx)>4 or abs(dy)>4:
                continue
            c,s = math.cos(car['yaw']),math.sin(car['yaw'])
            along,across = abs(dx*c+dy*s),abs(dy*c-dx*s)
            length,width,height = car['size_m']
            if obj['size_m'][2]>=1.35 and across>width/2+.4:
                continue
            if obj['size_m'][2]<height and math.hypot(dx,dy)<length/2+.85 and across<width/2+.45:
                break
            if along>length/2+.6 or across>width/2+.55:
                continue
            if obj['classification']=='PEDESTRIAN' and obj['size_m'][2]>height+.12:
                continue
            break
        else:
            keep.append(obj)
    return keep


def front_face(obj, yaw):
    # 가까운 끝면에서 중심까지의 벡터를 map 축으로 저장한다.
    x,y = obj['center'][:2]
    angle = obj['yaw']
    length,width,_ = obj['size_m']
    along = x*math.cos(angle)+y*math.sin(angle)
    if (obj['classification']!='VEHICLE' or width<1.2
            or abs(along)<.8*math.hypot(x,y)):
        return None
    angle += yaw
    return math.copysign(length/2,along)*np.array([math.cos(angle),math.sin(angle)])


def person_size(shape):
    length,width,height = shape
    return length<=1.1 and width<=.95 and height<=2.1


def pedestrian_pair(shapes, obj):
    # 두 번만 보인 조각은 보행자 크기와 이동량을 함께 확인한다.
    first, last = shapes
    if not all(person_size(shape) and max(shape[:2]) <= .8 for shape in shapes):
        return False
    if min(first[2], last[2]) < .7 or max(first[2], last[2]) < 1.25:
        return False
    x, y = obj['center'][:2]
    vx, vy = obj['velocity_mps'][:2]
    if x <= 0. or math.hypot(x, y) > 35. or not .55 <= math.hypot(vx, vy) <= 3.:
        return False
    # 성긴 차체 끝면은 거리 방향으로 중심이 뛴다. 옆으로 건너거나
    # 두 관측 모두 몸통 높이와 평면 크기가 안정적일 때만 앞당긴다.
    stable = min(first[2], last[2]) >= 1.25 and max(
        abs(a-b) for a, b in zip(first, last)) <= .25
    return abs(vy) > abs(vx) or stable


def consistent_velocity(history, shapes, obj, velocity):
    # 가까운 보행자는 가로지르는 도중에 방향을 바꿀 수 있다.
    if (obj['classification']=='PEDESTRIAN' and math.hypot(*obj['center'][:2])<=25
            and all(map(person_size,shapes))):
        return True
    if obj['confidence']>=.6 and max(max(a)-min(a) for a in zip(*shapes))<=.15:
        return True
    # 점이 성기거나 모양이 바뀌면 같은 크기로 복원된 상자도 중심이 튄다.
    # 추정 속도로 이동한 직선에서 벗어난 최대 거리를 전체 이동량과 비교한다.
    times = np.array([t for t,_ in history])
    centers = np.array([p for _,p in history])
    residual = centers-centers.mean(axis=0)-(times-times.mean())[:,None]*velocity
    distance = np.linalg.norm(velocity)*(times[-1]-times[0])
    return np.max(np.linalg.norm(residual,axis=1))<=max(.1,distance/3)


def surface_motion(samples, velocity):
    # 자차에 고정된 격자 경계가 정지 물체 위를 지나가도 조각 중심은 움직인다.
    # 한 조각의 점을 이전 군집에 그대로 대거나 추정 이동량만큼 되돌려 본다.
    # 분할과 재결합 경계에서는 서로 다른 기준의 중심을 연결하지 않는다.
    if any(sample is None for sample in samples):
        return False
    old,_,surface = samples[0]
    now,points,_ = samples[-1]
    tree = cKDTree(surface)
    still = tree.query(points)[0]
    displacement = (now-old)*velocity
    shifted = tree.query(points-displacement)[0]
    # 평평한 면에서 점 간격과 이동량이 겹치면 미세한 오차로도 우열이 바뀐다.
    # 같은 점끼리 비교해 이동량의 10%보다 큰 개선이 있어야 한다.
    return np.median(still-shifted)>.1*np.linalg.norm(displacement)


def compatible_shapes(shapes, kind, previous):
    # 조각이 차체로 합쳐지는 순간에는 중심 이동만으로 속도를 알 수 없다.
    length,width,_ = shapes[-1]
    prev_length,prev_width,_ = shapes[-2]
    if abs(width-prev_width)>1. or (min(length,prev_length)<2.25 and abs(length-prev_length)>1.):
        return False
    # 원거리에서 유지한 차량 분류가 풀리거나 다른 크기의 물체에서 넘어온 경우.
    if kind=='PEDESTRIAN':
        return previous!='VEHICLE' and person_size(shapes[-2]) and person_size(shapes[-3])
    return True


def motion(history, shapes, faces, obj, v, previous=None):
    if len(history)<3 or not compatible_shapes(shapes,obj['classification'],previous):
        return False,v
    # 여러 스캔이 빠지고 길이까지 급변하면 다른 표면에 붙었을 수 있다.
    if history[-1][0]-history[-2][0]>.16 and abs(shapes[-1][0]-shapes[-2][0])>1.:
        return False,v
    if obj['classification'] not in ('VEHICLE','UNKNOWN') and max(a[0] for a in shapes)<2.5:
        return True,v
    # 차체 마스크에서 잘린 상자의 중심 이동은 실제 운동과 다를 수 있다.
    x,y = obj['center'][:2]
    length,width,_ = obj['size_m']
    front = abs(x)-.5*(abs(math.cos(obj['yaw']))*length+abs(math.sin(obj['yaw']))*width)
    if abs(y)<1.08 and abs(front-2.5)<.1:
        return False,v
    spread = max(max(axis)-min(axis) for axis in zip(*shapes))
    if spread<=.15 or not np.dot(v,v):
        return True,v
    # 모양이 크게 달라진 상자의 중심 속도를 그대로 쓰지 않는다.
    times = np.array([t for t,_ in history])
    positions = np.array([xy for _,xy in history])
    if (all(f is not None for f in faces) and len(faces)>=4
            and np.ptp([a[1] for a in shapes])<.2):
        # 차의 길이만 변하고 같은 면이 보이면 가까운 끝면으로 속도를 잰다.
        tips = positions-np.asarray(faces)
        slope = (tips[-1]-tips[0])/(times[-1]-times[0])
        deviation = tips-tips[0]-(times-times[0])[:,None]*slope
        if (np.max(np.linalg.norm(deviation,axis=1))<.08
                and np.linalg.norm(slope-v)<3. and np.linalg.norm(slope)<=15.):
            return True,slope if np.dot(slope,slope)>=.55**2 else np.zeros(2)
    # 각 변 길이가 비슷한 관측 쌍들의 속도 중앙값으로 재확인한다.
    i,j = np.triu_indices(len(history),1)
    sizes = np.asarray(shapes)
    keep = (np.abs(sizes[i]-sizes[j]).max(axis=1)<.25) & (times[j]-times[i]>.09)
    i,j = i[keep],j[keep]
    if len(i)>=3 and j.max()==len(history)-1:
        speeds = (positions[j]-positions[i])/(times[j]-times[i])[:,None]
        estimate = np.median(speeds,axis=0)
        residual = np.linalg.norm(speeds-estimate,axis=1)
        if np.median(residual)<.6 and np.linalg.norm(estimate-v)<3. and np.linalg.norm(estimate)<15.:
            return True,estimate if np.dot(estimate,estimate)>=.55**2 else np.zeros(2)
    # 빠른 물체는 이력의 앞·뒤 절반을 짝지어 같은 방향으로 이동했는지 확인한다.
    speed = np.linalg.norm(v)
    if speed>=2.5 and len(history)>=4:
        n = len(history)//2
        spans = times[-n:]-times[:n]
        slopes = (positions[-n:]-positions[:n])/spans[:,None]
        if np.all(slopes@v>speed**2/3):
            return True,v
    # 중심 이동이 변 길이의 변동보다 작으면 움직였다고 확신할 수 없다.
    valid = spread<1. and np.linalg.norm(positions[-1]-positions[0])>=spread
    return valid,v


# 도로와 갓길에 1m 여유를 둔 지도 끝에서 약 한 칸(군집 격자 0.22m) 이내인지 본다.
EDGE_OFFSETS = np.array([[.25,0.],[-.25,0.],[0.,.25],[0.,-.25]])


class Tracker:
    def __init__(self,road=None):
        self.road = road
        self.tracks = {}
        self.next_id = 1
        self.previous = {}
        self.parked = {}
        self.single_scans = deque(maxlen=2)
        self.shapes = {}
        self.surfaces = {}
        self.sides = deque(maxlen=12)
        self.bodies = deque(maxlen=40)
        self.turning = TurningVehicles()
        self.rear_boxes = RearBoxes()
        self.person_scans = deque(maxlen=3)

    def recover_people(self, objects, observed, stamp):
        # 중복 제거와 조각 판정까지 통과한 실측만 센다. 빈 스캔도 추적
        # 기간에 포함하되 스캔 자체가 없거나 순서가 뒤집힌 경우와 구분한다.
        if self.person_scans and stamp <= self.person_scans[-1][0]:
            self.person_scans.clear()
        people = set()
        for i, obj in enumerate(objects):
            key = obj['track_id']
            if key not in observed or obj['classification'] != 'PEDESTRIAN':
                continue
            people.add(key)
            history, _ = self.tracks[key]
            if len(history) != 2 or obj['velocity_valid'] or key in self.surfaces:
                continue
            first = history[0][0]
            if not .1-1e-7 <= stamp-first <= .25+1e-7:
                continue
            if not any(t == first and key in ids for t, ids in list(self.person_scans)[:-1]):
                continue
            # 중심 추적기가 두 실측의 지도 좌표 차를 시간으로 나눈 값을
            # 이미 계산했다. 출력만 바꾸고 다음 외삽에는 사용하지 않는다.
            if pedestrian_pair(self.shapes[key][0], obj):
                objects[i] = dict(obj, velocity_valid=True)
        self.person_scans.append((stamp, people))

    def remember_vehicles(self, objects, stamp, rot, origin, yaw):
        # 짧은 가림 사이에 보인 큰 차의 옆면을 map 좌표로 보관한다.
        if self.sides and stamp<=self.sides[-1][0]:
            self.sides.clear()
            self.bodies.clear()
        while self.sides and stamp-self.sides[0][0]>.61:
            self.sides.popleft()
        while self.bodies and stamp-self.bodies[0][0]>2.:
            self.bodies.popleft()
        sample = []
        bodies = []
        for obj in objects:
            length,width,height = obj['size_m']
            if obj['classification']=='VEHICLE' and length>=2.5 and width>=1.2:
                xy = rot @ obj['center'][:2]+origin
                angle = yaw+obj['yaw']
                c,s = math.cos(angle),math.sin(angle)
                # 속도가 확정되기 전이라도 이동 추정이 크면 이력을 남기지 않는다.
                if math.hypot(*obj['velocity_mps'][:2])<=.8:
                    bodies.append((float(xy[0]),float(xy[1]),c,s,length/2,width/2))
                if obj['confidence']>=.6 and length>=4 and width>=1.3 and height>=1.85:
                    sample.append((obj['track_id'],xy,c,s,length/2,width/2))
        self.bodies.append((stamp,bodies))
        self.sides.append((stamp,sample))

    def on_vehicle_side(self, point, velocity):
        # 같은 차가 여러 번 같은 위치에 보이고, 작은 군집이 그 옆면에 붙어 있다.
        seen = {}
        for t,sample in self.sides:
            for key,xy,c,s,half_length,half_width in sample:
                dx,dy = point-xy
                along,across = dx*c+dy*s,dy*c-dx*s
                if abs(along)>half_length or abs(abs(across)-half_width)>.15:
                    continue
                side = math.copysign(1.,across)
                # 차에서 바깥으로 움직이는 사람은 옆면 가까이에서도 유지한다.
                if velocity is not None and side*(velocity[1]*c-velocity[0]*s)>.5:
                    continue
                offset = side*half_width
                edge = (xy[0]-offset*s,xy[1]+offset*c)
                first,center,count = seen.get(key,(t,edge,0))
                if math.dist(edge,center)>.3:
                    continue
                if count>=2 and t-first>=.09:
                    return True
                seen[key] = first,center,count+1
        return False

    def on_parked_body(self, point, velocity):
        # 같은 지도 위치가 0.1초 이상 간격을 둔 두 관측의 차체 안에 있어야 한다.
        x,y = point
        vx,vy = velocity
        latest = None
        for stamp,sample in reversed(self.bodies):
            for cx,cy,c,s,a,b in sample:
                dx,dy = x-cx,y-cy
                u,v = dx*c+dy*s,dy*c-dx*s
                if abs(u)>a+.3 or abs(v)>b+.3:
                    continue
                # 곧 차체 밖으로 나오는 사람은 바로 유지한다.
                if abs(u+.3*(vx*c+vy*s))<=a+.3 and abs(v+.3*(vy*c-vx*s))<=b+.3:
                    if latest is None:
                        latest = stamp
                    elif latest-stamp>.09:
                        return True
                    break
        return False

    def classify_fragment(self, obj, rot, origin):
        if obj['classification']!='PEDESTRIAN':
            return obj
        point = rot @ obj['center'][:2]+origin
        velocity = rot @ obj['velocity_mps'][:2] if obj['velocity_valid'] else None
        shapes,_ = self.shapes[obj['track_id']]
        # 큰 물체에서 떨어진 성긴 조각은 분류를 보류해도 점유는 유지한다.
        if velocity is None and obj['confidence']<=.4 and len(shapes)>=3:
            recent = shapes[-2],shapes[-3]
            if (not any(map(person_size,recent))
                    and any(w>=.95 or h>2.1 or length>=2.25 for length,w,h in recent)):
                return dict(obj,classification='UNKNOWN')
            height = obj['size_m'][2]
            if height<1.25 and any(length>=2.5 and abs(h-height)<.15 for length,_,h in recent):
                return dict(obj,classification='UNKNOWN')
        if obj['size_m'][2]<1.25:
            # 차량 크기의 관측 직후 낮은 조각만 제자리에 반복되면 점유만 유지한다.
            key = obj['track_id']
            history,_ = self.tracks[key]
            repeated = (velocity is None and len(shapes)>=3 and shapes[-3][0]>=2.5
                        and shapes[-2][0]<=1.1 and shapes[-2][2]<1.25
                        and history[-1][0]-history[-2][0]>.09 and math.dist(history[-2][1],point)<.2)
            if repeated or self.on_parked_body(
                    point.tolist(),velocity.tolist() if velocity is not None else (0.,0.)):
                return dict(obj,classification='UNKNOWN')
        if obj['confidence']>.3 or obj['size_m'][1]>.25:
            return obj
        clipped = self.road is not None and not self.road.keep(point+EDGE_OFFSETS).all()
        if clipped and velocity is not None and np.dot(velocity,velocity)>.5**2:
            # 지도 경계의 가는 기둥은 반사 위치가 번갈아 바뀐다.
            # 마지막 두 위치도 추정한 방향으로 움직였을 때만 외삽한다.
            history,_ = self.tracks[obj['track_id']]
            if np.dot(history[-1][1]-history[-2][1],velocity)>0:
                clipped = not self.road.keep(point+.3*velocity+EDGE_OFFSETS).all()
        if clipped or self.on_vehicle_side(point,velocity):
            # 분류 근거가 약해도 위치와 속도는 유지해 점유 검사를 계속한다.
            return dict(obj,classification='UNKNOWN')
        return obj

    def sparse_people(self, singles, stamp, origin, rot):
        # 한 빔씩만 맞은 경우도 최근 3회 위치가 이어지고 높이 차가 있어야 한다.
        points = np.array(singles).reshape(-1,3)
        coords = points[:,:2] @ rot.T + origin
        result = []
        if self.single_scans and not 0<stamp-self.single_scans[-1][0]<=.06:
            self.single_scans.clear()
        if len(self.single_scans)==2:
            for point, xy in zip(points,coords):
                if not .75<=point[2]<=1.9 or math.hypot(*point[:2])>35:
                    continue
                heights = [point[2]]
                for t,old,z in self.single_scans:
                    if not len(old):
                        break
                    dist = np.sum((old-xy)**2,axis=1)
                    i = dist.argmin()
                    if dist[i]>(.12+3*(stamp-t))**2 or z[i]>1.9:
                        break
                    heights.append(z[i])
                else:
                    if max(heights)-min(heights)>.45:
                        height = float(max(heights)-.15)
                        result.append(dict(classification='PEDESTRIAN',
                                           center=[*point[:2].tolist(),.15+height/2],
                                           yaw=0.,size_m=[.2,.15,height],confidence=.15))
        self.single_scans.append((stamp,coords,points[:,2]))
        return result

    def detect(self, cloud, stamp, pose):
        origin = np.array(pose[:2])
        rot = rotation(pose[3])
        # 급제동으로 앞이 숙여질 때 평지 반사가 장애물이 되지 않게 수평화한다.
        pitch = pose[4] if len(pose)>4 else 0.
        if pitch:
            cloud = cloud[:,:3].copy()
            cloud[:,2] = cloud[:,2]*math.cos(pitch)+cloud[:,0]*math.sin(pitch)
        singles = []
        tiles = {}
        objects = clusters(cloud,self.road,origin,rot,singles,tiles)
        objects.extend(self.sparse_people(singles,stamp,origin,rot))
        if pitch:
            for obj in objects:
                center = obj['center']
                center[2] = (center[2]-center[0]*math.sin(pitch))/math.cos(pitch)
        self.tracks = {k:t for k,t in self.tracks.items()
                       if 0 < stamp-t[0][-1][0] <= .31}
        positions = np.array([o['center'][:2] for o in objects]).reshape(-1,2) @ rot.T + origin
        tree = cKDTree(positions)
        pairs = []
        for key,(history,v) in self.tracks.items():
            last,xy = history[-1]
            dt = stamp-last
            pred = xy+dt*v
            for i in tree.query_ball_point(pred,min(2.,.6+dt*16)):
                old = self.previous[key][0]
                a,b = old['size_m'],objects[i]['size_m']
                if abs(objects[i]['center'][2]-old['center'][2])>1.5:
                    continue
                if max(a[0],b[0])>=2.5 and min(a[0],b[0])<1 and max(a[2],b[2])>2:
                    continue
                # 높은 반사는 위치가 비슷해도 차체와 지지대가 번갈아 관측된다.
                cost = np.linalg.norm(positions[i]-pred)
                if max(a[2],b[2])>2:
                    cost += .25*max(abs(x-y) for x,y in zip(a,b))
                pairs.append((cost,key,i))
        matched, used = {}, set()
        for _,key,i in sorted(pairs):
            if i not in matched and key not in used:
                matched[i] = key
                used.add(key)
        for i,(obj,xy) in enumerate(zip(objects,positions)):
            if i in matched:
                key = matched[i]
                history,v = self.tracks[key]
            else:
                key = self.next_id
                self.next_id += 1
                history,v = deque(maxlen=8),np.zeros(2)
            history.append((stamp,xy))
            if len(history)>1:
                dt = stamp-history[0][0]
                measurement = (xy-history[0][1])/dt
                v = measurement if len(history)==2 else .65*measurement+.35*v
            # 부분 가림과 재결합 때 상자 중심이 튀면 속도 추정을 다시 시작
            kind = obj['classification']
            limit = {'PEDESTRIAN':5.,'CYCLIST':12.,'VEHICLE':15.,'UNKNOWN':3.}[kind]
            if len(history)>=4 and np.dot(v,v)<.55**2:
                v = np.zeros(2)
            if np.dot(v,v)>limit**2:
                history.clear()
                history.append((stamp,xy))
                v = np.zeros(2)
            # 성긴 반사로 차 폭이 잠시 줄어도 누적된 차종을 유지
            if key in self.previous and len(history)>=3:
                prior = self.previous[key][0]
                if (prior['classification']=='VEHICLE' and kind!='VEHICLE'
                        and np.linalg.norm(xy-origin)>25 and obj['confidence']<.4
                        and obj['size_m'][2]<1.6):
                    obj['classification'] = 'VEHICLE'
            self.tracks[key] = history,v
            if len(history)==1:
                self.shapes[key] = deque(maxlen=history.maxlen),deque(maxlen=history.maxlen)
            shapes,faces = self.shapes[key]
            shapes.append(obj['size_m'])
            faces.append(front_face(obj,pose[3]))
            previous = self.previous[key][0]['classification'] if len(history)>1 else None
            valid,measured = motion(history,shapes,faces,obj,v,previous)
            valid = valid and np.dot(measured,measured)<=limit**2
            if valid and np.dot(measured,measured):
                valid = consistent_velocity(history,shapes,obj,measured)
            tile = tiles.get(id(obj))
            if tile is not None or key in self.surfaces:
                if len(history)==1 or key not in self.surfaces:
                    self.surfaces[key] = deque([None,None],maxlen=3)
                samples = self.surfaces[key]
                samples.append(None if tile is None else (stamp,*tile))
                if all(s is None for s in samples):
                    del self.surfaces[key]
                elif valid and np.dot(measured,measured):
                    valid = surface_motion(samples,measured)
            obj.update(track_id=key, velocity_valid=bool(valid),
                       velocity_mps=[*(rot.T @ measured).tolist(),0.])
            self.previous[key] = (obj,pose[3])
            # 근접해 지나친 정지 차량은 후방에서 점이 성겨져도 짧게 보관한다.
            if (kind=='VEHICLE' and len(history)>=7 and obj['confidence']>=.8
                    and valid and np.dot(measured,measured)<.64):
                if np.linalg.norm(xy-origin)<25 and obj['size_m'][0]>=3:
                    for other,(_,pos,_,_) in list(self.parked.items()):
                        if np.linalg.norm(pos-xy)<3:
                            del self.parked[other]
                    self.parked[key] = stamp,xy,obj,pose[3]
            elif (key in self.parked and len(history)>=6 and np.dot(v,v)>4
                  and np.linalg.norm(xy-self.parked[key][1])>3.):
                del self.parked[key]
        # 현재 관측한 물체의 ID로 과거 위치를 중복 발행하지 않는다.
        self.surfaces = {k:o for k,o in self.surfaces.items() if k in self.tracks}
        self.shapes = {k:o for k,o in self.shapes.items() if k in self.tracks}
        self.previous = {k:o for k,o in self.previous.items() if k in self.tracks}
        self.remember_vehicles(objects,stamp,rot,origin,pose[3])
        self.turning.correct(objects, stamp, pose)
        observed = {obj['track_id'] for obj in objects}
        for key,(history,v) in self.tracks.items():
            last,xy = history[-1]
            dt = stamp-last
            if dt<=0 or dt>.25 or len(history)<3:
                continue
            old,yaw = self.previous[key]
            if old['classification'] not in ('VEHICLE','PEDESTRIAN') or key in used:
                continue
            # 실제 관측은 유지하고, 불안정한 중심 이력의 외삽만 막는다.
            times = np.array([t for t,_ in history])
            centers = np.array([p for _,p in history])
            centered_t = times-times.mean()
            centered_p = centers-centers.mean(axis=0)
            denominator = np.dot(centered_t,centered_t)
            estimate = np.sum(centered_t[:,None]*centered_p,axis=0)/denominator
            residual = centered_p-centered_t[:,None]*estimate
            uncertainty = np.sqrt(np.sum(residual**2,axis=0)/max(1,len(history)-2)/denominator)
            reliable_motion = old['velocity_valid'] and float(np.max(uncertainty))<=1.
            measured = rotation(yaw) @ old['velocity_mps'][:2]
            predicted = xy+dt*measured if reliable_motion else xy
            if old['classification']=='PEDESTRIAN' and (old['size_m'][2]<1.25 or old['confidence']<.2):
                continue
            if any(o['classification']=='VEHICLE' and np.linalg.norm(p-predicted)<o['size_m'][0]/2
                   for o,p in zip(objects,positions)):
                continue
            if tree.query_ball_point(predicted,3.5 if old['classification']=='VEHICLE' else 1.2):
                continue
            relative = rot.T @ (predicted-origin)
            if np.linalg.norm(relative)<=100:
                objects.append(dict(old,center=[*relative.tolist(),old['center'][2]],
                                    yaw=old['yaw']+yaw-pose[3],confidence=old['confidence']*(1-dt/.3),
                                    velocity_valid=reliable_motion,
                                    velocity_mps=[*(rot.T @ measured).tolist(),0.]))
        for key,(last,xy,old,yaw) in list(self.parked.items()):
            dt = stamp-last
            relative = rot.T @ (xy-origin)
            if dt>18 or np.linalg.norm(relative)>100:
                del self.parked[key]
            elif relative[0]<-8 and not tree.query_ball_point(xy,2.5) and not any(
                    o['track_id']==key or np.linalg.norm(relative-o['center'][:2])<2.5 for o in objects):
                objects.append(dict(old,center=[*relative.tolist(),old['center'][2]],
                                    yaw=old['yaw']+yaw-pose[3],confidence=.5*(1-dt/18),
                                    velocity_valid=False,velocity_mps=[0.,0.,0.]))
        # 추적 중에도 가림 때문에 같은 차량 표면이 여러 ID로 쪼개진다.
        # 차량 가까이에서 잠깐 나타나는 점 수가 적은 낮은 군집만 중복으로 본다.
        cars = [o for o in objects if o['classification']=='VEHICLE' and o['size_m'][0]>=2.5]
        result = []
        for o in objects:
            x,y,_ = o['center']
            length,width,height = o['size_m']
            if o['classification']=='VEHICLE' and any(
                    c is not o and c['confidence']>o['confidence'] and
                    math.hypot(x-c['center'][0],y-c['center'][1])<max(length,c['size_m'][0])*.6
                    for c in cars):
                continue
            if length<2.5 and o['confidence']<=.3 and any(
                    math.hypot(x-c['center'][0],y-c['center'][1])<c['size_m'][0]/2+.65
                    and height<=c['size_m'][2]+.1
                    and (height<1.35 or abs((x-c['center'][0])*math.sin(c['yaw'])
                         -(y-c['center'][1])*math.cos(c['yaw']))<=c['size_m'][1]/2+.4)
                    for c in cars):
                continue
            result.append(self.classify_fragment(o,rot,origin))
        self.rear_boxes.correct(result, stamp, pose, observed)
        self.recover_people(result, observed, stamp)
        return result
