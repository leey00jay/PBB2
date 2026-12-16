from types import SimpleNamespace
from captures import root, json, np, cv2
from pbb_perception.core import Perception, Poses
from pbb_perception.perception_node import points
from pbb_perception.replay import stream
from test_lidar import surface


def test_poses():
    poses = Poses()
    for i in range(60):
        poses.add(i*.05,[i,0,0,3.1 if i%2==0 else -3.1])
    assert poses.at(0) is None
    assert np.allclose(poses.at(1.025),[20.5,0,0,np.pi])
    assert poses.at(5) is None


def test_points():
    msg = SimpleNamespace(fields=[SimpleNamespace(name=k,offset=i*4) for i,k in enumerate('xyzi')],
                          width=2,height=1,point_step=16,row_step=32,is_bigendian=False,
                          data=np.arange(8,dtype=np.float32).tobytes())
    assert np.array_equal(points(msg),[[0,1,2],[4,5,6]])


def fixture(folder):
    folder.mkdir(exist_ok=True,parents=True)
    start = json.loads((root/'config/route.json').read_text())['points'][0]
    image = next((root/'data/capture_day/front_camera/images').glob('*.png'))
    (folder/'frame.png').write_bytes(image.read_bytes())
    np.save(folder/'scan.npy',surface(12,0,4,2).astype(np.float32))
    for key in ('odometry','front','lidar','imu'):
        with (folder/(key+'.jsonl')).open('w') as f:
            for i in range(22 if key!='front' else 1):
                row = dict(stamp=1+i*.05,frame=i)
                if key=='odometry':
                    row.update(x=start['x'],y=start['y'],z=start['z'],yaw=start['yaw'])
                else:
                    row.update(file='frame.png' if key=='front' else 'scan.npy')
                print(json.dumps(row),file=f)


def test_replay(tmp_path):
    fixture(tmp_path)
    result = list(stream(tmp_path,Perception(root,'camera')))
    assert [r['sequence_id'] for r in result]==list(range(1,23))
    assert result[1]['lane']['stamp']==result[1]['traffic_light']['stamp']==1
    assert result[1]['obstacles']['stamp']==1.05
    assert result[2]['obstacles']['obstacles'][0]['velocity_valid']
    assert result[8]['sensors'][0]['status']=='STALE'
    assert result[13]['sensors'][0]['status']=='STALE'
    assert result[13]['sensors'][0]['detail']=='stale_age_s=0.650'
    assert not result[13]['lane']['valid'] and not result[13]['camera_light']['valid']
    assert result[20]['sensors'][0]['status']=='STALE'
    assert result[-1]['sensors'][0]['status']=='FAILED'
    assert result[-1]['sensors'][0]['detail']=='stale_age_s=1.050'
    assert not result[-1]['lane']['valid']
    assert len(result[-1]['sensors'])==4
    json.dumps(result,allow_nan=False)


def test_route():
    core = Perception(root)
    route = json.loads((root/'config/route.json').read_text())['points']
    for signal in core.lights.signals:
        point = min(route,key=lambda p:abs(p['s']-signal['route_s_stop_line']+10))
        sid,heads = core.lights.select([point['x'],point['y'],0,point['yaw']])
        assert sid==str(signal['opendrive_id']) and heads


def test_blockage_precedes_delay_and_other_sensors_keep_timeout():
    core = Perception(root)
    for t in [1.,1.1,1.2]:
        core.front(t,np.zeros((540,960,3),np.uint8))
    core.last['rear_camera'] = core.last['imu'] = 1.2
    result = core.process(1.2,None,now=1.75)
    front,lidar,imu,rear = result['sensors']
    assert front['status']=='FAILED' and front['detail']=='blocked=1.000'
    assert lidar['status']=='FAILED' and lidar['detail']=='empty'
    assert imu['status']=='FAILED'
    assert rear['status']=='STALE' and rear['detail']=='stale_age_s=0.550'
    assert not result['lane']['valid'] and not result['camera_light']['valid']


if __name__=='__main__':
    fixture(root/'runs/perception/fixture')
