from captures import root, json, np, LaneDetector


def test_projection_and_loss():
    det = LaneDetector(root, json.loads((root/'config/perception.json').read_text())['camera'])
    image = np.zeros((540,960,3), np.uint8)
    assert not det.detect(image,0)['valid']
    v = np.arange(350,521)
    sides = [[np.column_stack((480+s*(v-270),v))] for s in (-1,1)]
    det.paint.detect = lambda im: (sides,None)
    result = det.detect(image,1)
    x,y = np.array(result['centerline']).T
    assert result['valid'] and len(x)>=5 and np.all(np.diff(x)>0)
    assert np.allclose(y,0) and np.isclose(result['width_m'],3.4)
    sides[0] = []
    assert det.detect(image,1.1)['confidence'] < result['confidence']
    assert not det.detect(image,2)['valid']
