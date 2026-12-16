from captures import root, images, np, cv2
from pbb_perception.health import CameraHealth, status


def contaminate(image, kind, frame):
    out = image.copy()
    radius = min(390,100+45*frame)
    if kind == 'drops':
        mask = np.zeros(image.shape[:2],np.uint8)
        for x,y in [(240,200),(490,350),(730,160)]:
            cv2.circle(mask,(x,y),int(radius*.66),255,-1)
        blur = cv2.GaussianBlur(image,(41,41),10)
        out[mask>0] = blur[mask>0]
    elif kind == 'paint':
        cv2.ellipse(out,(430,265),(radius+60,radius),20,0,360,(25,70,220),-1)
    else:
        cv2.circle(out,(530,260),radius,(3,2,4),-1)
    return out


def test_timeout():
    assert status(.15,None,0)=='STALE'
    assert status(.2,0,0)=='OK'
    assert status(.5,0,0)=='STALE'
    assert status(.51,0,0)=='STALE'
    assert status(.51,0,0,camera=False)=='FAILED'
    assert status(.51,.51,0)=='OK'


def test_camera_timeout_and_recovery():
    for last in [None,10.]:
        assert status(11.,last,10.)=='STALE'
        assert status(11.000000015,last,10.)=='STALE'
        assert status(11.001,last,10.)=='FAILED'
    assert status(11.05,11.,10.)=='OK'
    assert status(11.05,11.,10.,blocked=True)=='FAILED'
    assert status(11.05,10.5,10.,blocked=True)=='FAILED'


def test_dark_texture():
    rng = np.random.default_rng(2)
    h = CameraHealth()
    for i in range(5):
        assert not h.update(rng.integers(0,16,(540,960,3),dtype=np.uint8),i/10)
    for i in range(3):
        h.update(np.zeros((540,960,3),np.uint8),1+i/10)
    assert h.failed


def test_progressive_blockage_needs_three_different_samples():
    rng = np.random.default_rng(5)
    clear = rng.integers(0,256,(540,960,3),dtype=np.uint8)
    partial = clear.copy()
    partial[:,:360] = 0
    blocked = np.zeros_like(clear)
    h = CameraHealth()
    assert not h.update(clear,0.)
    assert not h.update(partial,.1)
    assert .25<=h.ratio<.45
    assert not h.update(partial,.1)
    assert not h.update(blocked,.2)
    assert h.update(blocked,.3)
    assert not h.update(clear,.4)
    for stamp in [.5,.6,.7]:
        assert not h.update(partial,stamp)
    assert h.update(blocked,.8)
    assert h.update(blocked,1.5)
    assert not h.update(clear,1.6)


def noisy_ink():
    rng = np.random.default_rng(18)
    clear = rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)
    # 완전한 검정과 달리 잔여 무늬가 있어 절대 선명도만으로 잡히지 않는다.
    ink = np.repeat(rng.integers(10, 13, (540, 960, 1), dtype=np.uint8), 3, axis=2)
    return clear, ink


def test_gap_does_not_teach_ink_as_clear():
    clear, ink = noisy_ink()
    for dt in [.5, .500000008, .9, 1.1]:
        h = CameraHealth()
        assert not h.update(clear, 0.)
        assert not h.update(ink, dt)
        assert h.ratio >= .45
        assert not h.update(ink, dt)
        assert not h.update(ink, dt+.1)
        assert h.update(ink, dt+.2)
        assert not h.update(clear, dt+.3)


def test_growth_across_sparse_samples():
    clear, ink = noisy_ink()
    h = CameraHealth()
    assert not h.update(clear, .4)
    for t, width in [(.8, 300), (.9, 360), (1.400000008, 600), (2.300000021, 840)]:
        frame = clear.copy()
        frame[:, :width] = ink[:, :width]
        assert h.update(frame, t) == (t > 1.)


def test_gap_requires_same_growing_region_within_timeout():
    clear, ink = noisy_ink()
    partial = clear.copy()
    partial[:, :360] = ink[:, :360]
    for dt, left, expected in [(.9, 0, True), (.9, 420, False), (1.01, 0, False)]:
        h = CameraHealth()
        assert not h.update(clear, 0.)
        assert not h.update(partial, .1)
        assert not h.update(partial, .2)
        larger = clear.copy()
        larger[:, left:left+540] = ink[:, left:left+540]
        assert h.update(larger, .2+dt) == expected
        assert h.ratio >= .45


def test_failed_plateau_survives_camera_gaps_until_recovery():
    clear, ink = noisy_ink()
    for dt in [.5, .9, 1.1]:
        h = CameraHealth()
        assert not h.update(clear, 0.)
        assert not h.update(ink, .1)
        assert not h.update(ink, .2)
        assert h.update(ink, .3)
        assert status(.3+dt, h.last, 0., h.failed) == 'FAILED'
        assert h.update(ink, .3+dt)
        assert status(.3+dt, h.last, 0., h.failed) == 'FAILED'
        # 가림이 조금 줄어도 같은 곳이 계속 가려져 있다.
        smaller = ink.copy()
        smaller[:, 720:] = clear[:, 720:]
        assert h.update(smaller, .3+2*dt)
        assert not h.update(clear, .3+3*dt)
        assert h.count == 0


def test_gap_before_failure_and_partial_recovery_after_failure():
    clear, ink = noisy_ink()
    h = CameraHealth()
    assert not h.update(clear, 0.)
    assert not h.update(ink, .1)
    assert not h.update(ink, .2)
    # 확정 전에 가림이 늘지 않은 채 틈이 생기면 세 장을 다시 센다.
    assert not h.update(ink, 1.1)
    assert not h.update(ink, 1.2)
    assert h.update(ink, 1.3)
    # 확정 뒤 같은 곳이 25~45% 가려져 있으면 장수만 유지한다.
    partial = clear.copy()
    partial[:, :360] = 0
    assert not h.update(partial, 2.2)
    assert .25 <= h.ratio < .45
    assert h.update(ink, 2.3)


def test_failed_gap_requires_quarter_frame_overlap():
    clear, _ = noisy_ink()
    first = clear.copy()
    first[:, :480] = 0
    for left, expected in [(240, True), (300, False)]:
        h = CameraHealth()
        h.update(clear, 0.)
        for t in [.1, .2, .3]:
            h.update(first, t)
        assert h.failed
        previous = h.previous_mask
        moved = clear.copy()
        moved[:, left:left+480] = 0
        assert h.update(moved, 1.2) == expected
        assert h.ratio == .5
        assert (previous & h.previous_mask).sum() == (36 if expected else 27)


def test_darkening_after_gap_with_visible_scene_detail():
    rng = np.random.default_rng(31)
    ramp = np.linspace(15, 235, 960, dtype=np.uint8)
    gray = ramp + rng.integers(0, 20, (540, 960), dtype=np.uint8)
    clear = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    shade = cv2.convertScaleAbs(clear, alpha=.1)
    for dt in [.5, .9]:
        h = CameraHealth()
        assert not h.update(clear, 0.)
        for i in range(10):
            assert not h.update(shade, dt+i/10)
        assert not h.update(clear, dt+1.)


if __name__ == '__main__':
    for folder in sorted((root/'data').glob('capture_*')):
        h = CameraHealth()
        failures, peak, sample = 0, 0, []
        for i,(r,im) in enumerate(images(folder)):
            failures += h.update(im,r['timestamp'])
            peak = max(peak,h.ratio)
            if 100<=i<125:
                sample.append(im)
        print(folder.name,i+1,failures,peak)
        for kind in ['drops','paint','ink']:
            h = CameraHealth()
            for j,im in enumerate(sample):
                k = j-10
                if h.update(im if k<0 else contaminate(im,kind,k),j/10):
                    print(kind,k+1,k/10)
                    break
            else:
                print(kind,'miss')
