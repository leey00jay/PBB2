from evaluate import matches


def test_matching():
    car = dict(center=[0,0],classification='VEHICLE')
    person = dict(center=[1,0],classification='PEDESTRIAN')
    # 보행자에게 더 엄격한 거리 기준을 적용한다.
    pred = [dict(center=[.5,0]),dict(center=[-2,0])]
    pairs = list(matches([car,person],pred))
    assert pairs==[(car,pred[1],2.),(person,pred[0],.5)]
    assert not list(matches([person],[pred[1]]))
    assert not list(matches([],pred))
