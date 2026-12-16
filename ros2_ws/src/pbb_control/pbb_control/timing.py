"""ROS 시각을 20 Hz 틱 경계와 비교할 때만 쓰는 절대 허용치."""

# 50 ms 틱의 나노초 반올림과 초 단위 변환 오차를 흡수한다.
TIME_EPS_S = 1e-6
TIME_EPS_NS = round(TIME_EPS_S * 1_000_000_000)
