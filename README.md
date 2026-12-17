# PBB2 한계상황 시나리오 시연

CARLA 0.9.16 Town10HD에서 한 번 실행으로 다섯 한계상황을 차례로 지나는 자율주행 시연.
순서: 우천·야간 → 블랙아이스 → 역주행 차량 → 돌발 보행자 → 전방 카메라 오염.

## 실행

```bash
bash setup.sh      # 처음 한 번
bash run_demo.sh   # 시연
```

- 왼쪽 `PBB demo` 창: 전방 카메라, 주행 상태, 후방 영상. 인지한 물체를 네모 칸으로 표시한다(차량 파랑, 보행자 노랑, 역주행 차 빨강).
- 오른쪽 CARLA 창: 차 뒤에서 본 화면.
- 종료: 터미널에서 Ctrl+C 또는 PBB demo 창에서 Q.

```bash
bash run_demo.sh --seed 1234341893   # 같은 실행 다시 보기
bash run_demo.sh --traffic off        # 주변 차 없이
```

## 구성

- `ros2_ws/src/pp_interfaces` 공통 메시지 (/perception, /planning, /control)
- `ros2_ws/src/pbb_world` CARLA 연결, 센서, 시나리오, 화면
- `ros2_ws/src/pbb_perception` 인지 (차선, 신호등, 라이다 장애물, 카메라 상태)
- `ros2_ws/src/pbb_planning` 판단 (HD맵 경로, 상태 전환)
- `ros2_ws/src/pbb_control` 제어 (경로 추종, 속도, 미끄러짐 보정)
- `config/` 경로·시나리오·센서·판단·제어 설정
- `teammate/` 팀원 원본 코드
- `tools/` 실행·녹화 검사 도구
