# PP 공통 ROS 2 메시지

인지·판단·제어 담당자가 함께 사용하는 `pp_interfaces` 패키지다. ROS 2 Humble의 메시지 정의를 생성하며 실제 카메라 인식·경로 계획·차량 제어 알고리즘은 포함하지 않는다.

## 1. 확정한 통신 구성

| 토픽 | 타입 | 발행 → 구독 |
|---|---|---|
| `/perception` | `pp_interfaces/msg/Perception` | 인지 → 판단 |
| `/planning` | `pp_interfaces/msg/Planning` | 판단 → 제어 |
| `/control` | `pp_interfaces/msg/Control` | 제어 → CARLA 연결부 |

토픽 이름과 노드 이름은 별개다. 노드는 `perception_node`, `planning_node`, `control_node`처럼 정할 수 있다. 실제 토픽 문자열은 위처럼 `/`로 시작하는 이름을 사용한다.

원본 센서는 별도 토픽으로 전달한다. 아래 센서 토픽 이름은 연결부 구현 시 사용할 제안이며, CARLA가 자동으로 이 이름을 생성한다는 의미는 아니다.

| 센서·차량 상태 | 제안 토픽 | 표준 타입 |
|---|---|---|
| 전방 카메라 | `/sensors/front/image_raw` | `sensor_msgs/msg/Image` |
| 카메라 보정 정보 | `/sensors/front/camera_info` | `sensor_msgs/msg/CameraInfo` |
| 라이다 | `/sensors/lidar/points` | `sensor_msgs/msg/PointCloud2` |
| IMU | `/sensors/imu` | `sensor_msgs/msg/Imu` |
| 차량 위치·자세·속도 | `/localization/odometry` | `nav_msgs/msg/Odometry` |

원본 영상·점군은 `/perception`에 복사해서 넣지 않는다. `/perception`에는 처리 결과를 넣는다. 제어 노드는 `/planning` 외에 차량 속도·자세 등 피드백도 구독해야 한다.

2026-12-02 `pp_control`의 `camera_capture` 실행 구성에 전방 Image·CameraInfo·카메라 장착 TF 발행과 PNG/시각/보정 기록 코드를 추가했다. 실제 데이터 수집은 `../전방카메라_첫수집.md`를 따른다. 라이다·IMU 토픽은 아직 구현 전이다. 수집 코드는 실제 인지 결과인 `/perception`을 발행하지 않는다.

## 2. 빌드와 사용 준비

```bash
source /opt/ros/humble/setup.bash
cd /home/leey00jae/Desktop/pp/ros2_ws
colcon build --packages-select pp_interfaces --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

각 새 터미널에서 ROS 환경과 이 workspace의 `install/setup.bash`를 모두 source한다. VS Code에서도 ROS Humble과 맞는 Python 환경을 사용한다.

```bash
ros2 interface show pp_interfaces/msg/Perception
ros2 interface show pp_interfaces/msg/Planning
ros2 interface show pp_interfaces/msg/Control
```

팀원 PC에는 `src/pp_interfaces`와 이 문서를 공유하고 각자 빌드한다. 서로 다른 PC에 생성된 `build`·`install` 폴더를 그대로 복사하기보다 같은 소스 정의를 빌드한다. 메시지 정의를 바꾸면 세 사람 모두 다시 빌드하고 노드도 재시작한다.

## 3. 메시지별 의미

### Perception: 인지 결과 묶음

- `header`: 결과 묶음을 조립한 시각. 개별 센서 관측 시각과 다를 수 있다.
- `sequence_id`: 실행 중 증가하는 인지 결과 번호.
- `lane`: 차선 중심점들·차선 폭·신뢰도·유효 여부·관측 시각·출처.
- `traffic_light`: 신호 상태·자차 적용 여부·신뢰도·관측 시각·출처.
- `obstacles`: 물체 목록과 공통 추정 시각·좌표계·유효 여부.
- `free_space`: 주변 격자 지도. 별도의 `free_space_valid`, `free_space_source`와 함께 사용한다.
- `sensors`: 각 센서의 정상·지연·고장 상태 및 마지막 관측 시각.

신호는 `UNKNOWN`, `RED`, `YELLOW`, `GREEN` 중 하나이며, `valid`와 `relevant_to_ego`도 검사한다. `source`는 실제 영상 인식이면 `camera`, 합의된 대안으로 CARLA 상태를 받으면 `simulator`, 시험 입력이면 `mock`으로 표시한다. 카메라 인식을 먼저 구현한다는 프로젝트 방침을 유지한다.

장애물은 `UNKNOWN`, `VEHICLE`, `PEDESTRIAN`, `CYCLIST`, `STATIC` 중 하나로 표현한다. 객체 종류를 모른다고 장애물이 없는 것으로 처리하지 않는다. `ObstacleArray`의 시각에 맞춰 추적 결과를 정렬·예측하고, 그 시각을 공유하는 물체만 같은 배열에 넣는다. 물체 속도는 자차 이동을 보정한 지면 기준 속도를 해당 좌표축으로 표현하며, 추정 불가하면 `velocity_valid=false`로 둔다.

`obstacles.valid=true`이고 목록이 비었으면 검출 결과가 없다는 뜻이다. `valid=false`이면 사용할 수 있는 검출 결과가 없다는 뜻이다. 둘 다 가려진 공간까지 안전하다는 의미는 아니다. 격자 지도에서 미확인 영역은 `-1`이며 빈 공간 `0`과 구별한다.

### Planning: 경로·속도·정지 조건

- `header`, `plan_id`, `source_perception_id`: 계획 생성 시각·번호·참고한 인지 결과.
- `valid`, `valid_for`: 계획 사용 가능 여부와 생성 시각부터의 유효 기간.
- `target_path`: 현재 따라갈 경로. 경로와 속도를 한 메시지로 묶어 전달한다.
- `target_speed_mps`: 현재 제어 주기에 요청하는 속도. m/s 단위이며 음수가 아니다.
- `mode`: 정지·일반 추종·주의 주행·양보·회피·긴급 제동·최소위험 정차.
- `stop_target_valid`, `stop_target`: 정지 목표점이 있으면 지정한다.
- `emergency_stop`, `reason`: 긴급 정지 요청과 판단 이유.

모든 경로점·정지 목표점은 계획의 `header.frame_id`와 같은 좌표계로 전달한다. `target_speed_mps`는 경로 전체의 속도 프로파일이 아니라 현재 주기의 요청 값이다. 제어기는 정지 목표와 현재 속도를 함께 보고 제동해야 한다. 주행 계획에는 유효한 경로가 필요하지만 긴급 정지 요청은 경로가 비어 있어도 별도로 처리해야 한다.

### Control: CARLA에 보낼 최종 명령

- `header`, `command_id`, `source_plan_id`, `valid`, `valid_for`: 생성 시각·추적 번호·유효성.
- `throttle`, `brake`: CARLA 정규화 입력, 각각 0~1.
- `steer`: CARLA 정규화 입력, -1~1. 라디안 조향각과 혼용하지 않는다.
- `hand_brake`, `reverse`, `hazard_lights`: 부가 제어 요청.
- `emergency_stop`, `reason`: 긴급 정지 상태와 이유.

CARLA 연결부가 이 메시지를 `VehicleControl`과 차량 등화 설정으로 변환해야 한다. 이 패키지는 차량에 직접 명령을 적용하지 않는다. 전진/후진은 `reverse`로 구별하고 목표 속도의 음수로 암묵적으로 처리하지 않는다.

## 4. 공통 사용 규칙

1. **기본 생성값은 미검증 상태다.** 기본 `valid=false`, 신호 `UNKNOWN`, `valid_for=0`을 그대로 유효한 주행 결과로 사용하지 않는다.
2. **시각을 보존한다.** 새 Perception을 발행해도 오래된 차선·신호의 관측 시각을 현재 시각으로 덮어쓰지 않는다.
3. **시간 기준을 맞춘다.** CARLA 통합에서는 `/clock`·`use_sim_time`을 맞춘다. Planning/Control은 `header.stamp + valid_for` 이후 만료되며, 0초 유효 기간은 무제한을 뜻하지 않는다. 실제 시간의 통신 단절 감시도 별도로 구현한다.
4. **좌표계를 명시한다.** ROS 공간 좌표는 미터, 각도는 라디안, 기본 차량 축은 x 전방·y 좌측·z 위쪽으로 통일하는 것을 구현 규약으로 둔다. 카메라 optical frame과 CARLA 축 변환은 연결부에서 확인한다. CARLA 정규화 `steer`는 이 각도 규칙의 대상이 아니다.
5. **유효성 검사에는 코드가 필요하다.** `.msg`는 구조를 정의할 뿐 float 범위·좌표 일치·데이터 최신성을 자동 검사하지 않는다. 소비 노드에서 검사한다.
6. **비정상 명령은 그대로 적용하지 않는다.** NaN·무한대·범위 밖 값·오래된 계획·오래된 명령은 거부하고 정차 정책을 적용한다. 기본 규약상 가속과 제동을 동시에 양수로 보내지 않는다. 최종 출력부는 명령이 없어져도 기존 가속을 계속 유지하지 않게 해야 한다.
7. **발행자를 정한다.** 각 최상위 토픽의 실제 결과 발행자는 하나로 두고, 입력 방식 변경 시 중복 발행하지 않는다. 시험 입력을 실제 센서 결과와 섞지 않는다.
8. **추적 번호만 믿지 않는다.** 번호는 실행 중 증가하고 재시작하면 초기화할 수 있다. 시각과 실행 로그를 함께 비교하고 시뮬레이터 재시작 시 캐시를 비운다.

초기 QoS 제안은 `/perception`, `/planning`, `/control`에 RELIABLE·VOLATILE·KEEP_LAST(1)이다. 상태를 늦게 받은 경우에도 관측 시각과 유효 기간을 검사한다. 원본 센서는 실제 발행자와 호환되는 sensor-data QoS를 사용한다. 구체적인 발행 주기와 timeout은 실제 처리 속도 측정 후 정한다.

## 5. Python에서 연결하는 예시

아래는 이미 생성한 `rclpy.node.Node`의 메서드 안에서 사용하는 발췌다. 완성된 자율주행 노드가 아니다.

```python
from pp_interfaces.msg import Perception, Planning, Control

# 인지 담당: 결과를 /perception으로 전송
self.perception_pub = self.create_publisher(Perception, '/perception', 1)

# 판단 담당: 인지 결과를 받아 계획을 발행
self.perception_sub = self.create_subscription(
    Perception, '/perception', self.on_perception, 1)
self.planning_pub = self.create_publisher(Planning, '/planning', 1)

# 제어 담당: 계획을 받아 차량 명령을 발행
self.planning_sub = self.create_subscription(
    Planning, '/planning', self.on_planning, 1)
self.control_pub = self.create_publisher(Control, '/control', 1)
```

신호 인식 결과 작성 예시:

```python
from pp_interfaces.msg import Perception, TrafficLightState

result = Perception()
result.header.stamp = self.get_clock().now().to_msg()  # 묶음 생성 시각
result.sequence_id = self.sequence_id
signal = result.traffic_light
signal.header = image_message.header  # 실제 입력 영상의 시각 보존
signal.state = TrafficLightState.RED
signal.valid = True
signal.relevant_to_ego = True  # 실제로 자차 적용 신호를 판별한 경우
signal.confidence = 0.95       # 인식기가 계산한 값 사용
signal.source = 'camera'
self.perception_pub.publish(result)
```

위 예시는 신호 부분만 채운다. 다른 인지 결과가 채워지지 않았으면 해당 `valid`는 false인 채로 유지되어야 한다.

## 6. 팀원이 공유할 것

사용자는 제어 담당이며 CARLA는 사용자 PC에서만 실행할 수 있다. 인지·판단 담당자는 이 메시지 패키지와 기록 데이터·시험 입력으로 개발하고, 사용자 PC에서 CARLA 통합 검증을 수행하는 구성을 기본 개발 방식으로 둔다. 다른 팀원의 로컬 개발에 CARLA 서버 실행을 필수 조건으로 두지 않는다.

- 공통 메시지 원본: `src/pp_interfaces/msg/`.
- 빌드 정의: `CMakeLists.txt`, `package.xml`.
- 이 문서의 단위·시각·좌표계·유효성 규칙.
- 메시지 변경 시 세 담당자의 동시 업데이트와 재빌드.
- 인지용 센서 기록과 보정·좌표·시각 정보, 판단용 인지 결과와 시험 입력. 해당 데이터는 앞으로 수집한다.
- 각 담당자 노드의 실행 명령·의존성·설정. 인지·판단 담당자가 사용자 PC에서 재현 가능한 형태로 준비한다.

기록 재생은 실제 차량의 `/control`에 연결하지 않는 별도 시험 환경에서 수행한다. 사용자 PC에서 모든 노드를 동시에 실행할 수 있는지는 성능을 측정해 결정하며, 다른 PC로 노드를 분산할 경우에도 CARLA 실행은 사용자 PC에 유지한다.

초기 인터페이스 버전은 0.1.0이다. `package.xml`의 팀 연락처는 예시이며 라이선스는 아직 정하지 않아 TODO로 남겨 두었다. 외부 배포 전 팀 정보와 라이선스를 정한다.

기존 `../ros2_topic_demo/topic_demo.py`는 String/Float32로 개념을 익히는 연습 코드로 유지한다. 실제 프로젝트 노드에는 이 공통 패키지 타입을 사용한다.

## 7. 확인한 범위와 재검증

2026-12-01에 ROS 2 Humble에서 다음을 확인했다.

- `colcon build --packages-select pp_interfaces` 성공: 메시지 8종의 Python/C++ 코드 생성.
- Perception/Planning/Control의 직렬화·역직렬화 성공.
- 차선·신호의 서로 다른 관측 시각, 격자 지도의 미확인 값, 기본 invalid 상태 보존.
- 한 프로세스 안의 두 ROS 노드에서 타입별 발행·구독 성공.

위 메시지 검사만으로 여러 PC 간 통신 성공을 의미하지 않는다. 이후 2026-12-02에 `pp_control`의 시험 판단 → 제어 → CARLA 연결로 저속 정지·60km/h 직선·Town10HD 경로 추종 시험이 실제 CARLA에서 통과했다. 실제 인지 노드와 팀원 판단 노드 통합, 여러 PC 간 통신은 별도 검증 사항이다. 다음 판단 명령 연동 시험과 팀원 실행 방법은 `../판단_제어_연동.md`를 참고한다.

재검증 명령:

```bash
source /opt/ros/humble/setup.bash
cd /home/leey00jae/Desktop/pp/ros2_ws
source install/setup.bash
ROS_DOMAIN_ID=78 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR="$PWD/verification_logs/ros" python3 scripts/verify_interfaces.py
```

검증 스크립트는 `/pp_interface_check_<프로세스번호>/...` 토픽만 사용한다. 실제 프로젝트의 `/control`에는 발행하지 않는다. 통신 없이 메시지 생성·직렬화만 확인하려면 `--serialization-only`를 붙인다. 이 검증은 메시지 구조의 확인이며 입력 범위 검사나 차량 정차 정책의 구현을 대신하지 않는다.
