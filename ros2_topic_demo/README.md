# ROS 2 토픽 사용법: 인지·판단·제어 연결

현재 확인된 환경: Ubuntu 22.04 / ROS 2 Humble / CARLA 설치 파일 0.9.16.

검증 기록: 2026-12-01, 별도 ROS 도메인에서 세 개의 Python 프로세스를 실행해 RED→0, GREEN→5 m/s 전달과 인지·판단 프로세스 종료 시 입력 중단 감지를 확인했다. 로그는 `verification_logs/`에 있다. 실행 환경에서 UDP 소켓 권한 오류가 있었지만 동일 PC의 프로세스 간 메시지 전달은 확인되었다. 여러 PC 간 통신, CARLA 연동, 실제 영상 인식은 아직 검증하지 않았다. 테스트 프로세스는 모두 종료했다.

## 1. 무엇을 주고받는가

- **노드(Node):** 인지, 판단, 제어처럼 역할을 가진 실행 단위. 처음에는 각각 별도의 Python 프로세스로 실행하면 이해하기 쉽다.
- **토픽(Topic):** 데이터가 흐르는 이름 있는 통로. 실제 프로젝트에서는 `/perception`, `/planning`, `/control`을 사용한다.
- **메시지(Message):** 통로를 통해 보내는 데이터의 형식. 이미지, 점군, 경로 등마다 타입을 정한다.
- **발행(Publish):** 메시지를 토픽에 보낸다.
- **구독(Subscribe):** 특정 토픽을 받아 처리할 함수를 등록한다.

토픽 이름과 메시지 타입이 맞고 통신 설정이 호환되어야 연결된다. 한 노드가 구독과 발행을 동시에 할 수 있고, 한 토픽을 여러 노드가 함께 구독할 수도 있다. ROS 2에서는 `roscore`를 별도로 실행하지 않는다. [공식 토픽 설명](https://github.com/ros2/ros2_documentation/blob/humble/source/Tutorials/Beginner-CLI-Tools/Understanding-ROS2-Topics/Understanding-ROS2-Topics.rst)

```mermaid
flowchart LR
  C[CARLA 센서] --> P[인지 노드]
  P -->|차선·신호·장애물·센서 상태| J[판단 노드]
  M[지도·차량 위치] --> J
  J -->|목표 경로·속도·정지 조건| K[제어 노드]
  V[차량 속도·자세] --> K
  K -->|조향·가속·제동| A[CARLA 연결부]
  A --> C
```

인지 담당은 판단 담당의 함수를 직접 호출할 필요 없이 약속한 메시지를 발행한다. 판단 담당은 결과를 구독하고 목표 경로·속도를 발행한다. 제어 담당은 그 목표와 차량 상태를 받아 제어한다.

## 2. 먼저 터미널 두 개로 송수신해 보기

두 터미널 모두 아래 환경 설정을 실행한다. 이 설정은 해당 터미널과 그 자식 프로세스에만 적용된다. 도메인 42는 예제용으로 정한 값이다.

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1
cd /home/leey00jae/Desktop/pp/ros2_topic_demo
```

첫 번째 터미널에서 수신을 시작한다.

```bash
ros2 topic echo /pp/demo/traffic_light std_msgs/msg/String
```

두 번째 터미널에서 초당 2회 RED를 발행한다.

```bash
ros2 topic pub --rate 2 /pp/demo/traffic_light std_msgs/msg/String "{data: 'RED'}"
```

첫 번째 터미널에 `data: RED`가 반복해서 나오면 연결된 것이다. 각각 `Ctrl+C`로 종료한다. GREEN을 보내려면 위 명령의 RED를 GREEN으로 바꾼다. 아직 카메라를 사용하지 않는 통신 연습이다.

## 3. 인지 → 판단 → 제어, 세 프로세스 실행

각 터미널에서 2절의 환경 설정을 실행한 다음 다음 명령을 하나씩 실행한다. 앞 절의 수동 publisher는 종료해서 같은 토픽의 시험 발행자가 겹치지 않게 한다.

터미널 1 — 인지 역할:

```bash
python3 topic_demo.py perception
```

터미널 2 — 판단 역할:

```bash
python3 topic_demo.py planning
```

터미널 3 — 제어 역할:

```bash
python3 topic_demo.py control
```

인지 역할은 RED → GREEN → YELLOW → UNKNOWN을 각 2초씩 발행한다. 판단 역할은 연습용 규칙으로 GREEN이면 `5.0 m/s`, 나머지는 `0.0 m/s`를 발행한다. 제어 역할은 받은 목표 속도를 출력만 한다. **CARLA 연결·실제 영상 인식·차량 제어 기능은 없다.**

인지 프로세스를 `Ctrl+C`로 종료하면 판단 프로세스는 수신 중단을 확인해 목표 속도를 0으로 바꾼다. 판단 프로세스가 종료되면 제어 역할이 입력 중단 경고를 출력한다. 예제의 0.5초 제한은 학습용 값이며 실제 시스템에서는 센서 주기·지연·정차 거리로 정해야 한다.

이 예제의 `String`과 `Float32`에는 촬영 시각·신뢰도 등이 없다. 실제 메시지에는 그런 필드를 추가하고, 늦게 도착한 오래된 데이터까지 판별해야 한다. `time.monotonic()`은 이번 통신 연습의 수신 중단 감시용이다. CARLA 통합 시에는 시뮬레이션 시간과 실제 통신 감시 시간을 구분한다.

## 4. Python 코드에서 핵심은 세 가지

`topic_demo.py`에 실행 가능한 전체 코드가 있다. 아래는 동작을 설명하는 발췌다.

```python
# 발행 통로 만들기: String 타입, 토픽 이름, 대기열 크기 1
self.publisher = self.create_publisher(String, '/pp/demo/traffic_light', 1)

# 메시지 전송
self.publisher.publish(String(data='RED'))

# 수신 함수 등록: 메시지가 오면 receive_signal(message)가 실행됨
self.subscription = self.create_subscription(
    String, '/pp/demo/traffic_light', self.receive_signal, 1)
```

프로그램은 `rclpy.init()`로 ROS 2를 초기화하고, `rclpy.spin(node)`으로 수신 함수와 타이머가 실행되도록 한다. 카메라 모델의 추론 결과를 메시지로 만들어 `publish()`에 넣는 것이 인지 파트의 연결 작업이다. [ROS 2 공식 Python 발행 예제](https://github.com/ros2/examples/blob/humble/rclpy/topics/minimal_publisher/examples_rclpy_minimal_publisher/publisher_member_function.py)

## 5. 확정한 프로젝트 토픽과 공통 메시지

실제 프로젝트의 출력은 세 토픽으로 묶는다. 이 문서 앞부분의 `/pp/demo/...`는 별도의 연습용 토픽이다. CARLA 연결부가 실제 센서·제어 데이터와 연결해야 하며 이름만 정한다고 자동 연동되지는 않는다.

| 발행 → 구독 | 확정 토픽 | 메시지 타입 |
|---|---|---|
| 인지 → 판단 | `/perception` | `pp_interfaces/msg/Perception` |
| 판단 → 제어 | `/planning` | `pp_interfaces/msg/Planning` |
| 제어 → CARLA 연결부 | `/control` | `pp_interfaces/msg/Control` |

원본 카메라는 `sensor_msgs/msg/Image`, 라이다는 `sensor_msgs/msg/PointCloud2`, IMU는 `sensor_msgs/msg/Imu` 등 표준 메시지를 사용하고 별도 센서 토픽으로 전달한다. 인지 결과별 관측 시각을 보존하고, 경로·현재 목표 속도·정지 조건은 Planning 안에 함께 담는다.

공통 메시지 패키지는 `../ros2_ws/src/pp_interfaces`에 생성했다. 빌드 방법·필드 정의·사용 규약은 [공통 메시지 사용법](../ros2_ws/README.md)을 기준으로 한다. 세 사람이 같은 정의를 빌드해야 한다.

## 6. 실제 신호 메시지에 필요한 항목

다음은 공통 패키지의 `TrafficLightState.msg`에 정의한 주요 항목이다. 실제 파일은 `../ros2_ws/src/pp_interfaces/msg/TrafficLightState.msg`를 기준으로 한다.

```text
std_msgs/Header header
uint8 UNKNOWN=0
uint8 RED=1
uint8 YELLOW=2
uint8 GREEN=3
uint8 state
float32 confidence
bool valid
bool relevant_to_ego
string signal_id
string source
```

- `header.stamp`: 발행 함수 실행 시각이 아닌 입력 영상의 관측 시각을 유지한다.
- `confidence`: 인식 결과를 얼마나 신뢰하는지.
- `valid`: 사용 가능한 결과인지. 검출 실패와 초록불을 구분한다.
- `relevant_to_ego`: 자차 차로·진행 방향에 적용되는 신호인지.
- `signal_id`: 추적 중인 신호의 식별자. CARLA 정답 ID를 반드시 사용한다는 의미는 아니다.
- `source`: `camera` 또는 조건부 대안인 `simulator`처럼 정보 출처를 기록한다.

카메라 우선 원칙을 유지한다. 나중에 CARLA 상태 입력으로 전환하더라도 같은 메시지 형식과 토픽을 유지하면 판단·제어 코드를 크게 바꾸지 않고 입력 모듈을 교체할 수 있다. 동시에 두 입력 모듈이 같은 최종 신호 토픽을 발행하지 않게 실행 설정에서 하나를 선택한다.

## 7. CARLA와 ROS 2를 연결하는 방법

현재 CARLA 0.9.16 설치에는 `/home/leey00jae/CARLA/PythonAPI/examples/ros2/`의 네이티브 ROS 2 예제가 있다. 로컬 README는 CARLA 서버를 `--ros2` 옵션으로 실행한 뒤 센서를 생성하는 예제를 안내한다. 서버 옵션만 켠다고 원하는 차량과 센서가 전부 생성되는 것은 아니다.

공식 지원 경로는 네이티브 ROS 2 인터페이스와 별도의 ROS Bridge다. 이번에는 설치된 네이티브 예제로 센서 토픽 수신을 먼저 검증하는 것을 제안한다. 현재 세션에서는 `carla_msgs`와 CARLA Python 모듈을 import할 수 없었으므로, 사용 중인 Python 환경과 연결 패키지는 따로 확인해야 한다. 토픽 연습 코드는 이 패키지들을 요구하지 않는다. [CARLA 공식 ROS 연결 설명](https://carla.readthedocs.io/en/latest/ecosys_ros/)

연결 방식을 고를 때 확인할 것:

1. 실제 발행되는 센서 토픽 이름·타입·주기와 QoS.
2. 차량 제어 입력 토픽과 메시지 정의.
3. `/clock` 제공 여부 및 센서 타임스탬프.
4. 좌표 변환과 센서 장착 위치의 TF 제공 여부.
5. 시뮬레이터 tick을 누가 진행하는지. 네이티브 예제·별도 실행기·브리지가 중복 진행하지 않게 한다.

필요하면 CARLA Python API를 감싼 최소 ROS 노드로 직접 연결할 수도 있지만, 이것은 센서 변환·시각·좌표계·제어 출력을 직접 관리해야 하는 별도 구현이다. ROS 2 토픽 사용 자체가 Autoware 설치를 요구하지는 않는다.

## 8. 통신이 안 될 때 확인할 순서

동일한 환경 설정을 한 터미널에서 실행한다.

```bash
ros2 node list
ros2 topic list -t
ros2 topic info /pp/demo/traffic_light --verbose
ros2 topic echo /pp/demo/target_speed std_msgs/msg/Float32
ros2 topic hz /pp/demo/traffic_light
ros2 interface show std_msgs/msg/String
```

명령별로 노드 존재, 토픽·타입, 발행/구독자와 QoS, 실제 값, 수신 주기, 필드 형식을 확인한다. `echo`와 `hz`는 `Ctrl+C`로 끝낸다.

토픽이 보이는데 값이 안 오면 **QoS**를 확인한다. 카메라·라이다 구독의 출발점은 `qos_profile_sensor_data`이며, 실제 발행자와 호환되는지 확인해야 한다. 예를 들어 BEST_EFFORT 발행자에 RELIABLE 구독자가 붙으면 메시지를 받지 못한다. 제어·판단 메시지는 RELIABLE과 짧은 큐를 시작 설정으로 검토하되, 재전송 성공이 데이터의 최신성을 보장하는 것은 아니므로 시간 검사도 필요하다. [공식 QoS 설명](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst)

```python
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

self.image_sub = self.create_subscription(
    Image, '/sensors/front/image_raw', self.on_image,
    qos_profile_sensor_data)
```

현재 환경의 Python은 `/usr/bin/python3`이며 ROS 라이브러리는 Python 3.10용이다. 다른 가상환경에서 `rclpy`를 못 찾으면 우선 ROS 환경을 source했는지, VS Code가 어떤 Python을 선택했는지 확인한다. Python 버전이 다른 환경에 ROS 경로만 억지로 추가하지 않는다.

## 9. 세 사람이 다른 컴퓨터를 사용할 경우

확정된 조건은 **사용자가 제어 담당이며 CARLA는 사용자 PC에서만 실행할 수 있다**는 것이다. 인지·판단 담당자는 기록 센서 데이터나 시험 입력으로 로컬 개발을 진행하고, 사용자 PC에서 CARLA 통합 검증을 수행한다. 기록 데이터는 앞으로 수집해야 한다.

초기 통합은 사용자 PC에서 세 노드를 함께 실행하는 구성을 우선 검토한다. CARLA와 전체 노드의 동시 처리 성능을 측정한 뒤 라이브 구성을 확정하며, 필요하면 인지·판단 노드만 다른 PC로 분산한다. CARLA 서버와 최종 차량 제어 적용은 사용자 PC에 둔다.

여러 PC로 실행한다면 같은 ROS 도메인 ID, 호환되는 ROS 환경·메시지 패키지, 서로 통신 가능한 네트워크가 필요하다. 로컬 예제의 `ROS_LOCALHOST_ONLY=1`은 같은 PC로 통신을 제한하므로, 여러 PC에서는 해당 설정을 `0`으로 바꾼다. 같은 도메인 ID만 맞춘다고 방화벽·공유기의 기기 격리까지 해결되는 것은 아니다. 도메인 ID는 보안 인증 수단도 아니다.

공통 인터페이스·코드는 버전 관리로 공유하고, 토픽은 실행 중 데이터 전달에 사용한다. 한 사람이 보내는 Image와 다른 사람이 받는 String처럼 타입이 다르면 연결되지 않는다.

## 10. CARLA 통합 때 꼭 지킬 것

- CARLA 시뮬레이션 시간에 맞는 `/clock`을 한 곳에서 제공하고, 관련 노드는 `use_sim_time`을 설정한다. 지금 연습 예제는 CARLA가 없으므로 사용하지 않는다.
- 센서 시각·frame ID·외부 보정값을 보존한다. 카메라 optical frame과 차량 frame을 혼동하지 않는다.
- CARLA 좌표와 ROS 좌표의 방향 차이는 연결부의 변환 구현을 확인한다. 이미 변환한 데이터에 다시 부호 변환을 적용하지 않는다.
- 추론이 오래 걸리면 입력 큐가 누적되지 않게 최신 프레임 처리와 별도 작업 구조를 검토한다.
- 명령 수신이 중단되었을 때 차량이 마지막 가속 명령을 계속 유지하지 않도록 제어 출력부에서 정차 정책을 실행한다. 실제 시간 기준 통신 감시와 시뮬레이션 일시정지를 구별한다.
- 한 차량에 최종 제어를 쓰는 노드는 한 곳으로 유지한다.
- 신호·경로·속도·제어 결과를 rosbag이나 프로젝트 로그로 남겨 모듈 간 지연과 실패를 추적한다. 영상·점군 전체 저장은 디스크 사용량을 먼저 확인한다.

이 가이드는 팀 연결 방식의 출발점이다. 네이티브 CARLA 토픽 수신과 실제 차량 제어 연동은 아직 검증하지 않았다.
