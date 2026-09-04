#!/usr/bin/env python3

import math
import struct
import threading
import time

import rclpy
from rclpy.node import Node

from rcl_interfaces.msg import ParameterEvent, ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_parameter_events
from std_msgs.msg import Int32MultiArray

from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

import serial


def modbus_crc16(data: bytes) -> int:
    """
    Modbus RTU CRC16
    戻り値は16bit整数。
    フレーム末尾には low byte, high byte の順で付ける。
    """
    crc = 0xFFFF

    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x0001:
                crc >>= 1
                crc ^= 0xA001
            else:
                crc >>= 1

    return crc & 0xFFFF


def append_crc(frame_without_crc: bytes) -> bytes:
    crc = modbus_crc16(frame_without_crc)
    return frame_without_crc + bytes([crc & 0xFF, (crc >> 8) & 0xFF])


def check_crc(frame: bytes) -> bool:
    if len(frame) < 4:
        return False

    body = frame[:-2]
    recv_crc = frame[-2] | (frame[-1] << 8)
    calc_crc = modbus_crc16(body)
    return recv_crc == calc_crc


def int32_to_register_bytes(value: int) -> bytes:
    """
    KVC01仕様:
      int32 signed
      big-endian
      1 int32 = 2 Modbus registers = 4 bytes
    """
    return struct.pack(">i", int(value))


def register_bytes_to_int32(data: bytes) -> int:
    return struct.unpack(">i", data)[0]


def yaw_to_quaternion(yaw: float):
    """
    roll = pitch = 0 の2D odom用 quaternion
    """
    qz = math.sin(yaw * 0.5)
    qw = math.cos(yaw * 0.5)
    return 0.0, 0.0, qz, qw


def normalize_angle_rad(angle: float) -> float:
    """
    角度を -pi ～ +pi に正規化する
    """
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class Kvc01ModbusMasterNode(Node):
    def __init__(self):
        super().__init__("kvc01_modbus_master")

        # ----------------------------
        # Parameters
        # ----------------------------
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("baudrate", 230400)
        self.declare_parameter("slave_id", 1)

        self.declare_parameter("control_hz", 33.33)
        self.declare_parameter("serial_timeout", 0.1)

        self.declare_parameter("cmd_vel_topic", "/cmd_vel_out")
        self.declare_parameter("odom_topic", "/odom")

        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("base_frame_id", "base_footprint")
        self.declare_parameter("publish_tf", True)

        # 単体ドライバー試験用
        # Trueの場合、/cmd_vel の linear.x のみ使用し、linear.y / angular.z は0に固定する
        self.declare_parameter("single_driver_test_mode", False)

        # cmd_velが途切れた場合、PC側でも0指令に落とす
        self.declare_parameter("cmd_timeout_sec", 1.0)

        # 加減速パラメータ
        # KVC01 v0.1では受信・保持のみでも可、という前提
        self.declare_parameter("vx_accel", 1000)
        self.declare_parameter("wz_accel", 1000000)
        self.declare_parameter("vy_accel", 1000)
        self.declare_parameter("vx_decel", 1000)
        self.declare_parameter("wz_decel", 1000000)

        # 初期化Writeを送るか
        self.declare_parameter("send_init_write", True)

        self.port = self.get_parameter("port").value
        self.baudrate = int(self.get_parameter("baudrate").value)
        self.slave_id = int(self.get_parameter("slave_id").value)

        self.control_hz = float(self.get_parameter("control_hz").value)
        self.serial_timeout = float(self.get_parameter("serial_timeout").value)

        self.odom_frame_id = self.get_parameter("odom_frame_id").value
        self.base_frame_id = self.get_parameter("base_frame_id").value
        self.publish_tf = bool(self.get_parameter("publish_tf").value)

        self.single_driver_test_mode = bool(
            self.get_parameter("single_driver_test_mode").value
        )
        self.cmd_timeout_sec = float(self.get_parameter("cmd_timeout_sec").value)

        self.vx_accel = int(self.get_parameter("vx_accel").value)
        self.wz_accel = int(self.get_parameter("wz_accel").value)
        self.vy_accel = int(self.get_parameter("vy_accel").value)
        self.vx_decel = int(self.get_parameter("vx_decel").value)
        self.wz_decel = int(self.get_parameter("wz_decel").value)

        self.send_init_write = bool(self.get_parameter("send_init_write").value)

        # ----------------------------
        # State
        # ----------------------------
        self.lock = threading.Lock()

        self.last_cmd_time = 0.0
        self.cmd_vx_mps = 0.0
        self.cmd_vy_mps = 0.0
        self.cmd_wz_radps = 0.0

        # cmdvel_controller joymode
        # True  = manual -> write[0] = 0
        # False = auto   -> write[0] = 1

        # cmdvel_controllerから取得できるまではmanual
        self.operation_mode = 0

        self.joymode_initialized = False
        self.joymode_request_pending = False

        # odom reset state
        self.odom_lock = threading.Lock()

        self.odom_offset_x_m = 0.0
        self.odom_offset_y_m = 0.0
        self.odom_offset_yaw_rad = 0.0

        self.last_raw_x_m = 0.0
        self.last_raw_y_m = 0.0
        self.last_raw_yaw_rad = 0.0
        self.has_raw_odom = False

        # odom受信前にreset_odomされた場合、次回のodom受信時点で原点化する
        self.reset_odom_pending = False

        # ----------------------------
        # Serial
        # ----------------------------
        self.ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.serial_timeout,
        )

        self.get_logger().info(
            f"Opened serial port: {self.port}, baudrate={self.baudrate}, slave_id={self.slave_id}"
        )

        # ----------------------------
        # ROS I/O
        # ----------------------------
        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        odom_topic = self.get_parameter("odom_topic").value

        self.cmd_sub = self.create_subscription(
            Twist,
            cmd_vel_topic,
            self.cmd_vel_callback,
            10,
        )

        self.odom_pub = self.create_publisher(Odometry, odom_topic, 10)

        self.reset_odom_srv = self.create_service(
            Trigger,
            "/reset_odom",
            self.reset_odom_callback,
        )

        # ------------------------------------------------------------
        # cmdvel_controller joymode
        # ------------------------------------------------------------
        self.joymode_param_client = self.create_client(
            GetParameters,
            "/cmdvel_controller/get_parameters",
        )

        self.parameter_event_sub = self.create_subscription(
            ParameterEvent,
            "/parameter_events",
            self.parameter_event_callback,
            qos_profile_parameter_events,
        )

        # 起動時のjoymode取得用
        self.joymode_init_timer = self.create_timer(
            1.0,
            self.try_get_initial_joymode,
        )

        self.io_state_pub = self.create_publisher(
            Int32MultiArray,
            "/kvc01/io_state_raw",
            10,
        )

        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        # ----------------------------
        # Optional init write
        # ----------------------------
        if self.send_init_write:
            ok = self.write_init_share_registers()
            if ok:
                self.get_logger().info("KVC01 init write 0x1300 succeeded.")
            else:
                self.get_logger().warn("KVC01 init write 0x1300 failed.")

        # ----------------------------
        # Main timer
        # ----------------------------
        period = 1.0 / self.control_hz
        self.timer = self.create_timer(period, self.timer_callback)

    def destroy_node(self):
        try:
            if hasattr(self, "ser") and self.ser and self.ser.is_open:
                self.send_zero_command()
                self.ser.close()
        except Exception as e:
            self.get_logger().warn(f"Serial close error: {e}")

        super().destroy_node()

    # ------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------
    def reset_odom_callback(self, request, response):
        """
        /reset_odom service

        現在の生オドメトリ位置を新しい原点として保持する。
        STM32側の積算値は変更せず、ROS側で差分をpublishする。
        """
        del request

        with self.odom_lock:
            if self.has_raw_odom:
                self.odom_offset_x_m = self.last_raw_x_m
                self.odom_offset_y_m = self.last_raw_y_m
                self.odom_offset_yaw_rad = self.last_raw_yaw_rad
                self.reset_odom_pending = False

                response.success = True
                response.message = (
                    f"Odometry reset: "
                    f"x={self.odom_offset_x_m:.3f} m, "
                    f"y={self.odom_offset_y_m:.3f} m, "
                    f"yaw={self.odom_offset_yaw_rad:.3f} rad"
                )

                self.get_logger().info(response.message)
            else:
                # まだ1回もodomを受信していない場合
                self.reset_odom_pending = True

                response.success = True
                response.message = (
                    "Odometry reset requested. It will be applied on next odom sample."
                )

                self.get_logger().warn(response.message)

        return response

    def cmd_vel_callback(self, msg: Twist):
        with self.lock:
            self.last_cmd_time = time.monotonic()

            if self.single_driver_test_mode:
                # 単体ドライバー確認時は前進方向だけ使う
                self.cmd_vx_mps = float(msg.linear.x)
                self.cmd_vy_mps = 0.0
                self.cmd_wz_radps = 0.0
            else:
                self.cmd_vx_mps = float(msg.linear.x)
                self.cmd_vy_mps = float(msg.linear.y)
                self.cmd_wz_radps = float(msg.angular.z)

    def set_joymode(self, joymode: bool):
        # joymode=True  -> manual = 0
        # joymode=False -> auto   = 1
        new_mode = 0 if joymode else 1

        if new_mode != self.operation_mode:
            self.operation_mode = new_mode

            mode_name = "MANUAL" if new_mode == 0 else "AUTO"

            self.get_logger().info(
                f"joymode={joymode} -> operation_mode={new_mode} ({mode_name})"
            )


    def try_get_initial_joymode(self):
        if self.joymode_initialized:
            return

        if self.joymode_request_pending:
            return

        if not self.joymode_param_client.service_is_ready():
            return

        request = GetParameters.Request()
        request.names = ["joymode"]

        self.joymode_request_pending = True

        future = self.joymode_param_client.call_async(request)
        future.add_done_callback(self.initial_joymode_callback)


    def initial_joymode_callback(self, future):
        self.joymode_request_pending = False

        try:
            response = future.result()
        except Exception as e:
            self.get_logger().warn(
                f"Failed to get initial joymode: {e}"
            )
            return

        if response is None or len(response.values) != 1:
            return

        value = response.values[0]

        if value.type != ParameterType.PARAMETER_BOOL:
            self.get_logger().warn(
                "cmdvel_controller joymode is not bool"
            )
            return

        joymode = bool(value.bool_value)

        self.set_joymode(joymode)

        self.joymode_initialized = True
        self.joymode_init_timer.cancel()

        self.get_logger().info(
            f"Initial joymode={joymode}"
        )


    def parameter_event_callback(self, event: ParameterEvent):
        if event.node != "/cmdvel_controller":
            return

        parameters = (
            list(event.new_parameters)
            + list(event.changed_parameters)
        )

        for parameter in parameters:
            if parameter.name != "joymode":
                continue

            if parameter.value.type != ParameterType.PARAMETER_BOOL:
                return

            joymode = bool(parameter.value.bool_value)

            self.set_joymode(joymode)
            self.joymode_initialized = True

    def publish_io_state(self, read_data):
        if len(read_data) < 10:
            return

        msg = Int32MultiArray()

        msg.data = [
            int(read_data[8]),  # stop_bumper_state
            int(read_data[9]),  # shutdown_input
        ]

        self.io_state_pub.publish(msg)

    def timer_callback(self):
        vx_mps, vy_mps, wz_radps = self.get_current_command()

        try:
            read_data = self.read_write_kvc01(
                vx_mps=vx_mps,
                vy_mps=vy_mps,
                wz_radps=wz_radps,
            )

            if read_data is not None:
                # self.get_logger().info(f'read_date={read_data}')
                self.publish_odom(read_data)
                self.publish_io_state(read_data)

        except Exception as e:
            self.get_logger().warn(f"Communication error: {e}")

    def get_current_command(self):
        now = time.monotonic()

        with self.lock:
            elapsed = now - self.last_cmd_time

            if elapsed > self.cmd_timeout_sec:
                return 0.0, 0.0, 0.0

            return self.cmd_vx_mps, self.cmd_vy_mps, self.cmd_wz_radps

    # ------------------------------------------------------------
    # KVC01 protocol
    # ------------------------------------------------------------
    def write_init_share_registers(self) -> bool:
        """
        既存MOBI-CON互換の初期化Write。
        KVC01 v0.1では 0x1300 へのWriteは正常応答し、内容は無視してよい仕様。

        Function:
          0x10 Write Multiple Registers

        write_addr:
          0x1300

        write_num:
          32 int32 = 64 registers = 128 bytes
        """
        write_addr = 0x1300
        int32_count = 32
        register_count = int32_count * 2
        byte_count = int32_count * 4

        values = [0] * int32_count
        payload = b"".join(int32_to_register_bytes(v) for v in values)

        frame = bytearray()
        frame.append(self.slave_id)
        frame.append(0x10)
        frame += struct.pack(">H", write_addr)
        frame += struct.pack(">H", register_count)
        frame.append(byte_count)
        frame += payload

        request = append_crc(bytes(frame))

        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(request)
            self.ser.flush()

            # FC0x10応答:
            # slave_id, function, start_addr_hi, start_addr_lo, count_hi, count_lo, crc_lo, crc_hi
            response = self.ser.read(8)

        if len(response) != 8:
            self.get_logger().warn(
                f"Init write response length error: len={len(response)}, data={response.hex(' ')}"
            )
            return False

        if not check_crc(response):
            self.get_logger().warn(f"Init write CRC error: {response.hex(' ')}")
            return False

        if response[0] != self.slave_id or response[1] != 0x10:
            self.get_logger().warn(f"Init write invalid response: {response.hex(' ')}")
            return False

        return True

    def read_write_kvc01(self, vx_mps: float, vy_mps: float, wz_radps: float):
        """
        KVC01通常運転通信。

        Function:
          0x17 Read/Write Multiple Registers

        Read:
          addr = 0x1340
          8 int32 = 16 registers

        Write:
          addr = 0x1360
          10 int32 = 20 registers
        """

        # 単位変換
        vx_mm_s = int(round(vx_mps * 1000.0))
        vy_mm_s = int(round(vy_mps * 1000.0))
        wz_urad_s = int(round(wz_radps * 1000000.0))

        # Write data[0:10]
        write_values = [
            self.operation_mode, # data[0] 運転モード 0 = 手動 1 = 自律
            vx_mm_s,        # data[1] 前進速度 [mm/s]
            wz_urad_s,      # data[2] 角速度 [urad/s]
            vy_mm_s,        # data[3] 横行速度 [mm/s]
            1,              # data[4] 反映トリガー
            self.vx_accel,  # data[5] 前進加速度
            self.wz_accel,  # data[6] 角加速度
            self.vy_accel,  # data[7] 横行加速度
            self.vx_decel,  # data[8] 減速度
            self.wz_decel,  # data[9] 角減速度
        ]

        read_addr = 0x1340
        read_int32_count = 10
        read_register_count = read_int32_count * 2

        write_addr = 0x1360
        write_int32_count = 10
        write_register_count = write_int32_count * 2
        write_byte_count = write_int32_count * 4

        write_payload = b"".join(int32_to_register_bytes(v) for v in write_values)

        frame = bytearray()
        frame.append(self.slave_id)
        frame.append(0x17)

        frame += struct.pack(">H", read_addr)
        frame += struct.pack(">H", read_register_count)

        frame += struct.pack(">H", write_addr)
        frame += struct.pack(">H", write_register_count)

        frame.append(write_byte_count)
        frame += write_payload

        request = append_crc(bytes(frame))

        expected_response_len = 1 + 1 + 1 + (read_int32_count * 4) + 2

        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(request)
            self.ser.flush()
            response = self.ser.read(expected_response_len)

        if len(response) != expected_response_len:
            raise RuntimeError(
                f"FC0x17 response length error: "
                f"expected={expected_response_len}, actual={len(response)}, "
                f"data={response.hex(' ')}"
            )

        if not check_crc(response):
            raise RuntimeError(f"FC0x17 CRC error: {response.hex(' ')}")

        if response[0] != self.slave_id:
            raise RuntimeError(f"Invalid slave_id: {response.hex(' ')}")

        if response[1] & 0x80:
            exception_code = response[2] if len(response) >= 3 else None
            raise RuntimeError(f"Modbus exception: func=0x{response[1]:02X}, code={exception_code}")

        if response[1] != 0x17:
            raise RuntimeError(f"Invalid function code: {response.hex(' ')}")

        byte_count = response[2]
        if byte_count != read_int32_count * 4:
            raise RuntimeError(
                f"Invalid byte_count: expected={read_int32_count * 4}, actual={byte_count}"
            )

        data_bytes = response[3:3 + byte_count]

        read_values = []
        for i in range(read_int32_count):
            chunk = data_bytes[i * 4:(i + 1) * 4]
            read_values.append(register_bytes_to_int32(chunk))

        return read_values

    def send_zero_command(self):
        try:
            self.read_write_kvc01(0.0, 0.0, 0.0)
        except Exception:
            pass

    # ------------------------------------------------------------
    # Odom
    # ------------------------------------------------------------
    def publish_odom(self, read_data):
        """
        Read data:
          data[0] 位置X [mm]
          data[1] 位置Y [mm]
          data[2] 角度θ [urad]
          data[3] 電源電圧
          data[4] bootからの経過時間 [ms]
          data[5] 前進速度 [mm/s]
          data[6] 角速度 [urad/s]
          data[7] 横行速度 [mm/s]
        """
        if len(read_data) < 8:
            return

        raw_x_m = read_data[0] / 1000.0
        raw_y_m = read_data[1] / 1000.0
        raw_yaw_rad = read_data[2] / 1000000.0

        vx_mps = read_data[5] / 1000.0
        wz_radps = read_data[6] / 1000000.0
        vy_mps = read_data[7] / 1000.0

        with self.odom_lock:
            self.last_raw_x_m = raw_x_m
            self.last_raw_y_m = raw_y_m
            self.last_raw_yaw_rad = raw_yaw_rad
            self.has_raw_odom = True

            if self.reset_odom_pending:
                self.odom_offset_x_m = raw_x_m
                self.odom_offset_y_m = raw_y_m
                self.odom_offset_yaw_rad = raw_yaw_rad
                self.reset_odom_pending = False

                self.get_logger().info(
                    f"Pending odometry reset applied: "
                    f"x={self.odom_offset_x_m:.3f} m, "
                    f"y={self.odom_offset_y_m:.3f} m, "
                    f"yaw={self.odom_offset_yaw_rad:.3f} rad"
                )

            offset_x_m = self.odom_offset_x_m
            offset_y_m = self.odom_offset_y_m
            offset_yaw_rad = self.odom_offset_yaw_rad

        # reset時点からの差分
        dx = raw_x_m - offset_x_m
        dy = raw_y_m - offset_y_m

        # reset時点のyawを基準に、位置差分も回転補正する
        # これにより、resetした瞬間のbase向きが新しいodom座標のx軸になる
        cos_yaw = math.cos(-offset_yaw_rad)
        sin_yaw = math.sin(-offset_yaw_rad)

        x_m = cos_yaw * dx - sin_yaw * dy
        y_m = sin_yaw * dx + cos_yaw * dy
        yaw_rad = normalize_angle_rad(raw_yaw_rad - offset_yaw_rad)

        qx, qy, qz, qw = yaw_to_quaternion(yaw_rad)

        now = self.get_clock().now().to_msg()

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = self.odom_frame_id
        odom.child_frame_id = self.base_frame_id

        odom.pose.pose.position.x = x_m
        odom.pose.pose.position.y = y_m
        odom.pose.pose.position.z = 0.0

        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        odom.twist.twist.linear.x = vx_mps
        odom.twist.twist.linear.y = vy_mps
        odom.twist.twist.angular.z = wz_radps

        self.odom_pub.publish(odom)

        if self.publish_tf and self.tf_broadcaster is not None:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = now
            tf_msg.header.frame_id = self.odom_frame_id
            tf_msg.child_frame_id = self.base_frame_id

            tf_msg.transform.translation.x = x_m
            tf_msg.transform.translation.y = y_m
            tf_msg.transform.translation.z = 0.0

            tf_msg.transform.rotation.x = qx
            tf_msg.transform.rotation.y = qy
            tf_msg.transform.rotation.z = qz
            tf_msg.transform.rotation.w = qw

            self.tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    rclpy.init(args=args)

    node = Kvc01ModbusMasterNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
