#!/usr/bin/env python3

from subprocess import run
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)

from std_msgs.msg import Int32MultiArray

from kvc01_interfaces.msg import EstopBumperState
from kvc01_interfaces.srv import Shutdown


STOP_BUMPER_FRONT = 1 << 0
STOP_BUMPER_BACK = 1 << 1
STOP_BUMPER_RIGHT = 1 << 2
STOP_BUMPER_LEFT = 1 << 3
STOP_BUMPER_ESTOP = 1 << 4


class Kvc01EstopBumperNode(Node):

    def __init__(self):
        super().__init__("kvc01_state")

        # ----------------------------------------------------------
        # Parameters
        # ----------------------------------------------------------
        self.declare_parameter("io_state_topic", "/kvc01/io_state_raw")
        self.declare_parameter(
            "estop_bumper_topic",
            "/estop_bumper_state",
        )

        # True:
        #   shutdown要求を受けても実際にはpoweroffしない
        #
        # False:
        #   systemctl poweroff を実行する
        self.declare_parameter("dry_run", True)

        self.io_state_topic = (
            self.get_parameter("io_state_topic").value
        )

        self.estop_bumper_topic = (
            self.get_parameter("estop_bumper_topic").value
        )

        self.dry_run = bool(
            self.get_parameter("dry_run").value
        )

        # ----------------------------------------------------------
        # State
        # ----------------------------------------------------------
        self.last_shutdown_input = False

        # 将来MultiThreadedExecutorにしても
        # 同時にshutdownを走らせないため
        self.shutdown_lock = threading.Lock()

        # ----------------------------------------------------------
        # Publisher
        # ----------------------------------------------------------
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.estop_bumper_pub = self.create_publisher(
            EstopBumperState,
            self.estop_bumper_topic,
            qos,
        )

        # ----------------------------------------------------------
        # Subscriber
        # ----------------------------------------------------------
        self.io_state_sub = self.create_subscription(
            Int32MultiArray,
            self.io_state_topic,
            self.io_state_callback,
            10,
        )

        # ----------------------------------------------------------
        # Shutdown service
        # ----------------------------------------------------------
        self.shutdown_srv = self.create_service(
            Shutdown,
            "/shutdown",
            self.shutdown_service_callback,
        )

        # ----------------------------------------------------------
        # Logging
        # ----------------------------------------------------------
        if self.dry_run:
            self.get_logger().warn(
                "Shutdown is running in DRY-RUN mode. "
                "The PC will NOT actually power off."
            )
        else:
            self.get_logger().warn(
                "Shutdown is running in LIVE mode. "
                "Shutdown requests WILL power off the PC."
            )

        self.get_logger().info(
            f"Listening IO state: {self.io_state_topic}"
        )

        self.get_logger().info(
            f"Publishing Estop/Bumper state: "
            f"{self.estop_bumper_topic}"
        )
        def publish_io_state(self, read_data):
            if len(read_data) < 10:
                return

            msg = Int32MultiArray()

            msg.data = [
                int(read_data[8]),  # stop_bumper_state
                int(read_data[9]),  # shutdown_input
            ]

            self.io_state_pub.publish(msg)

    # --------------------------------------------------------------
    # IO state
    # --------------------------------------------------------------
    def io_state_callback(self, msg: Int32MultiArray):

        if len(msg.data) < 2:
            self.get_logger().warn(
                f"Invalid IO state message: "
                f"expected >=2 values, got {len(msg.data)}"
            )
            return

        stop_bumper_state = int(msg.data[0])
        shutdown_input = bool(msg.data[1])

        # ----------------------------------------------------------
        # Estop / bumper
        # ----------------------------------------------------------
        state = EstopBumperState()

        state.front = bool(
            stop_bumper_state & STOP_BUMPER_FRONT
        )

        state.back = bool(
            stop_bumper_state & STOP_BUMPER_BACK
        )

        state.right = bool(
            stop_bumper_state & STOP_BUMPER_RIGHT
        )

        state.left = bool(
            stop_bumper_state & STOP_BUMPER_LEFT
        )

        state.estop = bool(
            stop_bumper_state & STOP_BUMPER_ESTOP
        )

        self.estop_bumper_pub.publish(state)

        # ----------------------------------------------------------
        # Shutdown input
        #
        # 0 -> 1 の立ち上がり時だけ処理する。
        #
        # shutdown_inputが1のまま33Hzで送られてきても
        # systemctl poweroffを連打しない。
        # ----------------------------------------------------------
        if shutdown_input and not self.last_shutdown_input:
            self.get_logger().warn(
                "Shutdown input asserted."
            )

            success, status, dry_run = (
                self.perform_shutdown(
                    source="shutdown_input"
                )
            )

            if success:
                if dry_run:
                    self.get_logger().info(
                        "Dry-run shutdown input handled."
                    )
                else:
                    self.get_logger().info(
                        "Poweroff command accepted."
                    )
            else:
                self.get_logger().error(
                    f"Shutdown failed: status={status}"
                )

        self.last_shutdown_input = shutdown_input

    # --------------------------------------------------------------
    # ROS shutdown service
    # --------------------------------------------------------------
    def shutdown_service_callback(
        self,
        request: Shutdown.Request,
        response: Shutdown.Response,
    ):
        del request

        self.get_logger().info(
            "Shutdown service request received."
        )

        success, status, dry_run = self.perform_shutdown(
            source="service"
        )

        response.success = success
        response.status = status
        response.dry_run = dry_run

        return response

    # --------------------------------------------------------------
    # Actual shutdown implementation
    # --------------------------------------------------------------
    def perform_shutdown(self, source: str):

        # 同時実行防止
        if not self.shutdown_lock.acquire(blocking=False):
            self.get_logger().warn(
                f"Shutdown already in progress "
                f"(new request source={source})"
            )

            return False, -2, self.dry_run

        try:
            if self.dry_run:
                self.get_logger().warn(
                    f"DRY-RUN shutdown request "
                    f"(source={source})"
                )

                return True, 0, True

            self.get_logger().warn(
                f"Executing systemctl poweroff "
                f"(source={source})"
            )

            try:
                result = run(
                    ["systemctl", "poweroff"],
                    check=False,
                )

                returncode = int(result.returncode)

            except Exception as e:
                self.get_logger().error(
                    f"Failed to execute systemctl poweroff: {e}"
                )

                return False, -1, False

            # Shutdown.srv の status は int8 なので
            # 念のため範囲内へ収める
            status = max(
                -128,
                min(127, returncode),
            )

            if returncode == 0:
                return True, status, False

            self.get_logger().error(
                f"systemctl poweroff returned "
                f"{returncode}"
            )

            return False, status, False

        finally:
            self.shutdown_lock.release()


def main(args=None):
    rclpy.init(args=args)

    node = Kvc01EstopBumperNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
