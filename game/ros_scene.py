"""Send camera snapshots in ROS world coordinates to the simulated MoveIt scene."""

import time

import numpy


class PieceSender:
    def __init__(self):
        self.node = None
        self.context = None
        self.pending = None
        self.error = ""
        try:
            import rclpy
            import rclpy.context
            import rclpy.executors
            import rclpy.node
            import ludo_player.srv
        except ImportError:
            self.error = "ROS scene unavailable. Source ludo_ws/install/setup.bash before starting the game."
            return
        self.context = rclpy.context.Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.node.Node("ludo_camera", context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.client = self.node.create_client(ludo_player.srv.AddPiece, "/add_piece")

    def send(self, piece):
        if piece.board_position is None:
            return "Piece has no valid 3D position. Keep the ArUco markers visible."
        if self.node is None:
            return self.error
        if self.pending is not None:
            return "Waiting for the previous scene update."
        if not self.client.service_is_ready():
            return "Scene unavailable. Start: ros2 launch ludo_player simulation.launch.py"
        import ludo_player.srv

        position = numpy.asarray(piece.board_position, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            raise ValueError("Piece position must contain three finite coordinates.")
        request = ludo_player.srv.AddPiece.Request()
        request.base.header.frame_id = "world"
        request.base.point.x, request.base.point.y, request.base.point.z = map(float, position)
        request.color = piece.color
        request.id = piece.index
        self.pending = self.client.call_async(request)
        self.deadline = time.monotonic() + 5.0
        return f"Sending piece {piece.index}…"

    def check_updates(self):
        if self.node is None:
            return None
        self.executor.spin_once(timeout_sec=0.0)
        if self.pending is None:
            return None
        if self.pending.done():
            future, self.pending = self.pending, None
            try:
                response = future.result()
                return response.message if response.success else "Send failed: " + response.message
            except Exception as error:
                return f"Send failed: {error}"
        if time.monotonic() >= self.deadline:
            self.client.remove_pending_request(self.pending)
            self.pending.cancel()
            self.pending = None
            return "Scene update timed out. Check that the simulation is running."
        return None

    def close(self):
        if self.node is not None:
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
