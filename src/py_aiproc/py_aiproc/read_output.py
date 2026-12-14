import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import cv2
import numpy as np
from detectionmessage.msg import DetectionMessage, DetectionMessageList

ID_TO_COL = [(0,255,0),(0,255,0),(0,255,0),(0,255,0),(0,255,0),(0,255,0),(0,0,255)]
ID_TO_TXT = ["R", "G", "N", "S", "E", "W", "D"]

class RadarSubscriber(Node):

    def __init__(self):
        super().__init__('radar_subscriber')
        self.subscription = self.create_subscription(
            DetectionMessageList,
            'ai_output',
            self.callback,
            10
        )
        self.img = np.zeros((500, 500, 3), dtype=np.uint8)
        self.get_logger().info("Image Publisher Node has been started.")

    def callback(self, msg):
        print_msg = "Got detection: "
        
        size = (500, 500)
        h,w = size
        self.img.fill(0)

        cv2.rectangle(self.img, (0, h), (w, h), (0, 0, 0), thickness=-1)

        for x in range(0, w, 100):
            cv2.line(self.img, (x, h), (x, h), (0, 255, 0), thickness=1)
        
        for y in range(0, size[0], 100):
            cv2.line(self.img, (0, h-y), (w, h - y), (0, 255, 0), thickness=1)
        
        for _,target in enumerate(msg.messages):
            local_x_min = int((target.x_min / 1280) * w)
            local_x_max = int((target.x_max / 1280) * w)
            if not np.isfinite(target.depth):
                continue
            local_y = int((min(target.depth, 14) / 14) * h)
            print_msg += f"[{target.class_id}: {local_y}]     "
            cv2.line(self.img, (local_x_min, h-local_y), (local_x_max, h-local_y), ID_TO_COL[target.class_id], thickness=2)
            cv2.putText(self.img, ID_TO_TXT[target.class_id], (int((local_x_min+local_x_max)/2)-10, h-local_y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, ID_TO_COL[target.class_id], 2, cv2.LINE_AA)

        cv2.putText(self.img, "0", (int(w/2) - 10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)
        cv2.putText(self.img, "-30", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)
        cv2.putText(self.img, "30", (w-60, h-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)
        self.get_logger().info(print_msg)
        cv2.imshow("Detection Viewer", self.img)
        cv2.waitKey(1)
        


def main(args=None):
    rclpy.init(args=args)
    node = RadarSubscriber()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()