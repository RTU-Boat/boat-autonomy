import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import cv2
import os

RGB_FOLDER = "/media/samba/VIDEO2/RGB/"
DEP_FOLDER = "/media/samba/VIDEO2/DEPTH/"

IMAGE_COUNT = len(os.listdir(RGB_FOLDER))


class ImagePublisher(Node):

    def __init__(self):
        super().__init__('image_publisher')
        self.publisher_rgb_ = self.create_publisher(Image, 'rgb', 10)
        self.publisher_dep_ = self.create_publisher(Image, 'depth', 10)
        self.timer = self.create_timer(1/30, self.timer_callback)  # 30 Hz
        self.bridge = CvBridge()
        self.image_iter = 0
        self.get_logger().info("Image Publisher Node has been started.")

    def timer_callback(self):
        current_time = self.get_clock().now()
        # Read image using OpenCV (you can use your own image)
        header = Header()
        header.stamp = current_time.to_msg()  # Timestamp from ROS clock
        header.frame_id = "camera_link"  # You can use any appropriate frame
        
        img_rgb = cv2.imread(RGB_FOLDER + f"{self.image_iter}.jpg")
        img_dep = cv2.imread(DEP_FOLDER + f"{self.image_iter}.png", cv2.IMREAD_GRAYSCALE)
        ros_image_rgb = self.bridge.cv2_to_imgmsg(img_rgb, encoding="bgr8") #bgr8
        ros_image_dep = self.bridge.cv2_to_imgmsg(img_dep, encoding="mono8") #mono8

        ros_image_rgb.header = header
        ros_image_dep.header = header

        self.publisher_rgb_.publish(ros_image_rgb)
        self.publisher_dep_.publish(ros_image_dep)
        self.get_logger().info(f"Publishing image {self.image_iter}.")
        self.image_iter = (self.image_iter + 1) % IMAGE_COUNT


def main(args=None):
    rclpy.init(args=args)
    node = ImagePublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()