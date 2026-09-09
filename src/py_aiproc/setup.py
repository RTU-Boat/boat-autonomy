from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'py_aiproc'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RTU Boat Team',
    maintainer_email='maintainer@example.com',
    description='Synchronized RGB and depth perception for the RTU autonomous boat.',
    license='Proprietary',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ai = py_aiproc.run_ai:main',
            'radar = py_aiproc.read_output:main',
        ],
    },
)
