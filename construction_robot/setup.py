from glob import glob
import os

from setuptools import setup

package_name = 'construction_robot'


def files(folder, pattern='*'):
    return [f for f in glob(os.path.join(folder, pattern)) if os.path.isfile(f)]


setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', files('launch', '*.launch.py')),
        ('share/' + package_name + '/config', files('config', '*.yaml')),
        ('share/' + package_name + '/maps', files('maps')),
        ('share/' + package_name + '/models', files('models')),
        ('share/' + package_name + '/fonts', files('fonts')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Dev Bhodia',
    maintainer_email='devbhodia17@gmail.com',
    description='ECTE477 autonomous construction-site robot: Nav2 navigation, red/green sheet '
                'control, OpenCV zone verification and BulbNet light-bulb counting.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'destination_selector = construction_robot.destination_selector:main',
            'sheet_detector = construction_robot.sheet_detector:main',
            'zone_inspector = construction_robot.zone_inspector:main',
            'bulb_counter = construction_robot.bulb_counter:main',
            'live_view = construction_robot.live_view:main',
            'zone_recorder = construction_robot.zone_recorder:main',
        ],
    },
)
