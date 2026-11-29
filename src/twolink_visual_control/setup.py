from setuptools import setup
from glob import glob
name='twolink_visual_control'
setup(name=name,version='0.1.6',packages=[name],data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),('share/'+name,['package.xml']),('share/'+name+'/config',glob('config/*.yaml'))],install_requires=['setuptools'],zip_safe=True,maintainer='team',maintainer_email='team@example.invalid',description='2R visual servoing prototype',license='Apache-2.0',entry_points={'console_scripts':['visual_servoing = twolink_visual_control.node:main','marker_pose_bridge = twolink_visual_control.pose_bridge:main']})
